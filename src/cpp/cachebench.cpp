// Cache-resident inference benchmark for the stage-10 Graph-GPT.
//
// Compares the same stage-10 weights stored as float32 and as int8 with
// per-row symmetric scales. Weights are read from the exported files; int8
// weights are used directly by the dot products (activations stay float32).
// The optional 50 MB buffer is touched before every token to evict the
// model weights from L3 and force the RAM-resident case.
//
// Build: src/cpp/build_cachebench.ps1
// Run:   cachebench.exe --variant f32|f32t|i8|i8t --tokens 500 --out file.json

#include "json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kGraphPath = "results/graphs/graphgpt-deep.json";
constexpr size_t kWidth = 512;
constexpr size_t kLayers = 6;
constexpr int kPad = 0;
constexpr int kBos = 1;
constexpr int kUnk = 2;
constexpr int kEos = 3;

struct ModelF32 {
    size_t nWords = 0;
    std::vector<float> codebook;              // nWords * W, compacted rows 1..V
    std::vector<float> wordNorm;              // nWords
    std::vector<std::vector<float>> b;        // [L][W*W], row-major [out][in]
    std::vector<std::vector<float>> aDiag;    // [L][W]
    std::vector<std::vector<float>> bias;     // [L][W]
    std::vector<float> outMat;                // [W*W]
    float logitScale = 20.0f;
    size_t weightBytes = 0;
};

struct ModelI8 {
    size_t nWords = 0;
    std::vector<int8_t> codebook;
    std::vector<float> cbScale;
    std::vector<float> wordNorm;
    std::vector<std::vector<int8_t>> b;
    std::vector<std::vector<float>> bScale;
    std::vector<std::vector<float>> aDiag;
    std::vector<std::vector<float>> bias;
    std::vector<int8_t> outMat;
    std::vector<float> outScale;
    float logitScale = 20.0f;
    size_t weightBytes = 0;
};

struct State {
    std::vector<std::vector<float>> s;
    std::vector<float> u;
    std::vector<float> z;
    std::vector<float> sNew;

    State() : s(kLayers, std::vector<float>(kWidth, 0.0f)),
              u(kWidth, 0.0f), z(kWidth, 0.0f), sNew(kWidth, 0.0f) {}

    void reset() {
        for (auto& v : s) std::fill(v.begin(), v.end(), 0.0f);
        std::fill(u.begin(), u.end(), 0.0f);
        std::fill(z.begin(), z.end(), 0.0f);
        std::fill(sNew.begin(), sNew.end(), 0.0f);
    }
};

double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

bool loadF32(ModelF32& m, std::vector<std::string>& words, std::string& err) {
    LoadedGraph lg;
    if (!loadDiffGraph(kGraphPath, lg, err)) return false;
    if (!lg.isGenerate || lg.stateLayers != static_cast<int>(kLayers)) {
        err = "expected the stage-10 generate graph";
        return false;
    }
    WordSpec& ws = lg.wordSpec;
    std::filesystem::path cbPath;
    if (!findRelative(ws.vectors, kGraphPath, cbPath)) {
        err = "codebook not found: " + ws.vectors;
        return false;
    }
    ws.vectors = cbPath.string();
    if (!readCodebookMeta(ws.vectors, ws, err)) return false;
    if (ws.width != static_cast<int>(kWidth) || ws.nWords <= 0) {
        err = "unexpected width or vocabulary";
        return false;
    }
    ParamStore ps;
    if (!loadGenerateParams(ws, kGraphPath, ps, err)) return false;

    const size_t V = static_cast<size_t>(ws.nWords);
    const size_t W = kWidth;
    std::vector<float> raw;
    if (!readFloatFile(cbPath, (V + 1) * W, raw)) {
        err = "codebook has the wrong size";
        return false;
    }
    m.nWords = V;
    m.codebook.assign(raw.begin() + static_cast<std::ptrdiff_t>(W), raw.end());
    m.wordNorm.resize(V);
    for (size_t i = 0; i < V; ++i) {
        const float* row = m.codebook.data() + i * W;
        double acc = 0.0;
        for (size_t j = 0; j < W; ++j) acc += static_cast<double>(row[j]) * row[j];
        m.wordNorm[i] = static_cast<float>(std::sqrt(acc));
    }

    if (ps.matrices.size() != 2 * kLayers + 1 || ps.vectors.size() < kLayers) {
        err = "unexpected matrix or bias count";
        return false;
    }
    m.b.resize(kLayers);
    m.aDiag.resize(kLayers);
    m.bias.resize(kLayers);
    for (size_t l = 0; l < kLayers; ++l) {
        const std::vector<float>& a = ps.matrices[2 * l];
        m.aDiag[l].resize(W);
        for (size_t j = 0; j < W; ++j) m.aDiag[l][j] = a[j * W + j];
        m.b[l] = std::move(ps.matrices[2 * l + 1]);
        m.bias[l] = std::move(ps.vectors[l]);
    }
    m.outMat = std::move(ps.matrices[2 * kLayers]);
    m.logitScale = static_cast<float>(ws.logitScale);
    words = ws.words;

    m.weightBytes = m.codebook.size() * sizeof(float) + m.wordNorm.size() * sizeof(float) +
                    m.outMat.size() * sizeof(float);
    for (size_t l = 0; l < kLayers; ++l) {
        m.weightBytes += m.b[l].size() * sizeof(float) +
                         m.aDiag[l].size() * sizeof(float) +
                         m.bias[l].size() * sizeof(float);
    }
    return true;
}

void quantizeRow(const float* src, int8_t* dst, size_t n, float& scale) {
    float maxAbs = 0.0f;
    for (size_t i = 0; i < n; ++i) maxAbs = std::max(maxAbs, std::fabs(src[i]));
    scale = (maxAbs > 0.0f) ? maxAbs / 127.0f : 1.0f;
    const float inv = 1.0f / scale;
    for (size_t i = 0; i < n; ++i) {
        int v = static_cast<int>(std::lrintf(src[i] * inv));
        v = std::max(-127, std::min(127, v));
        dst[i] = static_cast<int8_t>(v);
    }
}

void quantizeMatrix(const std::vector<float>& src, std::vector<int8_t>& dst,
                    std::vector<float>& scales) {
    const size_t rows = src.size() / kWidth;
    dst.resize(src.size());
    scales.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        quantizeRow(src.data() + r * kWidth, dst.data() + r * kWidth, kWidth, scales[r]);
    }
}

void buildI8(const ModelF32& f, ModelI8& m) {
    m.nWords = f.nWords;
    m.codebook.resize(f.codebook.size());
    m.cbScale.resize(f.nWords);
    for (size_t i = 0; i < f.nWords; ++i) {
        quantizeRow(f.codebook.data() + i * kWidth, m.codebook.data() + i * kWidth,
                    kWidth, m.cbScale[i]);
    }
    m.wordNorm = f.wordNorm;
    m.b.resize(kLayers);
    m.bScale.resize(kLayers);
    m.aDiag = f.aDiag;
    m.bias = f.bias;
    for (size_t l = 0; l < kLayers; ++l) quantizeMatrix(f.b[l], m.b[l], m.bScale[l]);
    quantizeMatrix(f.outMat, m.outMat, m.outScale);
    m.logitScale = f.logitScale;

    m.weightBytes = m.codebook.size() * sizeof(int8_t) + m.cbScale.size() * sizeof(float) +
                    m.wordNorm.size() * sizeof(float) +
                    m.outMat.size() * sizeof(int8_t) + m.outScale.size() * sizeof(float);
    for (size_t l = 0; l < kLayers; ++l) {
        m.weightBytes += m.b[l].size() * sizeof(int8_t) +
                         m.bScale[l].size() * sizeof(float) +
                         m.aDiag[l].size() * sizeof(float) +
                         m.bias[l].size() * sizeof(float);
    }
}

void freeF32Weights(ModelF32& m) {
    std::vector<float>().swap(m.codebook);
    std::vector<float>().swap(m.wordNorm);
    std::vector<std::vector<float>>().swap(m.b);
    std::vector<std::vector<float>>().swap(m.aDiag);
    std::vector<std::vector<float>>().swap(m.bias);
    std::vector<float>().swap(m.outMat);
}

#if defined(__AVX2__)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}
#endif

inline float dotF32(const float* __restrict a, const float* __restrict b, size_t n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float s = hsum256(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
#endif
}

inline float dotI8F32(const int8_t* __restrict q, const float* __restrict x,
                      size_t n, float scale) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i q0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
        const __m128i q1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i + 8));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += static_cast<float>(q[i]) * x[i];
    return s * scale;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += static_cast<float>(q[i]) * x[i];
        s1 += static_cast<float>(q[i + 1]) * x[i + 1];
        s2 += static_cast<float>(q[i + 2]) * x[i + 2];
        s3 += static_cast<float>(q[i + 3]) * x[i + 3];
    }
    for (; i < n; ++i) s0 += static_cast<float>(q[i]) * x[i];
    return ((s0 + s1) + (s2 + s3)) * scale;
#endif
}

void consumeF32(const ModelF32& m, State& st, int token) {
    std::memcpy(st.u.data(), m.codebook.data() + static_cast<size_t>(token) * kWidth,
                kWidth * sizeof(float));
    for (size_t l = 0; l < kLayers; ++l) {
        const float* mat = m.b[l].data();
        const float* ad = m.aDiag[l].data();
        const float* bi = m.bias[l].data();
        for (size_t j = 0; j < kWidth; ++j) {
            st.sNew[j] = ad[j] * st.s[l][j] + bi[j] +
                         dotF32(mat + j * kWidth, st.u.data(), kWidth);
        }
        for (size_t j = 0; j < kWidth; ++j) {
            st.s[l][j] = st.sNew[j];
            st.u[j] += std::tanh(st.sNew[j]);
        }
    }
    for (size_t j = 0; j < kWidth; ++j) {
        st.z[j] = dotF32(m.outMat.data() + j * kWidth, st.u.data(), kWidth);
    }
}

void consumeI8(const ModelI8& m, State& st, int token) {
    const size_t row = static_cast<size_t>(token) * kWidth;
    const float sc = m.cbScale[static_cast<size_t>(token)];
    for (size_t j = 0; j < kWidth; ++j) st.u[j] = static_cast<float>(m.codebook[row + j]) * sc;
    for (size_t l = 0; l < kLayers; ++l) {
        const int8_t* mat = m.b[l].data();
        const float* ms = m.bScale[l].data();
        const float* ad = m.aDiag[l].data();
        const float* bi = m.bias[l].data();
        for (size_t j = 0; j < kWidth; ++j) {
            st.sNew[j] = ad[j] * st.s[l][j] + bi[j] +
                         dotI8F32(mat + j * kWidth, st.u.data(), kWidth, ms[j]);
        }
        for (size_t j = 0; j < kWidth; ++j) {
            st.s[l][j] = st.sNew[j];
            st.u[j] += std::tanh(st.sNew[j]);
        }
    }
    for (size_t j = 0; j < kWidth; ++j) {
        st.z[j] = dotI8F32(m.outMat.data() + j * kWidth, st.u.data(), kWidth,
                            m.outScale[j]);
    }
}

int argmaxF32(const ModelF32& m, const float* z, bool allowEos) {
    float norm = 0.0f;
    for (size_t j = 0; j < kWidth; ++j) norm += z[j] * z[j];
    const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);
    int best = -1;
    float bestCos = -2.0f;
    for (size_t i = 0; i < m.nWords; ++i) {
        if (i == kPad || i == kBos || i == kUnk) continue;
        if (!allowEos && i == kEos) continue;
        const float dot = dotF32(m.codebook.data() + i * kWidth, z, kWidth);
        const float cos = dot * inv / m.wordNorm[i];
        if (cos > bestCos) {
            bestCos = cos;
            best = static_cast<int>(i);
        }
    }
    return best;
}

int argmaxI8(const ModelI8& m, const float* z, bool allowEos) {
    float norm = 0.0f;
    for (size_t j = 0; j < kWidth; ++j) norm += z[j] * z[j];
    const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);
    int best = -1;
    float bestCos = -2.0f;
    for (size_t i = 0; i < m.nWords; ++i) {
        if (i == kPad || i == kBos || i == kUnk) continue;
        if (!allowEos && i == kEos) continue;
        const float dot = dotI8F32(m.codebook.data() + i * kWidth, z, kWidth, m.cbScale[i]);
        const float cos = dot * inv / m.wordNorm[i];
        if (cos > bestCos) {
            bestCos = cos;
            best = static_cast<int>(i);
        }
    }
    return best;
}

void thrashBuffer(std::vector<uint8_t>& buf) {
    volatile uint8_t* p = buf.data();
    const size_t n = buf.size();
    for (size_t i = 0; i < n; i += 64) p[i] = static_cast<uint8_t>(p[i] + 1);
}

struct RunResult {
    std::vector<double> tokenMs;
    std::vector<double> graphMs;
    std::vector<double> searchMs;
    std::vector<double> evictMs;
    std::vector<int> ids;
    double totalSeconds = 0.0;
};

template <typename Model>
RunResult runBench(const Model& model, bool useThrash, size_t thrashBytes,
                   const std::vector<int>& prompt, int warmup, int tokens) {
    RunResult res;
    res.tokenMs.reserve(static_cast<size_t>(tokens));
    res.graphMs.reserve(static_cast<size_t>(tokens));
    res.searchMs.reserve(static_cast<size_t>(tokens));
    res.evictMs.reserve(static_cast<size_t>(tokens));
    res.ids.reserve(static_cast<size_t>(tokens));

    std::vector<uint8_t> thrash;
    if (useThrash) thrash.assign(thrashBytes, 0);

    State st;
    st.reset();
    for (const int id : prompt) {
        if constexpr (std::is_same_v<Model, ModelF32>) consumeF32(model, st, id);
        else consumeI8(model, st, id);
    }

    const auto runStart = Clock::now();
    auto step = [&](bool record) {
        double evict = 0.0;
        if (useThrash) {
            const auto t = Clock::now();
            thrashBuffer(thrash);
            evict = secondsSince(t) * 1e3;
        }
        const auto t0 = Clock::now();
        const int token = [&] {
            if constexpr (std::is_same_v<Model, ModelF32>) return argmaxF32(model, st.z.data(), false);
            else return argmaxI8(model, st.z.data(), false);
        }();
        const auto t1 = Clock::now();
        if constexpr (std::is_same_v<Model, ModelF32>) consumeF32(model, st, token);
        else consumeI8(model, st, token);
        const auto t2 = Clock::now();
        if (record) {
            res.evictMs.push_back(evict);
            res.searchMs.push_back(std::chrono::duration<double>(t1 - t0).count() * 1e3);
            res.graphMs.push_back(std::chrono::duration<double>(t2 - t1).count() * 1e3);
            res.tokenMs.push_back(std::chrono::duration<double>(t2 - t0).count() * 1e3);
            res.ids.push_back(token);
        }
    };
    for (int i = 0; i < warmup; ++i) step(false);
    for (int i = 0; i < tokens; ++i) step(true);
    res.totalSeconds = secondsSince(runStart);
    return res;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
    return v[idx];
}

double mean(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

struct QualityResult {
    size_t positions = 0;
    size_t scored = 0;
    size_t top1F32 = 0;
    size_t top1I8 = 0;
    size_t agree = 0;
};

QualityResult runQuality(const ModelF32& f, const ModelI8& q, const std::vector<int>& ids) {
    QualityResult r;
    State sf, sq;
    for (size_t t = 0; t + 1 < ids.size(); ++t) {
        consumeF32(f, sf, ids[t]);
        consumeI8(q, sq, ids[t]);
        const int target = ids[t + 1];
        const int pf = argmaxF32(f, sf.z.data(), true);
        const int pq = argmaxI8(q, sq.z.data(), true);
        ++r.positions;
        if (pf == pq) ++r.agree;
        if (target != kPad && target != kBos && target != kUnk) {
            ++r.scored;
            if (pf == target) ++r.top1F32;
            if (pq == target) ++r.top1I8;
        }
    }
    return r;
}

std::string jsonNumber(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

std::string jsonNumbers(const std::vector<double>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += jsonNumber(v[i]);
    }
    s += "]";
    return s;
}

std::string jsonInts(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

bool writeFile(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << text;
    return static_cast<bool>(f);
}

std::vector<int> promptIds(const std::string& prompt,
                           const std::unordered_map<std::string, int>& index) {
    std::vector<int> out;
    size_t start = 0;
    while (start < prompt.size()) {
        while (start < prompt.size() && prompt[start] == ' ') ++start;
        size_t end = start;
        while (end < prompt.size() && prompt[end] != ' ') ++end;
        if (end > start) {
            const std::string w = prompt.substr(start, end - start);
            const auto it = index.find(w);
            if (it != index.end()) out.push_back(it->second);
        }
        start = end;
    }
    return out;
}

}   // namespace

int main(int argc, char** argv) {
    std::string mode = "bench";
    std::string variant = "f32";
    std::string outPath;
    std::string qualityPath;
    std::string prompt = "once upon a time";
    int tokens = 500;
    int warmup = 32;
    int thrashMb = 50;
    int core = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[cachebench] error: missing value after %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--mode") mode = value("--mode");
        else if (arg == "--variant") variant = value("--variant");
        else if (arg == "--out") outPath = value("--out");
        else if (arg == "--quality-file") qualityPath = value("--quality-file");
        else if (arg == "--prompt") prompt = value("--prompt");
        else if (arg == "--tokens") tokens = std::atoi(value("--tokens").c_str());
        else if (arg == "--warmup") warmup = std::atoi(value("--warmup").c_str());
        else if (arg == "--thrash-mb") thrashMb = std::atoi(value("--thrash-mb").c_str());
        else if (arg == "--core") core = std::atoi(value("--core").c_str());
        else {
            std::fprintf(stderr, "[cachebench] error: unknown option %s\n", arg.c_str());
            return 2;
        }
    }

#if defined(_WIN32)
    if (core >= 0) {
        const DWORD_PTR mask = static_cast<DWORD_PTR>(1) << (core % 64);
        if (!SetThreadAffinityMask(GetCurrentThread(), mask)) {
            std::fprintf(stderr, "[cachebench] warning: cannot pin to core %d\n", core);
        }
    }
#endif

    std::string err;
    ModelF32 f;
    std::vector<std::string> words;
    if (!loadF32(f, words, err)) {
        std::fprintf(stderr, "[cachebench] load error: %s\n", err.c_str());
        return 1;
    }
    std::unordered_map<std::string, int> wordIndex;
    wordIndex.reserve(words.size() * 2);
    for (size_t i = 0; i < words.size(); ++i) wordIndex.emplace(words[i], static_cast<int>(i));

    if (mode == "quality") {
        if (qualityPath.empty()) {
            std::fprintf(stderr, "[cachebench] error: --quality-file is required\n");
            return 2;
        }
        std::ifstream qf(qualityPath);
        if (!qf) {
            std::fprintf(stderr, "[cachebench] error: cannot open %s\n", qualityPath.c_str());
            return 1;
        }
        std::vector<int> ids;
        int id = 0;
        while (qf >> id) ids.push_back(id);
        ModelI8 q;
        buildI8(f, q);
        const QualityResult r = runQuality(f, q, ids);
        std::string js = "{\n";
        js += "  \"positions\": " + std::to_string(r.positions) + ",\n";
        js += "  \"scored\": " + std::to_string(r.scored) + ",\n";
        js += "  \"top1_f32\": " + std::to_string(r.top1F32) + ",\n";
        js += "  \"top1_i8\": " + std::to_string(r.top1I8) + ",\n";
        js += "  \"agree\": " + std::to_string(r.agree) + ",\n";
        js += "  \"top1_f32_rate\": " + jsonNumber(r.scored ? double(r.top1F32) / r.scored : 0.0) + ",\n";
        js += "  \"top1_i8_rate\": " + jsonNumber(r.scored ? double(r.top1I8) / r.scored : 0.0) + ",\n";
        js += "  \"agree_rate\": " + jsonNumber(r.positions ? double(r.agree) / r.positions : 0.0) + "\n";
        js += "}\n";
        std::printf("[cachebench] quality positions=%zu scored=%zu top1_f32=%.4f top1_i8=%.4f agree=%.4f\n",
                    r.positions, r.scored,
                    r.scored ? double(r.top1F32) / static_cast<double>(r.scored) : 0.0,
                    r.scored ? double(r.top1I8) / static_cast<double>(r.scored) : 0.0,
                    r.positions ? double(r.agree) / static_cast<double>(r.positions) : 0.0);
        if (!outPath.empty() && !writeFile(outPath, js)) {
            std::fprintf(stderr, "[cachebench] error: cannot write %s\n", outPath.c_str());
            return 1;
        }
        return 0;
    }

    const bool isI8 = variant == "i8" || variant == "i8t";
    const bool useThrash = variant == "f32t" || variant == "i8t";
    if (!(variant == "f32" || variant == "f32t" || variant == "i8" || variant == "i8t")) {
        std::fprintf(stderr, "[cachebench] error: variant must be f32, f32t, i8, or i8t\n");
        return 2;
    }

    const std::vector<int> promptSeq = promptIds(prompt, wordIndex);
    if (promptSeq.empty()) {
        std::fprintf(stderr, "[cachebench] error: prompt has no known words\n");
        return 1;
    }
    const size_t thrashBytes = static_cast<size_t>(std::max(0, thrashMb)) * 1024ull * 1024ull;

    RunResult rr;
    size_t weightBytes = 0;
    if (isI8) {
        ModelI8 q;
        buildI8(f, q);
        freeF32Weights(f);
        weightBytes = q.weightBytes;
        rr = runBench(q, useThrash, thrashBytes, promptSeq, warmup, tokens);
    } else {
        weightBytes = f.weightBytes;
        rr = runBench(f, useThrash, thrashBytes, promptSeq, warmup, tokens);
    }

    const double medToken = median(rr.tokenMs);
    const double medGraph = median(rr.graphMs);
    const double medSearch = median(rr.searchMs);
    const double medEvict = median(rr.evictMs);
    const double meanToken = mean(rr.tokenMs);
    const double p95Token = percentile(rr.tokenMs, 0.95);
    const double tokensPerSec = (medToken > 0.0) ? 1000.0 / medToken : 0.0;
    const double totalPerToken = medToken + medEvict;
    const double totalTokensPerSec = (totalPerToken > 0.0) ? 1000.0 / totalPerToken : 0.0;

    std::printf("[cachebench] variant=%s tokens=%d weight_bytes=%zu median_ms=%.4f "
                "mean_ms=%.4f p95_ms=%.4f graph_ms=%.4f search_ms=%.4f evict_ms=%.4f "
                "tok_s=%.1f total_ms=%.4f total_tok_s=%.1f\n",
                variant.c_str(), tokens, weightBytes, medToken, meanToken, p95Token,
                medGraph, medSearch, medEvict, tokensPerSec, totalPerToken, totalTokensPerSec);

    std::string js = "{\n";
    js += "  \"variant\": \"" + variant + "\",\n";
    js += "  \"tokens\": " + std::to_string(tokens) + ",\n";
    js += "  \"warmup\": " + std::to_string(warmup) + ",\n";
    js += "  \"thrash_mb\": " + std::to_string(thrashMb) + ",\n";
    js += "  \"weight_bytes\": " + std::to_string(weightBytes) + ",\n";
    js += "  \"working_bytes\": " +
          std::to_string(weightBytes + (useThrash ? thrashBytes : 0)) + ",\n";
    js += "  \"median_ms\": " + jsonNumber(medToken) + ",\n";
    js += "  \"mean_ms\": " + jsonNumber(meanToken) + ",\n";
    js += "  \"p95_ms\": " + jsonNumber(p95Token) + ",\n";
    js += "  \"median_graph_ms\": " + jsonNumber(medGraph) + ",\n";
    js += "  \"median_search_ms\": " + jsonNumber(medSearch) + ",\n";
    js += "  \"median_evict_ms\": " + jsonNumber(medEvict) + ",\n";
    js += "  \"tokens_per_sec\": " + jsonNumber(tokensPerSec) + ",\n";
    js += "  \"total_ms\": " + jsonNumber(totalPerToken) + ",\n";
    js += "  \"total_tokens_per_sec\": " + jsonNumber(totalTokensPerSec) + ",\n";
    js += "  \"seconds\": " + jsonNumber(rr.totalSeconds) + ",\n";
    js += "  \"per_token_ms\": " + jsonNumbers(rr.tokenMs) + ",\n";
    js += "  \"per_token_evict_ms\": " + jsonNumbers(rr.evictMs) + ",\n";
    js += "  \"ids\": " + jsonInts(rr.ids) + "\n";
    js += "}\n";
    if (!outPath.empty() && !writeFile(outPath, js)) {
        std::fprintf(stderr, "[cachebench] error: cannot write %s\n", outPath.c_str());
        return 1;
    }
    return 0;
}
