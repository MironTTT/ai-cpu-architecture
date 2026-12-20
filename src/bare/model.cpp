#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace bare {
namespace {

const char kMagic[8] = {'B', 'A', 'R', 'E', '1', '0', '2', '4'};

template <typename T>
bool writePod(std::ostream& os, const T& value) {
    os.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return os.good();
}

template <typename T>
bool readPod(std::istream& is, T& value) {
    is.read(reinterpret_cast<char*>(&value), sizeof(T));
    return is.good();
}

bool allowedTarget(uint16_t id, int vocabSize, bool ignoreEos) noexcept {
    if (id < kEos || id >= vocabSize) return false;
    if (ignoreEos && id == kEos) return false;
    return true;
}

int sampleCandidates(const std::vector<Candidate>& sortedCandidates, double temperature,
                     std::mt19937_64& rng) {
    if (sortedCandidates.empty()) return -1;
    if (temperature <= 1e-9) return static_cast<int>(sortedCandidates.front().target);
    double total = 0.0;
    std::vector<double> weights(sortedCandidates.size());
    const double exponent = 1.0 / temperature;
    for (size_t i = 0; i < sortedCandidates.size(); ++i) {
        const double w = std::pow(static_cast<double>(sortedCandidates[i].count), exponent);
        weights[i] = w;
        total += w;
    }
    if (!(total > 0.0)) return static_cast<int>(sortedCandidates.front().target);
    std::uniform_real_distribution<double> dist(0.0, total);
    double r = dist(rng);
    for (size_t i = 0; i < sortedCandidates.size(); ++i) {
        r -= weights[i];
        if (r <= 0.0) return static_cast<int>(sortedCandidates[i].target);
    }
    return static_cast<int>(sortedCandidates.back().target);
}

inline bool softBetter(const SoftCandidate& a, const SoftCandidate& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    return a.target < b.target;
}

// Keep the `keep` best soft candidates in data[0..n).
void selectBestSoft(SoftCandidate* data, size_t n, size_t keep) noexcept {
    if (keep == 0 || keep >= n) return;
    auto siftDown = [&](size_t i) {
        for (;;) {
            const size_t left = i * 2 + 1;
            if (left >= keep) break;
            size_t worst = i;
            if (softBetter(data[worst], data[left])) worst = left;
            const size_t right = left + 1;
            if (right < keep && softBetter(data[worst], data[right])) worst = right;
            if (worst == i) break;
            const SoftCandidate tmp = data[i];
            data[i] = data[worst];
            data[worst] = tmp;
            i = worst;
        }
    };
    for (size_t i = keep / 2; i-- > 0;) siftDown(i);
    for (size_t i = keep; i < n; ++i) {
        if (softBetter(data[i], data[0])) {
            data[0] = data[i];
            siftDown(0);
        }
    }
}

int sampleSoftCandidates(const std::vector<SoftCandidate>& sortedCandidates, double temperature,
                         bool softmaxSampling, std::mt19937_64& rng) {
    if (sortedCandidates.empty()) return -1;
    if (temperature <= 1e-9) return static_cast<int>(sortedCandidates.front().target);
    double total = 0.0;
    double stackWeights[64];
    std::vector<double> heapWeights;
    const size_t n = sortedCandidates.size();
    double* weights = stackWeights;
    if (n > 64) {
        heapWeights.resize(n);
        weights = heapWeights.data();
    }
    const double exponent = 1.0 / temperature;
    const double maxScore = sortedCandidates.front().score;
    for (size_t i = 0; i < n; ++i) {
        const double base = std::max(sortedCandidates[i].score, 1e-300);
        const double w = softmaxSampling
                             ? std::exp((base - maxScore) / temperature)
                             : std::pow(base, exponent);
        weights[i] = w;
        total += w;
    }
    if (!(total > 0.0)) return static_cast<int>(sortedCandidates.front().target);
    const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
    double r = u * total;
    for (size_t i = 0; i < n; ++i) {
        r -= weights[i];
        if (r <= 0.0) return static_cast<int>(sortedCandidates[i].target);
    }
    return static_cast<int>(sortedCandidates.back().target);
}

uint64_t fnv1a(const std::string& text) noexcept {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : text) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

void addPlane(uint64_t* acc, int planes, uint64_t x, int bit) noexcept {
    uint64_t carry = x;
    for (int j = bit; j < planes && carry != 0; ++j) {
        const uint64_t nextCarry = acc[j] & carry;
        acc[j] ^= carry;
        carry = nextCarry;
    }
}

}   // namespace

bool BareModel::init(const Vocabulary& vocab, int window, uint64_t seed, int tableMB,
                     int shards, std::string& error) {
    ModelOptions options;
    options.window = window;
    options.seed = seed;
    options.tableMB = tableMB;
    options.shards = shards;
    options.contextWindow = window;
    options.codebookTables = kCodebookTables;
    options.codebookKeyBits = kCodebookKeyBits;
    return init(vocab, options, error);
}

void BareModel::finalizeContextOptions(std::string& error, bool& ok) {
    ok = false;
    if (contextWindow_ < 1 || contextWindow_ > window_ || contextWindow_ > 16) {
        error = "context window must be in [1, window] and at most 16";
        return;
    }
    if (weights_.empty()) {
        weights_.assign(static_cast<size_t>(contextWindow_), 1);
        if (contextWindow_ >= 2) {
            weights_[static_cast<size_t>(contextWindow_ - 2)] = 2;
            weights_[static_cast<size_t>(contextWindow_ - 1)] = 4;
        }
    }
    if (static_cast<int>(weights_.size()) != contextWindow_) {
        error = "weight count does not match context window";
        return;
    }
    uint32_t total = 0;
    for (uint16_t w : weights_) {
        if (w == 0) {
            error = "context weights must be positive";
            return;
        }
        total += w;
        if (total > 65535) {
            error = "context weight sum exceeds 65535";
            return;
        }
    }
    if (total == 0) {
        error = "context weights sum to zero";
        return;
    }
    threshold_ = static_cast<int>(total / 2 + 1);
    fastBundle8_ = contextWindow_ == 8 && weights_.size() == 8 &&
                   weights_[0] == 1 && weights_[1] == 1 && weights_[2] == 1 &&
                   weights_[3] == 1 && weights_[4] == 1 && weights_[5] == 1 &&
                   weights_[6] == 2 && weights_[7] == 4;
    ok = true;
}

bool BareModel::init(const Vocabulary& vocab, const ModelOptions& options,
                     std::string& error) {
    if (options.window < 1 || options.window > 16) {
        error = "window must be in [1, 16]";
        return false;
    }
    if (options.contextWindow < 1 || options.contextWindow > options.window) {
        error = "context window must be in [1, window]";
        return false;
    }
    if (options.tableMB < 1) {
        error = "table MB must be positive";
        return false;
    }
    if (options.codebookTables < 1 || options.codebookTables > 64 ||
        options.codebookKeyBits < 1 || options.codebookKeyBits > 16) {
        error = "codebook tables must be in [1, 64] and key bits in [1, 16]";
        return false;
    }
    if (options.lshTables < 1 || options.lshTables > 64 ||
        options.lshKeyBits < 1 || options.lshKeyBits > 16) {
        error = "LSH tables must be in [1, 64] and key bits in [1, 16]";
        return false;
    }
    if (options.topM < 1 || options.topM > 256 || options.neighbors < 1 ||
        options.neighbors > 64) {
        error = "topM must be in [1, 256] and neighbors in [1, 64]";
        return false;
    }
    if (options.radiusBits < 0 || options.radiusBits > kBits ||
        options.maxDist < 0 || options.maxDist > kBits) {
        error = "radius and decode max distance must be in [0, 1024]";
        return false;
    }
    if (!(options.beta >= 0.0) || !(options.priorScale >= 0.0) || options.priorTop < 0) {
        error = "beta and prior scale must be non-negative";
        return false;
    }
    if (options.charN < 1 || options.charN > 8) {
        error = "character n-gram order must be in [1, 8]";
        return false;
    }
    if (vocab.words.size() < kFirstWord ||
        vocab.words[0] != "<pad>" || vocab.words[1] != "<bos>" ||
        vocab.words[2] != "<unk>" || vocab.words[3] != "<eos>") {
        error = "vocabulary must start with <pad>, <bos>, <unk>, <eos>";
        return false;
    }
    try {
        vocab_ = vocab;
        vocab_.buildIndex();
        window_ = options.window;
        seed_ = options.seed;
        maxDist_ = options.maxDist;
        fuzzyMode_ = options.fuzzy;
        contextMode_ = options.contextMode;
        codebookKind_ = options.codebookKind;
        contextWindow_ = options.contextWindow;
        weights_ = options.weights;
        lshTables_ = options.lshTables;
        lshKeyBits_ = options.lshKeyBits;
        neighbors_ = options.neighbors;
        radiusBits_ = options.radiusBits;
        topM_ = options.topM;
        beta_ = options.beta;
        priorScale_ = options.priorScale;
        priorTop_ = options.priorTop;
        codebookTables_ = options.codebookTables;
        codebookKeyBits_ = options.codebookKeyBits;
        charN_ = options.charN;
        embeddingsPath_ = options.embeddingsPath;
        resonanceIterations_ = std::max(1, std::min(options.resonanceIterations, 8));
        resonanceWeight_ = std::max(0.0, options.resonanceWeight);
        softmaxSampling_ = options.softmaxSampling;

        bool ok = false;
        finalizeContextOptions(error, ok);
        if (!ok) return false;

        if (!buildCodebook(vocab_, error)) return false;
        buildRoleCodebook();
        index_.build(codebook_, hv::mix64(seed_ ^ 0x9e3779b97f4a7c15ULL),
                     codebookTables_, codebookKeyBits_);
        index_.setMaxDist(maxDist_);
        if (fuzzyMode_) {
            fuzzy_.init(options.tableMB, lshTables_, lshKeyBits_,
                        hv::mix64(seed_ ^ 0x0f0221a55eULL));
        } else {
            memory_.init(options.tableMB, options.shards);
        }
        const size_t n = codebook_.size();
        unigram_.assign(n, 0);
        unigramOrder_.clear();
        unigramReady_ = false;
        score_.assign(n, 0);
        scoreStamp_.assign(n, 0);
        support_.assign(n, 0);
        nearest_.assign(n, kBits);
        expTable_.resize(static_cast<size_t>(kBits + 1));
        for (int d = 0; d <= kBits; ++d) {
            const double v = std::exp(-beta_ * static_cast<double>(d)) * 16777216.0;
            expTable_[static_cast<size_t>(d)] = static_cast<uint32_t>(v + 0.5);
        }
        priorScore_.assign(n, 0);
        scoreCounter_ = 0;
        scoreTouched_.clear();
        scoreTouched_.reserve(512);
        resonanceScore_.assign(n, 0);
        resonanceStamp_.assign(n, 0);
        resonanceTouched_.clear();
        resonanceBits_.assign(static_cast<size_t>(kBits), 0);
        resonanceTokens_.clear();
        fuzzyHits_.clear();
        fuzzyInserted_ = 0;
        fuzzyReinforced_ = 0;
        fuzzyExactHits_ = 0;
        ensureUnigramOrder();
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    return true;
}

bool BareModel::readSemanticCodebook(const std::string& path, std::string& error) {
    std::ifstream is(path, std::ios::binary);
    if (!is) {
        error = "cannot open semantic codebook: " + path;
        return false;
    }
    char magic[8];
    is.read(magic, sizeof(magic));
    static const char kHvMagic[8] = {'B', 'A', 'R', 'E', 'H', 'V', '0', '1'};
    if (!is || std::memcmp(magic, kHvMagic, sizeof(magic)) != 0) {
        error = "not a BARE semantic codebook: " + path;
        return false;
    }
    uint32_t version = 0, n = 0, bits = 0, dim = 0;
    if (!readPod(is, version) || !readPod(is, n) || !readPod(is, bits) || !readPod(is, dim)) {
        error = "truncated semantic codebook header: " + path;
        return false;
    }
    if (version != 1 || bits != static_cast<uint32_t>(kBits)) {
        error = "unsupported semantic codebook geometry: " + path;
        return false;
    }
    if (n != vocab_.words.size()) {
        error = "semantic codebook vocab size does not match vocabulary";
        return false;
    }
    codebook_.resize(n);
    is.read(reinterpret_cast<char*>(codebook_.data()),
            static_cast<std::streamsize>(static_cast<size_t>(n) * sizeof(HV)));
    if (!is) {
        error = "truncated semantic codebook data: " + path;
        return false;
    }
    if (!is.eof()) {
        // The exporter writes exactly n hypervectors; trailing bytes mean a bad file.
        char extra = 0;
        if (is.read(&extra, 1)) {
            error = "semantic codebook has trailing bytes: " + path;
            return false;
        }
    }
    return true;
}

bool BareModel::buildCodebook(const Vocabulary& vocab, std::string& error) {
    if (codebookKind_ == CodebookKind::Semantic) {
        if (embeddingsPath_.empty()) {
            error = "--embeddings FILE is required for --codebook semantic";
            return false;
        }
        return readSemanticCodebook(embeddingsPath_, error);
    }
    codebook_.assign(vocab.words.size(), HV{});
    if (codebookKind_ == CodebookKind::Word) {
        for (size_t id = 0; id < codebook_.size(); ++id) {
            hv::makeConcept(codebook_[id], seed_, static_cast<uint32_t>(id));
        }
        return true;
    }
    std::unordered_map<std::string, HV> cache;
    std::vector<uint16_t> sums(static_cast<size_t>(kBits), 0);
    const int n = std::max(1, charN_);
    for (size_t id = 0; id < vocab.words.size(); ++id) {
        const std::string& word = vocab.words[id];
        const std::string padded = "<" + word + ">";
        std::fill(sums.begin(), sums.end(), static_cast<uint16_t>(0));
        size_t grams = 0;
        auto apply = [&](const std::string& gram) {
            auto it = cache.find(gram);
            if (it == cache.end()) {
                HV v;
                hv::makeConcept(v, seed_ ^ fnv1a(gram), 0x9e3779b9u);
                it = cache.emplace(gram, v).first;
            }
            const HV& v = it->second;
            for (int b = 0; b < kBits; ++b) {
                sums[static_cast<size_t>(b)] +=
                    static_cast<uint16_t>((v.w[b >> 6] >> (b & 63)) & 1ULL);
            }
            ++grams;
        };
        if (padded.size() >= static_cast<size_t>(n)) {
            for (size_t i = 0; i + static_cast<size_t>(n) <= padded.size(); ++i) {
                apply(padded.substr(i, static_cast<size_t>(n)));
            }
        } else {
            apply(padded);
        }
        const uint64_t half = static_cast<uint64_t>(grams) / 2;
        for (int b = 0; b < kBits; ++b) {
            if (static_cast<uint64_t>(sums[static_cast<size_t>(b)]) > half) {
                codebook_[id].w[b >> 6] |= 1ULL << (b & 63);
            }
        }
    }
    return true;
}

void BareModel::buildRoleCodebook() {
    const size_t n = codebook_.size();
    const size_t roles = static_cast<size_t>(contextWindow_);
    if (n == 0 || roles == 0) {
        roleCodebook_.clear();
        return;
    }
    roleCodebook_.resize(roles * n);
    for (size_t pos = 0; pos < roles; ++pos) {
        const int shift = (static_cast<int>(pos) * kRoleStride) & (kBits - 1);
        HV* dst = roleCodebook_.data() + pos * n;
        if (shift == 0) {
            std::memcpy(dst, codebook_.data(), n * sizeof(HV));
        } else {
            for (size_t id = 0; id < n; ++id) {
                hv::rotateLeft(codebook_[id], shift, dst[id]);
            }
        }
    }
}

void BareModel::addResonanceScores(const HV& ctx, uint32_t scoreCounter) {
    resonanceTouched_.clear();
    if (resonanceIterations_ <= 1 || fuzzyHits_.empty() || codebook_.empty()) return;
    std::fill(resonanceBits_.begin(), resonanceBits_.end(), 0);
    uint64_t totalWeight = 0;
    HV link;
    HV plain;
    for (const FuzzyHit& h : fuzzyHits_) {
        if (h.target >= codebook_.size() || h.cell < 0) continue;
        hv::xorInto(link, fuzzy_.cellKey(h.cell), codebook_[h.target]);
        hv::xorInto(plain, link, ctx);
        uint32_t weight = std::max<uint32_t>(1u, std::min<uint32_t>(h.count, 4096u));
        for (int b = 0; b < kBits; ++b) {
            if ((plain.w[b >> 6] >> (b & 63)) & 1ULL) {
                resonanceBits_[static_cast<size_t>(b)] += weight;
            }
        }
        totalWeight += weight;
    }
    if (totalWeight == 0) return;
    HV readout;
    hv::zero(readout);
    const uint64_t half = totalWeight / 2;
    for (int b = 0; b < kBits; ++b) {
        if (resonanceBits_[static_cast<size_t>(b)] > half) {
            readout.w[b >> 6] |= 1ULL << (b & 63);
        }
    }
    for (int iter = 0; iter < resonanceIterations_; ++iter) {
        const HashCodebook::Result res = index_.search(readout);
        if (res.id < 0) break;
        const double decay = std::exp(-beta_ * static_cast<double>(res.dist));
        const double scaled = resonanceWeight_ * decay * 16777216.0 /
                              static_cast<double>(iter + 1);
        const uint32_t contribution = static_cast<uint32_t>(scaled + 0.5);
        const uint16_t id = static_cast<uint16_t>(res.id);
        if (resonanceStamp_[id] != scoreCounter) {
            resonanceStamp_[id] = scoreCounter;
            resonanceScore_[id] = 0;
            resonanceTouched_.push_back(id);
        }
        resonanceScore_[id] += contribution;
        hv::xorInto(readout, readout, codebook_[id]);
        bool any = false;
        for (int w = 0; w < kWords; ++w) {
            if (readout.w[w] != 0) { any = true; break; }
        }
        if (!any) break;
    }
}

void BareModel::contextVector(const uint16_t* contextTokens, HV& out) const {
    const int offset = window_ - contextWindow_;
    if (contextMode_ == ContextMode::Exact) {
        hv::zero(out);
        if (!roleCodebook_.empty()) {
            const size_t n = codebook_.size();
            for (int pos = 0; pos < contextWindow_; ++pos) {
                const uint16_t id = contextTokens[offset + pos];
                if (id >= n) continue;
                const HV& role = roleCodebook_[static_cast<size_t>(pos) * n + id];
                hv::xorInto(out, out, role);
            }
            return;
        }
        for (int pos = 0; pos < contextWindow_; ++pos) {
            const uint16_t id = contextTokens[offset + pos];
            if (id >= codebook_.size()) continue;
            HV rotated;
            hv::rotateLeft(codebook_[id], (pos * kRoleStride) & (kBits - 1), rotated);
            hv::xorInto(out, out, rotated);
        }
        return;
    }

    const HV* inputs[16];
    HV fallbackInputs[16];
    uint16_t wts[16];
    int n = 0;
    uint32_t total = 0;
    const size_t vocabCount = codebook_.size();
    for (int pos = 0; pos < contextWindow_; ++pos) {
        const uint16_t id = contextTokens[offset + pos];
        if (id >= vocabCount) continue;
        if (!roleCodebook_.empty()) {
            inputs[n] = &roleCodebook_[static_cast<size_t>(pos) * vocabCount + id];
        } else {
            const int shift = (pos * kRoleStride) & (kBits - 1);
            if (shift == 0) fallbackInputs[n] = codebook_[id];
            else hv::rotateLeft(codebook_[id], shift, fallbackInputs[n]);
            inputs[n] = &fallbackInputs[n];
        }
        wts[n] = weights_[static_cast<size_t>(pos)];
        total += wts[n];
        ++n;
    }
    if (n == 0 || total == 0) {
        hv::zero(out);
        return;
    }
    if (contextMode_ == ContextMode::Xor) {
        hv::zero(out);
        for (int i = 0; i < n; ++i) hv::xorInto(out, out, *inputs[i]);
        return;
    }
    if (fastBundle8_ && n == 8) {
        // Weights are [1,1,1,1,1,1,2,4] and the threshold is 7. Compress the
        // six unit bits, the 2-bit and the 4-bit into a two-plane sum with
        // carry-save adders, then test >= 7 with one AND/OR expression.
        const HV& a = *inputs[0];
        const HV& b = *inputs[1];
        const HV& c = *inputs[2];
        const HV& d = *inputs[3];
        const HV& e = *inputs[4];
        const HV& f = *inputs[5];
        const HV& q = *inputs[6];
        const HV& r = *inputs[7];
        for (int w = 0; w < kWords; ++w) {
            const uint64_t p0 = a.w[w], p1 = b.w[w], p2 = c.w[w];
            const uint64_t p3 = d.w[w], p4 = e.w[w], p5 = f.w[w];
            const uint64_t qw = q.w[w], rw = r.w[w];

            const uint64_t sA = p0 ^ p1 ^ p2;
            const uint64_t cA = (p0 & p1) | (p2 & (p0 ^ p1));
            const uint64_t sB = p3 ^ p4 ^ p5;
            const uint64_t cB = (p3 & p4) | (p5 & (p3 ^ p4));
            const uint64_t t0 = sA ^ sB;
            const uint64_t t1 = sA & sB;
            const uint64_t u0 = cA ^ cB;
            const uint64_t u1 = cA & cB;
            const uint64_t v0 = t1 ^ u0;
            const uint64_t v1 = t1 & u0;
            const uint64_t c4 = v1 | u1;
            const uint64_t nv0 = v0 ^ qw;
            const uint64_t nv2 = v0 & qw;
            const uint64_t w4 = c4 ^ nv2 ^ rw;
            const uint64_t w8 = (c4 & nv2) | (rw & (c4 ^ nv2));
            out.w[w] = w8 | (w4 & nv0 & t0);
        }
        return;
    }

    int planes = 0;
    for (uint32_t t = total; t != 0; t >>= 1) ++planes;
    const uint64_t threshold = static_cast<uint64_t>(total / 2 + 1);
    for (int w = 0; w < kWords; ++w) {
        uint64_t acc[16] = {};
        for (int i = 0; i < n; ++i) {
            uint32_t weight = wts[i];
            int bit = 0;
            while (weight != 0) {
                if ((weight & 1u) != 0) addPlane(acc, planes, inputs[i]->w[w], bit);
                weight >>= 1;
                ++bit;
            }
        }
        uint64_t greater = 0;
        uint64_t equal = ~0ULL;
        for (int j = planes - 1; j >= 0; --j) {
            const uint64_t tb = ((threshold >> j) & 1ULL) ? ~0ULL : 0ULL;
            greater |= equal & acc[j] & ~tb;
            equal &= ~(acc[j] ^ tb);
        }
        out.w[w] = greater | equal;
    }
}

bool BareModel::update(const HV& ctx, uint16_t target) {
    if (target >= codebook_.size()) return false;
    bool ok = false;
    if (fuzzyMode_) {
        FuzzyUpdateStats stats;
        ok = fuzzy_.update(ctx, target, neighbors_, radiusBits_, &stats);
        if (ok) {
            if (stats.inserted) ++fuzzyInserted_;
            if (stats.exactHit) ++fuzzyExactHits_;
            fuzzyReinforced_ += static_cast<uint64_t>(stats.reinforced);
        }
    } else {
        ok = memory_.update(ctx, target, codebook_[target]);
    }
    if (!ok) return false;
    ++unigram_[target];
    unigramReady_ = false;
    return true;
}

bool BareModel::updatePair(const uint16_t* contextTokens, uint16_t target) {
    HV ctx;
    contextVector(contextTokens, ctx);
    return update(ctx, target);
}

void BareModel::query(const HV& ctx, std::vector<Candidate>& out) {
    if (!fuzzyMode_) {
        memory_.query(ctx, out);
        return;
    }
    out.clear();
    fuzzy_.query(ctx, topM_, fuzzyHits_);
    if (fuzzyHits_.empty()) return;
    if (score_.size() != codebook_.size()) return;
    if (++scoreCounter_ == 0) {
        std::fill(scoreStamp_.begin(), scoreStamp_.end(), 0);
        scoreCounter_ = 1;
    }
    scoreTouched_.clear();
    for (const FuzzyHit& h : fuzzyHits_) {
        if (h.target >= score_.size()) continue;
        const uint16_t t = static_cast<uint16_t>(h.target);
        if (scoreStamp_[t] != scoreCounter_) {
            scoreStamp_[t] = scoreCounter_;
            score_[t] = 0;
            scoreTouched_.push_back(t);
        }
        score_[t] += static_cast<uint64_t>(h.count);
    }
    out.reserve(scoreTouched_.size());
    for (uint16_t t : scoreTouched_) {
        const uint16_t c = static_cast<uint16_t>(
            std::min<uint32_t>(static_cast<uint32_t>(score_[t]), 0xffffu));
        out.push_back(Candidate{t, c});
    }
    std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.target < b.target;
    });
}

void BareModel::querySoft(const HV& ctx, std::vector<SoftCandidate>& out) {
    out.clear();
    if (!fuzzyMode_) return;
    ensureUnigramOrder();
    fuzzy_.query(ctx, topM_, fuzzyHits_);
    if (score_.size() != codebook_.size()) return;
    if (++scoreCounter_ == 0) {
        std::fill(scoreStamp_.begin(), scoreStamp_.end(), 0);
        scoreCounter_ = 1;
    }
    scoreTouched_.clear();
    for (const FuzzyHit& h : fuzzyHits_) {
        if (h.target >= score_.size()) continue;
        const uint16_t t = static_cast<uint16_t>(h.target);
        if (scoreStamp_[t] != scoreCounter_) {
            scoreStamp_[t] = scoreCounter_;
            score_[t] = 0;
            support_[t] = 0;
            nearest_[t] = kBits;
            scoreTouched_.push_back(t);
        }
        score_[t] += static_cast<uint64_t>(
                         expTable_[static_cast<size_t>(std::min(h.dist, kBits))]) *
                     static_cast<uint64_t>(h.count);
        support_[t] += static_cast<uint32_t>(h.count);
        if (h.dist < nearest_[t]) nearest_[t] = h.dist;
    }
    addResonanceScores(ctx, scoreCounter_);
    const int nPrior = std::min<int>(priorTop_, static_cast<int>(unigramOrder_.size()));
    for (int i = 0; i < nPrior; ++i) {
        const uint16_t t = unigramOrder_[static_cast<size_t>(i)];
        if (t >= score_.size()) continue;
        if (scoreStamp_[t] != scoreCounter_) {
            scoreStamp_[t] = scoreCounter_;
            score_[t] = 0;
            support_[t] = 0;
            nearest_[t] = kBits;
            scoreTouched_.push_back(t);
        }
    }
    for (uint16_t t : resonanceTouched_) {
        if (t >= score_.size()) continue;
        if (scoreStamp_[t] != scoreCounter_) {
            scoreStamp_[t] = scoreCounter_;
            score_[t] = 0;
            support_[t] = 0;
            nearest_[t] = kBits;
            scoreTouched_.push_back(t);
        }
        score_[t] += resonanceScore_[t];
    }
    out.reserve(scoreTouched_.size());
    for (uint16_t t : scoreTouched_) {
        SoftCandidate c;
        c.target = t;
        c.score = static_cast<double>(score_[t] + static_cast<uint64_t>(priorScore_[t])) *
                  kScoreScaleInv;
        c.nearestDist = nearest_[t];
        c.support = static_cast<uint16_t>(std::min<uint32_t>(support_[t], 0xffffu));
        out.push_back(c);
    }
    const auto cmp = [](const SoftCandidate& a, const SoftCandidate& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.target < b.target;
    };
    const size_t keep = 64;
    if (out.size() > keep) {
        std::nth_element(out.begin(), out.begin() + static_cast<ptrdiff_t>(keep),
                         out.end(), cmp);
        out.resize(keep);
    }
    std::sort(out.begin(), out.end(), cmp);
}

bool BareModel::decode(const HV& ctx, uint16_t target, DecodeResult& result) {
    if (!fuzzyMode_) return memory_.decode(ctx, target, index_, maxDist_, result);
    result = DecodeResult{};
    if (target >= codebook_.size()) return false;
    fuzzy_.query(ctx, topM_, fuzzyHits_);
    int bestCell = -1;
    int bestDist = kBits + 1;
    for (const FuzzyHit& h : fuzzyHits_) {
        if (h.target == target && h.dist < bestDist) {
            bestDist = h.dist;
            bestCell = h.cell;
        }
    }
    if (bestCell < 0) return false;
    HV link;
    HV plain;
    hv::xorInto(link, fuzzy_.cellKey(bestCell), codebook_[target]);
    hv::xorInto(plain, link, ctx);
    const HashCodebook::Result r = index_.search(plain);
    result.id = r.id;
    result.dist = r.dist;
    result.found = (r.id >= 0 && r.dist <= maxDist_);
    return true;
}

bool BareModel::verifyCandidate(const HV& ctx, uint16_t target) {
    if (!fuzzyMode_) {
        DecodeResult result;
        if (!memory_.decode(ctx, target, index_, maxDist_, result)) return false;
        return result.found && result.id == static_cast<int>(target);
    }
    fuzzy_.query(ctx, topM_, fuzzyHits_);
    for (const FuzzyHit& h : fuzzyHits_) {
        if (h.target == target && h.dist <= maxDist_) return true;
    }
    return false;
}

bool BareModel::exactAssociation(const HV& ctx, uint16_t target) {
    if (!fuzzyMode_) return memory_.lookup(ctx, target);
    fuzzy_.query(ctx, topM_, fuzzyHits_);
    for (const FuzzyHit& h : fuzzyHits_) {
        if (h.target == target && h.dist == 0) return true;
    }
    return false;
}

void BareModel::ensureUnigramOrder() {
    if (unigramReady_) return;
    unigramOrder_.clear();
    for (size_t id = kEos; id < unigram_.size(); ++id) {
        if (unigram_[id] > 0) unigramOrder_.push_back(static_cast<uint16_t>(id));
    }
    std::sort(unigramOrder_.begin(), unigramOrder_.end(), [this](uint16_t a, uint16_t b) {
        if (unigram_[a] != unigram_[b]) return unigram_[a] > unigram_[b];
        return a < b;
    });
    if (priorScore_.size() != unigram_.size()) priorScore_.assign(unigram_.size(), 0);
    for (size_t id = 0; id < unigram_.size(); ++id) {
        const double v =
            priorScale_ * std::log(static_cast<double>(unigram_[id]) + 1.0) * 16777216.0;
        priorScore_[id] = static_cast<int64_t>(v + 0.5);
    }
    unigramReady_ = true;
}

const std::vector<uint16_t>& BareModel::unigramOrder() {
    ensureUnigramOrder();
    return unigramOrder_;
}

void BareModel::setResonance(int iterations, double weight) {
    resonanceIterations_ = std::max(1, std::min(iterations, 8));
    resonanceWeight_ = std::max(0.0, weight);
}

void BareModel::setScoring(double beta, double priorScale, int priorTop, int topM) {
    beta_ = std::max(0.0, beta);
    priorScale_ = std::max(0.0, priorScale);
    priorTop_ = std::max(0, priorTop);
    topM_ = std::max(1, std::min(topM, 256));
    if (!expTable_.empty()) {
        for (int d = 0; d <= kBits; ++d) {
            const double v = std::exp(-beta_ * static_cast<double>(d)) * 16777216.0;
            expTable_[static_cast<size_t>(d)] = static_cast<uint32_t>(v + 0.5);
        }
    }
    unigramReady_ = false;
    ensureUnigramOrder();
}

std::vector<uint16_t> BareModel::encodeText(const std::string& text) const {
    std::vector<uint16_t> ids;
    for (const std::string& token : tokenize(text)) ids.push_back(vocab_.id(token));
    return ids;
}

Generation BareModel::generate(const std::vector<uint16_t>& promptIds, int maxTokens,
                               double temperature, int topK, uint64_t rngSeed,
                               bool ignoreEos, bool verifyLinks) {
    Generation result;
    if (maxTokens <= 0) return result;
    topK = std::max(1, topK);
    ensureUnigramOrder();

    std::vector<uint16_t> history(static_cast<size_t>(window_), kBos);
    const size_t take = std::min(promptIds.size(), history.size());
    for (size_t i = 0; i < take; ++i) {
        history[history.size() - take + i] = promptIds[promptIds.size() - take + i];
    }
    std::mt19937_64 rng(rngSeed);
    std::vector<Candidate> raw;
    std::vector<Candidate> selected;
    std::vector<SoftCandidate> chosen;
    chosen.reserve(static_cast<size_t>(std::min(topK, 64)));
    HV ctx;
    for (int step = 0; step < maxTokens; ++step) {
        contextVector(history.data(), ctx);
        int next = -1;
        if (fuzzyMode_) {
            fuzzy_.query(ctx, topM_, fuzzyHits_);
            if (++scoreCounter_ == 0) {
                std::fill(scoreStamp_.begin(), scoreStamp_.end(), 0);
                scoreCounter_ = 1;
            }
            scoreTouched_.clear();
            for (const FuzzyHit& h : fuzzyHits_) {
                if (h.target >= score_.size()) continue;
                const uint16_t t = static_cast<uint16_t>(h.target);
                if (scoreStamp_[t] != scoreCounter_) {
                    scoreStamp_[t] = scoreCounter_;
                    score_[t] = 0;
                    support_[t] = 0;
                    nearest_[t] = kBits;
                    scoreTouched_.push_back(t);
                }
                score_[t] += static_cast<uint64_t>(
                                 expTable_[static_cast<size_t>(std::min(h.dist, kBits))]) *
                             static_cast<uint64_t>(h.count);
                support_[t] += static_cast<uint32_t>(h.count);
                if (h.dist < nearest_[t]) nearest_[t] = h.dist;
            }
            addResonanceScores(ctx, scoreCounter_);
            const int nPrior = std::min<int>(priorTop_,
                                             static_cast<int>(unigramOrder_.size()));
            for (int i = 0; i < nPrior; ++i) {
                const uint16_t t = unigramOrder_[static_cast<size_t>(i)];
                if (t >= score_.size()) continue;
                if (scoreStamp_[t] != scoreCounter_) {
                    scoreStamp_[t] = scoreCounter_;
                    score_[t] = 0;
                    support_[t] = 0;
                    nearest_[t] = kBits;
                    scoreTouched_.push_back(t);
                }
            }
            for (uint16_t t : resonanceTouched_) {
                if (t >= score_.size()) continue;
                if (scoreStamp_[t] != scoreCounter_) {
                    scoreStamp_[t] = scoreCounter_;
                    score_[t] = 0;
                    support_[t] = 0;
                    nearest_[t] = kBits;
                    scoreTouched_.push_back(t);
                }
                score_[t] += resonanceScore_[t];
            }
            chosen.clear();
            if (topK <= 32) {
                // Insert into the sorted topK directly; typical topK is 5.
                for (uint16_t t : scoreTouched_) {
                    if (!allowedTarget(t, vocabSize(), ignoreEos)) continue;
                    const uint16_t sup =
                        static_cast<uint16_t>(std::min<uint32_t>(support_[t], 0xffffu));
                    if (verifyLinks && sup > 0 && nearest_[t] > maxDist_) continue;
                    SoftCandidate c;
                    c.target = t;
                    c.score = static_cast<double>(
                                  score_[t] + static_cast<uint64_t>(priorScore_[t])) *
                              kScoreScaleInv;
                    c.nearestDist = nearest_[t];
                    c.support = sup;
                    size_t pos = chosen.size();
                    while (pos > 0 && softBetter(c, chosen[pos - 1])) --pos;
                    if (pos < static_cast<size_t>(topK)) {
                        if (chosen.size() < static_cast<size_t>(topK)) {
                            chosen.push_back(SoftCandidate{});
                        }
                        for (size_t j = chosen.size() - 1; j > pos; --j) {
                            chosen[j] = chosen[j - 1];
                        }
                        chosen[pos] = c;
                    }
                }
            } else {
                for (uint16_t t : scoreTouched_) {
                    if (!allowedTarget(t, vocabSize(), ignoreEos)) continue;
                    const uint16_t sup =
                        static_cast<uint16_t>(std::min<uint32_t>(support_[t], 0xffffu));
                    if (verifyLinks && sup > 0 && nearest_[t] > maxDist_) continue;
                    SoftCandidate c;
                    c.target = t;
                    c.score = static_cast<double>(
                                  score_[t] + static_cast<uint64_t>(priorScore_[t])) *
                              kScoreScaleInv;
                    c.nearestDist = nearest_[t];
                    c.support = sup;
                    chosen.push_back(c);
                }
                if (chosen.size() > static_cast<size_t>(topK)) {
                    selectBestSoft(chosen.data(), chosen.size(), static_cast<size_t>(topK));
                    chosen.resize(static_cast<size_t>(topK));
                }
                if (!chosen.empty()) std::sort(chosen.begin(), chosen.end(), softBetter);
            }
            if (chosen.empty()) {
                for (uint16_t id : unigramOrder_) {
                    if (!allowedTarget(id, vocabSize(), ignoreEos)) continue;
                    SoftCandidate c;
                    c.target = id;
                    c.score = static_cast<double>(priorScore_[id]) * kScoreScaleInv;
                    c.support = 0;
                    c.nearestDist = kBits;
                    chosen.push_back(c);
                    if (static_cast<int>(chosen.size()) >= topK) break;
                }
            }
            if (chosen.empty()) break;
            next = sampleSoftCandidates(chosen, temperature, softmaxSampling_, rng);
        } else {
            raw.clear();
            memory_.query(ctx, raw);
            std::sort(raw.begin(), raw.end(), [](const Candidate& a, const Candidate& b) {
                if (a.count != b.count) return a.count > b.count;
                return a.target < b.target;
            });
            selected.clear();
            for (const Candidate& c : raw) {
                if (!allowedTarget(c.target, vocabSize(), ignoreEos)) continue;
                if (verifyLinks && !verifyCandidate(ctx, c.target)) continue;
                selected.push_back(c);
                if (static_cast<int>(selected.size()) >= topK) break;
            }
            if (selected.empty()) {
                for (uint16_t id : unigramOrder_) {
                    if (!allowedTarget(id, vocabSize(), ignoreEos)) continue;
                    selected.push_back(Candidate{id, static_cast<uint16_t>(
                        std::min<uint32_t>(unigram_[id], 0xffffu))});
                    if (static_cast<int>(selected.size()) >= topK) break;
                }
            }
            if (selected.empty()) break;
            next = sampleCandidates(selected, temperature, rng);
        }
        if (next < 0) break;
        const uint16_t token = static_cast<uint16_t>(next);
        result.tokens.push_back(token);
        ++result.steps;
        if (token == kEos && !ignoreEos) {
            result.hitEos = true;
            break;
        }
        std::rotate(history.begin(), history.begin() + 1, history.end());
        history.back() = token;
    }
    return result;
}

bool BareModel::writeHeader(std::ostream& os) const {
    if (!writePod(os, kMagic)) return false;
    const uint32_t version = 3;
    const uint32_t win = static_cast<uint32_t>(window_);
    const uint32_t maxDist = static_cast<uint32_t>(maxDist_);
    const uint32_t shardCount = fuzzyMode_ ? 0u : static_cast<uint32_t>(memory_.shards());
    const uint64_t buckets = fuzzyMode_ ? 0ULL
                                        : static_cast<uint64_t>(memory_.bucketsPerShard());
    const uint32_t vocabCount = static_cast<uint32_t>(vocab_.words.size());
    const uint32_t memoryMode = fuzzyMode_ ? 1u : 0u;
    const uint32_t weightCount = static_cast<uint32_t>(weights_.size());
    const uint64_t fuzzyCapacity = fuzzyMode_ ? static_cast<uint64_t>(fuzzy_.capacity()) : 0ULL;
    bool ok = writePod(os, version) && writePod(os, seed_) && writePod(os, win) &&
              writePod(os, maxDist) && writePod(os, shardCount) && writePod(os, buckets) &&
              writePod(os, vocabCount) &&
              writePod(os, static_cast<uint32_t>(contextMode_)) &&
              writePod(os, static_cast<uint32_t>(codebookKind_)) &&
              writePod(os, static_cast<uint32_t>(contextWindow_)) &&
              writePod(os, memoryMode) &&
              writePod(os, static_cast<uint32_t>(codebookTables_)) &&
              writePod(os, static_cast<uint32_t>(codebookKeyBits_)) &&
              writePod(os, static_cast<uint32_t>(charN_)) &&
              writePod(os, static_cast<uint32_t>(lshTables_)) &&
              writePod(os, static_cast<uint32_t>(lshKeyBits_)) &&
              writePod(os, static_cast<uint32_t>(topM_)) &&
              writePod(os, static_cast<uint32_t>(neighbors_)) &&
              writePod(os, static_cast<uint32_t>(radiusBits_)) &&
              writePod(os, static_cast<uint32_t>(priorTop_)) && writePod(os, beta_) &&
              writePod(os, priorScale_) && writePod(os, fuzzyCapacity) &&
              writePod(os, weightCount);
    if (!ok) return false;
    for (uint16_t w : weights_) {
        if (!writePod(os, w)) return false;
    }
    if (!writePod(os, static_cast<uint32_t>(resonanceIterations_)) ||
        !writePod(os, resonanceWeight_) ||
        !writePod(os, static_cast<uint32_t>(softmaxSampling_ ? 1u : 0u))) {
        return false;
    }
    return os.good();
}

bool BareModel::readHeader(std::istream& is, std::string& error) {
    char magic[8];
    is.read(magic, sizeof(magic));
    if (!is || std::memcmp(magic, kMagic, sizeof(magic)) != 0) {
        error = "not a BARE model file";
        return false;
    }
    uint32_t version = 0;
    if (!readPod(is, version)) {
        error = "truncated BARE header";
        return false;
    }
    if (version != 1 && version != 2 && version != 3) {
        error = "unsupported BARE model version";
        return false;
    }
    fileVersion_ = version;
    if (!readPod(is, seed_)) {
        error = "truncated BARE header";
        return false;
    }
    uint32_t win = 0, maxDist = 0, shardCount = 0, vocabCount = 0;
    uint64_t buckets = 0;
    if (!readPod(is, win) || !readPod(is, maxDist) || !readPod(is, shardCount) ||
        !readPod(is, buckets) || !readPod(is, vocabCount)) {
        error = "truncated BARE header";
        return false;
    }
    if (win < 1 || win > 16 || vocabCount < kFirstWord) {
        error = "invalid BARE header geometry";
        return false;
    }
    window_ = static_cast<int>(win);
    maxDist_ = static_cast<int>(maxDist);
    vocab_.words.resize(vocabCount);

    if (version == 1) {
        if (shardCount == 0 || (shardCount & (shardCount - 1)) != 0 || buckets == 0) {
            error = "invalid BARE header geometry";
            return false;
        }
        fuzzyMode_ = false;
        contextMode_ = ContextMode::Exact;
        codebookKind_ = CodebookKind::Word;
        contextWindow_ = static_cast<int>(win);
        weights_.clear();
        codebookTables_ = 8;
        codebookKeyBits_ = 12;
        charN_ = 3;
        lshTables_ = 12;
        lshKeyBits_ = 13;
        topM_ = 32;
        neighbors_ = 4;
        radiusBits_ = 384;
        beta_ = 0.02;
        priorScale_ = 0.01;
        priorTop_ = 16;
        resonanceIterations_ = 1;
        resonanceWeight_ = 0.35;
        softmaxSampling_ = false;
        bool ok = false;
        finalizeContextOptions(error, ok);
        if (!ok) return false;
        try {
            memory_.setGeometry(shardCount, static_cast<size_t>(buckets));
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
        return true;
    }

    uint32_t contextMode = 0, codebookKind = 0, contextWindow = 0, memoryMode = 0;
    uint32_t codebookTables = 0, codebookKeyBits = 0, charN = 0;
    uint32_t lshTables = 0, lshKeyBits = 0, topM = 0, neighbors = 0, radiusBits = 0;
    uint32_t priorTop = 0, weightCount = 0;
    double beta = 0.0, priorScale = 0.0;
    uint64_t fuzzyCapacity = 0;
    if (!readPod(is, contextMode) || !readPod(is, codebookKind) ||
        !readPod(is, contextWindow) || !readPod(is, memoryMode) ||
        !readPod(is, codebookTables) || !readPod(is, codebookKeyBits) ||
        !readPod(is, charN) || !readPod(is, lshTables) || !readPod(is, lshKeyBits) ||
        !readPod(is, topM) || !readPod(is, neighbors) || !readPod(is, radiusBits) ||
        !readPod(is, priorTop) || !readPod(is, beta) || !readPod(is, priorScale) ||
        !readPod(is, fuzzyCapacity) || !readPod(is, weightCount)) {
        error = "truncated BARE header";
        return false;
    }
    if (contextMode > static_cast<uint32_t>(ContextMode::Xor) ||
        codebookKind > static_cast<uint32_t>(CodebookKind::Semantic) ||
        (version < 3 && codebookKind == static_cast<uint32_t>(CodebookKind::Semantic)) ||
        contextWindow < 1 || contextWindow > win || memoryMode > 1 ||
        codebookTables < 1 || codebookTables > 64 || codebookKeyBits < 1 ||
        codebookKeyBits > 16 || charN < 1 || charN > 8 || lshTables < 1 ||
        lshTables > 64 || lshKeyBits < 1 || lshKeyBits > 16 || topM < 1 ||
        topM > 256 || neighbors < 1 || neighbors > 64 || radiusBits > kBits ||
        priorTop > 4096 || weightCount != contextWindow) {
        error = "invalid BARE header fields";
        return false;
    }
    if (!(beta >= 0.0) || !(priorScale >= 0.0)) {
        error = "invalid BARE header parameters";
        return false;
    }
    contextMode_ = static_cast<ContextMode>(contextMode);
    codebookKind_ = static_cast<CodebookKind>(codebookKind);
    contextWindow_ = static_cast<int>(contextWindow);
    fuzzyMode_ = (memoryMode == 1);
    codebookTables_ = static_cast<int>(codebookTables);
    codebookKeyBits_ = static_cast<int>(codebookKeyBits);
    charN_ = static_cast<int>(charN);
    lshTables_ = static_cast<int>(lshTables);
    lshKeyBits_ = static_cast<int>(lshKeyBits);
    topM_ = static_cast<int>(topM);
    neighbors_ = static_cast<int>(neighbors);
    radiusBits_ = static_cast<int>(radiusBits);
    priorTop_ = static_cast<int>(priorTop);
    beta_ = beta;
    priorScale_ = priorScale;
    weights_.resize(weightCount);
    for (uint32_t i = 0; i < weightCount; ++i) {
        if (!readPod(is, weights_[i])) {
            error = "truncated BARE weights";
            return false;
        }
    }
    resonanceIterations_ = 1;
    resonanceWeight_ = 0.35;
    softmaxSampling_ = false;
    if (version >= 3) {
        uint32_t resonance = 0;
        uint32_t softmax = 0;
        if (!readPod(is, resonance) || !readPod(is, resonanceWeight_) ||
            !readPod(is, softmax)) {
            error = "truncated BARE version 3 fields";
            return false;
        }
        if (resonance < 1 || resonance > 8 || softmax > 1 ||
            !(resonanceWeight_ >= 0.0)) {
            error = "invalid BARE resonance fields";
            return false;
        }
        resonanceIterations_ = static_cast<int>(resonance);
        softmaxSampling_ = (softmax == 1);
    }
    bool ok = false;
    finalizeContextOptions(error, ok);
    if (!ok) return false;
    try {
        if (fuzzyMode_) {
            if (fuzzyCapacity == 0) {
                error = "invalid fuzzy memory capacity";
                return false;
            }
            fuzzy_.setGeometry(static_cast<size_t>(fuzzyCapacity), lshTables_, lshKeyBits_,
                               hv::mix64(seed_ ^ 0x0f0221a55eULL));
        } else {
            if (shardCount == 0 || (shardCount & (shardCount - 1)) != 0 || buckets == 0) {
                error = "invalid BARE header geometry";
                return false;
            }
            memory_.setGeometry(shardCount, static_cast<size_t>(buckets));
        }
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    return true;
}

bool BareModel::save(const std::string& path, std::string& error) const {
    std::ofstream os(path, std::ios::binary);
    if (!os) {
        error = "cannot open model for writing: " + path;
        return false;
    }
    if (!writeHeader(os)) {
        error = "failed to write BARE header";
        return false;
    }
    for (const std::string& word : vocab_.words) {
        const uint32_t len = static_cast<uint32_t>(word.size());
        if (!writePod(os, len)) {
            error = "failed to write vocabulary";
            return false;
        }
        os.write(word.data(), static_cast<std::streamsize>(len));
        if (!os) {
            error = "failed to write vocabulary";
            return false;
        }
    }
    if (codebookKind_ == CodebookKind::Semantic) {
        if (!writePod(os, static_cast<uint64_t>(codebook_.size()))) {
            error = "failed to write semantic codebook size";
            return false;
        }
        os.write(reinterpret_cast<const char*>(codebook_.data()),
                 static_cast<std::streamsize>(codebook_.size() * sizeof(HV)));
        if (!os) {
            error = "failed to write semantic codebook";
            return false;
        }
    }
    for (uint32_t count : unigram_) {
        if (!writePod(os, count)) {
            error = "failed to write unigram counts";
            return false;
        }
    }
    if (fuzzyMode_) {
        if (!fuzzy_.writeTable(os)) {
            error = "failed to write fuzzy memory table";
            return false;
        }
    } else if (!memory_.writeTable(os)) {
        error = "failed to write memory table";
        return false;
    }
    return true;
}

bool BareModel::load(const std::string& path, std::string& error) {
    std::ifstream is(path, std::ios::binary);
    if (!is) {
        error = "cannot open model for reading: " + path;
        return false;
    }
    if (!readHeader(is, error)) return false;
    try {
        for (std::string& word : vocab_.words) {
            uint32_t len = 0;
            if (!readPod(is, len) || len > (1u << 20)) {
                error = "invalid vocabulary entry";
                return false;
            }
            word.resize(len);
            is.read(word.data(), static_cast<std::streamsize>(len));
            if (!is) {
                error = "truncated vocabulary";
                return false;
            }
        }
        vocab_.buildIndex();
        if (vocab_.words.size() < kFirstWord || vocab_.words[0] != "<pad>" ||
            vocab_.words[1] != "<bos>" || vocab_.words[2] != "<unk>" ||
            vocab_.words[3] != "<eos>") {
            error = "invalid BARE vocabulary";
            return false;
        }
        if (codebookKind_ == CodebookKind::Semantic) {
            uint64_t stored = 0;
            if (fileVersion_ < 3 || !readPod(is, stored) ||
                stored != static_cast<uint64_t>(vocab_.words.size())) {
                error = "invalid semantic codebook in model file";
                return false;
            }
            codebook_.resize(static_cast<size_t>(stored));
            is.read(reinterpret_cast<char*>(codebook_.data()),
                    static_cast<std::streamsize>(codebook_.size() * sizeof(HV)));
            if (!is) {
                error = "truncated semantic codebook in model file";
                return false;
            }
        } else {
            if (!buildCodebook(vocab_, error)) return false;
        }
        buildRoleCodebook();
        index_.build(codebook_, hv::mix64(seed_ ^ 0x9e3779b97f4a7c15ULL),
                     codebookTables_, codebookKeyBits_);
        index_.setMaxDist(maxDist_);
        const size_t n = codebook_.size();
        unigram_.resize(n);
        for (uint32_t& count : unigram_) {
            if (!readPod(is, count)) {
                error = "truncated unigram counts";
                return false;
            }
        }
        if (fuzzyMode_) {
            if (!fuzzy_.readTable(is)) {
                error = "truncated fuzzy memory table";
                return false;
            }
        } else if (!memory_.readTable(is)) {
            error = "truncated memory table";
            return false;
        }
        unigramOrder_.clear();
        unigramReady_ = false;
        score_.assign(n, 0);
        scoreStamp_.assign(n, 0);
        support_.assign(n, 0);
        nearest_.assign(n, kBits);
        expTable_.resize(static_cast<size_t>(kBits + 1));
        for (int d = 0; d <= kBits; ++d) {
            const double v = std::exp(-beta_ * static_cast<double>(d)) * 16777216.0;
            expTable_[static_cast<size_t>(d)] = static_cast<uint32_t>(v + 0.5);
        }
        priorScore_.assign(n, 0);
        scoreCounter_ = 0;
        scoreTouched_.clear();
        scoreTouched_.reserve(512);
        resonanceScore_.assign(n, 0);
        resonanceStamp_.assign(n, 0);
        resonanceTouched_.clear();
        resonanceBits_.assign(static_cast<size_t>(kBits), 0);
        resonanceTokens_.clear();
        fuzzyHits_.clear();
        fuzzyInserted_ = 0;
        fuzzyReinforced_ = 0;
        fuzzyExactHits_ = 0;
        ensureUnigramOrder();
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    return true;
}

std::vector<uint16_t> promptToIds(const Vocabulary& vocab, const std::string& prompt) {
    std::vector<uint16_t> ids;
    for (const std::string& token : tokenize(prompt)) ids.push_back(vocab.id(token));
    return ids;
}

std::string idsToText(const Vocabulary& vocab, const std::vector<uint16_t>& ids) {
    std::vector<std::string> tokens;
    for (uint16_t id : ids) {
        if (id >= kFirstWord && id < vocab.words.size()) tokens.push_back(vocab.words[id]);
    }
    return detokenize(tokens);
}

}   // namespace bare
