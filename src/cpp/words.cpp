// Word mode: codebook, table rows, and cosine retrieval.
//
// Rows are never stored. They are rebuilt from the same formulas as the Python
// generator, so equal checksums mean every row matches, not just average
// agreement. The graph never sees the answer label; retrieval by cosine decides.

#include "words.h"

#include "json.h"
#include "tasks.h"   // popcount32 for the hash and hadamard codebooks

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

// Terminates a timed loop without console output: the volatile store cannot be
// elided, and this module never writes to the console.
void sinkGuard(float value) noexcept {
    volatile float keep = value;
    (void)keep;
}

void sinkGuard(double value) noexcept {
    volatile double keep = value;
    (void)keep;
}

// Sign of component j of vector idx in the "hash" codebook: the same formula as
// hashed_sign in Python (linear hash plus parity, no mixing).
float hashedSign(int idx, int j) noexcept {
    const uint32_t x = static_cast<uint32_t>(idx) * 0x9E3779B1u
                     + static_cast<uint32_t>(j) * 0x85EBCA77u;
    return (popcount32(x) & 1) ? -1.0f : 1.0f;
}

// Triple t: enumerate by multiplying with a stride coprime to the triple count.
struct WordTriple { int s, v, o; };

WordTriple wordTriple(const WordSpec& s, int t, uint32_t stride) {
    const uint64_t nouns = static_cast<uint64_t>(s.nNouns);
    const uint64_t total = nouns * static_cast<uint64_t>(s.nVerbs) * nouns;
    const uint64_t k = (static_cast<uint64_t>(t) * stride) % total;
    WordTriple r;
    r.s = static_cast<int>(k % nouns);
    r.v = s.nNouns + static_cast<int>((k / nouns) % static_cast<uint64_t>(s.nVerbs));
    r.o = static_cast<int>((k / (nouns * static_cast<uint64_t>(s.nVerbs))) % nouns);
    return r;
}

// Was this word seen in training? Every heldOutEvery-th was not, counted
// separately for nouns and verbs (otherwise no verb would ever be held out).
bool wordIsSeen(const WordSpec& s, int wordId) {
    if (s.heldOutEvery <= 0) return true;
    const int i = wordId;
    if (i < s.nNouns) return i % s.heldOutEvery != s.heldOutEvery - 1;
    return (i - s.nNouns) % s.heldOutEvery != s.heldOutEvery - 1;
}

// Distractor: a real vector of a formula-chosen word (no RNG), skipping every
// word of the row. The formula must match Python byte for byte, or the C++
// checksum stops matching the recorded one.
int semDistractor(int seed, int nWords, const int* bad, int nBad) {
    int d = static_cast<int>((static_cast<int64_t>(seed) * 7 + 13) %
                             static_cast<int64_t>(nWords));
    for (int guard = 0; guard < nWords; ++guard) {
        bool hit = false;
        for (int k = 0; k < nBad; ++k) if (d == bad[k]) { hit = true; break; }
        if (!hit) return d;
        d = (d + 1) % nWords;
    }
    return d;
}

}   // namespace

void buildWordLexicon(const WordSpec& s, WordLexicon& lex) {
    lex.width  = s.width;
    lex.nWords = s.nWords;
    const size_t W = static_cast<size_t>(s.width);
    const int nVec = s.nWords + 1 + s.nRoles;

    lex.vec.assign(static_cast<size_t>(nVec) * W, 1.0f);   // row 0 = all ones
    for (int idx = 1; idx < nVec; ++idx) {
        float* dst = lex.vec.data() + static_cast<size_t>(idx) * W;
        if (s.lexicon == "hadamard") {
            for (int j = 0; j < s.width; ++j) dst[j] = hadamardBit(idx, j);
        } else {
            for (int j = 0; j < s.width; ++j) dst[j] = hashedSign(idx, j);
        }
    }

    lex.wordMat.assign(static_cast<size_t>(s.nWords) * W, 0.0f);
    lex.wordNorm.assign(static_cast<size_t>(s.nWords), 1.0f);
    for (int i = 0; i < s.nWords; ++i) {
        const float* src = lex.at(1 + i);
        float* dst = lex.wordMat.data() + static_cast<size_t>(i) * W;
        std::memcpy(dst, src, W * sizeof(float));
        double acc = 0.0;
        for (size_t j = 0; j < W; ++j) acc += static_cast<double>(src[j]) * static_cast<double>(src[j]);
        lex.wordNorm[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(acc));
    }
}

// Read the codebook written by Python. The checksums (sum and sum of abs) exist
// so the file cannot be swapped unnoticed; they are recorded in the JSON and
// repeated in the graph. Nothing is printed here: the facts go to CodebookInfo
// and the console layer renders them.
bool loadSemanticLexicon(const WordSpec& s, WordLexicon& lex, std::string& err,
                         CodebookInfo* info) {
    std::filesystem::path path;
    // As given in the JSON (from cwd) first, then next to the graph, so --load
    // also works outside the project root.
    if (!findRelative(s.vectors, s.path, path)) {
        err = "codebook file not found: " + s.vectors;
        return false;
    }
    const size_t W = static_cast<size_t>(s.width);
    const size_t nVec = static_cast<size_t>(s.nWords) + 1 + static_cast<size_t>(s.nRoles);
    std::vector<float> data;
    if (!readFloatFile(path, nVec * W, data)) {
        err = "codebook file has the wrong size: " + path.string();
        return false;
    }

    double sum = 0.0, sumAbs = 0.0;
    for (float v : data) { sum += static_cast<double>(v); sumAbs += std::fabs(static_cast<double>(v)); }
    const bool sumsOk = !s.verifyVectors ||
                        (std::fabs(sum - s.vectorsSum) < 1e-2 &&
                         std::fabs(sumAbs - s.vectorsSumAbs) < 1e-1);

    lex.width  = s.width;
    lex.nWords = s.nWords;
    lex.vec    = std::move(data);
    lex.wordMat.assign(static_cast<size_t>(s.nWords) * W, 0.0f);
    lex.wordNorm.assign(static_cast<size_t>(s.nWords), 1.0f);
    for (int i = 0; i < s.nWords; ++i) {
        const float* src = lex.at(1 + i);
        float* dst = lex.wordMat.data() + static_cast<size_t>(i) * W;
        std::memcpy(dst, src, W * sizeof(float));
        double acc = 0.0;
        for (size_t j = 0; j < W; ++j) acc += static_cast<double>(src[j]) * static_cast<double>(src[j]);
        lex.wordNorm[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(acc));
    }

    if (info) {
        info->path     = path.string();
        info->bytes    = nVec * W * sizeof(float);
        info->rows     = nVec;
        info->width    = s.width;
        info->sum      = sum;
        info->sumAbs   = sumAbs;
        info->verified = s.verifyVectors;
        info->matched  = sumsOk;
    }
    return sumsOk;
}

// Role vector index: 0 subj, 1 verb, 2 obj, 3 clause_a, 4 clause_b, 5 decoy.
int wordRoleIndex(const WordSpec& s, int which) noexcept {
    return s.nWords + 1 + which;
}

std::string wordName(const WordSpec& s, int id) {
    if (id >= 0 && static_cast<size_t>(id) < s.words.size())
        return s.words[static_cast<size_t>(id)];
    return "w" + std::to_string(id);
}

const char* wordRoleName(int role) noexcept {
    switch (role) {
        case 0:  return "who";
        case 1:  return "does what";
        default: return "what";
    }
}

namespace {

// Row generator for the formula tables, same order as _plan/_build in Python.
// emit receives the row [nChannels*width], the channel count, and the labels;
// returning false stops the enumeration.
void forEachWordRow(const WordSpec& s, const WordLexicon& lex, const RowEmitter& emit) {
    const size_t W = static_cast<size_t>(s.width);
    const size_t nCh = static_cast<size_t>(s.nClauses == 1 ? 4 : 5);
    std::vector<float> row(nCh * W, 0.0f);
    std::vector<float> partA(W), partB(W);

    const float* rSubj = lex.at(wordRoleIndex(s, 0));
    const float* rVerb = lex.at(wordRoleIndex(s, 1));
    const float* rObj  = lex.at(wordRoleIndex(s, 2));
    const float* rCA   = lex.at(wordRoleIndex(s, 3));
    const float* rCB   = lex.at(wordRoleIndex(s, 4));
    const float* rRole[3] = {rSubj, rVerb, rObj};
    const float* one = lex.at(0);

    auto fillPart = [&](float* dst, const WordTriple& tr) {
        const float* sv = lex.at(1 + tr.s);
        const float* vv = lex.at(1 + tr.v);
        const float* ov = lex.at(1 + tr.o);
        for (size_t j = 0; j < W; ++j)
            dst[j] = sv[j] * rSubj[j] + vv[j] * rVerb[j] + ov[j] * rObj[j];
    };

    auto emitRow = [&](const WordTriple& a, const WordTriple& b, int nUsed,
                       int role, int clause, bool simple) -> bool {
        fillPart(partA.data(), a);
        float* fact = row.data();
        if (simple) {
            std::memcpy(fact, partA.data(), W * sizeof(float));
        } else {
            fillPart(partB.data(), b);
            for (size_t j = 0; j < W; ++j) fact[j] = partA[j] * rCA[j] + partB[j] * rCB[j];
        }
        if (s.nClauses == 2) {
            // Clause channel: neutral for a simple row, BIND(fact, 1) = fact.
            const float* qc = simple ? one : (clause == 0 ? rCA : rCB);
            std::memcpy(row.data() + W, qc, W * sizeof(float));
            std::memcpy(row.data() + 2 * W, rRole[role], W * sizeof(float));
            std::memcpy(row.data() + 3 * W, one, W * sizeof(float));
        } else {
            // Single clause: no clause question, channel 1 is the role itself.
            std::memcpy(row.data() + W, rRole[role], W * sizeof(float));
            std::memcpy(row.data() + 2 * W, one, W * sizeof(float));
        }

        // Distractor channel: a real word that is definitely not the answer.
        auto isBad = [&](int d) {
            if (d == a.s || d == a.v || d == a.o) return true;
            if (nUsed > 1 && (d == b.s || d == b.v || d == b.o)) return true;
            return false;
        };
        int d = (a.s * 7 + 13 + role) % s.nWords;
        while (isBad(d)) d = (d + 1) % s.nWords;
        std::memcpy(row.data() + (s.nClauses == 2 ? 4 : 3) * W, lex.at(1 + d),
                    W * sizeof(float));

        WordRowInfo info;
        info.role   = role;
        info.clause = clause;
        info.nUsed  = nUsed;
        info.simple = simple;
        const WordTriple& src = (clause == 0) ? a : b;
        info.answer = (role == 0) ? src.s : (role == 1 ? src.v : src.o);
        info.word[0][0] = a.s;
        info.word[0][1] = a.v;
        info.word[0][2] = a.o;
        info.word[1][0] = b.s;
        info.word[1][1] = b.v;
        info.word[1][2] = b.o;
        info.seen = wordIsSeen(s, a.s) && wordIsSeen(s, a.v) && wordIsSeen(s, a.o);
        if (nUsed > 1) {
            info.seen = info.seen && wordIsSeen(s, b.s) && wordIsSeen(s, b.v)
                                  && wordIsSeen(s, b.o);
        }
        return emit(row.data(), nCh, info);
    };

    const int simple = std::min(s.nSimple, s.nTriples);
    for (int t = 0; t < s.nTriples; ++t) {
        const WordTriple a = wordTriple(s, t, s.strideA);
        if (t < simple || s.nClauses == 1) {
            for (int r = 0; r < 3; ++r)
                if (!emitRow(a, a, 1, r, 0, true)) return;
        } else {
            WordTriple b = wordTriple(s, t, s.strideB);
            // Identical clauses (happens once per sweep) are split by shifting
            // the object; the rule must match Python.
            if (b.s == a.s && b.v == a.v && b.o == a.o) b.o = (b.o + 1) % s.nNouns;
            for (int cl = 0; cl < 2; ++cl)
                for (int r = 0; r < 3; ++r)
                    if (!emitRow(a, b, 2, r, cl, false)) return;
        }
    }
}

// Semantic row generator: the formulas are exactly those of Python
// (semtask._build), with the same addition order. Otherwise the checksums
// diverge and "C++ got the same table" proves nothing.
void forEachSemanticRow(const WordSpec& s, const WordLexicon& lex, const RowEmitter& emit) {
    const size_t W = static_cast<size_t>(s.width);
    const size_t nCh = static_cast<size_t>(s.nChannels());
    std::vector<float> row(nCh * W, 0.0f);

    const float* one = lex.at(0);
    const float* rSubj = lex.at(wordRoleIndex(s, 0));
    const float* rVerb = lex.at(wordRoleIndex(s, 1));
    const float* rObj  = lex.at(wordRoleIndex(s, 2));
    const float* rCA   = lex.at(wordRoleIndex(s, 3));
    const float* rCB   = lex.at(wordRoleIndex(s, 4));
    const float* rGt   = lex.at(wordRoleIndex(s, 6));
    const float* rLt   = lex.at(wordRoleIndex(s, 7));
    const float* rRole[3] = {rSubj, rVerb, rObj};

    // part(F) = S*r_s + V*r_v + O*r_o: one statement, no clauses.
    auto fillPart = [&](float* dst, const int* tr) {
        const float* sv = lex.at(1 + tr[0]);
        const float* vv = lex.at(1 + tr[1]);
        const float* ov = lex.at(1 + tr[2]);
        for (size_t j = 0; j < W; ++j)
            dst[j] = sv[j] * rSubj[j] + vv[j] * rVerb[j] + ov[j] * rObj[j];
    };

    auto setDistractor = [&](int t, const int* bad, int nBad) {
        const int d = semDistractor(t, s.nWords, bad, nBad);
        std::memcpy(row.data() + (nCh - 1) * W, lex.at(1 + d), W * sizeof(float));
    };

    if (s.kind == "facts1") {
        // One fact, three questions (who / does what / what). The distractor is
        // per ROW (seed = row index), as in Python: _distractor(t, ...) is called
        // in the row loop, not the fact loop.
        int rowIdx = 0;
        for (size_t t = 0; t < s.facts.size(); ++t) {
            const int* tr = s.facts[t].data();
            fillPart(row.data(), tr);
            for (int r = 0; r < 3; ++r, ++rowIdx) {
                std::memcpy(row.data() + W, rRole[r], W * sizeof(float));
                std::memcpy(row.data() + 2 * W, one, W * sizeof(float));
                setDistractor(rowIdx, tr, 3);
                WordRowInfo info;
                info.role = r; info.answer = tr[r];
                info.nChannels = static_cast<int>(nCh);
                info.text = wordName(s, tr[0]) + " " + wordName(s, tr[1]) + " " +
                            wordName(s, tr[2]);
                info.ask = wordRoleName(r);
                if (!emit(row.data(), nCh, info)) return;
            }
        }
        return;
    }

    if (s.kind == "facts2") {
        // Two facts superposed, a question per clause. The pair is the same as
        // _pair in Python: (t + n/2) % n.
        const int n = static_cast<int>(s.facts.size());
        std::vector<float> partB(W);
        std::vector<float> fact(W);
        int rowIdx = 0;
        for (int t = 0; t < n; ++t) {
            const int* a = s.facts[static_cast<size_t>(t)].data();
            const int* b = s.facts[static_cast<size_t>((t + n / 2) % n)].data();
            fillPart(fact.data(), a);
            fillPart(partB.data(), b);
            for (size_t j = 0; j < W; ++j)
                fact[j] = fact[j] * rCA[j] + partB[j] * rCB[j];
            std::memcpy(row.data(), fact.data(), W * sizeof(float));
            int bad[6] = {a[0], a[1], a[2], b[0], b[1], b[2]};
            for (int cl = 0; cl < 2; ++cl) {
                const int* tr = (cl == 0) ? a : b;
                std::memcpy(row.data() + W, (cl == 0) ? rCA : rCB, W * sizeof(float));
                for (int r = 0; r < 3; ++r, ++rowIdx) {
                    std::memcpy(row.data() + 2 * W, rRole[r], W * sizeof(float));
                    std::memcpy(row.data() + 3 * W, one, W * sizeof(float));
                    setDistractor(rowIdx, bad, 6);
                    WordRowInfo info;
                    info.role = r; info.answer = tr[r]; info.clause = cl; info.nUsed = 2;
                    info.simple = false;
                    info.nChannels = static_cast<int>(nCh);
                    info.text = wordName(s, a[0]) + " " + wordName(s, a[1]) + " " +
                                wordName(s, a[2]) + " + " + wordName(s, b[0]) + " " +
                                wordName(s, b[1]) + " " + wordName(s, b[2]);
                    info.ask = wordRoleName(r);
                    if (!emit(row.data(), nCh, info)) return;
                }
            }
        }
        return;
    }

    if (s.kind == "chain") {
        // Chain A > B > C: two relations in one row, the question asks the middle.
        for (size_t t = 0; t < s.chains.size(); ++t) {
            const int a = s.chains[t][0], b = s.chains[t][1], c = s.chains[t][2];
            const float* sa = lex.at(1 + a);
            const float* sb = lex.at(1 + b);
            const float* sc = lex.at(1 + c);
            for (size_t j = 0; j < W; ++j) {
                const float p1 = sa[j] * rGt[j] + sb[j] * rLt[j];
                const float p2 = sb[j] * rGt[j] + sc[j] * rLt[j];
                row[j] = p1 * rCA[j] + p2 * rCB[j];
            }
            std::memcpy(row.data() + W, rCA, W * sizeof(float));
            std::memcpy(row.data() + 2 * W, rCB, W * sizeof(float));
            std::memcpy(row.data() + 3 * W, rGt, W * sizeof(float));
            std::memcpy(row.data() + 4 * W, rLt, W * sizeof(float));
            std::memcpy(row.data() + 5 * W, one, W * sizeof(float));
            const int bad[3] = {a, b, c};
            setDistractor(static_cast<int>(t), bad, 3);
            WordRowInfo info;
            info.role = 0; info.answer = b;
            info.nChannels = static_cast<int>(nCh);
            info.text = wordName(s, a) + " > " + wordName(s, b) + " > " +
                        wordName(s, c) + "   middle: ?";
            info.ask = "middle";
            if (!emit(row.data(), nCh, info)) return;
        }
        return;
    }

    if (s.kind == "analogy") {
        // A - B + C = D. Input words are excluded from the answers, otherwise the
        // answer would always be A itself (closest to A - B + C by construction).
        for (size_t t = 0; t < s.tuples.size(); ++t) {
            const auto& q = s.tuples[t];
            std::memcpy(row.data(), lex.at(1 + q[0]), W * sizeof(float));
            std::memcpy(row.data() + W, lex.at(1 + q[1]), W * sizeof(float));
            std::memcpy(row.data() + 2 * W, lex.at(1 + q[2]), W * sizeof(float));
            const int bad[3] = {q[0], q[1], q[2]};
            setDistractor(static_cast<int>(t), bad, 3);
            WordRowInfo info;
            info.role = 0; info.answer = q[3];
            info.nChannels = static_cast<int>(nCh);
            info.nExcl = 3;
            info.excl[0] = q[0]; info.excl[1] = q[1]; info.excl[2] = q[2];
            info.text = wordName(s, q[0]) + " - " + wordName(s, q[1]) + " + " +
                        wordName(s, q[2]) + " = ?";
            info.ask = "analogy";
            if (!emit(row.data(), nCh, info)) return;
        }
        return;
    }
}

}   // namespace

// Single entry point for both generators: formula tables and semantic tables
// differ only in content.
void forEachRow(const WordSpec& s, const WordLexicon& lex, const RowEmitter& emit) {
    if (s.semantic()) forEachSemanticRow(s, lex, emit);
    else              forEachWordRow(s, lex, emit);
}

// Answer lookup: cosine argmax over the whole lexicon. Returns the best index,
// its cosine, and the runner-up cosine (needed for the margin).
void retrieveWord(const float* __restrict out, const WordLexicon& lex,
                  int& bestWord, float& bestCos, float& secondCos,
                  int target, float* targetCos,
                  const int* excl, int nExcl) {
    const size_t W = static_cast<size_t>(lex.width);
    float norm = 0.0f;
    for (size_t j = 0; j < W; ++j) norm += out[j] * out[j];
    const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);

    bestWord = 0;
    bestCos = -2.0f;
    secondCos = -2.0f;
    for (int i = 0; i < lex.nWords; ++i) {
        const float* w = lex.word(i);
        // Four independent accumulators instead of one: fp add latency is ~4
        // cycles, so a single accumulator stalls the pipeline. The 500-word
        // search is nearly all of solve time.
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        size_t j = 0;
        for (; j + 4 <= W; j += 4) {
            d0 += out[j]     * w[j];
            d1 += out[j + 1] * w[j + 1];
            d2 += out[j + 2] * w[j + 2];
            d3 += out[j + 3] * w[j + 3];
        }
        for (; j < W; ++j) d0 += out[j] * w[j];
        const float dot = (d0 + d1) + (d2 + d3);
        float c = dot * inv / lex.wordNorm[static_cast<size_t>(i)];
        if (nExcl > 0) {
            // Input words of an analogy are excluded from the answers, exactly
            // as in Python where they get cosine -2; else A would always win.
            bool skip = false;
            for (int k = 0; k < nExcl; ++k) if (i == excl[k]) { skip = true; break; }
            if (skip) c = -3.0f;
        }
        if (i == target && targetCos) *targetCos = c;
        if (c > bestCos) {
            secondCos = bestCos;
            bestCos = c;
            bestWord = i;
        } else if (c > secondCos) {
            secondCos = c;
        }
    }
}

// Cosine over the whole lexicon, top-k. Separate from retrieveWord, which only
// tracks best and runner-up; the interface needs the full list.
void retrieveTopK(const float* __restrict out, const WordLexicon& lex, int k,
                  const std::vector<int>& excl, std::vector<QueryHit>& hits) {
    const size_t W = static_cast<size_t>(lex.width);
    float norm = 0.0f;
    for (size_t j = 0; j < W; ++j) norm += out[j] * out[j];
    const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);

    hits.clear();
    hits.reserve(static_cast<size_t>(lex.nWords));
    for (int i = 0; i < lex.nWords; ++i) {
        const float* w = lex.word(i);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        size_t j = 0;
        for (; j + 4 <= W; j += 4) {
            d0 += out[j]     * w[j];
            d1 += out[j + 1] * w[j + 1];
            d2 += out[j + 2] * w[j + 2];
            d3 += out[j + 3] * w[j + 3];
        }
        for (; j < W; ++j) d0 += out[j] * w[j];
        float c = ((d0 + d1) + (d2 + d3)) * inv / lex.wordNorm[static_cast<size_t>(i)];
        for (int e : excl) if (e == i) { c = -3.0f; break; }
        hits.push_back({i, c});
    }
    const int take = std::max(0, std::min(k, static_cast<int>(hits.size())));
    std::partial_sort(hits.begin(), hits.begin() + take, hits.end(),
                      [](const QueryHit& a, const QueryHit& b) { return a.cos > b.cos; });
    hits.resize(static_cast<size_t>(take));
}

// Run the word graph over the full table and time both phases.
WordReport runWordGraph(const LoadedGraph& lg, double minSeconds, const WordLexicon& lex) {
    WordReport rep;
    const WordSpec& s = lg.wordSpec;
    const Graph& g = lg.graph;
    const size_t W = static_cast<size_t>(s.width);
    const size_t outIdx = static_cast<size_t>(g.outputs[0]);
    std::vector<float> values(g.nodes.size() * W, 0.0f);
    std::vector<double> margins;
    margins.reserve(static_cast<size_t>(s.nRows()) + 1);

    // ---- pass 1: quality and checksums ----
    forEachRow(s, lex, [&](const float* row, size_t nCh, const WordRowInfo& info) {
        for (size_t c = 0; c < nCh; ++c)
            for (size_t j = 0; j < W; ++j)
                rep.sumX += static_cast<double>(row[c * W + j]);
        rep.sumY += static_cast<double>(info.answer);

        executeConceptInto(g, W, row, values.data());
        int best = 0;
        float cos = 0.0f, second = 0.0f, cosAnswer = 0.0f;
        retrieveWord(values.data() + outIdx * W, lex, best, cos, second,
                     info.answer, &cosAnswer, info.excl, info.nExcl);

        ++rep.nRows;
        const bool ok = (best == info.answer);
        // Cosine and margin use the CORRECT word, not the best one: otherwise a
        // wrong row would show a positive margin and a weak case (for example
        // "brother - man + woman") would look confident.
        rep.meanCos += static_cast<double>(cosAnswer);
        const float maxOther = (best == info.answer) ? second : cos;
        margins.push_back(static_cast<double>(cosAnswer - maxOther));
        if (ok) ++rep.correct;
        if (info.seen) { ++rep.totalSeen; if (ok) ++rep.correctSeen; }
        else           { ++rep.totalUnseen; if (ok) ++rep.correctUnseen; }
        if (info.simple) { ++rep.totalSimple; if (ok) ++rep.correctSimple; }
        else             { ++rep.totalCompound; if (ok) ++rep.correctCompound; }
        ++rep.totalRole[info.role];
        if (ok) ++rep.correctRole[info.role];
        return true;
    });

    rep.sumX = std::round(rep.sumX * 10000.0) / 10000.0;
    rep.sumY = std::round(rep.sumY * 10000.0) / 10000.0;
    if (rep.nRows > 0) rep.meanCos /= static_cast<double>(rep.nRows);
    if (!margins.empty()) {
        rep.minMargin = *std::min_element(margins.begin(), margins.end());
        const size_t mid = margins.size() / 2;
        std::nth_element(margins.begin(), margins.begin() + static_cast<long>(mid), margins.end());
        rep.medianMargin = margins[mid];
    }

    // ---- pass 2: graph speed without the search ----
    // 64-row buffer, fully cache-resident, so this measures node work rather
    // than memory bandwidth.
    const size_t nCh = static_cast<size_t>(s.nChannels());
    const size_t kBufRows = 64;
    std::vector<float> buf(kBufRows * nCh * W, 0.0f);
    size_t nBuf = 0;
    forEachRow(s, lex, [&](const float* row, size_t rowCh, const WordRowInfo&) {
        if (nBuf >= kBufRows) return false;
        if (rowCh != nCh) return false;
        std::memcpy(buf.data() + nBuf * nCh * W, row, nCh * W * sizeof(float));
        ++nBuf;
        return nBuf < kBufRows;
    });

    if (nBuf > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        float sink = 0.0f;
        do {
            for (size_t r = 0; r < nBuf; ++r) {
                executeConceptInto(g, W, buf.data() + r * nCh * W, values.data());
                sink += values[outIdx * W];
            }
            ++rep.repeatsGraph;
        } while (std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0).count() < minSeconds);
        rep.secondsGraph = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        if (sink == -1.0f) sinkGuard(sink);
    }

    // ---- pass 3: graph + search over the full table ----
    {
        const auto t0 = std::chrono::steady_clock::now();
        double sink = 0.0;
        do {
            forEachRow(s, lex, [&](const float* row, size_t, const WordRowInfo& info) {
                executeConceptInto(g, W, row, values.data());
                int best = 0;
                float cos = 0.0f, second = 0.0f;
                retrieveWord(values.data() + outIdx * W, lex, best, cos, second,
                             info.answer, nullptr, info.excl, info.nExcl);
                sink += static_cast<double>(cos);
                return true;
            });
            ++rep.repeatsFull;
        } while (std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0).count() < minSeconds);
        rep.secondsFull = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        if (sink == -1.0) sinkGuard(sink);
    }
    return rep;
}
