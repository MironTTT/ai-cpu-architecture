// --generate: one graph execution per token.
//
// The loop below is the definition of the model at inference time: consume the
// current word, get the readout that scores the NEXT word, sample, repeat. Every
// arithmetic expression and rng call stays in this order so that a fixed seed
// reproduces the same token sequence as the Python trainer.

#include "generate.h"

#include "graph.h"
#include "json.h"
#include "kernels.h"
#include "print.h"
#include "words.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Compact int8 copy of the stage-10 state model. The A matrices are diagonal by
// construction, so only their diagonal is kept; the dense copies in the graph
// would add 6.3 MB of traffic per token without changing the result.
struct FastStateModel {
    int width  = 0;
    int layers = 0;
    int nWords = 0;
    std::vector<int8_t> codebook;
    std::vector<float>  cbScale;
    std::vector<float>  wordNorm;
    std::vector<std::vector<int8_t>> b;
    std::vector<std::vector<float>>  bScale;
    std::vector<std::vector<float>>  aDiag;
    std::vector<std::vector<float>>  bias;
    std::vector<int8_t> outMat;
    std::vector<float>  outScale;
    std::vector<float>  state;
    std::vector<float>  u;
    std::vector<float>  z;
    std::vector<float>  sNew;
    size_t weightBytes = 0;
};

// The fast path follows the node layout emitted by the Python exporter:
// L+1 inputs, then per layer MAT(state), MAT(u), PLUS, BIAS, TANH, PLUS, and a
// final output MAT. Any other state graph keeps the generic graph executor.
bool matchesStateGraph(const LoadedGraph& lg, int width, std::string& why) {
    const Graph& g = lg.graph;
    const size_t L = static_cast<size_t>(lg.stateLayers);
    if (L == 0 || width <= 0) {
        why = "not a state graph";
        return false;
    }
    const size_t expectedNodes = L + 1 + 6 * L + 1;
    if (g.nodes.size() != expectedNodes) {
        why = "unexpected node count";
        return false;
    }
    if (g.inputs.size() != L + 1) {
        why = "unexpected input count";
        return false;
    }
    if (g.outputs.size() != L + 1) {
        why = "unexpected output count";
        return false;
    }
    for (size_t i = 0; i <= L; ++i) {
        if (g.nodes[i].op != Op::Input ||
            g.inputs[i] != static_cast<int32_t>(i)) {
            why = "unexpected input layout";
            return false;
        }
    }

    std::vector<int32_t> stateOut(L, -1);
    int32_t uNode = 0;
    for (size_t l = 0; l < L; ++l) {
        const size_t idx = L + 1 + 6 * l;
        const Node& aNode = g.nodes[idx];
        const Node& bNode = g.nodes[idx + 1];
        const Node& sum   = g.nodes[idx + 2];
        const Node& bias  = g.nodes[idx + 3];
        const Node& tanh  = g.nodes[idx + 4];
        const Node& plus  = g.nodes[idx + 5];
        if (aNode.op != Op::Mat || aNode.in[0] != static_cast<int32_t>(l + 1) ||
            aNode.in[1] != static_cast<int32_t>(2 * l)) {
            why = "unexpected state transition node";
            return false;
        }
        if (bNode.op != Op::Mat || bNode.in[0] != uNode ||
            bNode.in[1] != static_cast<int32_t>(2 * l + 1)) {
            why = "unexpected input transition node";
            return false;
        }
        if (sum.op != Op::Plus || sum.in[0] != static_cast<int32_t>(idx) ||
            sum.in[1] != static_cast<int32_t>(idx + 1)) {
            why = "unexpected layer sum";
            return false;
        }
        if (bias.op != Op::Bias || bias.in[0] != static_cast<int32_t>(idx + 2) ||
            bias.in[1] != static_cast<int32_t>(l)) {
            why = "unexpected layer bias";
            return false;
        }
        if (tanh.op != Op::Tanh || tanh.in[0] != static_cast<int32_t>(idx + 3)) {
            why = "unexpected layer activation";
            return false;
        }
        if (plus.op != Op::Plus || plus.in[0] != uNode ||
            plus.in[1] != static_cast<int32_t>(idx + 4)) {
            why = "unexpected residual node";
            return false;
        }
        stateOut[l] = static_cast<int32_t>(idx + 3);
        uNode = static_cast<int32_t>(idx + 5);
    }
    const size_t outIdx = L + 1 + 6 * L;
    if (g.nodes[outIdx].op != Op::Mat || g.nodes[outIdx].in[0] != uNode ||
        g.nodes[outIdx].in[1] != static_cast<int32_t>(2 * L)) {
        why = "unexpected output node";
        return false;
    }
    if (g.outputs[0] != static_cast<int32_t>(outIdx)) {
        why = "unexpected readout output";
        return false;
    }
    for (size_t l = 0; l < L; ++l) {
        if (g.outputs[l + 1] != stateOut[l]) {
            why = "unexpected state output";
            return false;
        }
    }
    if (lg.params.matrices.size() < 2 * L + 1 ||
        lg.params.vectors.size() < L) {
        why = "missing parameters";
        return false;
    }
    const size_t W = static_cast<size_t>(width);
    for (const auto& mat : lg.params.matrices) {
        if (mat.size() != W * W) {
            why = "unexpected matrix size";
            return false;
        }
    }
    for (size_t l = 0; l < L; ++l) {
        if (lg.params.vectors[l].size() != W) {
            why = "unexpected bias size";
            return false;
        }
        const std::vector<float>& a = lg.params.matrices[2 * l];
        for (size_t r = 0; r < W; ++r) {
            for (size_t c = 0; c < W; ++c) {
                if (r != c && std::fabs(a[r * W + c]) > 1e-6f) {
                    why = "A matrix is not diagonal";
                    return false;
                }
            }
        }
    }
    return true;
}

bool buildFastStateModel(const LoadedGraph& lg, const WordLexicon& lex,
                         FastStateModel& m, std::string& err) {
    const size_t W = static_cast<size_t>(lex.width);
    const size_t L = static_cast<size_t>(lg.stateLayers);
    const size_t V = static_cast<size_t>(lex.nWords);
    if (W == 0 || L == 0 || V == 0 || lex.wordMat.size() != V * W ||
        lex.wordNorm.size() != V) {
        err = "unexpected codebook layout";
        return false;
    }

    m.width = lex.width;
    m.layers = lg.stateLayers;
    m.nWords = lex.nWords;
    m.codebook.resize(V * W);
    m.cbScale.resize(V);
    m.wordNorm = lex.wordNorm;
    for (size_t i = 0; i < V; ++i) {
        kernels::quantizeRow(lex.word(static_cast<int>(i)),
                             m.codebook.data() + i * W, W, m.cbScale[i]);
    }

    m.b.resize(L);
    m.bScale.resize(L);
    m.aDiag.resize(L);
    m.bias.resize(L);
    for (size_t l = 0; l < L; ++l) {
        const std::vector<float>& a = lg.params.matrices[2 * l];
        m.aDiag[l].resize(W);
        for (size_t j = 0; j < W; ++j) m.aDiag[l][j] = a[j * W + j];

        const std::vector<float>& bSrc = lg.params.matrices[2 * l + 1];
        m.b[l].resize(W * W);
        m.bScale[l].resize(W);
        for (size_t r = 0; r < W; ++r) {
            kernels::quantizeRow(bSrc.data() + r * W, m.b[l].data() + r * W,
                                 W, m.bScale[l][r]);
        }
        m.bias[l] = lg.params.vectors[l];
    }
    const std::vector<float>& outSrc = lg.params.matrices[2 * L];
    m.outMat.resize(W * W);
    m.outScale.resize(W);
    for (size_t r = 0; r < W; ++r) {
        kernels::quantizeRow(outSrc.data() + r * W, m.outMat.data() + r * W,
                             W, m.outScale[r]);
    }

    m.state.assign(L * W, 0.0f);
    m.u.assign(W, 0.0f);
    m.z.assign(W, 0.0f);
    m.sNew.assign(W, 0.0f);

    m.weightBytes = m.codebook.size() * sizeof(int8_t) +
                    m.cbScale.size() * sizeof(float) +
                    m.wordNorm.size() * sizeof(float) +
                    m.outMat.size() * sizeof(int8_t) +
                    m.outScale.size() * sizeof(float);
    for (size_t l = 0; l < L; ++l) {
        m.weightBytes += m.b[l].size() * sizeof(int8_t) +
                         m.bScale[l].size() * sizeof(float) +
                         m.aDiag[l].size() * sizeof(float) +
                         m.bias[l].size() * sizeof(float);
    }
    return true;
}

void consumeFastState(FastStateModel& m, int token) {
    const size_t W = static_cast<size_t>(m.width);
    const size_t L = static_cast<size_t>(m.layers);
    const size_t row = static_cast<size_t>(token) * W;
    const float sc = m.cbScale[static_cast<size_t>(token)];
    for (size_t j = 0; j < W; ++j) m.u[j] = static_cast<float>(m.codebook[row + j]) * sc;

    for (size_t l = 0; l < L; ++l) {
        kernels::matvecI8F32(m.b[l].data(), m.bScale[l].data(), W, W,
                             m.u.data(), m.sNew.data());
        const float* ad = m.aDiag[l].data();
        const float* bi = m.bias[l].data();
        for (size_t j = 0; j < W; ++j) {
            m.sNew[j] = ad[j] * m.state[l * W + j] + bi[j] + m.sNew[j];
        }
        for (size_t j = 0; j < W; ++j) {
            m.state[l * W + j] = m.sNew[j];
            m.u[j] += std::tanh(m.sNew[j]);
        }
    }
    kernels::matvecI8F32(m.outMat.data(), m.outScale.data(), W, W,
                         m.u.data(), m.z.data());
}

}   // namespace

// Same tokenization as the Python trainer: words (with inner apostrophes) and
// sentence punctuation. Everything else is a separator.
std::vector<std::string> promptTokens(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (const char raw : text) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            cur.push_back(static_cast<char>(c | 0x20));
            continue;
        }
        if (c == '\'' && !cur.empty()) { cur.push_back('\''); continue; }
        if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        if (c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':') {
            out.emplace_back(1, static_cast<char>(c));
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string detokenizeCpp(const std::vector<std::string>& tokens) {
    std::string out;
    bool capitalize = true;
    const std::string punct = ".,!?;:";
    for (const std::string& tok : tokens) {
        if (tok.size() == 1 && punct.find(tok[0]) != std::string::npos) {
            if (!out.empty() && out.back() == ' ') out.pop_back();
            out += tok;
            capitalize = (tok == "." || tok == "!" || tok == "?");
            continue;
        }
        std::string word = tok;
        bool fixedCase = false;
        if (word == "i") {
            word = "I";
            fixedCase = true;
        } else if (word == "ai") {
            word = "AI";
            fixedCase = true;
        } else if (word == "graphbot") {
            word = "GraphBot";
            fixedCase = true;
        }
        if (!fixedCase && capitalize && !word.empty()) {
            word[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(word[0])));
        }
        capitalize = false;
        if (!out.empty() && out.back() != ' ' && out.back() != '\n') out.push_back(' ');
        out += word;
    }
    return out;
}

GenerateReport runGenerateMode(const Options& opt) {
    GenerateReport rep;

    console::banner("GRAPH-GPT (C++) - graph transitions, word by word");
    kernels::forceScalar(opt.scalarKernels);

    std::filesystem::path graphPath;
    if (!findRelative(opt.generatePath, std::string(), graphPath)) {
        console::error("graph not found: " + opt.generatePath);
        rep.exitCode = 1;
        return rep;
    }

    LoadedGraph lg;
    std::string err;
    if (!loadDiffGraph(graphPath, lg, err)) {
        console::error("graph load failed: " + err);
        rep.exitCode = 1;
        return rep;
    }
    if (!lg.isGenerate) {
        console::error("generate mode accepts only mode=generate graphs");
        rep.exitCode = 1;
        return rep;
    }

    WordSpec& ws = lg.wordSpec;
    std::filesystem::path cbPath;
    if (!findRelative(ws.vectors, graphPath.string(), cbPath)) {
        console::error("codebook not found: " + ws.vectors);
        rep.exitCode = 1;
        return rep;
    }
    ws.vectors = cbPath.string();
    if (!readCodebookMeta(ws.vectors, ws, err)) {
        console::error(err);
        rep.exitCode = 1;
        return rep;
    }
    WordLexicon lex;
    if (!loadSemanticLexicon(ws, lex, err)) {
        console::error(err);
        rep.exitCode = 1;
        return rep;
    }
    if (!loadGenerateParams(ws, graphPath, lg.params, err)) {
        console::error(err);
        rep.exitCode = 1;
        return rep;
    }

    // MAT and BIAS carry a parameter id; a missing id would silently produce
    // zeros inside the executor, so it is rejected before generation starts.
    for (const Node& nd : lg.graph.nodes) {
        if (nd.op == Op::Mat &&
            (nd.in[1] < 0 || static_cast<size_t>(nd.in[1]) >= lg.params.matrices.size())) {
            console::error("MAT references missing matrix " + std::to_string(nd.in[1]));
            rep.exitCode = 1;
            return rep;
        }
        if (nd.op == Op::Bias &&
            (nd.in[1] < 0 || static_cast<size_t>(nd.in[1]) >= lg.params.vectors.size())) {
            console::error("BIAS references missing vector " + std::to_string(nd.in[1]));
            rep.exitCode = 1;
            return rep;
        }
    }

    // The stage-10 state model has a fixed structure. When the loaded graph
    // matches it, the token loop uses the int8 kernels; otherwise it keeps the
    // generic float graph executor.
    FastStateModel fast;
    bool fastReady = false;
    std::string engine = "float-graph";
    if (lg.stateLayers > 0) {
        std::string why;
        if (matchesStateGraph(lg, ws.width, why) &&
            buildFastStateModel(lg, lex, fast, why)) {
            fastReady = true;
            engine = std::string("int8-") + kernels::backendName();
        }
    }

    std::unordered_map<std::string, int> wordId;
    wordId.reserve(static_cast<size_t>(ws.nWords) * 2);
    for (int i = 0; i < ws.nWords && static_cast<size_t>(i) < ws.words.size(); ++i) {
        wordId.emplace(ws.words[static_cast<size_t>(i)], i);
    }

    std::vector<int> seed;
    const std::vector<std::string> promptWords = promptTokens(opt.prompt);
    for (const std::string& tok : promptWords) {
        const auto it = wordId.find(tok);
        if (it == wordId.end()) {
            console::error("prompt word \"" + tok + "\" is not in the model vocabulary");
            rep.exitCode = 1;
            return rep;
        }
        seed.push_back(it->second);
    }

    const size_t W = static_cast<size_t>(ws.width);
    const int order = ws.order;
    const int stateLayers = lg.stateLayers;
    const size_t nCh = static_cast<size_t>(stateLayers > 0 ? stateLayers + 1 : order);
    std::vector<float> channels(nCh * W, 0.0f);
    std::vector<float> values(lg.graph.nodes.size() * W, 0.0f);
    // The state is what survives between executions: it carries the whole history,
    // so the next word depends on every previous one, not on a 2-word window.
    std::vector<float> state(static_cast<size_t>(stateLayers) * W, 0.0f);
    std::vector<int> ctx(static_cast<size_t>(order), kBosId);
    if (seed.empty()) seed.push_back(kBosId);

    const int topK = std::max(1, std::min(opt.topK, ws.nWords));
    const double temp = std::max(opt.temperature, 1e-3);
    const bool applyRepeat = opt.repeatPenalty > 1.0;
    std::mt19937 rng(static_cast<uint32_t>(opt.seed));
    std::vector<int> generated;
    std::vector<int> recent;
    int sentenceCount = 0;
    double graphUs = 0.0, searchUs = 0.0, promptUs = 0.0;
    int steps = 0;

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto elapsedUs = [&now](const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double>(now() - t0).count() * 1e6;
    };

    // One execution per token: feed `wordId`, advance the state (or the window),
    // and return the readout vector that scores the NEXT token.
    auto consume = [&](int wordIdValue) -> const float* {
        if (fastReady) {
            consumeFastState(fast, wordIdValue);
            return fast.z.data();
        }
        if (stateLayers > 0) {
            std::memcpy(channels.data(), lex.at(1 + wordIdValue), W * sizeof(float));
            for (int l = 0; l < stateLayers; ++l) {
                std::memcpy(channels.data() + static_cast<size_t>(l + 1) * W,
                            state.data() + static_cast<size_t>(l) * W, W * sizeof(float));
            }
            executeConceptInto(lg.graph, W, channels.data(), values.data(), &lg.params);
            for (int l = 0; l < stateLayers; ++l) {
                std::memcpy(state.data() + static_cast<size_t>(l) * W,
                            values.data() + static_cast<size_t>(lg.graph.outputs[
                                static_cast<size_t>(l + 1)]) * W,
                            W * sizeof(float));
            }
            return values.data() + static_cast<size_t>(lg.graph.outputs[0]) * W;
        }

        ctx.erase(ctx.begin());
        ctx.push_back(wordIdValue);
        for (int k = 0; k < order; ++k) {
            const int id = ctx[static_cast<size_t>(order - 1 - k)];
            std::memcpy(channels.data() + static_cast<size_t>(k) * W, lex.at(1 + id),
                        W * sizeof(float));
        }
        executeConceptInto(lg.graph, W, channels.data(), values.data(), &lg.params);
        return values.data() + static_cast<size_t>(lg.graph.outputs[0]) * W;
    };

    // Prompt warmup: the deep model turns the prompt into state (one execution
    // per prompt word); the order-2 model just fills its window.
    const auto tw = now();
    const float* outVec = nullptr;
    for (const int id : seed) outVec = consume(id);
    promptUs = elapsedUs(tw);

    // Reused across tokens: allocating 3,693 hits per step costs more than the
    // search itself on the int8 path.
    std::vector<QueryHit> hits;
    hits.reserve(static_cast<size_t>(ws.nWords));
    std::vector<double> probs;
    std::vector<float> scores(fastReady ? static_cast<size_t>(ws.nWords) : 0);

    for (int step = 0; step < opt.genTokens; ++step) {
        const auto ts = now();
        float norm = 0.0f;
        for (size_t j = 0; j < W; ++j) norm += outVec[j] * outVec[j];
        const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);

        hits.clear();
        if (fastReady) {
            kernels::scoreWordsI8(fast.codebook.data(), fast.cbScale.data(),
                                  fast.wordNorm.data(), static_cast<size_t>(ws.nWords),
                                  W, outVec, inv, scores.data());
            if (topK == 1) {
                // Greedy sampling does not need the hit list.
                int best = -1;
                float bestScore = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < ws.nWords; ++i) {
                    if (i == kPadId || i == kBosId || i == kUnkId) continue;
                    if (opt.ignoreEos && i == kEosId) continue;
                    float score = scores[static_cast<size_t>(i)] *
                                  static_cast<float>(ws.logitScale) / static_cast<float>(temp);
                    if (applyRepeat) {
                        for (const int r : recent) {
                            if (r == i) {
                                score = (score > 0.0f) ? score / static_cast<float>(opt.repeatPenalty)
                                                       : score * static_cast<float>(opt.repeatPenalty);
                                break;
                            }
                        }
                    }
                    if (score > bestScore) {
                        bestScore = score;
                        best = i;
                    }
                }
                hits.push_back({best, bestScore});
            } else {
                for (int i = 0; i < ws.nWords; ++i) {
                    if (i == kPadId || i == kBosId || i == kUnkId) continue;
                    if (opt.ignoreEos && i == kEosId) continue;
                    float score = scores[static_cast<size_t>(i)] *
                                  static_cast<float>(ws.logitScale) / static_cast<float>(temp);
                    if (applyRepeat) {
                        for (const int r : recent) {
                            if (r == i) {
                                score = (score > 0.0f) ? score / static_cast<float>(opt.repeatPenalty)
                                                       : score * static_cast<float>(opt.repeatPenalty);
                                break;
                            }
                        }
                    }
                    hits.push_back({i, score});
                }
            }
        } else {
            for (int i = 0; i < ws.nWords; ++i) {
                if (i == kPadId || i == kBosId || i == kUnkId) continue;
                if (opt.ignoreEos && i == kEosId) continue;
                const float* w = lex.word(i);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                size_t j = 0;
                for (; j + 4 <= W; j += 4) {
                    d0 += outVec[j]     * w[j];
                    d1 += outVec[j + 1] * w[j + 1];
                    d2 += outVec[j + 2] * w[j + 2];
                    d3 += outVec[j + 3] * w[j + 3];
                }
                for (; j < W; ++j) d0 += outVec[j] * w[j];
                float score = static_cast<float>(
                    (((d0 + d1) + (d2 + d3)) * inv / lex.wordNorm[static_cast<size_t>(i)]) *
                    ws.logitScale / temp);
                if (applyRepeat) {
                    for (const int r : recent) {
                        if (r == i) {
                            score = (score > 0.0f) ? score / static_cast<float>(opt.repeatPenalty)
                                                   : score * static_cast<float>(opt.repeatPenalty);
                            break;
                        }
                    }
                }
                hits.push_back({i, score});
            }
        }
        const int take = std::min(topK, static_cast<int>(hits.size()));
        std::partial_sort(hits.begin(), hits.begin() + take, hits.end(),
                          [](const QueryHit& a, const QueryHit& b) { return a.cos > b.cos; });
        hits.resize(static_cast<size_t>(take));

        double maxScore = hits[0].cos;
        probs.resize(hits.size());
        double sum = 0.0;
        for (size_t i = 0; i < hits.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(hits[i].cos) - maxScore);
            sum += probs[i];
        }
        for (double& p : probs) p /= sum;
        std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
        const int token = hits[dist(rng)].id;
        searchUs += elapsedUs(ts);

        if (token == kEosId) break;
        generated.push_back(token);
        recent.push_back(token);
        if (recent.size() > 8) recent.erase(recent.begin());

        const auto tg = now();
        outVec = consume(token);
        graphUs += elapsedUs(tg);
        ++steps;

        if (static_cast<size_t>(token) < ws.words.size()) {
            const std::string& w = ws.words[static_cast<size_t>(token)];
            if (w == "." || w == "!" || w == "?") {
                ++sentenceCount;
                if (opt.sentences > 0 && sentenceCount >= opt.sentences) break;
            }
        }
    }

    std::vector<std::string> words;
    words.reserve(generated.size());
    for (const int id : generated) {
        if (id >= 0 && static_cast<size_t>(id) < ws.words.size()) {
            words.push_back(ws.words[static_cast<size_t>(id)]);
        }
    }
    const std::string continuation = detokenizeCpp(words);
    std::vector<std::string> allWords = promptWords;
    allWords.insert(allWords.end(), words.begin(), words.end());
    const std::string text = detokenizeCpp(allWords);

    rep.graphPath        = graphPath.string();
    rep.backend          = engine;
    rep.nodes            = lg.graph.nodeCount();
    rep.matrices         = lg.params.matrices.size();
    rep.width            = ws.width;
    rep.stateLayers      = stateLayers;
    rep.order            = order;
    rep.nWords           = ws.nWords;
    rep.prompt           = opt.prompt;
    rep.text             = text;
    rep.continuation     = continuation;
    rep.ids              = generated;
    rep.tokens           = static_cast<int>(generated.size());
    rep.sentences        = sentenceCount;
    rep.promptWords      = seed.size();
    rep.promptUs         = promptUs;
    rep.graphUsPerToken  = (steps > 0) ? graphUs / static_cast<double>(steps) : 0.0;
    rep.searchUsPerToken = (steps > 0) ? searchUs / static_cast<double>(steps) : 0.0;
    rep.steps            = steps;
    rep.temperature      = temp;
    rep.topK             = topK;
    rep.repeatPenalty    = opt.repeatPenalty;
    rep.seed             = opt.seed;

    if (!opt.generateOut.empty()) {
        GenerateResultJson g;
        g.graph             = graphPath.string();
        g.backend           = engine;
        g.prompt            = opt.prompt;
        g.temperature       = temp;
        g.topK              = topK;
        g.seed              = opt.seed;
        g.tokens            = generated.size();
        g.sentences         = sentenceCount;
        g.text              = text;
        g.continuation      = continuation;
        g.ids               = generated;
        g.hasTiming         = steps > 0;
        g.graphUsPerToken   = rep.graphUsPerToken;
        g.searchUsPerToken  = rep.searchUsPerToken;
        g.width             = ws.width;
        g.order             = order;
        g.stateLayers       = stateLayers;
        g.nWords            = ws.nWords;
        if (!writeGenerateResult(std::filesystem::path(opt.generateOut), g)) {
            console::error("cannot write " + opt.generateOut);
            rep.exitCode = 1;
        } else {
            rep.jsonOut = opt.generateOut;
        }
    }

    printGenerateReport(rep);
    return rep;
}
