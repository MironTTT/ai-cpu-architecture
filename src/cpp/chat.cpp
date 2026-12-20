#include "chat.h"

#include "generate.h"
#include "json.h"
#include "kernels.h"
#include "print.h"
#include "../bare/model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct ChatModel {
    int width = 0;
    int layers = 0;
    int nWords = 0;
    double logitScale = 20.0;

    std::vector<std::string> words;
    std::unordered_map<std::string, int> wordId;
    int padId = -1;
    int bosId = -1;
    int unkId = -1;
    int eosId = -1;
    int userId = -1;
    int botId = -1;

    std::vector<int8_t> codebook;
    std::vector<float> cbScale;
    std::vector<float> wordNorm;
    std::vector<std::vector<int8_t>> b;
    std::vector<std::vector<float>> bScale;
    std::vector<std::vector<float>> aDiag;
    std::vector<std::vector<float>> bias;
    std::vector<int8_t> outMat;
    std::vector<float> outScale;

    std::vector<float> state;
    std::vector<float> u;
    std::vector<float> z;
    std::vector<float> sNew;

    size_t weightBytes = 0;
};

template <typename T>
bool readBinary(const std::filesystem::path& path, size_t count,
                std::vector<T>& out, std::string& err) {
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(path, ec);
    if (ec) {
        err = "file not found: " + path.string();
        return false;
    }
    if (bytes != count * sizeof(T)) {
        err = "wrong size: " + path.string();
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot read: " + path.string();
        return false;
    }
    out.resize(count);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    if (!f) {
        err = "read failed: " + path.string();
        return false;
    }
    return true;
}

bool readWords(const std::filesystem::path& path, std::vector<std::string>& words,
               std::string& err) {
    std::string text;
    if (!readTextFile(path, text)) {
        err = "cannot read vocab: " + path.string();
        return false;
    }
    JsonValue root;
    JsonParser parser(text);
    if (!parser.parse(root)) {
        err = "vocab JSON: " + parser.error();
        return false;
    }
    const JsonValue* arr = root.find("words");
    if (!arr || arr->type != JsonValue::Type::Array) {
        err = "vocab.json has no words array";
        return false;
    }
    words.clear();
    words.reserve(arr->items.size());
    for (const JsonValue& item : arr->items) words.push_back(item.text);
    return !words.empty();
}

bool readMeta(const std::filesystem::path& path, int& width, int& layers,
              int& nWords, double& scale, std::string& err) {
    std::string text;
    if (!readTextFile(path, text)) {
        err = "cannot read meta: " + path.string();
        return false;
    }
    JsonValue root;
    JsonParser parser(text);
    if (!parser.parse(root)) {
        err = "meta JSON: " + parser.error();
        return false;
    }
    auto number = [&](const char* key, double& out) -> bool {
        const JsonValue* v = root.find(key);
        if (!v || v->type != JsonValue::Type::Number) return false;
        out = v->number;
        return true;
    };
    double w = 0.0, l = 0.0, n = 0.0;
    if (!number("width", w) || !number("layers", l) || !number("n_words", n) ||
        !number("logit_scale", scale)) {
        err = "meta.json is missing width, layers, n_words or logit_scale";
        return false;
    }
    width = static_cast<int>(w);
    layers = static_cast<int>(l);
    nWords = static_cast<int>(n);
    return width > 0 && layers > 0 && nWords > 0;
}

bool loadChatModel(const std::filesystem::path& dir, ChatModel& m, std::string& err) {
    if (!readMeta(dir / "meta.json", m.width, m.layers, m.nWords, m.logitScale, err)) {
        return false;
    }
    if (!readWords(dir / "vocab.json", m.words, err)) return false;
    if (static_cast<int>(m.words.size()) != m.nWords) {
        err = "vocab size does not match meta.json";
        return false;
    }
    for (int i = 0; i < m.nWords; ++i) m.wordId.emplace(m.words[static_cast<size_t>(i)], i);
    auto findId = [&](const char* token) -> int {
        const auto it = m.wordId.find(token);
        return it == m.wordId.end() ? -1 : it->second;
    };
    m.padId = findId("<pad>");
    m.bosId = findId("<bos>");
    m.unkId = findId("<unk>");
    m.eosId = findId("<eos>");
    m.userId = findId("<user>");
    m.botId = findId("<bot>");
    if (m.padId < 0 || m.bosId < 0 || m.unkId < 0 || m.eosId < 0 ||
        m.userId < 0 || m.botId < 0) {
        err = "vocab.json is missing a reserved token";
        return false;
    }

    const size_t W = static_cast<size_t>(m.width);
    const size_t L = static_cast<size_t>(m.layers);
    const size_t V = static_cast<size_t>(m.nWords);
    if (!readBinary(dir / "codebook.i8", V * W, m.codebook, err)) return false;
    if (!readBinary(dir / "codebook.scales.f32", V, m.cbScale, err)) return false;
    if (!readBinary(dir / "codebook.norms.f32", V, m.wordNorm, err)) return false;
    if (!readBinary(dir / "out.i8", W * W, m.outMat, err)) return false;
    if (!readBinary(dir / "out.scales.f32", W, m.outScale, err)) return false;

    m.b.resize(L);
    m.bScale.resize(L);
    m.aDiag.resize(L);
    m.bias.resize(L);
    for (size_t l = 0; l < L; ++l) {
        const std::string tag = std::to_string(l + 1);
        if (!readBinary(dir / ("b-" + tag + ".i8"), W * W, m.b[l], err)) return false;
        if (!readBinary(dir / ("b-" + tag + ".scales.f32"), W, m.bScale[l], err)) return false;
        if (!readBinary(dir / ("a-" + tag + ".diag.f32"), W, m.aDiag[l], err)) return false;
        if (!readBinary(dir / ("bias-" + tag + ".f32"), W, m.bias[l], err)) return false;
    }

    m.state.assign(L * W, 0.0f);
    m.u.assign(W, 0.0f);
    m.z.assign(W, 0.0f);
    m.sNew.assign(W, 0.0f);
    m.weightBytes = m.codebook.size() + m.cbScale.size() * sizeof(float) +
                    m.wordNorm.size() * sizeof(float) +
                    m.outMat.size() + m.outScale.size() * sizeof(float);
    for (size_t l = 0; l < L; ++l) {
        m.weightBytes += m.b[l].size() + m.bScale[l].size() * sizeof(float) +
                         m.aDiag[l].size() * sizeof(float) +
                         m.bias[l].size() * sizeof(float);
    }
    return true;
}

void resetState(ChatModel& m) {
    std::fill(m.state.begin(), m.state.end(), 0.0f);
}

// One token through the exported recurrence. The matrices are already stored
// as [out][in] rows, so the engine applies them without a transpose.
void consume(ChatModel& m, int token) {
    const size_t W = static_cast<size_t>(m.width);
    const size_t L = static_cast<size_t>(m.layers);
    const size_t row = static_cast<size_t>(token) * W;
    const float sc = m.cbScale[static_cast<size_t>(token)];
    for (size_t j = 0; j < W; ++j) {
        m.u[j] = static_cast<float>(m.codebook[row + j]) * sc;
    }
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

std::vector<int> userTokens(const ChatModel& m, const std::string& line,
                            size_t* unknown) {
    std::vector<int> ids;
    const std::vector<std::string> toks = promptTokens(line);
    for (const std::string& tok : toks) {
        const auto it = m.wordId.find(tok);
        if (it == m.wordId.end()) {
            ids.push_back(m.unkId);
            if (unknown) ++*unknown;
        } else {
            ids.push_back(it->second);
        }
    }
    return ids;
}

std::string fixedReal(double v, int precision) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(precision) << v;
    return os.str();
}

std::string jsonEscapeText(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream ss;
                    ss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<int>(c);
                    out += ss.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' ||
                     s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

struct BareCandidate {
    int id = -1;
    double score = 0.0;
};

void computeGraphScores(ChatModel& m, std::vector<float>& scores) {
    const size_t W = static_cast<size_t>(m.width);
    float norm = 0.0f;
    for (size_t j = 0; j < W; ++j) norm += m.z[j] * m.z[j];
    const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);
    kernels::scoreWordsI8(m.codebook.data(), m.cbScale.data(), m.wordNorm.data(),
                          static_cast<size_t>(m.nWords), W, m.z.data(), inv, scores.data());
}

void barePush(std::vector<uint16_t>& history, int id) {
    if (history.empty()) return;
    std::rotate(history.begin(), history.begin() + 1, history.end());
    history.back() = static_cast<uint16_t>(id);
}

bool bareAllowed(int id, const ChatModel& m) {
    return id >= 0 && id < m.nWords && id != m.padId && id != m.bosId &&
           id != m.unkId && id != m.userId && id != m.botId;
}

// BARE top candidates in the shared chat vocabulary.  Confidence is the share
// of the top-candidate resonance score among the returned top-list.
std::vector<BareCandidate> collectBareCandidates(bare::BareModel& bare,
                                                 const std::vector<uint16_t>& history,
                                                 const ChatModel& m, int limit,
                                                 double& confidence,
                                                 std::vector<bare::SoftCandidate>& scratch) {
    confidence = 0.0;
    bare::HV ctx;
    bare.contextVector(history.data(), ctx);
    bare.querySoft(ctx, scratch);
    std::vector<BareCandidate> out;
    out.reserve(static_cast<size_t>(std::max(1, limit)));
    double total = 0.0;
    for (const bare::SoftCandidate& c : scratch) {
        const int id = static_cast<int>(c.target);
        if (!bareAllowed(id, m)) continue;
        out.push_back(BareCandidate{id, c.score});
        total += std::max(0.0, c.score);
        if (static_cast<int>(out.size()) >= limit) break;
    }
    if (!out.empty() && total > 0.0) {
        confidence = std::max(0.0, std::min(1.0, out.front().score / total));
    }
    return out;
}

std::vector<int> rerankBare(const std::vector<BareCandidate>& candidates,
                            const std::vector<float>& scores,
                            const ChatModel& model, double hint) {
    std::vector<int> order(candidates.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const BareCandidate& ca = candidates[static_cast<size_t>(a)];
        const BareCandidate& cb = candidates[static_cast<size_t>(b)];
        const double sa = static_cast<double>(scores[static_cast<size_t>(ca.id)]) *
                              model.logitScale +
                          hint * std::log(std::max(ca.score, 1e-30));
        const double sb = static_cast<double>(scores[static_cast<size_t>(cb.id)]) *
                              model.logitScale +
                          hint * std::log(std::max(cb.score, 1e-30));
        if (sa != sb) return sa > sb;
        return ca.id < cb.id;
    });
    return order;
}

bool loadHybridBare(const Options& opt, const ChatModel& model,
                    std::unique_ptr<bare::BareModel>& bare, std::string& err) {
    bare.reset(new bare::BareModel());
    if (!bare->load(opt.bareModel, err)) {
        bare.reset();
        return false;
    }
    if (bare->vocabSize() != model.nWords) {
        err = "BARE vocab size does not match the chat model";
        bare.reset();
        return false;
    }
    for (int i = 0; i < model.nWords; ++i) {
        if (bare->vocab().words[static_cast<size_t>(i)] != model.words[static_cast<size_t>(i)]) {
            err = "BARE vocabulary does not match the chat model at id " + std::to_string(i);
            bare.reset();
            return false;
        }
    }
    if (bare->fuzzyMode()) {
        bare->fuzzy().setMaxCandidates(static_cast<size_t>(opt.bareMaxCandidates));
        bare->fuzzy().setSketchTop(opt.bareSketchTop);
        bare->fuzzy().setSketchScan(opt.bareSketchScan);
    }
    bare->setScoring(bare->beta(), bare->priorScale(), bare->priorTop(), opt.bareTopM);
    if (bare->fuzzyMode()) {
        // Build the CSR/sketch index once before the first timed user turn.
        bare::HV warm;
        bare::hv::zero(warm);
        std::vector<bare::FuzzyHit> hits;
        bare->fuzzy().query(warm, bare->topM(), hits);
    }
    return true;
}

ChatReport runHybridEval(const Options& opt, ChatModel& model, bare::BareModel& bare) {
    ChatReport rep;
    std::ifstream in(opt.hybridEvalPath);
    if (!in) {
        console::error("cannot read hybrid eval file: " + opt.hybridEvalPath);
        rep.exitCode = 1;
        return rep;
    }
    size_t pairs = 0;
    if (!(in >> pairs)) {
        console::error("hybrid eval file has no pair count");
        rep.exitCode = 1;
        return rep;
    }
    const int nWords = model.nWords;
    std::vector<float> scores(static_cast<size_t>(nWords));
    std::vector<bare::SoftCandidate> bareSoft;
    std::vector<QueryHit> graphHits;
    graphHits.reserve(static_cast<size_t>(nWords));
    std::vector<int> recent;
    std::vector<uint16_t> bareHistory;
    struct TokenRecord {
        double confidence = 0.0;
        bool bareTop1 = false;
        bool bareTop5 = false;
        bool rerankTop1 = false;
        bool rerankTop5 = false;
        bool graphTop1 = false;
        bool graphTop5 = false;
        bool inCandidates = false;
    };
    std::vector<TokenRecord> records;
    records.reserve(pairs * 16);
    double bareMs = 0.0;
    double graphMs = 0.0;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    for (size_t p = 0; p < pairs; ++p) {
        int nPrompt = 0, nAnswer = 0;
        if (!(in >> nPrompt >> nAnswer) || nPrompt < 0 || nAnswer < 0) {
            console::error("malformed hybrid eval row");
            rep.exitCode = 1;
            return rep;
        }
        std::vector<int> prompt(static_cast<size_t>(nPrompt));
        std::vector<int> answer(static_cast<size_t>(nAnswer));
        for (int& id : prompt) in >> id;
        for (int& id : answer) in >> id;
        if (!in) {
            console::error("truncated hybrid eval row");
            rep.exitCode = 1;
            return rep;
        }
        resetState(model);
        consume(model, model.bosId);
        consume(model, model.userId);
        for (int id : prompt) consume(model, id);
        consume(model, model.botId);
        bareHistory.assign(static_cast<size_t>(bare.window()), bare::kBos);
        barePush(bareHistory, model.bosId);
        barePush(bareHistory, model.userId);
        for (int id : prompt) barePush(bareHistory, id);
        barePush(bareHistory, model.botId);
        recent.clear();
        for (const int target : answer) {
            const auto tg0 = now();
            computeGraphScores(model, scores);
            const auto tg1 = now();
            graphMs += std::chrono::duration<double, std::milli>(tg1 - tg0).count();
            double confidence = 0.0;
            std::vector<BareCandidate> candidates =
                collectBareCandidates(bare, bareHistory, model, opt.bareTop, confidence,
                                      bareSoft);
            const auto tg2 = now();
            bareMs += std::chrono::duration<double, std::milli>(tg2 - tg1).count();
            TokenRecord rec;
            rec.confidence = confidence;
            int bareRank = -1;
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (candidates[i].id == target) {
                    bareRank = static_cast<int>(i);
                    break;
                }
            }
            rec.inCandidates = bareRank >= 0;
            rec.bareTop1 = bareRank == 0;
            rec.bareTop5 = bareRank >= 0 && bareRank < 5;
            const std::vector<int> order = rerankBare(candidates, scores, model, opt.bareHint);
            int rerankRank = -1;
            for (size_t i = 0; i < order.size(); ++i) {
                if (candidates[static_cast<size_t>(order[i])].id == target) {
                    rerankRank = static_cast<int>(i);
                    break;
                }
            }
            rec.rerankTop1 = rerankRank == 0;
            rec.rerankTop5 = rerankRank >= 0 && rerankRank < 5;
            graphHits.clear();
            for (int i = 0; i < nWords; ++i) {
                if (i == model.padId || i == model.bosId || i == model.unkId ||
                    i == model.userId || i == model.botId) {
                    continue;
                }
                graphHits.push_back({i, scores[static_cast<size_t>(i)]});
            }
            const int take = std::min(5, static_cast<int>(graphHits.size()));
            std::partial_sort(graphHits.begin(), graphHits.begin() + take, graphHits.end(),
                              [](const QueryHit& a, const QueryHit& b) {
                                  if (a.cos != b.cos) return a.cos > b.cos;
                                  return a.id < b.id;
                              });
            rec.graphTop1 = take > 0 && graphHits[0].id == target;
            rec.graphTop5 = false;
            for (int i = 0; i < take; ++i) {
                if (graphHits[static_cast<size_t>(i)].id == target) rec.graphTop5 = true;
            }
            records.push_back(rec);
            consume(model, target);
            recent.push_back(target);
            if (recent.size() > 8) recent.erase(recent.begin());
            barePush(bareHistory, target);
        }
    }
    const size_t n = records.size();
    auto rate = [&](auto predicate) {
        size_t hits = 0;
        for (const TokenRecord& rec : records) {
            if (predicate(rec)) ++hits;
        }
        return n ? static_cast<double>(hits) / static_cast<double>(n) : 0.0;
    };
    const double bareTop1 = rate([](const TokenRecord& r) { return r.bareTop1; });
    const double bareTop5 = rate([](const TokenRecord& r) { return r.bareTop5; });
    const double rerankTop1 = rate([](const TokenRecord& r) { return r.rerankTop1; });
    const double rerankTop5 = rate([](const TokenRecord& r) { return r.rerankTop5; });
    const double graphTop1 = rate([](const TokenRecord& r) { return r.graphTop1; });
    const double graphTop5 = rate([](const TokenRecord& r) { return r.graphTop5; });
    const double candidateRecall = rate([](const TokenRecord& r) { return r.inCandidates; });
    std::vector<double> thresholds = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9};
    thresholds.push_back(opt.bareThreshold);
    std::sort(thresholds.begin(), thresholds.end());
    thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
    struct Row {
        double threshold;
        double top1;
        double top5;
        double bareShare;
    };
    std::vector<Row> rows;
    for (double threshold : thresholds) {
        size_t top1 = 0, top5 = 0, bareHits = 0;
        for (const TokenRecord& rec : records) {
            const bool useBare = rec.confidence >= threshold;
            if (useBare) ++bareHits;
            if (useBare ? rec.bareTop1 : rec.rerankTop1) ++top1;
            if (useBare ? rec.bareTop5 : rec.rerankTop5) ++top5;
        }
        rows.push_back(Row{threshold,
                           n ? static_cast<double>(top1) / static_cast<double>(n) : 0.0,
                           n ? static_cast<double>(top5) / static_cast<double>(n) : 0.0,
                           n ? static_cast<double>(bareHits) / static_cast<double>(n) : 0.0});
    }
    size_t bareShareHits = 0, hybridTop1 = 0, hybridTop5 = 0;
    for (const TokenRecord& rec : records) {
        const bool useBare = rec.confidence >= opt.bareThreshold;
        if (useBare) ++bareShareHits;
        if (useBare ? rec.bareTop1 : rec.rerankTop1) ++hybridTop1;
        if (useBare ? rec.bareTop5 : rec.rerankTop5) ++hybridTop5;
    }
    const double bshare = n ? static_cast<double>(bareShareHits) / static_cast<double>(n) : 0.0;
    const double h1 = n ? static_cast<double>(hybridTop1) / static_cast<double>(n) : 0.0;
    const double h5 = n ? static_cast<double>(hybridTop5) / static_cast<double>(n) : 0.0;
    console::field("hybrid eval", std::to_string(n) + " answer tokens from " +
                                      std::to_string(pairs) + " pairs");
    console::field("BARE top-1/top-5", fixedReal(bareTop1, 4) + " / " + fixedReal(bareTop5, 4));
    console::field("rerank top-1/top-5", fixedReal(rerankTop1, 4) + " / " +
                                             fixedReal(rerankTop5, 4));
    console::field("Graph-GPT top-1/top-5", fixedReal(graphTop1, 4) + " / " +
                                                fixedReal(graphTop5, 4));
    console::field("BARE top-" + std::to_string(opt.bareTop) + " recall",
                   fixedReal(candidateRecall, 4));
    console::field("hybrid threshold", fixedReal(opt.bareThreshold, 2) + " top-1/top-5 " +
                                           fixedReal(h1, 4) + " / " + fixedReal(h5, 4) +
                                           " bare_share=" + fixedReal(bshare, 3));
    for (const Row& row : rows) {
        console::line("  [sweep] threshold=" + fixedReal(row.threshold, 2) +
                      " top1=" + fixedReal(row.top1, 4) +
                      " top5=" + fixedReal(row.top5, 4) +
                      " bare_share=" + fixedReal(row.bareShare, 3));
    }
    if (!opt.hybridOut.empty()) {
        std::ofstream os(opt.hybridOut);
        if (!os) {
            console::error("cannot write hybrid eval output: " + opt.hybridOut);
            rep.exitCode = 1;
            return rep;
        }
        os << std::setprecision(9);
        os << "{\n"
           << "  \"kind\": \"hybrid-eval\",\n"
           << "  \"bare_model\": \"" << jsonEscapeText(opt.bareModel) << "\",\n"
           << "  \"eval_file\": \"" << jsonEscapeText(opt.hybridEvalPath) << "\",\n"
           << "  \"tokens\": " << n << ",\n"
           << "  \"bare_top\": " << opt.bareTop << ",\n"
           << "  \"bare_hint\": " << opt.bareHint << ",\n"
           << "  \"threshold\": " << opt.bareThreshold << ",\n"
           << "  \"bare_top1\": " << bareTop1 << ",\n"
           << "  \"bare_top5\": " << bareTop5 << ",\n"
           << "  \"rerank_top1\": " << rerankTop1 << ",\n"
           << "  \"rerank_top5\": " << rerankTop5 << ",\n"
           << "  \"graph_full_top1\": " << graphTop1 << ",\n"
           << "  \"graph_full_top5\": " << graphTop5 << ",\n"
           << "  \"candidate_recall\": " << candidateRecall << ",\n"
           << "  \"hybrid_top1\": " << h1 << ",\n"
           << "  \"hybrid_top5\": " << h5 << ",\n"
           << "  \"bare_share\": " << bshare << ",\n"
           << "  \"bare_ms\": " << bareMs << ",\n"
           << "  \"graph_ms\": " << graphMs << ",\n"
           << "  \"sweep\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            os << "    {\"threshold\": " << rows[i].threshold
               << ", \"top1\": " << rows[i].top1
               << ", \"top5\": " << rows[i].top5
               << ", \"bare_share\": " << rows[i].bareShare << "}";
            if (i + 1 < rows.size()) os << ",";
            os << "\n";
        }
        os << "  ]\n}\n";
    }
    return rep;
}

}   // namespace

ChatReport runChatMode(const Options& opt) {
    ChatReport report;
    console::banner("GRAPH-GPT CHAT (C++) - stage-10 recurrence, CPU int8");
    kernels::forceScalar(opt.scalarKernels);

    std::filesystem::path dir;
    if (!findRelative(opt.chatDir, std::string(), dir)) {
        const std::filesystem::path base =
            std::filesystem::current_path() / "src" / "cpp" / "main.cpp";
        if (!findRelative(opt.chatDir, base.string(), dir)) {
            console::error("chat directory not found: " + opt.chatDir);
            report.exitCode = 1;
            return report;
        }
    }

    ChatModel model;
    std::string err;
    if (!loadChatModel(dir, model, err)) {
        console::error("chat load failed: " + err);
        report.exitCode = 1;
        return report;
    }
    std::unique_ptr<bare::BareModel> hybridBare;
    if (opt.hybrid && !loadHybridBare(opt, model, hybridBare, err)) {
        console::error("hybrid BARE load failed: " + err);
        report.exitCode = 1;
        return report;
    }

    console::field("dir", dir.string());
    console::field("engine", std::string("int8-") + kernels::backendName());
    console::field("model", "state " + std::to_string(model.width) + " × " +
                              std::to_string(model.layers) + " layers, order 1");
    console::field("vocab", std::to_string(model.nWords) + " tokens");
    console::field("weights", std::to_string(model.weightBytes / 1024) + " KiB");
    if (hybridBare) {
        console::field("bare", opt.bareModel);
        console::field("hybrid", "threshold=" + fixedReal(opt.bareThreshold, 2) +
                                     " candidates=" + std::to_string(opt.bareTop) +
                                     " hint=" + fixedReal(opt.bareHint, 3) +
                                     " window=" + std::to_string(hybridBare->window()));
    }
    if (hybridBare && !opt.hybridEvalPath.empty()) {
        return runHybridEval(opt, model, *hybridBare);
    }
    console::line("Type a message and press Enter. exit or quit ends the session.");
    console::line(std::string(67, '-'));

    const double temperature = std::max(opt.temperature, 1e-3);
    const int topK = std::max(1, std::min(opt.topK, model.nWords));
    const bool applyRepeat = opt.repeatPenalty > 1.0;
    const int maxTokens = std::max(1, opt.genTokens);
    std::mt19937 rng(static_cast<uint32_t>(opt.seed));
    const bool tty = console::stdinIsTty();

    std::vector<QueryHit> hits;
    hits.reserve(static_cast<size_t>(model.nWords));
    std::vector<double> probs;
    std::vector<float> scores(static_cast<size_t>(model.nWords));
    std::vector<int> recent;
    std::vector<int> answer;
    std::vector<bare::SoftCandidate> bareSoft;
    std::vector<uint16_t> bareHistory;

    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto elapsedMs = [&now](const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double, std::milli>(now() - t0).count();
    };

    std::string line;
    while (true) {
        if (tty) console::prompt("User> ");
        if (!console::readStdinLine(line)) break;
        const std::string message = trim(line);
        if (message.empty()) continue;
        if (message == "exit" || message == "quit") break;
        if (!tty) console::line("User: " + message);

        size_t unknown = 0;
        const std::vector<int> ids = userTokens(model, message, &unknown);
        if (ids.empty()) {
            if (!tty) console::line("Bot: ");
            continue;
        }

        resetState(model);
        const auto t0 = now();
        consume(model, model.bosId);
        consume(model, model.userId);
        for (const int id : ids) consume(model, id);
        consume(model, model.botId);
        const double promptMs = elapsedMs(t0);

        answer.clear();
        recent.clear();
        if (hybridBare) {
            bareHistory.assign(static_cast<size_t>(hybridBare->window()), bare::kBos);
            barePush(bareHistory, model.bosId);
            barePush(bareHistory, model.userId);
            for (const int id : ids) barePush(bareHistory, id);
            barePush(bareHistory, model.botId);
        }
        int steps = 0;
        bool hitEos = false;
        int bareUsed = 0;
        int graphUsed = 0;
        int graphFallback = 0;
        const auto tg = now();
        for (int step = 0; step < maxTokens; ++step) {
            computeGraphScores(model, scores);
            int token = -1;
            bool picked = false;
            if (hybridBare) {
                double confidence = 0.0;
                std::vector<BareCandidate> candidates =
                    collectBareCandidates(*hybridBare, bareHistory, model, opt.bareTop,
                                          confidence, bareSoft);
                if (!candidates.empty() && confidence >= opt.bareThreshold) {
                    token = candidates[0].id;
                    picked = true;
                    ++bareUsed;
                } else if (!candidates.empty()) {
                    const std::vector<int> order =
                        rerankBare(candidates, scores, model, opt.bareHint);
                    token = candidates[static_cast<size_t>(order[0])].id;
                    picked = true;
                    ++graphUsed;
                } else {
                    ++graphFallback;
                }
            }
            if (!picked) {
                hits.clear();
                for (int i = 0; i < model.nWords; ++i) {
                    if (i == model.padId || i == model.bosId || i == model.unkId ||
                        i == model.userId || i == model.botId) {
                        continue;
                    }
                    float score = scores[static_cast<size_t>(i)] *
                                  static_cast<float>(model.logitScale) /
                                  static_cast<float>(temperature);
                    if (applyRepeat) {
                        for (const int r : recent) {
                            if (r == i) {
                                score = (score > 0.0f)
                                            ? score / static_cast<float>(opt.repeatPenalty)
                                            : score * static_cast<float>(opt.repeatPenalty);
                                break;
                            }
                        }
                    }
                    hits.push_back({i, score});
                }
                if (hits.empty()) break;
                const int take = std::min(topK, static_cast<int>(hits.size()));
                std::partial_sort(hits.begin(), hits.begin() + take, hits.end(),
                                  [](const QueryHit& a, const QueryHit& b) {
                                      return a.cos > b.cos;
                                  });
                hits.resize(static_cast<size_t>(take));
                const double maxScore = hits[0].cos;
                probs.resize(hits.size());
                double sum = 0.0;
                for (size_t i = 0; i < hits.size(); ++i) {
                    probs[i] = std::exp(static_cast<double>(hits[i].cos) - maxScore);
                    sum += probs[i];
                }
                for (double& p : probs) p /= sum;
                std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
                token = hits[dist(rng)].id;
                if (hybridBare) ++graphUsed;
            }
            if (token < 0) break;
            ++steps;
            if (token == model.eosId) {
                hitEos = true;
                break;
            }
            answer.push_back(token);
            recent.push_back(token);
            if (recent.size() > 8) recent.erase(recent.begin());
            consume(model, token);
            if (hybridBare) barePush(bareHistory, token);
        }
        const double genMs = elapsedMs(tg);

        std::vector<std::string> words;
        words.reserve(answer.size());
        for (const int id : answer) {
            if (id >= 0 && static_cast<size_t>(id) < model.words.size()) {
                words.push_back(model.words[static_cast<size_t>(id)]);
            }
        }
        const std::string reply = detokenizeCpp(words);
        console::line("Bot: " + reply);
        const double speed = genMs > 0.0 ? static_cast<double>(steps) * 1000.0 / genMs : 0.0;
        console::line("  [chat] tokens=" + std::to_string(answer.size()) +
                      " steps=" + std::to_string(steps) +
                      " eos=" + std::string(hitEos ? "1" : "0") +
                      " unk=" + std::to_string(unknown) +
                      " prompt_ms=" + fixedReal(promptMs, 2) +
                      " gen_ms=" + fixedReal(genMs, 2) +
                      " speed=" + fixedReal(speed, 1) + " tok/s" +
                      (hybridBare ? " bare=" + std::to_string(bareUsed) +
                                        " graph=" + std::to_string(graphUsed) +
                                        " fallback=" + std::to_string(graphFallback)
                                  : std::string()));
        ++report.turns;
        report.tokens += answer.size();
        report.unk += unknown;
        report.bareTokens += static_cast<size_t>(bareUsed);
        report.graphTokens += static_cast<size_t>(graphUsed);
        report.seconds += genMs / 1000.0;
    }
    return report;
}
