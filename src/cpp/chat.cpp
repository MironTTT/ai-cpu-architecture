#include "chat.h"

#include "generate.h"
#include "json.h"
#include "kernels.h"
#include "print.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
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

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' ||
                     s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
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

    console::field("dir", dir.string());
    console::field("engine", std::string("int8-") + kernels::backendName());
    console::field("model", "state " + std::to_string(model.width) + " × " +
                              std::to_string(model.layers) + " layers, order 1");
    console::field("vocab", std::to_string(model.nWords) + " tokens");
    console::field("weights", std::to_string(model.weightBytes / 1024) + " KiB");
    console::line("Type a message and press Enter. exit or quit ends the session.");
    console::line(std::string(67, '-'));

    const size_t W = static_cast<size_t>(model.width);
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
        int steps = 0;
        bool hitEos = false;
        const auto tg = now();
        for (int step = 0; step < maxTokens; ++step) {
            float norm = 0.0f;
            for (size_t j = 0; j < W; ++j) norm += model.z[j] * model.z[j];
            const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);
            kernels::scoreWordsI8(model.codebook.data(), model.cbScale.data(),
                                  model.wordNorm.data(),
                                  static_cast<size_t>(model.nWords), W,
                                  model.z.data(), inv, scores.data());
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
            const int token = hits[dist(rng)].id;
            ++steps;
            if (token == model.eosId) {
                hitEos = true;
                break;
            }
            answer.push_back(token);
            recent.push_back(token);
            if (recent.size() > 8) recent.erase(recent.begin());
            consume(model, token);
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
                      " speed=" + fixedReal(speed, 1) + " tok/s");
        ++report.turns;
        report.tokens += answer.size();
        report.unk += unknown;
        report.seconds += genMs / 1000.0;
    }
    return report;
}
