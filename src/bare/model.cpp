#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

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

}   // namespace

bool BareModel::init(const Vocabulary& vocab, int window, uint64_t seed, int tableMB,
                     int shards, std::string& error) {
    if (window < 1 || window > 16) {
        error = "window must be in [1, 16]";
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
        window_ = window;
        seed_ = seed;
        maxDist_ = kDecodeMaxDist;
        codebook_.resize(vocab_.words.size());
        for (size_t id = 0; id < codebook_.size(); ++id) {
            hv::makeConcept(codebook_[id], seed_, static_cast<uint32_t>(id));
        }
        index_.build(codebook_, hv::mix64(seed_ ^ 0x9e3779b97f4a7c15ULL),
                     kCodebookTables, kCodebookKeyBits);
        index_.setMaxDist(maxDist_);
        memory_.init(tableMB, shards);
        unigram_.assign(codebook_.size(), 0);
        unigramOrder_.clear();
        unigramReady_ = false;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    return true;
}

void BareModel::contextVector(const uint16_t* contextTokens, HV& out) const {
    HV acc;
    hv::zero(acc);
    for (int pos = 0; pos < window_; ++pos) {
        const uint16_t id = contextTokens[pos];
        if (id >= codebook_.size()) continue;
        const HV& word = codebook_[id];
        const int shift = (pos * kRoleStride) & (kBits - 1);
        if (shift == 0) {
            hv::xorInto(acc, acc, word);
        } else {
            HV rotated;
            hv::rotateLeft(word, shift, rotated);
            hv::xorInto(acc, acc, rotated);
        }
    }
    out = acc;
}

bool BareModel::update(const HV& ctx, uint16_t target) {
    if (target >= codebook_.size()) return false;
    if (!memory_.update(ctx, target, codebook_[target])) return false;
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
    memory_.query(ctx, out);
}

bool BareModel::decode(const HV& ctx, uint16_t target, DecodeResult& result) {
    return memory_.decode(ctx, target, index_, maxDist_, result);
}

bool BareModel::verifyCandidate(const HV& ctx, uint16_t target) {
    DecodeResult result;
    if (!memory_.decode(ctx, target, index_, maxDist_, result)) return false;
    return result.found && result.id == static_cast<int>(target);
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
    unigramReady_ = true;
}

const std::vector<uint16_t>& BareModel::unigramOrder() {
    ensureUnigramOrder();
    return unigramOrder_;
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
    HV ctx;
    for (int step = 0; step < maxTokens; ++step) {
        contextVector(history.data(), ctx);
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
        const int next = sampleCandidates(selected, temperature, rng);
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
    const uint32_t version = 1;
    const uint32_t win = static_cast<uint32_t>(window_);
    const uint32_t maxDist = static_cast<uint32_t>(maxDist_);
    const uint32_t shardCount = static_cast<uint32_t>(memory_.shards());
    const uint64_t buckets = static_cast<uint64_t>(memory_.bucketsPerShard());
    const uint32_t vocabCount = static_cast<uint32_t>(vocab_.words.size());
    return writePod(os, version) && writePod(os, seed_) && writePod(os, win) &&
           writePod(os, maxDist) && writePod(os, shardCount) && writePod(os, buckets) &&
           writePod(os, vocabCount);
}

bool BareModel::readHeader(std::istream& is, std::string& error) {
    char magic[8];
    is.read(magic, sizeof(magic));
    if (!is || std::memcmp(magic, kMagic, sizeof(magic)) != 0) {
        error = "not a BARE model file";
        return false;
    }
    uint32_t version = 0, win = 0, maxDist = 0, shardCount = 0, vocabCount = 0;
    uint64_t buckets = 0;
    if (!readPod(is, version) || !readPod(is, seed_) || !readPod(is, win) ||
        !readPod(is, maxDist) || !readPod(is, shardCount) || !readPod(is, buckets) ||
        !readPod(is, vocabCount)) {
        error = "truncated BARE header";
        return false;
    }
    if (version != 1) {
        error = "unsupported BARE model version";
        return false;
    }
    if (win < 1 || win > 16 || shardCount == 0 || (shardCount & (shardCount - 1)) != 0 ||
        buckets == 0 || vocabCount < kFirstWord) {
        error = "invalid BARE header geometry";
        return false;
    }
    window_ = static_cast<int>(win);
    maxDist_ = static_cast<int>(maxDist);
    try {
        memory_.setGeometry(shardCount, static_cast<size_t>(buckets));
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    vocab_.words.resize(vocabCount);
    (void)shardCount;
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
    for (uint32_t count : unigram_) {
        if (!writePod(os, count)) {
            error = "failed to write unigram counts";
            return false;
        }
    }
    if (!memory_.writeTable(os)) {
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
        codebook_.resize(vocab_.words.size());
        for (size_t id = 0; id < codebook_.size(); ++id) {
            hv::makeConcept(codebook_[id], seed_, static_cast<uint32_t>(id));
        }
        index_.build(codebook_, hv::mix64(seed_ ^ 0x9e3779b97f4a7c15ULL),
                     kCodebookTables, kCodebookKeyBits);
        index_.setMaxDist(maxDist_);
        unigram_.resize(vocab_.words.size());
        for (uint32_t& count : unigram_) {
            if (!readPod(is, count)) {
                error = "truncated unigram counts";
                return false;
            }
        }
        if (!memory_.readTable(is)) {
            error = "truncated memory table";
            return false;
        }
        unigramOrder_.clear();
        unigramReady_ = false;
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
