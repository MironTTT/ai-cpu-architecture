#pragma once
// BARE model: codebook, sharded memory, unigram fallback and sampling.

#include "data.h"
#include "memory.h"

#include <string>
#include <vector>

namespace bare {

constexpr int kRoleStride = 389;
constexpr int kDecodeMaxDist = 256;
constexpr int kCodebookTables = 8;
constexpr int kCodebookKeyBits = 12;

struct Generation {
    std::vector<uint16_t> tokens;   // includes the final EOS when it was sampled
    int steps = 0;
    bool hitEos = false;
};

class BareModel {
public:
    BareModel() = default;
    BareModel(const BareModel&) = delete;
    BareModel& operator=(const BareModel&) = delete;

    bool init(const Vocabulary& vocab, int window, uint64_t seed, int tableMB, int shards,
              std::string& error);
    bool save(const std::string& path, std::string& error) const;
    bool load(const std::string& path, std::string& error);

    const Vocabulary& vocab() const noexcept { return vocab_; }
    int window() const noexcept { return window_; }
    int vocabSize() const noexcept { return static_cast<int>(vocab_.words.size()); }
    int maxDist() const noexcept { return maxDist_; }
    uint64_t seed() const noexcept { return seed_; }
    const std::vector<HV>& codebook() const noexcept { return codebook_; }
    const HashCodebook& index() const noexcept { return index_; }
    const std::vector<uint32_t>& unigram() const noexcept { return unigram_; }
    const BareMemory& memory() const noexcept { return memory_; }
    BareMemory& memory() noexcept { return memory_; }

    void contextVector(const uint16_t* contextTokens, HV& out) const;
    bool update(const HV& ctx, uint16_t target);
    bool updatePair(const uint16_t* contextTokens, uint16_t target);
    void query(const HV& ctx, std::vector<Candidate>& out);
    bool decode(const HV& ctx, uint16_t target, DecodeResult& result);
    bool verifyCandidate(const HV& ctx, uint16_t target);

    std::vector<uint16_t> encodeText(const std::string& text) const;
    Generation generate(const std::vector<uint16_t>& promptIds, int maxTokens,
                        double temperature, int topK, uint64_t rngSeed,
                        bool ignoreEos, bool verifyLinks);

    void ensureUnigramOrder();
    const std::vector<uint16_t>& unigramOrder();

private:
    bool writeHeader(std::ostream& os) const;
    bool readHeader(std::istream& is, std::string& error);

    Vocabulary vocab_;
    std::vector<HV> codebook_;
    HashCodebook index_;
    BareMemory memory_;
    std::vector<uint32_t> unigram_;
    std::vector<uint16_t> unigramOrder_;
    int window_ = 2;
    int maxDist_ = kDecodeMaxDist;
    uint64_t seed_ = 0;
    bool unigramReady_ = false;
};

std::vector<uint16_t> promptToIds(const Vocabulary& vocab, const std::string& prompt);
std::string idsToText(const Vocabulary& vocab, const std::vector<uint16_t>& ids);

}   // namespace bare
