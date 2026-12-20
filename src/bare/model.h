#pragma once
// BARE model: codebook, exact or fuzzy memory, context encoding and sampling.

#include "data.h"
#include "fuzzy.h"
#include "memory.h"

#include <cstdint>
#include <string>
#include <vector>

namespace bare {

constexpr int kRoleStride = 389;
constexpr int kDecodeMaxDist = 256;
constexpr int kDefaultCodebookTables = 32;
constexpr int kDefaultCodebookKeyBits = 12;
constexpr int kCodebookTables = 8;
constexpr int kCodebookKeyBits = 12;

enum class ContextMode : uint32_t {
    Exact = 0,   // older hash-table behaviour: XOR of the window tokens
    Bundle = 1,  // recency-weighted bitwise majority of the last K tokens
    Xor = 2,     // XOR binding of the last K tokens (comparison baseline)
};

enum class CodebookKind : uint32_t {
    Word = 0,       // independent deterministic vector per token
    Char = 1,       // majority bundle of character n-gram vectors
    Semantic = 2,   // hypervectors loaded from a SimHash semantic codebook
};

struct ModelOptions {
    int window = 2;
    uint64_t seed = 42;
    int tableMB = 4;
    int shards = 64;
    ContextMode contextMode = ContextMode::Exact;
    CodebookKind codebookKind = CodebookKind::Word;
    std::string embeddingsPath;  // semantic-<dim>.hv for --codebook semantic
    int resonanceIterations = 1; // 1 = single query, 2..3 = cleanup/unbind loop
    double resonanceWeight = 0.35;
    bool softmaxSampling = false;
    int contextWindow = 2;
    std::vector<uint16_t> weights;  // oldest first; empty means recency default
    bool fuzzy = false;
    int lshTables = 16;
    int lshKeyBits = 15;
    int neighbors = 1;
    int radiusBits = 384;
    int topM = 32;
    double beta = 0.02;
    double priorScale = 0.01;
    int priorTop = 16;
    int maxDist = kDecodeMaxDist;
    int codebookTables = kDefaultCodebookTables;
    int codebookKeyBits = kDefaultCodebookKeyBits;
    int charN = 3;
};

struct Generation {
    std::vector<uint16_t> tokens;   // includes the final EOS when it was sampled
    int steps = 0;
    bool hitEos = false;
};

struct SoftCandidate {
    uint16_t target = 0;
    double score = 0.0;
    int nearestDist = kBits;
    uint16_t support = 0;
};

class BareModel {
public:
    BareModel() = default;
    BareModel(const BareModel&) = delete;
    BareModel& operator=(const BareModel&) = delete;

    // Legacy entry point: exact context, word codebook, exact memory.
    bool init(const Vocabulary& vocab, int window, uint64_t seed, int tableMB, int shards,
              std::string& error);
    bool init(const Vocabulary& vocab, const ModelOptions& options, std::string& error);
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
    const FuzzyMemory& fuzzy() const noexcept { return fuzzy_; }
    FuzzyMemory& fuzzy() noexcept { return fuzzy_; }

    bool fuzzyMode() const noexcept { return fuzzyMode_; }
    ContextMode contextMode() const noexcept { return contextMode_; }
    CodebookKind codebookKind() const noexcept { return codebookKind_; }
    int contextWindow() const noexcept { return contextWindow_; }
    const std::vector<uint16_t>& contextWeights() const noexcept { return weights_; }
    int contextThreshold() const noexcept { return threshold_; }
    int lshTables() const noexcept { return lshTables_; }
    int lshKeyBits() const noexcept { return lshKeyBits_; }
    int neighbors() const noexcept { return neighbors_; }
    int radiusBits() const noexcept { return radiusBits_; }
    int topM() const noexcept { return topM_; }
    double beta() const noexcept { return beta_; }
    double priorScale() const noexcept { return priorScale_; }
    int priorTop() const noexcept { return priorTop_; }
    int codebookTables() const noexcept { return codebookTables_; }
    int codebookKeyBits() const noexcept { return codebookKeyBits_; }
    int charN() const noexcept { return charN_; }
    const std::string& embeddingsPath() const noexcept { return embeddingsPath_; }
    int resonanceIterations() const noexcept { return resonanceIterations_; }
    double resonanceWeight() const noexcept { return resonanceWeight_; }
    bool softmaxSampling() const noexcept { return softmaxSampling_; }
    uint64_t fuzzyInserted() const noexcept { return fuzzyInserted_; }
    uint64_t fuzzyReinforced() const noexcept { return fuzzyReinforced_; }
    uint64_t fuzzyExactHits() const noexcept { return fuzzyExactHits_; }

    void contextVector(const uint16_t* contextTokens, HV& out) const;
    bool update(const HV& ctx, uint16_t target);
    bool updatePair(const uint16_t* contextTokens, uint16_t target);
    void query(const HV& ctx, std::vector<Candidate>& out);
    void querySoft(const HV& ctx, std::vector<SoftCandidate>& out);
    bool decode(const HV& ctx, uint16_t target, DecodeResult& result);
    bool verifyCandidate(const HV& ctx, uint16_t target);
    bool exactAssociation(const HV& ctx, uint16_t target);

    std::vector<uint16_t> encodeText(const std::string& text) const;
    Generation generate(const std::vector<uint16_t>& promptIds, int maxTokens,
                        double temperature, int topK, uint64_t rngSeed,
                        bool ignoreEos, bool verifyLinks);

    void ensureUnigramOrder();
    const std::vector<uint16_t>& unigramOrder();
    void setResonance(int iterations, double weight);
    void setSoftmaxSampling(bool on) noexcept { softmaxSampling_ = on; }
    void setScoring(double beta, double priorScale, int priorTop, int topM);

private:
    bool writeHeader(std::ostream& os) const;
    bool readHeader(std::istream& is, std::string& error);
    bool buildCodebook(const Vocabulary& vocab, std::string& error);
    bool readSemanticCodebook(const std::string& path, std::string& error);
    void buildRoleCodebook();
    void finalizeContextOptions(std::string& error, bool& ok);
    void addResonanceScores(const HV& ctx, uint32_t scoreCounter);

    Vocabulary vocab_;
    std::vector<HV> codebook_;
    // Rotated token vectors indexed by role position: [pos * vocab + id].
    // Built once after the codebook so contextVector() does not rotate per token.
    std::vector<HV> roleCodebook_;
    HashCodebook index_;
    BareMemory memory_;
    FuzzyMemory fuzzy_;
    std::vector<uint32_t> unigram_;
    std::vector<uint16_t> unigramOrder_;
    std::vector<FuzzyHit> fuzzyHits_;
    std::vector<uint64_t> score_;
    std::vector<uint32_t> scoreStamp_;
    std::vector<uint32_t> support_;
    std::vector<int> nearest_;
    std::vector<uint32_t> expTable_;
    std::vector<int64_t> priorScore_;
    static constexpr double kScoreScaleInv = 1.0 / 16777216.0;
    uint32_t scoreCounter_ = 0;
    std::vector<uint16_t> scoreTouched_;
    std::vector<uint32_t> resonanceScore_;
    std::vector<uint32_t> resonanceStamp_;
    std::vector<uint16_t> resonanceTouched_;
    std::vector<uint32_t> resonanceBits_;
    std::vector<uint16_t> resonanceTokens_;

    int window_ = 2;
    int maxDist_ = kDecodeMaxDist;
    uint64_t seed_ = 0;
    bool unigramReady_ = false;
    uint32_t fileVersion_ = 3;

    bool fuzzyMode_ = false;
    ContextMode contextMode_ = ContextMode::Exact;
    CodebookKind codebookKind_ = CodebookKind::Word;
    int contextWindow_ = 2;
    std::vector<uint16_t> weights_;
    int threshold_ = 1;
    bool fastBundle8_ = false;
    int lshTables_ = 32;
    int lshKeyBits_ = 12;
    int neighbors_ = 4;
    int radiusBits_ = 384;
    int topM_ = 32;
    double beta_ = 0.02;
    double priorScale_ = 0.01;
    int priorTop_ = 256;
    int codebookTables_ = kDefaultCodebookTables;
    int codebookKeyBits_ = kDefaultCodebookKeyBits;
    int charN_ = 3;
    std::string embeddingsPath_;
    int resonanceIterations_ = 1;
    double resonanceWeight_ = 0.35;
    bool softmaxSampling_ = false;
    uint64_t fuzzyInserted_ = 0;
    uint64_t fuzzyReinforced_ = 0;
    uint64_t fuzzyExactHits_ = 0;
};

std::vector<uint16_t> promptToIds(const Vocabulary& vocab, const std::string& prompt);
std::string idsToText(const Vocabulary& vocab, const std::vector<uint16_t>& ids);

}   // namespace bare
