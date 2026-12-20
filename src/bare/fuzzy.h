#pragma once
// Fuzzy associative memory for the generalizing BARE path.
//
// Cells store a full context hypervector, a target id and a count. Retrieval
// finds the nearest cells by Hamming distance through a multi-table LSH index
// over the context keys. Updates reinforce the nearest same-target cells
// (sparse distributed update) and insert the exact association when needed.

#include "hv.h"

#include <algorithm>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <vector>

namespace bare {

struct FuzzyHit {
    int cell = -1;
    uint32_t target = 0;
    uint16_t count = 0;
    int dist = kBits;
};

struct FuzzyUpdateStats {
    bool inserted = false;
    int reinforced = 0;     // cells incremented, including the exact match
    bool exactHit = false;  // an exact (context, target) cell existed
};

class FuzzyMemory {
public:
    FuzzyMemory() = default;

    void init(int tableMB, int tables, int keyBits, uint64_t seed);
    void setGeometry(size_t capacity, int tables, int keyBits, uint64_t seed);

    // Add one observation. With neighbors > 1, the nearest same-target cells
    // inside radiusBits are incremented as well as the exact association.
    // Returns false only when the cell store is full and no exact cell exists.
    bool update(const HV& ctx, uint16_t target, int neighbors, int radiusBits,
                FuzzyUpdateStats* stats = nullptr);

    // Retain up to topM stored cells with the smallest Hamming distance to
    // ctx. Selection ties are broken by cell id; the output order is
    // unspecified. Clears out first.
    void query(const HV& ctx, int topM, std::vector<FuzzyHit>& out);

    int tables() const noexcept { return tables_; }
    int keyBits() const noexcept { return keyBits_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t size() const noexcept { return size_; }
    size_t memoryBytes() const noexcept;
    size_t indexBytes() const noexcept;
    size_t usedQueryCandidates() const noexcept { return lastCandidates_; }
    void setMaxCandidates(size_t limit) noexcept { maxCandidates_ = limit; }
    size_t maxCandidates() const noexcept { return maxCandidates_; }
    // Per-table 64-bit sketch prefilter. 0 disables it and scans full keys.
    void setSketchTop(int perTable) noexcept;
    int sketchTop() const noexcept { return sketchTop_; }
    void setSketchScan(int perTable) noexcept { sketchScan_ = std::max(0, perTable); }
    int sketchScan() const noexcept { return sketchScan_; }
    const HV& cellKey(int cell) const noexcept { return keyVecs_[static_cast<size_t>(cell)]; }

    bool writeTable(std::ostream& os) const;
    bool readTable(std::istream& is);

private:
    void insertCell(const HV& key, uint16_t target);
    void rebuildIndex();
    void rebuildCsr();
    void queryImpl(const HV& ctx, int topM, std::vector<FuzzyHit>& out, bool useCsr,
                   bool sortHits);
    bool findExactCell(const HV& ctx, uint16_t target, int& cell);
    int extractKey(const HV& v, int table) const noexcept;
    const HV& keyAt(int cell) const noexcept { return keyVecs_[static_cast<size_t>(cell)]; }
    uint16_t targetOf(size_t c) const noexcept {
        return static_cast<uint16_t>(meta_[c] & 0xffffu);
    }
    uint16_t countOf(size_t c) const noexcept { return static_cast<uint16_t>(meta_[c] >> 16); }
    void incrementCount(size_t c) noexcept {
        if (countOf(c) != 0xffffu) meta_[c] += 0x10000u;
    }
    bool markSeen(size_t c) noexcept;

    int tables_ = 0;
    int keyBits_ = 0;
    int keyCount_ = 0;
    size_t capacity_ = 0;
    size_t size_ = 0;
    std::vector<HV> keyVecs_;
    std::vector<uint32_t> meta_;   // low 16 bits: target, high 16 bits: count
    std::vector<int32_t> head_;
    std::vector<int32_t> next_;
    std::vector<uint16_t> bitPos_;
    std::vector<hv::BitGroup> keyGroups_;
    std::vector<uint8_t> groupCounts_;
    bool usePext_ = false;
    std::vector<uint64_t> seenBits_;
    // Contiguous per-bucket cell lists rebuilt after insert batches. The
    // linked head_/next_ index stays available for sparse update queries.
    std::vector<uint32_t> bucketStart_;
    std::vector<uint32_t> bucketCells_;
    std::vector<uint64_t> bucketSketch_;
    bool csrDirty_ = true;
    size_t lastCandidates_ = 0;
    size_t maxCandidates_ = 0;   // 0 = scan every bucket; >0 caps LSH probe work
    int sketchTop_ = 0;          // 0 = full Hamming on every bucket cell
    int sketchScan_ = 0;         // 0 = scan every bucket entry, >0 = strided cap
    std::vector<FuzzyHit> scratch_;
    std::vector<FuzzyHit> updateHits_;
    std::unique_ptr<int32_t[]> candidateIds_;
    std::unique_ptr<uint16_t[]> candidateDist_;

};

}   // namespace bare
