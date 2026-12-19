#pragma once
// Fuzzy associative memory for the generalizing BARE path.
//
// Cells store a full context hypervector, a target id and a count. Retrieval
// finds the nearest cells by Hamming distance through a multi-table LSH index
// over the context keys. Updates reinforce the nearest same-target cells
// (sparse distributed update) and insert the exact association when needed.

#include "hv.h"

#include <cstdint>
#include <iosfwd>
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

    // Append up to topM stored cells ordered by Hamming distance to ctx.
    // Ties are broken by cell id. Clears out first.
    void query(const HV& ctx, int topM, std::vector<FuzzyHit>& out);

    int tables() const noexcept { return tables_; }
    int keyBits() const noexcept { return keyBits_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t size() const noexcept { return size_; }
    size_t memoryBytes() const noexcept;
    size_t indexBytes() const noexcept;
    size_t usedQueryCandidates() const noexcept { return lastCandidates_; }
    const HV& cellKey(int cell) const noexcept { return keyVecs_[static_cast<size_t>(cell)]; }

    bool writeTable(std::ostream& os) const;
    bool readTable(std::istream& is);

private:
    void insertCell(const HV& key, uint16_t target);
    void rebuildIndex();
    int extractKey(const HV& v, int table) const noexcept;
    const HV& keyAt(int cell) const noexcept { return keyVecs_[static_cast<size_t>(cell)]; }

    int tables_ = 0;
    int keyBits_ = 0;
    int keyCount_ = 0;
    size_t capacity_ = 0;
    size_t size_ = 0;
    std::vector<HV> keyVecs_;
    std::vector<uint16_t> targets_;
    std::vector<uint16_t> counts_;
    std::vector<int32_t> head_;
    std::vector<int32_t> next_;
    std::vector<uint16_t> bitPos_;
    std::vector<uint32_t> stamp_;
    uint32_t stampCounter_ = 0;
    size_t lastCandidates_ = 0;
    std::vector<FuzzyHit> scratch_;
    std::vector<FuzzyHit> updateHits_;
};

}   // namespace bare
