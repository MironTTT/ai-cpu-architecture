#pragma once
// Sharded associative memory and the hash codebook used to decode links.

#include "hv.h"

#include <atomic>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <vector>

namespace bare {

// LSH index over the concept codebook. Each table hashes 12 selected bits to
// a bucket; a query probes all tables and verifies candidates with the full
// Hamming distance. The index is read-only after build() and safe for
// concurrent searches.
class HashCodebook {
public:
    struct Result {
        int id = -1;
        int dist = kBits;
        int candidates = 0;
    };

    void build(const std::vector<HV>& codebook, uint64_t seed = 0xC0FFEEULL,
               int tables = 8, int keyBits = 12);

    Result search(const HV& query) const noexcept;
    Result searchLinear(const HV& query) const noexcept;

    size_t bytes() const noexcept;
    int tables() const noexcept { return tables_; }
    int keyBits() const noexcept { return keyBits_; }
    int keysPerTable() const noexcept { return keys_; }
    int maxDist() const noexcept { return maxDist_; }
    void setMaxDist(int d) noexcept { maxDist_ = d; }

private:
    int extractKey(const HV& v, int table) const noexcept;

    const std::vector<HV>* codebook_ = nullptr;
    int tables_ = 0;
    int keyBits_ = 0;
    int keys_ = 0;
    int maxDist_ = 256;
    std::vector<int32_t> head_;
    std::vector<int32_t> next_;
    std::vector<uint16_t> bitPos_;
};

struct Candidate {
    uint16_t target = 0;
    uint16_t count = 0;
};

struct DecodeResult {
    bool found = false;
    int id = -1;
    int dist = kBits;
};

// Hash table of Hebbian cells. A cell stores (context tag, target id, int16
// count, link = context XOR target). Buckets are 576 bytes with four cells.
// The table is split into independent shards; one atomic_flag protects each
// shard, so updates on different shards never share a lock.
class BareMemory {
public:
    static constexpr int kSlots = 4;

    struct alignas(64) Bucket {
        uint32_t tag[kSlots];
        uint16_t target[kSlots];
        uint16_t count[kSlots];
        uint32_t pad[8];
        HV link[kSlots];
    };
    static_assert(sizeof(Bucket) == 576, "unexpected bucket size");

    struct Location {
        size_t shard = 0;
        size_t bucket = 0;
        uint32_t tag = 0;
    };

    BareMemory() = default;
    BareMemory(int tableMB, int shards);
    void init(int tableMB, int shards);

    // Add one observation of (context, target). Returns false only when the
    // shard is completely full.
    bool update(const HV& ctx, uint16_t target, const HV& targetVec);
    bool updateAt(const Location& loc, const HV& ctx, uint16_t target, const HV& targetVec);

    // Subtract one observation. A count that reaches zero becomes a tombstone.
    bool decrement(const HV& ctx, uint16_t target);

    bool lookup(const HV& ctx, uint16_t target, uint16_t* countOut = nullptr);
    bool lookupAt(const Location& loc, uint16_t target, uint16_t* countOut = nullptr);
    bool readLink(const HV& ctx, uint16_t target, HV& linkOut);
    bool readLinkAt(const Location& loc, uint16_t target, HV& linkOut);
    bool decode(const HV& ctx, uint16_t target, const HashCodebook& index,
                int maxDist, DecodeResult& out);

    // Append every stored target for this context. Candidates are not
    // aggregated and not sorted; ordering follows open-addressing order.
    void query(const HV& ctx, std::vector<Candidate>& out);

    void prefetch(const HV& ctx) const noexcept;
    void prefetch(const Location& loc) const noexcept;
    Location location(const HV& ctx) const noexcept;

    // Stable address key for locality experiments: shard * buckets + bucket.
    size_t addressKey(const HV& ctx) const noexcept;
    size_t addressKey(const Location& loc) const noexcept;

    size_t capacityCells() const noexcept;
    size_t usedCells() const noexcept;
    size_t memoryBytes() const noexcept;
    size_t bucketBytes() const noexcept { return sizeof(Bucket); }
    size_t shards() const noexcept { return shards_.size(); }
    size_t bucketsPerShard() const noexcept { return nBuckets_; }

    // Raw table dump for the model file. Layout metadata is serialized by the
    // caller, so load() must be given the same shard and bucket geometry.
    bool writeTable(std::ostream& os) const;
    bool readTable(std::istream& is);
    void setGeometry(size_t shards, size_t bucketsPerShard);

private:
    struct alignas(64) Shard {
        std::atomic_flag lock = ATOMIC_FLAG_INIT;
        std::vector<Bucket> buckets;
    };
    static_assert(alignof(Shard) == 64, "shard alignment");

    void locate(const HV& ctx, size_t& shard, size_t& bucket, uint32_t& tag) const noexcept;

    std::vector<std::unique_ptr<Shard>> shards_;
    size_t nBuckets_ = 0;
};

}   // namespace bare
