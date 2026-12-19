#include "memory.h"

#include <algorithm>
#include <cstring>
#include <ostream>
#include <istream>
#include <stdexcept>

#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
#  include <immintrin.h>
#endif

namespace bare {
namespace {

inline void cpuPause() noexcept {
#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
    _mm_pause();
#endif
}

class ShardLock {
public:
    explicit ShardLock(std::atomic_flag& flag) noexcept : flag_(flag) {
        while (flag_.test_and_set(std::memory_order_acquire)) cpuPause();
    }
    ~ShardLock() { flag_.clear(std::memory_order_release); }
    ShardLock(const ShardLock&) = delete;
    ShardLock& operator=(const ShardLock&) = delete;

private:
    std::atomic_flag& flag_;
};

inline bool isPowerOfTwo(size_t n) noexcept { return n != 0 && (n & (n - 1)) == 0; }

}   // namespace

void HashCodebook::build(const std::vector<HV>& codebook, uint64_t seed,
                         int tables, int keyBits) {
    codebook_ = &codebook;
    tables_ = std::max(1, tables);
    keyBits_ = std::min(std::max(1, keyBits), 20);
    keys_ = 1 << keyBits_;
    const int n = static_cast<int>(codebook.size());
    head_.assign(static_cast<size_t>(tables_) * keys_, -1);
    next_.assign(static_cast<size_t>(tables_) * n, -1);
    bitPos_.assign(static_cast<size_t>(tables_) * keyBits_, 0);

    uint64_t state = hv::mix64(seed ^ 0x51ED270B9E3779B9ULL);
    for (int t = 0; t < tables_; ++t) {
        bool used[kBits] = {};
        for (int j = 0; j < keyBits_; ++j) {
            int pos = 0;
            do {
                state = hv::mix64(state + 0x9e3779b97f4a7c15ULL);
                pos = static_cast<int>(state & (kBits - 1));
            } while (used[pos]);
            used[pos] = true;
            bitPos_[static_cast<size_t>(t) * keyBits_ + j] = static_cast<uint16_t>(pos);
        }
    }

    for (int t = 0; t < tables_; ++t) {
        const int headBase = t * keys_;
        const int nextBase = t * n;
        for (int id = n - 1; id >= 0; --id) {
            const int key = extractKey(codebook[id], t);
            next_[static_cast<size_t>(nextBase + id)] = head_[headBase + key];
            head_[headBase + key] = id;
        }
    }
}

int HashCodebook::extractKey(const HV& v, int table) const noexcept {
    uint32_t key = 0;
    const uint16_t* pos = bitPos_.data() + static_cast<size_t>(table) * keyBits_;
    for (int j = 0; j < keyBits_; ++j) {
        const int b = pos[j];
        key |= ((v.w[b >> 6] >> (b & 63)) & 1u) << j;
    }
    return static_cast<int>(key);
}

HashCodebook::Result HashCodebook::search(const HV& query) const noexcept {
    Result result;
    if (!codebook_ || codebook_->empty()) return result;
    const int n = static_cast<int>(codebook_->size());
    for (int t = 0; t < tables_; ++t) {
        const int key = extractKey(query, t);
        int id = head_[static_cast<size_t>(t) * keys_ + key];
        while (id >= 0) {
            ++result.candidates;
            const int d = hv::hamming(query, (*codebook_)[id]);
            if (d < result.dist) {
                result.dist = d;
                result.id = id;
            }
            id = next_[static_cast<size_t>(t) * n + id];
        }
    }
    return result;
}

HashCodebook::Result HashCodebook::searchLinear(const HV& query) const noexcept {
    Result result;
    if (!codebook_ || codebook_->empty()) return result;
    const int n = static_cast<int>(codebook_->size());
    for (int id = 0; id < n; ++id) {
        ++result.candidates;
        const int d = hv::hamming(query, (*codebook_)[id]);
        if (d < result.dist) {
            result.dist = d;
            result.id = id;
        }
    }
    return result;
}

size_t HashCodebook::bytes() const noexcept {
    return sizeof(*this) + head_.capacity() * sizeof(int32_t) +
           next_.capacity() * sizeof(int32_t) + bitPos_.capacity() * sizeof(uint16_t);
}

BareMemory::BareMemory(int tableMB, int shards) { init(tableMB, shards); }

void BareMemory::init(int tableMB, int shards) {
    if (shards < 1 || !isPowerOfTwo(static_cast<size_t>(shards))) {
        throw std::invalid_argument("BareMemory shards must be a positive power of two");
    }
    size_t totalBuckets = static_cast<size_t>(std::max(1, tableMB)) * 1024u * 1024u / sizeof(Bucket);
    size_t perShard = totalBuckets / static_cast<size_t>(shards);
    if (perShard < 1) perShard = 1;
    shards_.clear();
    shards_.resize(static_cast<size_t>(shards));
    for (int s = 0; s < shards; ++s) {
        shards_[static_cast<size_t>(s)] = std::make_unique<Shard>();
        shards_[static_cast<size_t>(s)]->buckets.resize(perShard);
        std::memset(shards_[static_cast<size_t>(s)]->buckets.data(), 0,
                    perShard * sizeof(Bucket));
    }
    nBuckets_ = perShard;
}

void BareMemory::setGeometry(size_t shards, size_t bucketsPerShard) {
    if (shards == 0 || !isPowerOfTwo(shards) || bucketsPerShard == 0) {
        throw std::invalid_argument("invalid BareMemory geometry");
    }
    shards_.clear();
    shards_.resize(shards);
    for (size_t s = 0; s < shards; ++s) {
        shards_[s] = std::make_unique<Shard>();
        shards_[s]->buckets.resize(bucketsPerShard);
        std::memset(shards_[s]->buckets.data(), 0, bucketsPerShard * sizeof(Bucket));
    }
    nBuckets_ = bucketsPerShard;
}

void BareMemory::locate(const HV& ctx, size_t& shard, size_t& bucket, uint32_t& tag) const noexcept {
    const uint64_t h = hv::hash(ctx);
    const uint64_t a = hv::mix64(h ^ 0xa5a5a5a5d3b1c4e7ULL);
    const uint64_t b = hv::mix64(h ^ 0x3c3c3c3c9e3779b9ULL);
    shard = static_cast<size_t>(a & (shards_.size() - 1));
    bucket = static_cast<size_t>(((b >> 32) * nBuckets_) >> 32);
    if (bucket >= nBuckets_) bucket = nBuckets_ - 1;
    tag = static_cast<uint32_t>(a >> 32) | 1u;
}

bool BareMemory::update(const HV& ctx, uint16_t target, const HV& targetVec) {
    return updateAt(location(ctx), ctx, target, targetVec);
}

bool BareMemory::updateAt(const Location& loc, const HV& ctx, uint16_t target,
                          const HV& targetVec) {
    Shard& shard = *shards_[loc.shard];
    ShardLock guard(shard.lock);
    Bucket* buckets = shard.buckets.data();
    bool haveTomb = false;
    size_t tombBucket = 0;
    int tombSlot = 0;
    for (size_t probe = 0; probe < nBuckets_; ++probe) {
        size_t bi = loc.bucket + probe;
        if (bi >= nBuckets_) bi -= nBuckets_;
        Bucket& b = buckets[bi];
        for (int slot = 0; slot < kSlots; ++slot) {
            if (b.tag[slot] == 0) {
                const size_t insB = haveTomb ? tombBucket : bi;
                const int insS = haveTomb ? tombSlot : slot;
                Bucket& ib = buckets[insB];
                HV link;
                hv::xorInto(link, ctx, targetVec);
                ib.tag[insS] = loc.tag;
                ib.target[insS] = target;
                ib.count[insS] = 1;
                ib.link[insS] = link;
                return true;
            }
            if (b.count[slot] != 0) {
                if (b.tag[slot] == loc.tag && b.target[slot] == target) {
                    if (b.count[slot] != 0xffffu) ++b.count[slot];
                    return true;
                }
            } else if (!haveTomb) {
                haveTomb = true;
                tombBucket = bi;
                tombSlot = slot;
            }
        }
    }
    if (haveTomb) {
        Bucket& ib = buckets[tombBucket];
        HV link;
        hv::xorInto(link, ctx, targetVec);
        ib.tag[tombSlot] = loc.tag;
        ib.target[tombSlot] = target;
        ib.count[tombSlot] = 1;
        ib.link[tombSlot] = link;
        return true;
    }
    return false;
}

bool BareMemory::decrement(const HV& ctx, uint16_t target) {
    size_t s = 0, start = 0;
    uint32_t tag = 0;
    locate(ctx, s, start, tag);
    Shard& shard = *shards_[s];
    ShardLock guard(shard.lock);
    Bucket* buckets = shard.buckets.data();
    for (size_t probe = 0; probe < nBuckets_; ++probe) {
        size_t bi = start + probe;
        if (bi >= nBuckets_) bi -= nBuckets_;
        Bucket& b = buckets[bi];
        for (int slot = 0; slot < kSlots; ++slot) {
            if (b.tag[slot] == 0) return false;
            if (b.count[slot] != 0 && b.tag[slot] == tag && b.target[slot] == target) {
                if (b.count[slot] > 1) {
                    --b.count[slot];
                } else {
                    b.count[slot] = 0;
                    b.target[slot] = 0;
                    hv::xorInto(b.link[slot], b.link[slot], b.link[slot]);
                }
                return true;
            }
        }
    }
    return false;
}

bool BareMemory::lookup(const HV& ctx, uint16_t target, uint16_t* countOut) {
    return lookupAt(location(ctx), target, countOut);
}

bool BareMemory::lookupAt(const Location& loc, uint16_t target, uint16_t* countOut) {
    Shard& shard = *shards_[loc.shard];
    ShardLock guard(shard.lock);
    Bucket* buckets = shard.buckets.data();
    for (size_t probe = 0; probe < nBuckets_; ++probe) {
        size_t bi = loc.bucket + probe;
        if (bi >= nBuckets_) bi -= nBuckets_;
        Bucket& b = buckets[bi];
        for (int slot = 0; slot < kSlots; ++slot) {
            if (b.tag[slot] == 0) return false;
            if (b.count[slot] != 0 && b.tag[slot] == loc.tag && b.target[slot] == target) {
                if (countOut) *countOut = b.count[slot];
                return true;
            }
        }
    }
    return false;
}

bool BareMemory::readLink(const HV& ctx, uint16_t target, HV& linkOut) {
    return readLinkAt(location(ctx), target, linkOut);
}

bool BareMemory::readLinkAt(const Location& loc, uint16_t target, HV& linkOut) {
    Shard& shard = *shards_[loc.shard];
    ShardLock guard(shard.lock);
    Bucket* buckets = shard.buckets.data();
    for (size_t probe = 0; probe < nBuckets_; ++probe) {
        size_t bi = loc.bucket + probe;
        if (bi >= nBuckets_) bi -= nBuckets_;
        Bucket& b = buckets[bi];
        for (int slot = 0; slot < kSlots; ++slot) {
            if (b.tag[slot] == 0) return false;
            if (b.count[slot] != 0 && b.tag[slot] == loc.tag && b.target[slot] == target) {
                linkOut = b.link[slot];
                return true;
            }
        }
    }
    return false;
}

bool BareMemory::decode(const HV& ctx, uint16_t target, const HashCodebook& index,
                        int maxDist, DecodeResult& out) {
    HV link;
    if (!readLink(ctx, target, link)) {
        out = DecodeResult{};
        return false;
    }
    HV plain;
    hv::xorInto(plain, link, ctx);
    const HashCodebook::Result r = index.search(plain);
    out.id = r.id;
    out.dist = r.dist;
    out.found = (r.id >= 0 && r.dist <= maxDist);
    return true;
}

void BareMemory::query(const HV& ctx, std::vector<Candidate>& out) {
    size_t s = 0, start = 0;
    uint32_t tag = 0;
    locate(ctx, s, start, tag);
    Shard& shard = *shards_[s];
    ShardLock guard(shard.lock);
    Bucket* buckets = shard.buckets.data();
    for (size_t probe = 0; probe < nBuckets_; ++probe) {
        size_t bi = start + probe;
        if (bi >= nBuckets_) bi -= nBuckets_;
        Bucket& b = buckets[bi];
        for (int slot = 0; slot < kSlots; ++slot) {
            if (b.tag[slot] == 0) return;
            if (b.count[slot] != 0 && b.tag[slot] == tag) {
                out.push_back(Candidate{b.target[slot], b.count[slot]});
            }
        }
    }
}

BareMemory::Location BareMemory::location(const HV& ctx) const noexcept {
    Location loc;
    locate(ctx, loc.shard, loc.bucket, loc.tag);
    return loc;
}

void BareMemory::prefetch(const HV& ctx) const noexcept { prefetch(location(ctx)); }

void BareMemory::prefetch(const Location& loc) const noexcept {
    const void* p = &shards_[loc.shard]->buckets[loc.bucket];
#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#else
    (void)p;
#endif
}

size_t BareMemory::addressKey(const HV& ctx) const noexcept { return addressKey(location(ctx)); }

size_t BareMemory::addressKey(const Location& loc) const noexcept {
    return loc.shard * nBuckets_ + loc.bucket;
}

size_t BareMemory::capacityCells() const noexcept {
    return shards_.size() * nBuckets_ * static_cast<size_t>(kSlots);
}

size_t BareMemory::usedCells() const noexcept {
    size_t used = 0;
    for (const auto& s : shards_) {
        for (const Bucket& b : s->buckets) {
            for (int slot = 0; slot < kSlots; ++slot) used += (b.count[slot] != 0);
        }
    }
    return used;
}

size_t BareMemory::memoryBytes() const noexcept {
    return shards_.size() * nBuckets_ * sizeof(Bucket);
}

bool BareMemory::writeTable(std::ostream& os) const {
    for (const auto& s : shards_) {
        os.write(reinterpret_cast<const char*>(s->buckets.data()),
                 static_cast<std::streamsize>(nBuckets_ * sizeof(Bucket)));
        if (!os) return false;
    }
    return true;
}

bool BareMemory::readTable(std::istream& is) {
    for (auto& s : shards_) {
        is.read(reinterpret_cast<char*>(s->buckets.data()),
                static_cast<std::streamsize>(nBuckets_ * sizeof(Bucket)));
        if (!is) return false;
    }
    return true;
}

}   // namespace bare
