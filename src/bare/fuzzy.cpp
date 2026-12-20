#include "fuzzy.h"

#include <algorithm>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
#  include <immintrin.h>
#endif

namespace bare {

namespace {

// 64 bits spread over all sixteen words: a cheap prefilter for bucket scans.
inline int popcount64(uint64_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

inline uint64_t sketch64(const HV& v) noexcept {
    uint64_t s = 0;
    int b = 0;
    for (int w = 0; w < kWords; ++w) {
        const uint64_t word = v.w[w];
        for (int j = 0; j < 64; j += 16) {
            s |= ((word >> j) & 1ULL) << b++;
        }
    }
    return s;
}

inline bool hitBetter(const FuzzyHit& a, const FuzzyHit& b) noexcept {
    if (a.dist != b.dist) return a.dist < b.dist;
    return a.cell < b.cell;
}

// Keep the `keep` smallest hits in data[0..n). The first `keep` entries form
// a max-heap by (dist, cell), so a worse element sits at the root.
void selectBestHits(FuzzyHit* data, size_t n, size_t keep) noexcept {
    if (keep == 0 || keep >= n) return;
    auto siftDown = [&](size_t i) {
        for (;;) {
            const size_t left = i * 2 + 1;
            if (left >= keep) break;
            size_t worst = i;
            if (hitBetter(data[worst], data[left])) worst = left;
            const size_t right = left + 1;
            if (right < keep && hitBetter(data[worst], data[right])) worst = right;
            if (worst == i) break;
            const FuzzyHit tmp = data[i];
            data[i] = data[worst];
            data[worst] = tmp;
            i = worst;
        }
    };
    for (size_t i = keep / 2; i-- > 0;) siftDown(i);
    for (size_t i = keep; i < n; ++i) {
        if (hitBetter(data[i], data[0])) {
            data[0] = data[i];
            siftDown(0);
        }
    }
}

}   // namespace

void FuzzyMemory::init(int tableMB, int tables, int keyBits, uint64_t seed) {
    tables = std::max(1, std::min(tables, 64));
    keyBits = std::max(1, std::min(keyBits, 16));
    const int keys = 1 << keyBits;
    const size_t budget = static_cast<size_t>(std::max(1, tableMB)) * 1024u * 1024u;
    const size_t headBytes = static_cast<size_t>(tables) * static_cast<size_t>(keys) *
                             sizeof(int32_t);
    const size_t perCell = sizeof(HV) + 2 * sizeof(uint16_t) +
                           static_cast<size_t>(tables) * sizeof(int32_t) +
                           sizeof(uint32_t);
    if (budget <= headBytes + perCell) {
        throw std::invalid_argument("FuzzyMemory budget is too small for the LSH index");
    }
    size_t capacity = (budget - headBytes) / perCell;
    if (capacity < 1) capacity = 1;
    if (capacity > static_cast<size_t>(0x7fffffff)) capacity = 0x7fffffff;
    setGeometry(capacity, tables, keyBits, seed);
}

void FuzzyMemory::setGeometry(size_t capacity, int tables, int keyBits, uint64_t seed) {
    tables = std::max(1, std::min(tables, 64));
    keyBits = std::max(1, std::min(keyBits, 16));
    if (capacity < 1 || capacity > static_cast<size_t>(0x7fffffff)) {
        throw std::invalid_argument("FuzzyMemory capacity is out of range");
    }
    const int keys = 1 << keyBits;

    tables_ = tables;
    keyBits_ = keyBits;
    keyCount_ = keys;
    capacity_ = capacity;
    size_ = 0;
    keyVecs_.assign(capacity_, HV{});
    meta_.assign(capacity_, 0);
    head_.assign(static_cast<size_t>(tables_) * static_cast<size_t>(keyCount_), -1);
    next_.assign(static_cast<size_t>(tables_) * capacity_, -1);
    bitPos_.assign(static_cast<size_t>(tables_) * static_cast<size_t>(keyBits_), 0);
    keyGroups_.assign(static_cast<size_t>(tables_) * 16, hv::BitGroup{0, 0, 0, 0});
    groupCounts_.assign(static_cast<size_t>(tables_), 0);
    usePext_ = hv::usingBmi2();
    const size_t blocks = (capacity_ + 63) / 64;
    seenBits_.assign(blocks, 0);
    bucketStart_.clear();
    bucketCells_.clear();
    csrDirty_ = true;
    lastCandidates_ = 0;
    scratch_.clear();
    scratch_.reserve(1024);
    updateHits_.clear();
    candidateIds_.reset(new int32_t[capacity_ + 1]);
    candidateDist_.reset(new uint16_t[capacity_ + 1]);

    uint64_t state = hv::mix64(seed ^ 0x51ED270B9E3779B9ULL);
    std::vector<uint8_t> used(static_cast<size_t>(kBits), 0);
    for (int t = 0; t < tables_; ++t) {
        std::fill(used.begin(), used.end(), static_cast<uint8_t>(0));
        for (int j = 0; j < keyBits_; ++j) {
            int pos = 0;
            do {
                state = hv::mix64(state + 0x9e3779b97f4a7c15ULL);
                pos = static_cast<int>(state & (kBits - 1));
            } while (used[static_cast<size_t>(pos)]);
            used[static_cast<size_t>(pos)] = 1;
            bitPos_[static_cast<size_t>(t) * keyBits_ + j] = static_cast<uint16_t>(pos);
        }
        // Sorted bit positions let the PEXT path concatenate per-word groups
        // into the same key bits as the scalar fallback.
        uint16_t* positions = bitPos_.data() + static_cast<size_t>(t) * keyBits_;
        std::sort(positions, positions + keyBits_);
        int group = 0;
        uint16_t offset = 0;
        int j = 0;
        while (j < keyBits_) {
            const int word = positions[j] >> 6;
            const uint16_t groupOffset = offset;
            uint64_t mask = 0;
            while (j < keyBits_ && (positions[j] >> 6) == word) {
                mask |= 1ULL << (positions[j] & 63);
                ++j;
                ++offset;
            }
            keyGroups_[static_cast<size_t>(t) * 16 + static_cast<size_t>(group)] =
                hv::BitGroup{mask, static_cast<uint16_t>(word), groupOffset, 0};
            ++group;
        }
        groupCounts_[static_cast<size_t>(t)] = static_cast<uint8_t>(group);
    }
}

int FuzzyMemory::extractKey(const HV& v, int table) const noexcept {
    uint32_t key = 0;
    const uint16_t* pos = bitPos_.data() + static_cast<size_t>(table) * keyBits_;
    for (int j = 0; j < keyBits_; ++j) {
        const int b = pos[j];
        key |= ((v.w[b >> 6] >> (b & 63)) & 1u) << j;
    }
    return static_cast<int>(key);
}

bool FuzzyMemory::markSeen(size_t c) noexcept {
    const size_t block = c >> 6;
    const uint64_t bit = 1ULL << (c & 63);
    const uint64_t old = seenBits_[block];
    seenBits_[block] = old | bit;
    return (old & bit) == 0;
}

void FuzzyMemory::insertCell(const HV& key, uint16_t target) {
    const int cell = static_cast<int>(size_);
    keyVecs_[static_cast<size_t>(cell)] = key;
    meta_[static_cast<size_t>(cell)] = static_cast<uint32_t>(target) | 0x10000u;
    for (int t = 0; t < tables_; ++t) {
        const int k = extractKey(key, t);
        const size_t headIndex = static_cast<size_t>(t) * keyCount_ + k;
        next_[static_cast<size_t>(t) * capacity_ + cell] = head_[headIndex];
        head_[headIndex] = cell;
    }
    ++size_;
    csrDirty_ = true;
}

void FuzzyMemory::rebuildIndex() {
    std::fill(head_.begin(), head_.end(), -1);
    std::fill(next_.begin(), next_.end(), -1);
    std::fill(seenBits_.begin(), seenBits_.end(), 0);
    lastCandidates_ = 0;
    for (size_t c = 0; c < size_; ++c) {
        for (int t = 0; t < tables_; ++t) {
            const int k = extractKey(keyVecs_[c], t);
            const size_t headIndex = static_cast<size_t>(t) * keyCount_ + k;
            next_[static_cast<size_t>(t) * capacity_ + c] = head_[headIndex];
            head_[headIndex] = static_cast<int>(c);
        }
    }
    rebuildCsr();
}

void FuzzyMemory::rebuildCsr() {
    const size_t bucketCount = static_cast<size_t>(tables_) * static_cast<size_t>(keyCount_);
    bucketStart_.assign(bucketCount + 1, 0);
    for (size_t c = 0; c < size_; ++c) {
        for (int t = 0; t < tables_; ++t) {
            const int k = extractKey(keyVecs_[c], t);
            ++bucketStart_[static_cast<size_t>(t) * keyCount_ + k + 1];
        }
    }
    for (size_t i = 1; i <= bucketCount; ++i) bucketStart_[i] += bucketStart_[i - 1];
    bucketCells_.resize(static_cast<size_t>(tables_) * size_);
    if (sketchTop_ > 0) bucketSketch_.resize(bucketCells_.size());
    else bucketSketch_.clear();
    std::vector<uint32_t> pos(bucketStart_.begin(), bucketStart_.end() - 1);
    for (size_t c = 0; c < size_; ++c) {
        const uint64_t sk = sketchTop_ > 0 ? sketch64(keyVecs_[c]) : 0;
        for (int t = 0; t < tables_; ++t) {
            const int k = extractKey(keyVecs_[c], t);
            const size_t b = static_cast<size_t>(t) * keyCount_ + k;
            const uint32_t at = pos[b]++;
            bucketCells_[at] = static_cast<uint32_t>(c);
            if (sketchTop_ > 0) bucketSketch_[at] = sk;
        }
    }
    csrDirty_ = false;
}

void FuzzyMemory::setSketchTop(int perTable) noexcept {
    const int clamped = std::max(0, std::min(perTable, 64));
    if (clamped == sketchTop_) return;
    sketchTop_ = clamped;
    csrDirty_ = true;
}

bool FuzzyMemory::findExactCell(const HV& ctx, uint16_t target, int& cell) {
    if (size_ == 0) return false;
    std::memset(seenBits_.data(), 0, seenBits_.size() * sizeof(uint64_t));
    for (int t = 0; t < tables_; ++t) {
        const int key = extractKey(ctx, t);
        int id = head_[static_cast<size_t>(t) * keyCount_ + key];
        while (id >= 0) {
            const size_t c = static_cast<size_t>(id);
            if (markSeen(c) && targetOf(c) == target &&
                std::memcmp(&keyVecs_[c], &ctx, sizeof(HV)) == 0) {
                cell = id;
                return true;
            }
            id = next_[static_cast<size_t>(t) * capacity_ + c];
        }
    }
    return false;
}

bool FuzzyMemory::update(const HV& ctx, uint16_t target, int neighbors, int radiusBits,
                         FuzzyUpdateStats* stats) {
    FuzzyUpdateStats local;
    if (!stats) stats = &local;
    *stats = FuzzyUpdateStats{};
    radiusBits = std::max(0, std::min(radiusBits, kBits));
    const int limit = std::max(1, neighbors);

    if (limit <= 1) {
        int exactCell = -1;
        stats->exactHit = findExactCell(ctx, target, exactCell);
        if (stats->exactHit) {
            incrementCount(static_cast<size_t>(exactCell));
            stats->reinforced = 1;
            return true;
        }
        if (size_ >= capacity_) return false;
        insertCell(ctx, target);
        stats->inserted = true;
        stats->reinforced = 1;
        return true;
    }

    const int wanted = std::max(64, limit * 4);
    queryImpl(ctx, wanted, updateHits_, false, true);

    int exactCell = -1;
    for (const FuzzyHit& h : updateHits_) {
        if (h.dist == 0 && h.target == target) {
            exactCell = h.cell;
            break;
        }
    }
    stats->exactHit = exactCell >= 0;
    if (exactCell >= 0) {
        incrementCount(static_cast<size_t>(exactCell));
        stats->reinforced = 1;
        for (const FuzzyHit& h : updateHits_) {
            if (stats->reinforced >= limit) break;
            if (h.cell == exactCell) continue;
            if (h.target == target && h.dist <= radiusBits) {
                incrementCount(static_cast<size_t>(h.cell));
                ++stats->reinforced;
            }
        }
        return true;
    }

    int reinforced = 0;
    for (const FuzzyHit& h : updateHits_) {
        if (reinforced >= limit - 1) break;
        if (h.target == target && h.dist <= radiusBits) {
            incrementCount(static_cast<size_t>(h.cell));
            ++reinforced;
        }
    }
    if (size_ >= capacity_) {
        stats->reinforced = reinforced;
        return false;
    }
    insertCell(ctx, target);
    stats->inserted = true;
    stats->reinforced = reinforced + 1;
    return true;
}

void FuzzyMemory::queryImpl(const HV& ctx, int topM, std::vector<FuzzyHit>& out,
                            bool useCsr, bool sortHits) {
    out.clear();
    lastCandidates_ = 0;
    if (size_ == 0 || topM <= 0) return;
    std::memset(seenBits_.data(), 0, seenBits_.size() * sizeof(uint64_t));

    if (useCsr) {
        if (csrDirty_) rebuildCsr();
        int32_t* ids = candidateIds_.get();
        uint16_t* dists = candidateDist_.get();
        size_t count = 0;
        int32_t keys[64];
        if (usePext_) {
            hv::extractKeysBmi2(ctx.w, keyGroups_.data(), groupCounts_.data(), tables_,
                                16, keys);
        } else {
            for (int t = 0; t < tables_; ++t) keys[t] = extractKey(ctx, t);
        }
        if (sketchTop_ > 0) {
            struct SketchHit {
                uint16_t dist;
                int32_t id;
            };
            const uint64_t querySketch = sketch64(ctx);
            SketchHit best[64];
            for (int t = 0; t < tables_; ++t) {
                if (maxCandidates_ != 0 && count >= maxCandidates_) break;
                const int key = keys[t];
                const size_t base = static_cast<size_t>(t) * keyCount_ + key;
                const uint32_t begin = bucketStart_[base];
                const uint32_t end = bucketStart_[base + 1];
                const int perTable = std::min(sketchTop_, 64);
                int n = 0;
                uint16_t worstDist = 0xffffu;
                int worstPos = 0;
                auto recomputeWorst = [&]() {
                    worstPos = 0;
                    worstDist = best[0].dist;
                    for (int k = 1; k < n; ++k) {
                        if (best[k].dist > worstDist) {
                            worstDist = best[k].dist;
                            worstPos = k;
                        }
                    }
                };
                uint32_t step = 1;
                if (sketchScan_ > 0 && end > begin &&
                    end - begin > static_cast<uint32_t>(sketchScan_)) {
                    step = (end - begin) / static_cast<uint32_t>(sketchScan_);
                    if (step < 1) step = 1;
                }
                for (uint32_t i = begin; i < end; i += step) {
                    const uint16_t d = static_cast<uint16_t>(
                        popcount64(bucketSketch_[i] ^ querySketch));
                    const int32_t id = static_cast<int32_t>(bucketCells_[i]);
                    if (n < perTable) {
                        best[n].dist = d;
                        best[n].id = id;
                        ++n;
                        if (n == perTable) recomputeWorst();
                    } else if (d < worstDist) {
                        best[worstPos].dist = d;
                        best[worstPos].id = id;
                        recomputeWorst();
                    }
                }
                for (int k = 0; k < n; ++k) {
                    const int32_t id = best[k].id;
                    if (markSeen(static_cast<size_t>(id))) {
                        ids[count++] = id;
                    }
                }
            }
        } else {
            for (int t = 0; t < tables_; ++t) {
                if (maxCandidates_ != 0 && count >= maxCandidates_) break;
                const int key = keys[t];
                const size_t base = static_cast<size_t>(t) * keyCount_ + key;
                const uint32_t begin = bucketStart_[base];
                const uint32_t end = bucketStart_[base + 1];
                for (uint32_t i = begin; i < end; ++i) {
                    if (maxCandidates_ != 0 && count >= maxCandidates_) break;
                    const int id = static_cast<int>(bucketCells_[i]);
                    const size_t c = static_cast<size_t>(id);
                    const bool first = markSeen(c);
                    ids[count] = id;
                    count += first ? 1 : 0;
                    // A duplicate rewrites the same free slot, so no branch is
                    // needed on the common path.
#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
                    const char* p = reinterpret_cast<const char*>(&keyVecs_[c]);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
#endif
                }
            }
        }
        lastCandidates_ = count;
        if (count == 0) return;
#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
        for (size_t i = 0; i < count; ++i) {
            const char* p = reinterpret_cast<const char*>(
                &keyVecs_[static_cast<size_t>(ids[i])]);
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p + 64, _MM_HINT_T0);
        }
#endif
        hv::hammingBatch(ctx, keyVecs_.data(), ids, static_cast<int>(count), dists);
        int cutoff = kBits;
        if (count > static_cast<size_t>(topM)) {
            if (capacity_ <= 65535) {
                uint16_t hist[kBits + 1] = {};
                int minDist = kBits;
                for (size_t i = 0; i < count; ++i) {
                    const uint16_t d = dists[i];
                    ++hist[d];
                    if (d < minDist) minDist = d;
                }
                size_t acc = 0;
                cutoff = minDist;
                const size_t keep = static_cast<size_t>(topM);
                for (; cutoff <= kBits; ++cutoff) {
                    acc += hist[cutoff];
                    if (acc >= keep) break;
                }
            } else {
                scratch_.clear();
                for (size_t i = 0; i < count; ++i) {
                    const size_t c = static_cast<size_t>(ids[i]);
                    scratch_.push_back(FuzzyHit{ids[i], targetOf(c), countOf(c), dists[i]});
                }
                selectBestHits(scratch_.data(), scratch_.size(),
                               static_cast<size_t>(topM));
                scratch_.resize(static_cast<size_t>(topM));
                out.assign(scratch_.begin(), scratch_.end());
                return;
            }
        }
        out.reserve(static_cast<size_t>(topM) + 16);
        for (size_t i = 0; i < count; ++i) {
            if (dists[i] <= cutoff) {
                const size_t c = static_cast<size_t>(ids[i]);
                out.push_back(FuzzyHit{ids[i], targetOf(c), countOf(c), dists[i]});
            }
        }
        return;
    }

    // Linked-list path: used by sparse updates that want distance order.
    scratch_.clear();
    for (int t = 0; t < tables_; ++t) {
        const int key = extractKey(ctx, t);
        int id = head_[static_cast<size_t>(t) * keyCount_ + key];
        while (id >= 0) {
            const size_t c = static_cast<size_t>(id);
            if (markSeen(c)) {
                scratch_.push_back(FuzzyHit{id, targetOf(c), countOf(c), kBits});
            }
            id = next_[static_cast<size_t>(t) * capacity_ + c];
        }
    }
    lastCandidates_ = scratch_.size();
    if (scratch_.empty()) return;
    for (FuzzyHit& h : scratch_) {
        h.dist = hv::hamming(ctx, keyVecs_[static_cast<size_t>(h.cell)]);
    }
    if (scratch_.size() > static_cast<size_t>(topM)) {
        selectBestHits(scratch_.data(), scratch_.size(), static_cast<size_t>(topM));
        scratch_.resize(static_cast<size_t>(topM));
    }
    if (sortHits) {
        std::sort(scratch_.begin(), scratch_.end(), [](const FuzzyHit& a, const FuzzyHit& b) {
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.cell < b.cell;
        });
    }
    out.assign(scratch_.begin(), scratch_.end());
}

void FuzzyMemory::query(const HV& ctx, int topM, std::vector<FuzzyHit>& out) {
    queryImpl(ctx, topM, out, true, false);
}

size_t FuzzyMemory::memoryBytes() const noexcept {
    return sizeof(*this) + keyVecs_.capacity() * sizeof(HV) +
           meta_.capacity() * sizeof(uint32_t) +
           head_.capacity() * sizeof(int32_t) + next_.capacity() * sizeof(int32_t) +
           bitPos_.capacity() * sizeof(uint16_t) +
           seenBits_.capacity() * sizeof(uint64_t) +
           bucketStart_.capacity() * sizeof(uint32_t) +
           bucketCells_.capacity() * sizeof(uint32_t) +
           bucketSketch_.capacity() * sizeof(uint64_t);
}

size_t FuzzyMemory::indexBytes() const noexcept {
    return head_.capacity() * sizeof(int32_t) + next_.capacity() * sizeof(int32_t) +
           bitPos_.capacity() * sizeof(uint16_t) +
           seenBits_.capacity() * sizeof(uint64_t) +
           bucketStart_.capacity() * sizeof(uint32_t) +
           bucketCells_.capacity() * sizeof(uint32_t) +
           bucketSketch_.capacity() * sizeof(uint64_t);
}

bool FuzzyMemory::writeTable(std::ostream& os) const {
    const uint64_t n = static_cast<uint64_t>(size_);
    os.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (!os) return false;
    os.write(reinterpret_cast<const char*>(keyVecs_.data()),
             static_cast<std::streamsize>(size_ * sizeof(HV)));
    std::vector<uint16_t> part(size_);
    for (size_t c = 0; c < size_; ++c) part[c] = targetOf(c);
    os.write(reinterpret_cast<const char*>(part.data()),
             static_cast<std::streamsize>(size_ * sizeof(uint16_t)));
    for (size_t c = 0; c < size_; ++c) part[c] = countOf(c);
    os.write(reinterpret_cast<const char*>(part.data()),
             static_cast<std::streamsize>(size_ * sizeof(uint16_t)));
    return static_cast<bool>(os);
}

bool FuzzyMemory::readTable(std::istream& is) {
    uint64_t n = 0;
    is.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!is || n > capacity_) return false;
    size_ = static_cast<size_t>(n);
    if (size_ > 0) {
        is.read(reinterpret_cast<char*>(keyVecs_.data()),
                static_cast<std::streamsize>(size_ * sizeof(HV)));
        std::vector<uint16_t> targets(size_);
        is.read(reinterpret_cast<char*>(targets.data()),
                static_cast<std::streamsize>(size_ * sizeof(uint16_t)));
        if (!is) return false;
        for (size_t c = 0; c < size_; ++c) {
            uint16_t count = 0;
            if (!is.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;
            meta_[c] = static_cast<uint32_t>(targets[c]) |
                       (static_cast<uint32_t>(count) << 16);
        }
    }
    rebuildIndex();
    return true;
}

}   // namespace bare
