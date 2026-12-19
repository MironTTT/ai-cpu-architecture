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
    targets_.assign(capacity_, 0);
    counts_.assign(capacity_, 0);
    head_.assign(static_cast<size_t>(tables_) * static_cast<size_t>(keyCount_), -1);
    next_.assign(static_cast<size_t>(tables_) * capacity_, -1);
    bitPos_.assign(static_cast<size_t>(tables_) * static_cast<size_t>(keyBits_), 0);
    stamp_.assign(capacity_, 0);
    stampCounter_ = 0;
    lastCandidates_ = 0;
    scratch_.clear();
    updateHits_.clear();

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

void FuzzyMemory::insertCell(const HV& key, uint16_t target) {
    const int cell = static_cast<int>(size_);
    keyVecs_[static_cast<size_t>(cell)] = key;
    targets_[static_cast<size_t>(cell)] = target;
    counts_[static_cast<size_t>(cell)] = 1;
    for (int t = 0; t < tables_; ++t) {
        const int k = extractKey(key, t);
        const size_t headIndex = static_cast<size_t>(t) * keyCount_ + k;
        next_[static_cast<size_t>(t) * capacity_ + cell] = head_[headIndex];
        head_[headIndex] = cell;
    }
    ++size_;
}

void FuzzyMemory::rebuildIndex() {
    std::fill(head_.begin(), head_.end(), -1);
    std::fill(next_.begin(), next_.end(), -1);
    std::fill(stamp_.begin(), stamp_.end(), 0);
    stampCounter_ = 0;
    lastCandidates_ = 0;
    for (size_t c = 0; c < size_; ++c) {
        for (int t = 0; t < tables_; ++t) {
            const int k = extractKey(keyVecs_[c], t);
            const size_t headIndex = static_cast<size_t>(t) * keyCount_ + k;
            next_[static_cast<size_t>(t) * capacity_ + c] = head_[headIndex];
            head_[headIndex] = static_cast<int>(c);
        }
    }
}

bool FuzzyMemory::update(const HV& ctx, uint16_t target, int neighbors, int radiusBits,
                         FuzzyUpdateStats* stats) {
    FuzzyUpdateStats local;
    if (!stats) stats = &local;
    *stats = FuzzyUpdateStats{};
    radiusBits = std::max(0, std::min(radiusBits, kBits));
    const int wanted = std::max(64, neighbors * 4);
    query(ctx, wanted, updateHits_);

    int exactCell = -1;
    for (const FuzzyHit& h : updateHits_) {
        if (h.dist == 0 && h.target == target) {
            exactCell = h.cell;
            break;
        }
    }
    stats->exactHit = exactCell >= 0;
    const int limit = std::max(1, neighbors);
    if (exactCell >= 0) {
        uint16_t& count = counts_[static_cast<size_t>(exactCell)];
        if (count != 0xffffu) ++count;
        stats->reinforced = 1;
        if (limit > 1) {
            for (const FuzzyHit& h : updateHits_) {
                if (stats->reinforced >= limit) break;
                if (h.cell == exactCell) continue;
                if (h.target == target && h.dist <= radiusBits) {
                    uint16_t& other = counts_[static_cast<size_t>(h.cell)];
                    if (other != 0xffffu) ++other;
                    ++stats->reinforced;
                }
            }
        }
        return true;
    }

    int reinforced = 0;
    if (limit > 1) {
        for (const FuzzyHit& h : updateHits_) {
            if (reinforced >= limit - 1) break;
            if (h.target == target && h.dist <= radiusBits) {
                uint16_t& other = counts_[static_cast<size_t>(h.cell)];
                if (other != 0xffffu) ++other;
                ++reinforced;
            }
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

void FuzzyMemory::query(const HV& ctx, int topM, std::vector<FuzzyHit>& out) {
    out.clear();
    lastCandidates_ = 0;
    if (size_ == 0 || topM <= 0) return;
    if (++stampCounter_ == 0) {
        std::fill(stamp_.begin(), stamp_.end(), 0);
        stampCounter_ = 1;
    }
    scratch_.clear();
    for (int t = 0; t < tables_; ++t) {
        const int key = extractKey(ctx, t);
        int id = head_[static_cast<size_t>(t) * keyCount_ + key];
        while (id >= 0) {
            const size_t c = static_cast<size_t>(id);
            if (stamp_[c] != stampCounter_) {
                stamp_[c] = stampCounter_;
                FuzzyHit h;
                h.cell = id;
                scratch_.push_back(h);
            }
            id = next_[static_cast<size_t>(t) * capacity_ + c];
        }
    }
    lastCandidates_ = scratch_.size();
    if (scratch_.empty()) return;
    for (const FuzzyHit& h : scratch_) {
        const void* p = &keyVecs_[static_cast<size_t>(h.cell)];
#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#else
        (void)p;
#endif
    }
    for (FuzzyHit& h : scratch_) {
        const size_t c = static_cast<size_t>(h.cell);
        h.target = targets_[c];
        h.count = counts_[c];
        h.dist = hv::hamming(ctx, keyVecs_[c]);
    }
    const size_t m = std::min(static_cast<size_t>(topM), scratch_.size());
    const auto cmp = [](const FuzzyHit& a, const FuzzyHit& b) {
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.cell < b.cell;
    };
    if (m < scratch_.size()) {
        std::nth_element(scratch_.begin(), scratch_.begin() + static_cast<ptrdiff_t>(m - 1),
                         scratch_.end(), cmp);
        scratch_.resize(m);
    }
    std::sort(scratch_.begin(), scratch_.end(), cmp);
    out.assign(scratch_.begin(), scratch_.end());
}

size_t FuzzyMemory::memoryBytes() const noexcept {
    return sizeof(*this) + keyVecs_.capacity() * sizeof(HV) +
           targets_.capacity() * sizeof(uint16_t) + counts_.capacity() * sizeof(uint16_t) +
           head_.capacity() * sizeof(int32_t) + next_.capacity() * sizeof(int32_t) +
           bitPos_.capacity() * sizeof(uint16_t) + stamp_.capacity() * sizeof(uint32_t);
}

size_t FuzzyMemory::indexBytes() const noexcept {
    return head_.capacity() * sizeof(int32_t) + next_.capacity() * sizeof(int32_t) +
           bitPos_.capacity() * sizeof(uint16_t) + stamp_.capacity() * sizeof(uint32_t);
}

bool FuzzyMemory::writeTable(std::ostream& os) const {
    const uint64_t n = static_cast<uint64_t>(size_);
    os.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (!os) return false;
    os.write(reinterpret_cast<const char*>(keyVecs_.data()),
             static_cast<std::streamsize>(size_ * sizeof(HV)));
    os.write(reinterpret_cast<const char*>(targets_.data()),
             static_cast<std::streamsize>(size_ * sizeof(uint16_t)));
    os.write(reinterpret_cast<const char*>(counts_.data()),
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
        is.read(reinterpret_cast<char*>(targets_.data()),
                static_cast<std::streamsize>(size_ * sizeof(uint16_t)));
        is.read(reinterpret_cast<char*>(counts_.data()),
                static_cast<std::streamsize>(size_ * sizeof(uint16_t)));
        if (!is) return false;
    }
    rebuildIndex();
    return true;
}

}   // namespace bare
