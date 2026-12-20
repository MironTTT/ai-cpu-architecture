#include "hv.h"

#include <immintrin.h>

namespace bare {
namespace hv {

namespace {

constexpr int kChunks = kBytes / 32;

inline __m256i load256(const void* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

inline void store256(void* p, __m256i v) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

}   // namespace

bool avx2Linked() noexcept { return true; }

void extractKeysBmi2(const uint64_t* words, const BitGroup* groups,
                     const uint8_t* groupCounts, int tables, int stride,
                     int32_t* out) noexcept {
    for (int t = 0; t < tables; ++t) {
        const BitGroup* g = groups + static_cast<size_t>(t) * stride;
        const int count = groupCounts[t];
        uint64_t key = 0;
        for (int j = 0; j < count; ++j) {
            key |= _pext_u64(words[g[j].word], g[j].mask) << g[j].offset;
        }
        out[t] = static_cast<int32_t>(key);
    }
}

void xorAvx2(HV& dst, const HV& a, const HV& b) noexcept {
    for (int i = 0; i < kChunks; ++i) {
        const __m256i va = load256(reinterpret_cast<const char*>(&a) + i * 32);
        const __m256i vb = load256(reinterpret_cast<const char*>(&b) + i * 32);
        store256(reinterpret_cast<char*>(&dst) + i * 32, _mm256_xor_si256(va, vb));
    }
}

void andAvx2(HV& dst, const HV& a, const HV& b) noexcept {
    for (int i = 0; i < kChunks; ++i) {
        const __m256i va = load256(reinterpret_cast<const char*>(&a) + i * 32);
        const __m256i vb = load256(reinterpret_cast<const char*>(&b) + i * 32);
        store256(reinterpret_cast<char*>(&dst) + i * 32, _mm256_and_si256(va, vb));
    }
}

void orAvx2(HV& dst, const HV& a, const HV& b) noexcept {
    for (int i = 0; i < kChunks; ++i) {
        const __m256i va = load256(reinterpret_cast<const char*>(&a) + i * 32);
        const __m256i vb = load256(reinterpret_cast<const char*>(&b) + i * 32);
        store256(reinterpret_cast<char*>(&dst) + i * 32, _mm256_or_si256(va, vb));
    }
}

int hammingAvx2(const HV& a, const HV& b) noexcept {
    alignas(32) static const unsigned char nibble[32] = {
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    };
    const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(nibble));
    const __m256i mask = _mm256_set1_epi8(0x0f);
    __m256i total = _mm256_setzero_si256();
    for (int i = 0; i < kChunks; ++i) {
        const __m256i x = _mm256_xor_si256(
            load256(reinterpret_cast<const char*>(&a) + i * 32),
            load256(reinterpret_cast<const char*>(&b) + i * 32));
        const __m256i lo = _mm256_and_si256(x, mask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask);
        const __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo),
                                            _mm256_shuffle_epi8(lut, hi));
        total = _mm256_add_epi8(total, cnt);
    }
    const __m256i sums = _mm256_sad_epu8(total, _mm256_setzero_si256());
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sums);
    return static_cast<int>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
}

void hammingBatchAvx2(const HV& ctx, const HV* base, const int32_t* cells, int n,
                      uint16_t* out) noexcept {
    alignas(32) static const unsigned char nibble[32] = {
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    };
    const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(nibble));
    const __m256i mask = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();
    __m256i q0 = load256(reinterpret_cast<const char*>(&ctx) + 0);
    __m256i q1 = load256(reinterpret_cast<const char*>(&ctx) + 32);
    __m256i q2 = load256(reinterpret_cast<const char*>(&ctx) + 64);
    __m256i q3 = load256(reinterpret_cast<const char*>(&ctx) + 96);
    alignas(32) uint64_t lanes[4];
    for (int i = 0; i < n; ++i) {
        const char* p = reinterpret_cast<const char*>(&base[cells[i]]);
        __m256i x0 = _mm256_xor_si256(q0, load256(p + 0));
        __m256i x1 = _mm256_xor_si256(q1, load256(p + 32));
        __m256i x2 = _mm256_xor_si256(q2, load256(p + 64));
        __m256i x3 = _mm256_xor_si256(q3, load256(p + 96));
        x0 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x0, mask)),
                             _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask)));
        x1 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x1, mask)),
                             _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask)));
        x2 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x2, mask)),
                             _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x2, 4), mask)));
        x3 = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x3, mask)),
                             _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x3, 4), mask)));
        const __m256i total = _mm256_add_epi8(_mm256_add_epi8(x0, x1), _mm256_add_epi8(x2, x3));
        const __m256i sums = _mm256_sad_epu8(total, zero);
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sums);
        out[i] = static_cast<uint16_t>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    }
}

void rotateLeftAvx2(const HV& src, int r, HV& dst) noexcept {
    r &= kBits - 1;
    if (r == 0) {
        dst = src;
        return;
    }
    // Rotate whole bytes with unaligned loads from a duplicated ring, then
    // funnel the remaining 0..7 bits with 64-bit lane shifts. This avoids the
    // scalar word permutation copy used by the fallback.
    const int byteShift = r >> 3;
    const int bitShift = r & 7;
    alignas(32) unsigned char ring[384];
    for (int c = 0; c < kChunks; ++c) {
        const __m256i v = load256(reinterpret_cast<const char*>(&src) + c * 32);
        store256(ring + c * 32, v);
        store256(ring + 128 + c * 32, v);
        store256(ring + 256 + c * 32, v);
    }
    const int yBase = 256 - byteShift;
    const int zBase = 248 - byteShift;
    if (bitShift == 0) {
        for (int c = 0; c < kChunks; ++c) {
            const __m256i y = load256(ring + yBase + c * 32);
            store256(reinterpret_cast<char*>(&dst) + c * 32, y);
        }
        return;
    }
    const __m256i shift = _mm256_set1_epi64x(bitShift);
    const __m256i rshift = _mm256_set1_epi64x(64 - bitShift);
    for (int c = 0; c < kChunks; ++c) {
        const __m256i y = load256(ring + yBase + c * 32);
        const __m256i z = load256(ring + zBase + c * 32);
        const __m256i v = _mm256_or_si256(_mm256_sllv_epi64(y, shift),
                                          _mm256_srlv_epi64(z, rshift));
        store256(reinterpret_cast<char*>(&dst) + c * 32, v);
    }
}

}   // namespace hv
}   // namespace bare
