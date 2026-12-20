#include "hv.h"

#if defined(BARE_NO_AVX512)
namespace bare {
namespace hv {

bool avx512Linked() noexcept { return false; }

int hammingAvx512(const HV& a, const HV& b) noexcept {
    return hammingScalar(a, b);
}

void hammingBatchAvx512(const HV& ctx, const HV* base, const int32_t* cells, int n,
                        uint16_t* out) noexcept {
    hammingBatchScalar(ctx, base, cells, n, out);
}

}   // namespace hv
}   // namespace bare
#else
#include <immintrin.h>

namespace bare {
namespace hv {

bool avx512Linked() noexcept { return true; }

int hammingAvx512(const HV& a, const HV& b) noexcept {
    const __m512i x0 = _mm512_xor_si512(
        _mm512_loadu_si512(reinterpret_cast<const void*>(&a)),
        _mm512_loadu_si512(reinterpret_cast<const void*>(&b)));
    const __m512i x1 = _mm512_xor_si512(
        _mm512_loadu_si512(reinterpret_cast<const void*>(reinterpret_cast<const char*>(&a) + 64)),
        _mm512_loadu_si512(reinterpret_cast<const void*>(reinterpret_cast<const char*>(&b) + 64)));
    const __m512i c = _mm512_add_epi64(_mm512_popcnt_epi64(x0), _mm512_popcnt_epi64(x1));
    return static_cast<int>(_mm512_reduce_add_epi64(c));
}

void hammingBatchAvx512(const HV& ctx, const HV* base, const int32_t* cells, int n,
                        uint16_t* out) noexcept {
    const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(&ctx));
    const __m512i q1 = _mm512_loadu_si512(
        reinterpret_cast<const void*>(reinterpret_cast<const char*>(&ctx) + 64));
    int i = 0;
    for (; i + 1 < n; i += 2) {
        const char* p0 = reinterpret_cast<const char*>(&base[cells[i]]);
        const char* p1 = reinterpret_cast<const char*>(&base[cells[i + 1]]);
        const __m512i a0 = _mm512_xor_si512(q0, _mm512_loadu_si512(p0));
        const __m512i a1 = _mm512_xor_si512(q1, _mm512_loadu_si512(p0 + 64));
        const __m512i b0 = _mm512_xor_si512(q0, _mm512_loadu_si512(p1));
        const __m512i b1 = _mm512_xor_si512(q1, _mm512_loadu_si512(p1 + 64));
        const __m512i ca = _mm512_add_epi64(_mm512_popcnt_epi64(a0), _mm512_popcnt_epi64(a1));
        const __m512i cb = _mm512_add_epi64(_mm512_popcnt_epi64(b0), _mm512_popcnt_epi64(b1));
        out[i] = static_cast<uint16_t>(_mm512_reduce_add_epi64(ca));
        out[i + 1] = static_cast<uint16_t>(_mm512_reduce_add_epi64(cb));
    }
    for (; i < n; ++i) {
        const char* p = reinterpret_cast<const char*>(&base[cells[i]]);
        const __m512i a0 = _mm512_xor_si512(q0, _mm512_loadu_si512(p));
        const __m512i a1 = _mm512_xor_si512(q1, _mm512_loadu_si512(p + 64));
        const __m512i c = _mm512_add_epi64(_mm512_popcnt_epi64(a0), _mm512_popcnt_epi64(a1));
        out[i] = static_cast<uint16_t>(_mm512_reduce_add_epi64(c));
    }
}

}   // namespace hv
}   // namespace bare
#endif
