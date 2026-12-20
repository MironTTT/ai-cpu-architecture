#include "hv.h"

#include <cstring>

#if defined(_MSC_VER)
#  include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#  include <cpuid.h>
#endif

namespace bare {
namespace hv {
namespace {

bool gForceScalar = false;

int popcount64(uint64_t x) noexcept {
    // SWAR fallback stays valid when POPCNT is not part of the baseline build.
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
}

}   // namespace

bool cpuSupportsAvx2() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    if ((_xgetbv(0) & 0x6u) != 0x6u) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#elif (defined(__GNUC__) || defined(__clang__)) && \
      (defined(__x86_64__) || defined(__i386__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __get_cpuid(1, &eax, &ebx, &ecx, &edx);
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) return false;
    unsigned xeax = 0, xedx = 0;
    __asm__ volatile("xgetbv" : "=a"(xeax), "=d"(xedx) : "c"(0));
    if ((((static_cast<uint64_t>(xedx) << 32) | xeax) & 0x6u) != 0x6u) return false;
    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    return (ebx & (1u << 5)) != 0;
#else
    return false;
#endif
}

bool avx2Compiled() noexcept { return avx2Linked(); }

bool cpuSupportsAvx512() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    if ((_xgetbv(0) & 0xe6u) != 0xe6u) return false;
    __cpuidex(info, 7, 0);
    const bool f = (info[1] & (1 << 16)) != 0;
    const bool vl = (info[1] & (1u << 31)) != 0;
    const bool vpopcnt = (info[2] & (1 << 14)) != 0;
    return f && vl && vpopcnt;
#elif (defined(__GNUC__) || defined(__clang__)) && \
      (defined(__x86_64__) || defined(__i386__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __get_cpuid(1, &eax, &ebx, &ecx, &edx);
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) return false;
    unsigned xeax = 0, xedx = 0;
    __asm__ volatile("xgetbv" : "=a"(xeax), "=d"(xedx) : "c"(0));
    const uint64_t xcr0 = (static_cast<uint64_t>(xedx) << 32) | xeax;
    if ((xcr0 & 0xe6u) != 0xe6u) return false;
    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    const bool f = (ebx & (1u << 16)) != 0;
    const bool vl = (ebx & (1u << 31)) != 0;
    const bool vpopcnt = (ecx & (1u << 14)) != 0;
    return f && vl && vpopcnt;
#else
    return false;
#endif
}

bool avx512Compiled() noexcept { return avx512Linked(); }

bool cpuSupportsBmi2() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 8)) != 0;
#elif (defined(__GNUC__) || defined(__clang__)) && \
      (defined(__x86_64__) || defined(__i386__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    return (ebx & (1u << 8)) != 0;
#else
    return false;
#endif
}

void forceScalar(bool on) noexcept { gForceScalar = on; }

bool usingAvx2() noexcept {
    static const bool available = avx2Compiled() && cpuSupportsAvx2();
    return !gForceScalar && available;
}

bool usingAvx512() noexcept {
    static const bool available = avx512Compiled() && cpuSupportsAvx512();
    return !gForceScalar && available;
}

bool usingBmi2() noexcept {
    static const bool available = cpuSupportsBmi2();
    return !gForceScalar && available;
}

const char* backendName() noexcept {
    if (usingAvx512()) return "avx512";
    return usingAvx2() ? "avx2" : "scalar";
}

void xorScalar(HV& dst, const HV& a, const HV& b) noexcept {
    for (int i = 0; i < kWords; ++i) dst.w[i] = a.w[i] ^ b.w[i];
}

void andScalar(HV& dst, const HV& a, const HV& b) noexcept {
    for (int i = 0; i < kWords; ++i) dst.w[i] = a.w[i] & b.w[i];
}

void orScalar(HV& dst, const HV& a, const HV& b) noexcept {
    for (int i = 0; i < kWords; ++i) dst.w[i] = a.w[i] | b.w[i];
}

int hammingScalar(const HV& a, const HV& b) noexcept {
    int d = 0;
    for (int i = 0; i < kWords; ++i) d += popcount64(a.w[i] ^ b.w[i]);
    return d;
}

void rotateLeftScalar(const HV& src, int r, HV& dst) noexcept {
    r &= kBits - 1;
    if (r == 0) {
        dst = src;
        return;
    }
    const int ws = r >> 6;
    const int bs = r & 63;
    if (bs == 0) {
        for (int i = 0; i < kWords; ++i) dst.w[i] = src.w[(i - ws) & (kWords - 1)];
        return;
    }
    const int rs = 64 - bs;
    for (int i = 0; i < kWords; ++i) {
        const int a = (i - ws) & (kWords - 1);
        const int b = (a - 1) & (kWords - 1);
        dst.w[i] = (src.w[a] << bs) | (src.w[b] >> rs);
    }
}

void xorInto(HV& dst, const HV& a, const HV& b) noexcept {
    if (usingAvx2()) xorAvx2(dst, a, b);
    else xorScalar(dst, a, b);
}

void andInto(HV& dst, const HV& a, const HV& b) noexcept {
    if (usingAvx2()) andAvx2(dst, a, b);
    else andScalar(dst, a, b);
}

void orInto(HV& dst, const HV& a, const HV& b) noexcept {
    if (usingAvx2()) orAvx2(dst, a, b);
    else orScalar(dst, a, b);
}

void copy(HV& dst, const HV& src) noexcept {
    if (&dst == &src) return;
    std::memcpy(&dst, &src, sizeof(HV));
}

void zero(HV& dst) noexcept { std::memset(&dst, 0, sizeof(HV)); }

int hamming(const HV& a, const HV& b) noexcept {
    if (usingAvx512()) return hammingAvx512(a, b);
    return usingAvx2() ? hammingAvx2(a, b) : hammingScalar(a, b);
}

void hammingBatchScalar(const HV& ctx, const HV* base, const int32_t* cells, int n,
                        uint16_t* out) noexcept {
    for (int i = 0; i < n; ++i) {
        out[i] = static_cast<uint16_t>(hammingScalar(ctx, base[cells[i]]));
    }
}

void hammingBatch(const HV& ctx, const HV* base, const int32_t* cells, int n,
                  uint16_t* out) noexcept {
    if (usingAvx512()) hammingBatchAvx512(ctx, base, cells, n, out);
    else if (usingAvx2()) hammingBatchAvx2(ctx, base, cells, n, out);
    else hammingBatchScalar(ctx, base, cells, n, out);
}

void rotateLeft(const HV& src, int r, HV& dst) noexcept {
    if (usingAvx2()) rotateLeftAvx2(src, r, dst);
    else rotateLeftScalar(src, r, dst);
}

uint64_t hash(const HV& v) noexcept {
    uint64_t h = 0x243f6a8885a308d3ULL;
    for (int i = 0; i < kWords; ++i) {
        const uint64_t z = mix64(v.w[i] ^ (0x9e3779b97f4a7c15ULL * (i + 1)));
        h ^= z;
        h = (h << 27) | (h >> 37);
        h = h * 5 + 0x52dce729ULL;
    }
    return mix64(h);
}

void makeConcept(HV& dst, uint64_t seed, uint32_t id) noexcept {
    uint64_t s = seed ^ (0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(id) + 1));
    for (int i = 0; i < kWords; ++i) {
        s += 0x9e3779b97f4a7c15ULL;
        dst.w[i] = mix64(s);
    }
}

void random(HV& dst, uint64_t& state) noexcept {
    for (int i = 0; i < kWords; ++i) {
        state += 0x9e3779b97f4a7c15ULL;
        dst.w[i] = mix64(state);
    }
}

}   // namespace hv
}   // namespace bare
