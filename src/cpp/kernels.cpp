#include "kernels.h"

#include <algorithm>
#include <cmath>

#if defined(_MSC_VER)
#  include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#  include <cpuid.h>
#endif

namespace kernels {
namespace {

bool gForceScalar = false;

float dotF32Scalar(const float* a, const float* b, size_t n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

float dotI8F32Scalar(const int8_t* q, const float* x, size_t n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += static_cast<float>(q[i]) * x[i];
        s1 += static_cast<float>(q[i + 1]) * x[i + 1];
        s2 += static_cast<float>(q[i + 2]) * x[i + 2];
        s3 += static_cast<float>(q[i + 3]) * x[i + 3];
    }
    for (; i < n; ++i) s0 += static_cast<float>(q[i]) * x[i];
    return (s0 + s1) + (s2 + s3);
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

void forceScalar(bool on) noexcept { gForceScalar = on; }

bool usingAvx2() noexcept {
    // CPUID is expensive; the hardware capability does not change mid-process.
    static const bool available = avx2Compiled() && cpuSupportsAvx2();
    return !gForceScalar && available;
}

const char* backendName() noexcept { return usingAvx2() ? "avx2" : "scalar"; }

void quantizeRow(const float* src, int8_t* dst, size_t n, float& scale) {
    float maxAbs = 0.0f;
    for (size_t i = 0; i < n; ++i) maxAbs = std::max(maxAbs, std::fabs(src[i]));
    scale = (maxAbs > 0.0f) ? maxAbs / 127.0f : 1.0f;
    const float inv = 1.0f / scale;
    for (size_t i = 0; i < n; ++i) {
        int v = static_cast<int>(std::lrintf(src[i] * inv));
        v = std::max(-127, std::min(127, v));
        dst[i] = static_cast<int8_t>(v);
    }
}

void matvecI8F32(const int8_t* q, const float* rowScale, size_t rows, size_t cols,
                 const float* x, float* y) {
    if (usingAvx2()) {
        matvecI8F32Avx2(q, rowScale, rows, cols, x, y);
        return;
    }
    for (size_t r = 0; r < rows; ++r) {
        y[r] = dotI8F32Scalar(q + r * cols, x, cols) * rowScale[r];
    }
}

void matvecF32(const float* q, size_t rows, size_t cols, const float* x, float* y) {
    if (usingAvx2()) {
        matvecF32Avx2(q, rows, cols, x, y);
        return;
    }
    for (size_t r = 0; r < rows; ++r) {
        y[r] = dotF32Scalar(q + r * cols, x, cols);
    }
}

void scoreWordsI8(const int8_t* q, const float* rowScale, const float* norm,
                  size_t rows, size_t cols, const float* z, float invNorm,
                  float* scores) {
    if (usingAvx2()) {
        scoreWordsI8Avx2(q, rowScale, norm, rows, cols, z, invNorm, scores);
        return;
    }
    for (size_t r = 0; r < rows; ++r) {
        const float dot = dotI8F32Scalar(q + r * cols, z, cols);
        scores[r] = dot * rowScale[r] * invNorm / norm[r];
    }
}

}   // namespace kernels
