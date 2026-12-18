#pragma once
// Weight-only int8 inference kernels and runtime backend selection.
//
// The AVX2 implementation lives in kernels_avx2.cpp and is compiled with
// /arch:AVX2 (MSVC) or -mavx2 -mfma (g++). This file and kernels.cpp stay on
// the baseline instruction set, so the same binary runs on CPUs without AVX2
// and falls back to the scalar kernels there. Callers can force the scalar path
// with forceScalar(true) for parity checks and benchmarks.

#include <cstddef>
#include <cstdint>

namespace kernels {

// True when the CPU reports AVX2, OSXSAVE, and the required XCR0 bits.
bool cpuSupportsAvx2() noexcept;

// True when kernels_avx2.cpp was compiled with AVX2 enabled.
bool avx2Compiled() noexcept;

// Force the scalar backend. Selection is read on every call, so a command can
// switch before generation starts.
void forceScalar(bool on) noexcept;

// Effective backend: AVX2 only when compiled in, supported by the CPU, and not
// forced off.
bool usingAvx2() noexcept;

// "avx2" or "scalar".
const char* backendName() noexcept;

// Symmetric per-row quantization: q[i] = clamp(round(src[i] / scale), -127, 127),
// scale = max(abs(src)) / 127.
void quantizeRow(const float* src, int8_t* dst, size_t n, float& scale);

// y[r] = scale[r] * sum(q[r][c] * x[c]), q is row-major [rows][cols].
void matvecI8F32(const int8_t* q, const float* rowScale, size_t rows, size_t cols,
                 const float* x, float* y);

// y[r] = sum(q[r][c] * x[c]), q is row-major [rows][cols].
void matvecF32(const float* q, size_t rows, size_t cols, const float* x, float* y);

// scores[r] = dot(q[r], z) * rowScale[r] * invNorm / norm[r]. The codebook search
// dispatches once per token instead of once per word.
void scoreWordsI8(const int8_t* q, const float* rowScale, const float* norm,
                  size_t rows, size_t cols, const float* z, float invNorm,
                  float* scores);

// AVX2 entry points, defined in kernels_avx2.cpp. They are only called when
// usingAvx2() is true.
void matvecI8F32Avx2(const int8_t* q, const float* rowScale, size_t rows, size_t cols,
                     const float* x, float* y);
void matvecF32Avx2(const float* q, size_t rows, size_t cols, const float* x, float* y);
void scoreWordsI8Avx2(const int8_t* q, const float* rowScale, const float* norm,
                      size_t rows, size_t cols, const float* z, float invNorm,
                      float* scores);

}   // namespace kernels
