#include "kernels.h"

#if defined(__AVX2__)

#include <immintrin.h>

namespace kernels {
namespace {

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

inline float dotF32Avx2(const float* __restrict a, const float* __restrict b, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float s = hsum256(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline float dotI8F32Avx2(const int8_t* __restrict q, const float* __restrict x, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i q0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
        const __m128i q1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i + 8));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += static_cast<float>(q[i]) * x[i];
    return s;
}

}   // namespace

bool avx2Compiled() noexcept { return true; }

void matvecI8F32Avx2(const int8_t* q, const float* rowScale, size_t rows, size_t cols,
                     const float* x, float* y) {
    for (size_t r = 0; r < rows; ++r) {
        y[r] = dotI8F32Avx2(q + r * cols, x, cols) * rowScale[r];
    }
}

void matvecF32Avx2(const float* q, size_t rows, size_t cols, const float* x, float* y) {
    for (size_t r = 0; r < rows; ++r) {
        y[r] = dotF32Avx2(q + r * cols, x, cols);
    }
}

void scoreWordsI8Avx2(const int8_t* q, const float* rowScale, const float* norm,
                      size_t rows, size_t cols, const float* z, float invNorm,
                      float* scores) {
    for (size_t r = 0; r < rows; ++r) {
        const float dot = dotI8F32Avx2(q + r * cols, z, cols);
        scores[r] = dot * rowScale[r] * invNorm / norm[r];
    }
}

}   // namespace kernels

#else

namespace kernels {

bool avx2Compiled() noexcept { return false; }

void matvecI8F32Avx2(const int8_t* q, const float* rowScale, size_t rows, size_t cols,
                     const float* x, float* y) {
    for (size_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (size_t c = 0; c < cols; ++c) s += static_cast<float>(q[r * cols + c]) * x[c];
        y[r] = s * rowScale[r];
    }
}

void matvecF32Avx2(const float* q, size_t rows, size_t cols, const float* x, float* y) {
    for (size_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (size_t c = 0; c < cols; ++c) s += q[r * cols + c] * x[c];
        y[r] = s;
    }
}

void scoreWordsI8Avx2(const int8_t* q, const float* rowScale, const float* norm,
                      size_t rows, size_t cols, const float* z, float invNorm,
                      float* scores) {
    for (size_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (size_t c = 0; c < cols; ++c) s += static_cast<float>(q[r * cols + c]) * z[c];
        scores[r] = s * rowScale[r] * invNorm / norm[r];
    }
}

}   // namespace kernels

#endif
