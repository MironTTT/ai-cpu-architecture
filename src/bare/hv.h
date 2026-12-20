#pragma once
// 1024-bit binary hypervectors: the only data unit of BARE.
//
// A vector is 16 uint64_t words (128 bytes, two cache lines). All roles,
// contexts, links and concepts use this layout. AVX2 kernels live in
// hv_avx2.cpp; hv.cpp keeps the scalar fallback and the runtime dispatcher.

#include <cstdint>
#include <cstddef>

namespace bare {

constexpr int kBits = 1024;
constexpr int kWords = 16;
constexpr int kBytes = 128;

// A dense 1024-bit value. XOR is the binding operation; hamming distance is
// the resonance score. The representation is binary, so no floats are stored.
struct alignas(64) HV {
    uint64_t w[kWords];
};
static_assert(sizeof(HV) == kBytes, "HV must be two cache lines");

namespace hv {

bool cpuSupportsAvx2() noexcept;
bool avx2Compiled() noexcept;
bool avx2Linked() noexcept;
bool cpuSupportsAvx512() noexcept;
bool avx512Compiled() noexcept;
bool avx512Linked() noexcept;
bool cpuSupportsBmi2() noexcept;
bool usingBmi2() noexcept;
void forceScalar(bool on) noexcept;
bool usingAvx2() noexcept;
bool usingAvx512() noexcept;
const char* backendName() noexcept;

// Bitwise operations, selected at runtime. Outputs may alias inputs.
void xorInto(HV& dst, const HV& a, const HV& b) noexcept;
void andInto(HV& dst, const HV& a, const HV& b) noexcept;
void orInto(HV& dst, const HV& a, const HV& b) noexcept;
void copy(HV& dst, const HV& src) noexcept;
void zero(HV& dst) noexcept;

// Hamming distance in bits, 0..1024.
int hamming(const HV& a, const HV& b) noexcept;

// One LSH table group: a 64-bit word mask and its key bit offset.
struct BitGroup {
    uint64_t mask;
    uint16_t word;
    uint16_t offset;
    uint32_t pad;
};

// Extract one key per table using BMI2 PEXT (requires runtime BMI2 support).
void extractKeysBmi2(const uint64_t* words, const BitGroup* groups,
                     const uint8_t* groupCounts, int tables, int stride,
                     int32_t* out) noexcept;

// Hamming distances from one context to n stored vectors indexed by cells.
// The context is loaded once and kept in registers across the batch.
void hammingBatch(const HV& ctx, const HV* base, const int32_t* cells, int n,
                  uint16_t* out) noexcept;

// Cyclic left rotation of the 1024-bit string by r bits. rotateLeft(src, r)
// followed by rotateLeft(dst, 1024-r) restores src. Roles use the inverse.
void rotateLeft(const HV& src, int r, HV& dst) noexcept;

// 64-bit signature used for shard and bucket selection.
uint64_t hash(const HV& v) noexcept;

// Deterministic concept vector from a seed and a concept id.
void makeConcept(HV& dst, uint64_t seed, uint32_t id) noexcept;

// Advance a caller-owned SplitMix64 state and fill a vector.
void random(HV& dst, uint64_t& state) noexcept;

// Direct kernels, exposed for parity tests and microbenchmarks.
void xorScalar(HV& dst, const HV& a, const HV& b) noexcept;
void andScalar(HV& dst, const HV& a, const HV& b) noexcept;
void orScalar(HV& dst, const HV& a, const HV& b) noexcept;
int hammingScalar(const HV& a, const HV& b) noexcept;
void hammingBatchScalar(const HV& ctx, const HV* base, const int32_t* cells, int n,
                        uint16_t* out) noexcept;
void rotateLeftScalar(const HV& src, int r, HV& dst) noexcept;

void xorAvx2(HV& dst, const HV& a, const HV& b) noexcept;
void andAvx2(HV& dst, const HV& a, const HV& b) noexcept;
void orAvx2(HV& dst, const HV& a, const HV& b) noexcept;
int hammingAvx2(const HV& a, const HV& b) noexcept;
void hammingBatchAvx2(const HV& ctx, const HV* base, const int32_t* cells, int n,
                      uint16_t* out) noexcept;
int hammingAvx512(const HV& a, const HV& b) noexcept;
void hammingBatchAvx512(const HV& ctx, const HV* base, const int32_t* cells, int n,
                        uint16_t* out) noexcept;
void rotateLeftAvx2(const HV& src, int r, HV& dst) noexcept;

// Mixing helper shared by hash(), benchmarks and SplitMix64.
inline uint64_t mix64(uint64_t z) noexcept {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}   // namespace hv
}   // namespace bare
