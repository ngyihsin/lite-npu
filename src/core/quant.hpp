#pragma once

#include <cstddef>
#include <cstdint>

#include "litenpu/abi_types.hpp"

namespace litenpu::core {

constexpr size_t kQuantBlockSize = 32;
constexpr size_t kQuantKBlockSize = 256;
constexpr size_t kQuantKScaleSize = 12;

#pragma pack(push, 1)
struct BlockQ8_0 {
  uint16_t d;  // FP16 scale
  int8_t qs[kQuantBlockSize];
};

struct BlockQ4_0 {
  uint16_t d;  // FP16 scale
  uint8_t qs[kQuantBlockSize / 2];  // low nibbles [0..15], high nibbles [16..31]
};

struct BlockQ4_1 {
  uint16_t d;  // FP16 scale
  uint16_t m;  // FP16 min
  uint8_t qs[kQuantBlockSize / 2];
};

struct BlockQ5_0 {
  uint16_t d;      // FP16 scale
  uint8_t qh[4];   // 32 high bits (1 per weight)
  uint8_t qs[kQuantBlockSize / 2];
};

struct BlockQ5_1 {
  uint16_t d;      // FP16 scale
  uint16_t m;      // FP16 min
  uint8_t qh[4];   // 32 high bits (1 per weight)
  uint8_t qs[kQuantBlockSize / 2];
};

// GGML Q4_K super-block (256 weights, 144 bytes).
struct BlockQ4_K {
  uint16_t d;                       // FP16 super-block scale for quantized scales
  uint16_t dmin;                    // FP16 super-block scale for quantized mins
  uint8_t scales[kQuantKScaleSize]; // 8 scales and 8 mins, 6 bits each
  uint8_t qs[kQuantKBlockSize / 2]; // 256 4-bit quants
};

// GGML Q5_K super-block (256 weights, 176 bytes).
struct BlockQ5_K {
  uint16_t d;                       // FP16 super-block scale for quantized scales
  uint16_t dmin;                    // FP16 super-block scale for quantized mins
  uint8_t scales[kQuantKScaleSize]; // 8 scales and 8 mins, 6 bits each
  uint8_t qh[kQuantKBlockSize / 8]; // high bits of 256 5-bit quants
  uint8_t qs[kQuantKBlockSize / 2]; // low 4 bits of 256 5-bit quants
};

// GGML Q6_K super-block (256 weights, 210 bytes).
struct BlockQ6_K {
  uint8_t ql[kQuantKBlockSize / 2];  // lower 4 bits of 256 6-bit quants
  uint8_t qh[kQuantKBlockSize / 4];  // upper 2 bits of 256 6-bit quants
  int8_t scales[kQuantKBlockSize / 16];  // 16 8-bit signed sub-block scales
  uint16_t d;                        // FP16 super-block scale
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 must be 20 bytes");
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 must be 24 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

// Bit-exact IEEE-754 half/bfloat16 conversions.
float Fp16ToFp32(uint16_t h) noexcept;
uint16_t Fp32ToFp16(float f) noexcept;
float Bf16ToFp32(uint16_t b) noexcept;
uint16_t Fp32ToBf16(float f) noexcept;

// Row quantization helpers.
void QuantizeF32ToF16(const float* src, uint16_t* dst, size_t n_elems) noexcept;
void QuantizeF32ToBf16(const float* src, uint16_t* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ8_0(const float* src, BlockQ8_0* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ4_0(const float* src, BlockQ4_0* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ4_1(const float* src, BlockQ4_1* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ5_0(const float* src, BlockQ5_0* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ5_1(const float* src, BlockQ5_1* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ4_K(const float* src, BlockQ4_K* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ5_K(const float* src, BlockQ5_K* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ6_K(const float* src, BlockQ6_K* dst, size_t n_elems) noexcept;

// Dequantizes a single row of any supported DataType to F32.
void DequantizeRowToF32(DataType dt, const void* src, float* dst, size_t n_elems) noexcept;

// Encodes a single row from F32 into any supported float/quantized DataType.
bool QuantizeRowFromF32(DataType dt, const float* src, void* dst, size_t n_elems) noexcept;

// Exact scalar reference implementation of VecDotToF32 (also used for tail blocks & parity tests).
float VecDotToF32Scalar(DataType weight_type,
                        const void* weight_row,
                        const float* act_row,
                        size_t k_elems) noexcept;

// Runtime-dispatched x86_64 AVX2+FMA+F16C implementation (compiled in quant_simd_avx2.cpp).
float VecDotToF32Avx2(DataType weight_type,
                      const void* weight_row,
                      const float* act_row,
                      size_t k_elems) noexcept;

// Returns a human-readable label for the active SIMD kernel path ("AVX2+FMA+F16C", "ARM64 NEON", "Scalar").
const char* ActiveSimdBackendName() noexcept;

// Direct quantized dot product: dot(weight_row[dt], act_row[F32]) without full dequant buffer.
// Automatically dispatches to AVX2+FMA+F16C (x86_64), ARM64 NEON (aarch64), or scalar fallback.
float VecDotToF32(DataType weight_type,
                  const void* weight_row,
                  const float* act_row,
                  size_t k_elems) noexcept;

}  // namespace litenpu::core
