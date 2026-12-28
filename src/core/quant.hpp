#pragma once

#include <cstddef>
#include <cstdint>

#include "litenpu/abi_types.hpp"

namespace litenpu::core {

constexpr size_t kQuantBlockSize = 32;

#pragma pack(push, 1)
struct BlockQ8_0 {
  uint16_t d;  // FP16 scale
  int8_t qs[kQuantBlockSize];
};

struct BlockQ4_0 {
  uint16_t d;  // FP16 scale
  uint8_t qs[kQuantBlockSize / 2];  // low nibbles [0..15], high nibbles [16..31]
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

// Bit-exact IEEE-754 half/bfloat16 conversions.
float Fp16ToFp32(uint16_t h) noexcept;
uint16_t Fp32ToFp16(float f) noexcept;
float Bf16ToFp32(uint16_t b) noexcept;
uint16_t Fp32ToBf16(float f) noexcept;

// Row quantization helpers (n_elems must be multiple of 32 for Q8_0 / Q4_0).
void QuantizeF32ToF16(const float* src, uint16_t* dst, size_t n_elems) noexcept;
void QuantizeF32ToBf16(const float* src, uint16_t* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ8_0(const float* src, BlockQ8_0* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ4_0(const float* src, BlockQ4_0* dst, size_t n_elems) noexcept;

// Dequantizes a single row of any supported DataType to F32.
void DequantizeRowToF32(DataType dt, const void* src, float* dst, size_t n_elems) noexcept;

// Encodes a single row from F32 into F32/F16/BF16/Q8_0/Q4_0.
bool QuantizeRowFromF32(DataType dt, const float* src, void* dst, size_t n_elems) noexcept;

// Direct quantized dot product: dot(weight_row[dt], act_row[F32]) without full dequant buffer.
float VecDotToF32(DataType weight_type,
                  const void* weight_row,
                  const float* act_row,
                  size_t k_elems) noexcept;

}  // namespace litenpu::core
