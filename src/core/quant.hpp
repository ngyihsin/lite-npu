#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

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

// GGML Q2_K super-block (256 weights, 84 bytes).
struct BlockQ2_K {
  uint8_t scales[kQuantKBlockSize / 16];  // per 16 weights: 4-bit scale (low) and 4-bit min (high)
  uint8_t qs[kQuantKBlockSize / 4];       // 256 2-bit quants
  uint16_t d;                             // FP16 super-block scale for quantized scales
  uint16_t dmin;                          // FP16 super-block scale for quantized mins
};

// GGML Q3_K super-block (256 weights, 110 bytes).
struct BlockQ3_K {
  uint8_t hmask[kQuantKBlockSize / 8];  // high bits of 256 3-bit quants
  uint8_t qs[kQuantKBlockSize / 4];     // low 2 bits of 256 3-bit quants
  uint8_t scales[kQuantKScaleSize];     // 16 scales, 6 bits each
  uint16_t d;                           // FP16 super-block scale
};

// GGML IQ4_NL block (32 weights, 18 bytes): 4-bit indexes into kIq4Levels.
struct BlockIQ4_NL {
  uint16_t d;  // FP16 scale
  uint8_t qs[kQuantBlockSize / 2];
};

// GGML MXFP4 block (32 weights, 17 bytes): 4-bit floating-point weights, as indexes into kMxfp4Levels.
struct BlockMXFP4 {
  uint8_t e;  // exponent of the scale, see Mxfp4Scale
  uint8_t qs[kQuantBlockSize / 2];
};

// GGML IQ4_XS super-block (256 weights, 136 bytes): eight groups of 32 indexes into kIq4Levels.
struct BlockIQ4_XS {
  uint16_t d;         // FP16 super-block scale
  uint16_t scales_h;  // upper 2 bits of eight 6-bit scales
  uint8_t scales_l[kQuantKBlockSize / 64];  // lower 4 bits
  uint8_t qs[kQuantKBlockSize / 2];
};
#pragma pack(pop)

// The weight levels of IQ4_NL and IQ4_XS, closer together near zero. Fixed by the file format.
constexpr int8_t kIq4Levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 must be 20 bytes");
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 must be 24 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");
static_assert(sizeof(BlockQ2_K) == 84, "BlockQ2_K must be 84 bytes");
static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K must be 110 bytes");
static_assert(sizeof(BlockMXFP4) == 17, "BlockMXFP4 must be 17 bytes");
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL must be 18 bytes");
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");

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
void QuantizeF32ToIQ4_NL(const float* src, BlockIQ4_NL* dst, size_t n_elems) noexcept;
void QuantizeF32ToIQ4_XS(const float* src, BlockIQ4_XS* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ2_K(const float* src, BlockQ2_K* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ3_K(const float* src, BlockQ3_K* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ4_K(const float* src, BlockQ4_K* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ5_K(const float* src, BlockQ5_K* dst, size_t n_elems) noexcept;
void QuantizeF32ToQ6_K(const float* src, BlockQ6_K* dst, size_t n_elems) noexcept;

// Dequantizes a single row of any supported DataType to F32.
void DequantizeRowToF32(DataType dt, const void* src, float* dst, size_t n_elems) noexcept;

// Encodes a single row from F32. Returns false, and writes nothing, for types that can only be read: I32,
// MXFP4, IQ1 to IQ3 and the TQ formats.
bool QuantizeRowFromF32(DataType dt, const float* src, void* dst, size_t n_elems) noexcept;
// The same, but errors count more in columns with a high importance (n_elems values >= 0, or null). Types without
// such an encoder (F32, F16, BF16, Q8_0) ignore it. Also returns false if the row does not consist of whole blocks.
bool QuantizeRowWithImportance(DataType dt, const float* src, const float* importance, void* dst,
                               size_t n_elems) noexcept;

// Exact scalar reference implementation of VecDotToF32 (also used for tail blocks & parity tests).
float VecDotToF32Scalar(DataType weight_type,
                        const void* weight_row,
                        const float* act_row,
                        size_t k_elems) noexcept;

// acc[i] = acc[i] * keep + row[i] * weight, for a row of any type in DequantizeRowToF32. Attention uses it to
// add up cached values without expanding them first.
void VecScaleAdd(DataType row_type, const void* row, float weight, float keep, float* acc, size_t n_elems) noexcept;
void VecScaleAddScalar(DataType row_type, const void* row, float weight, float keep, float* acc,
                       size_t n_elems) noexcept;
void VecScaleAddAvx2(DataType row_type, const void* row, float weight, float keep, float* acc,
                     size_t n_elems) noexcept;

// The states of recurrent models: state[i] = state[i] * keep[i] + add[i] * weight. Returns the sum of state[i] * out[i].
// With one_keep, keep has a single factor for all values.
float VecUpdateState(float* state, const float* keep, bool one_keep, const float* add, float weight, const float* out,
                     size_t n_elems) noexcept;
float VecUpdateStateScalar(float* state, const float* keep, bool one_keep, const float* add, float weight,
                           const float* out, size_t n_elems) noexcept;
float VecUpdateStateAvx2(float* state, const float* keep, bool one_keep, const float* add, float weight,
                         const float* out, size_t n_elems) noexcept;

// Runtime-dispatched x86_64 AVX2+FMA+F16C implementation (compiled in quant_simd_avx2.cpp).
float VecDotToF32Avx2(DataType weight_type,
                      const void* weight_row,
                      const float* act_row,
                      size_t k_elems) noexcept;

// Returns a human-readable label for the active SIMD kernel path ("AVX2+FMA+F16C", "ARM64 NEON+DotProd", "ARM64 NEON", "Scalar").
const char* ActiveSimdBackendName() noexcept;

// One row of activations rounded to int8, with a scale per 32 values. This is finer than GGML's Q8_K
// (one scale per 256 values), so it loses less accuracy, and it works for every quantized weight type.
struct Int8Row {
  const int8_t* qs;      // k values in [-127, 127]
  const float* scales;   // k / 32 scales: activation = scale * qs
  const float* sums;     // k / 32 values: scale * (sum of the 32 qs)
};

// False when LITENPU_DISABLE_INT8_ACT=1 asks for the slower kernels that keep activations in F32.
bool Int8ActivationsEnabled() noexcept;

// True if MulMat should use int8 activations for rows of k_elems weights: they are enabled, the weights
// are quantized, and the row is made of whole blocks.
bool UseInt8Activations(DataType weight_type, size_t k_elems) noexcept;

// Fills qs[k_elems], scales[k_elems / 32] and sums[k_elems / 32]. k_elems must be a multiple of 32.
// A block containing NaN or infinity gets a NaN scale, so it still shows up in the result.
void QuantizeInt8Row(const float* src, size_t k_elems, int8_t* qs, float* scales, float* sums) noexcept;

// dot(weight_row, act) for the weight types and lengths accepted by UseInt8Activations.
float VecDotInt8(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept;

// The rounded activations of 8 or 4 tokens, stored so that one weight can be multiplied with all of them at once: 4
// values of token 0, the same 4 of token 1 and so on, then 4 other values of token 0. With 8 tokens those are the next
// ones. With 4 tokens, 16 bytes are enough for that, so every 32 values are stored in the order 0, 4, 1, 5, 2, 6, 3, 7:
// the kernel for AVX2 then finds the same values of both halves in one register.
constexpr size_t kInt8PanelRows = 8;
constexpr size_t kInt8HalfPanelRows = 4;
struct Int8Panel {
  const int8_t* qs;        // k * rows values
  const float* scales;     // for each 32 values: one scale per token
  const float* sums;       // for each 32 values: scale * (sum of the 32 qs) per token
  const float* half_sums;  // for each 16 values: the same for 16
  size_t rows = kInt8PanelRows;  // must be this or kInt8HalfPanelRows
};
// Where values 4 * four to 4 * four + 3 of every 32 start in a panel for 4 tokens.
constexpr size_t HalfPanelOffset(size_t four) noexcept { return ((four % 4u) * 2u + four / 4u) * 16u; }

// Fills the four arrays of a panel for panel_rows tokens. Tokens after n_rows become zeros.
void PackInt8Panel(const Int8Row* rows, size_t n_rows, size_t k_elems, int8_t* qs, float* scales, float* sums,
                   float* half_sums, size_t panel_rows = kInt8PanelRows) noexcept;

// VecDotInt8 for every token of a panel, several times faster because the weights are only unpacked once. The results
// are bit-identical: rounding activations magnifies even the smallest difference from layer to layer. Writes act.rows
// values.
void VecDotInt8Panel(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                     float out[kInt8PanelRows]) noexcept;

// Implementations behind the functions above, exposed for tests.
void VecDotInt8PanelScalar(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                           float out[kInt8PanelRows]) noexcept;
void VecDotInt8PanelAvx2(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                         float out[kInt8PanelRows]) noexcept;
void VecDotInt8PanelNeon(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                         float out[kInt8PanelRows]) noexcept;
void VecDotInt8PanelNeonDotProd(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                                float out[kInt8PanelRows]) noexcept;
void QuantizeInt8RowScalar(const float* src, size_t k_elems, int8_t* qs, float* scales, float* sums) noexcept;
float VecDotInt8Scalar(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept;
void QuantizeInt8RowAvx2(const float* src, size_t k_elems, int8_t* qs, float* scales, float* sums) noexcept;
float VecDotInt8Avx2(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept;
float VecDotInt8Neon(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept;
float VecDotInt8NeonDotProd(DataType weight_type, const void* weight_row, const Int8Row& act,
                            size_t k_elems) noexcept;

// How one block of 32 activations is rounded: qs = round(value * inverse), value = qs * scale.
struct Int8BlockScale {
  float scale;
  float inverse;
  bool usable;  // false: store zeros, with scale 0 (all values are ~0) or NaN (not all are finite)
};

static inline Int8BlockScale ChooseInt8Scale(float max_abs, bool all_finite) noexcept {
  if (!all_finite) return {std::numeric_limits<float>::quiet_NaN(), 0.0f, false};
  if (max_abs < 1e-30f) return {0.0f, 0.0f, false};  // 127 / max_abs could overflow
  return {max_abs / 127.0f, 127.0f / max_abs, true};
}

// Splits the packed 6-bit scales and mins of a Q4_K / Q5_K block into eight bytes each.
static inline void UnpackScalesMinsK4(const uint8_t* packed, uint64_t& scales, uint64_t& mins) noexcept {
  uint32_t u[3];
  std::memcpy(u, packed, sizeof(u));
  const uint32_t s_hi = (u[2] & 0x0F0F0F0Fu) | (((u[0] >> 6) & 0x03030303u) << 4);
  const uint32_t m_hi = ((u[2] >> 4) & 0x0F0F0F0Fu) | (((u[1] >> 6) & 0x03030303u) << 4);
  scales = (static_cast<uint64_t>(s_hi) << 32) | (u[0] & 0x3F3F3F3Fu);
  mins = (static_cast<uint64_t>(m_hi) << 32) | (u[1] & 0x3F3F3F3Fu);
}

// The 6-bit signed scale of 16 weights (index i of 16) in a Q3_K block.
static inline int Q3KScale(const BlockQ3_K& b, size_t i) noexcept {
  const int lo = (b.scales[i % 8u] >> (i < 8u ? 0u : 4u)) & 0x0F;
  const int hi = (b.scales[8u + i % 4u] >> (2u * (i / 4u))) & 3;
  return (lo | (hi << 4)) - 32;
}

// The weight levels of MXFP4, doubled to make them whole.
constexpr int8_t kMxfp4Levels[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// The scale for kMxfp4Levels: 2^(e - 128).
static inline float Mxfp4Scale(const BlockMXFP4& b) noexcept {
  const uint32_t bits = b.e < 2u ? 0x00200000u << b.e : (b.e - 1u) << 23;
  float scale = 0.0f;
  std::memcpy(&scale, &bits, sizeof(scale));
  return scale;
}

// The 6-bit signed scale of 32 weights (group g of 8) in an IQ4_XS block.
static inline int Iq4XsScale(const BlockIQ4_XS& b, size_t g) noexcept {
  const int lo = (b.scales_l[g / 2u] >> (4u * (g % 2u))) & 0x0F;
  const int hi = (b.scales_h >> (2u * g)) & 3;
  return (lo | (hi << 4)) - 32;
}

// Direct quantized dot product: dot(weight_row[dt], act_row[F32]) without full dequant buffer.
// Automatically dispatches to AVX2+FMA+F16C (x86_64), ARM64 NEON (aarch64), or scalar fallback.
float VecDotToF32(DataType weight_type,
                  const void* weight_row,
                  const float* act_row,
                  size_t k_elems) noexcept;

}  // namespace litenpu::core
