#pragma once

// ARM64 int8 kernels. quant.cpp builds them for baseline ARMv8, quant_int8_neon_dotprod.cpp again with
// the dot-product extension. Everything has internal linkage so the two builds cannot be mixed up.

#include <arm_neon.h>

#include <cfloat>
#include <cstring>

#include "core/quant.hpp"
#include "core/quant_unpack_neon.hpp"

namespace litenpu::core {
namespace {

inline float NeonHalfToFloat(uint16_t h) noexcept {
#if defined(_MSC_VER)
  return Fp16ToFp32(h);
#else
  return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
#endif
}

inline float32x4_t DotS8x16(int8x16_t w, const int8_t* a) noexcept {
  const int8x16_t va = vld1q_s8(a);
#if defined(__ARM_FEATURE_DOTPROD)
  return vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w, va));
#else
  const int32x4_t lo = vpaddlq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(va)));
  return vcvtq_f32_s32(vpadalq_s16(lo, vmull_s8(vget_high_s8(w), vget_high_s8(va))));
#endif
}

inline float32x4_t DotS8x32(int8x16_t w0, int8x16_t w1, const int8_t* a) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
  const int32x4_t lo = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a));
  return vcvtq_f32_s32(vdotq_s32(lo, w1, vld1q_s8(a + 16)));
#else
  return vaddq_f32(DotS8x16(w0, a), DotS8x16(w1, a + 16));
#endif
}

// 16 bits -> 16 bytes holding 0x10 where the bit is set.
inline uint8x16_t ExpandBitsTo0x10(const uint8_t* bits) noexcept {
  static const uint8_t kMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t bytes = vcombine_u8(vdup_n_u8(bits[0]), vdup_n_u8(bits[1]));
  return vandq_u8(vtstq_u8(bytes, vld1q_u8(kMask)), vdupq_n_u8(0x10));
}

inline int8x16_t AsS8(uint8x16_t v) noexcept { return vreinterpretq_s8_u8(v); }

// Shared shape of the 32-weight formats: value = d * (q + offset) + m, with unsigned q.
template <typename Block>
inline float NeonBlockScale(const Block& b) noexcept {
  return NeonHalfToFloat(b.d);
}
inline float NeonBlockScale(const BlockMXFP4& b) noexcept { return Mxfp4Scale(b); }

template <typename Block, typename Unpack, typename Bias>
inline float NeonDotBlocks32(const void* row, const Int8Row& act, size_t k, Unpack unpack, Bias bias) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  float bias_sum = 0.0f;
  for (size_t b = 0; b < k / kQuantBlockSize; ++b) {
    const float d = NeonBlockScale(blocks[b]);
    const int8x16x2_t w = unpack(blocks[b]);
    acc[b & 1u] = vfmaq_n_f32(acc[b & 1u], DotS8x32(w.val[0], w.val[1], act.qs + b * kQuantBlockSize),
                              d * act.scales[b]);
    bias_sum += bias(blocks[b], d) * act.sums[b];
  }
  return vaddvq_f32(vaddq_f32(acc[0], acc[1])) + bias_sum;
}

inline int8x16x2_t NeonNibbles(const uint8_t* q) noexcept {
  const uint8x16_t raw = vld1q_u8(q);
  return {{AsS8(vandq_u8(raw, vdupq_n_u8(0x0F))), AsS8(vshrq_n_u8(raw, 4))}};
}

inline int8x16x2_t NeonNibblesWithHighBits(const uint8_t* q, const uint8_t* qh) noexcept {
  const int8x16x2_t lo = NeonNibbles(q);
  return {{vorrq_s8(lo.val[0], AsS8(ExpandBitsTo0x10(qh))), vorrq_s8(lo.val[1], AsS8(ExpandBitsTo0x10(qh + 2)))}};
}

// Q4_K / Q5_K: eight groups of 32 unsigned weights with 6-bit scales and mins.
template <typename Block>
inline float NeonDotBlocksK(const void* row, const Int8Row& act, size_t k) noexcept {
  constexpr bool kHasHighBits = sizeof(Block) == sizeof(BlockQ5_K);
  const auto* blocks = static_cast<const Block*>(row);
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  float32x4_t acc_min = vdupq_n_f32(0.0f);
  for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
    const Block& blk = blocks[b];
    uint64_t scales = 0;
    uint64_t mins = 0;
    UnpackScalesMinsK4(blk.scales, scales, mins);
    const uint16x8_t s16 = vmovl_u8(vcreate_u8(scales));
    const uint16x8_t m16 = vmovl_u8(vcreate_u8(mins));
    const float dv = NeonHalfToFloat(blk.d);
    const float mv = NeonHalfToFloat(blk.dmin);
    const float* a_scale = act.scales + b * 8u;
    const float* a_sum = act.sums + b * 8u;
    float d[8];
    vst1q_f32(d, vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s16))), dv), vld1q_f32(a_scale)));
    vst1q_f32(d + 4, vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s16))), dv), vld1q_f32(a_scale + 4)));
    acc_min = vfmaq_f32(acc_min, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m16))), mv), vld1q_f32(a_sum));
    acc_min = vfmaq_f32(acc_min, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m16))), mv), vld1q_f32(a_sum + 4));
    uint8x16_t high[2] = {vdupq_n_u8(0), vdupq_n_u8(0)};
    if constexpr (kHasHighBits) {
      high[0] = vld1q_u8(blk.qh);
      high[1] = vld1q_u8(blk.qh + 16);
    }
    for (size_t j = 0; j < 4u; ++j) {
      uint8x16_t lo[2];
      uint8x16_t hi[2];
      for (size_t i = 0; i < 2u; ++i) {
        const uint8x16_t raw = vld1q_u8(blk.qs + j * 32u + i * 16u);
        lo[i] = vandq_u8(raw, mask_lo);
        hi[i] = vshrq_n_u8(raw, 4);
        if constexpr (kHasHighBits) {
          lo[i] = vorrq_u8(lo[i], vshlq_n_u8(vandq_u8(high[i], vdupq_n_u8(1)), 4));
          hi[i] = vorrq_u8(hi[i], vshlq_n_u8(vandq_u8(high[i], vdupq_n_u8(2)), 3));
          high[i] = vshrq_n_u8(high[i], 2);
        }
      }
      const int8_t* a = act.qs + b * kQuantKBlockSize + j * 64u;
      acc[0] = vfmaq_n_f32(acc[0], DotS8x32(AsS8(lo[0]), AsS8(lo[1]), a), d[2u * j]);
      acc[1] = vfmaq_n_f32(acc[1], DotS8x32(AsS8(hi[0]), AsS8(hi[1]), a + 32), d[2u * j + 1u]);
    }
  }
  return vaddvq_f32(vsubq_f32(vaddq_f32(acc[0], acc[1]), acc_min));
}

// Q6_K: signed 6-bit weights with one scale per 16.
inline float NeonDotBlocksQ6K(const void* row, const Int8Row& act, size_t k) noexcept {
  const auto* blocks = static_cast<const BlockQ6_K*>(row);
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  const uint8x16_t mask_hi = vdupq_n_u8(0x30);
  const int8x16_t bias = vdupq_n_s8(32);
  float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
    const BlockQ6_K& blk = blocks[b];
    const float d = NeonHalfToFloat(blk.d);
    for (size_t half = 0; half < 2u; ++half) {
      for (size_t i = 0; i < 2u; ++i) {
        const uint8x16_t l0 = vld1q_u8(blk.ql + half * 64u + i * 16u);
        const uint8x16_t l1 = vld1q_u8(blk.ql + half * 64u + 32u + i * 16u);
        const uint8x16_t h = vld1q_u8(blk.qh + half * 32u + i * 16u);
        const uint8x16_t q[4] = {
            vorrq_u8(vandq_u8(l0, mask_lo), vandq_u8(vshlq_n_u8(h, 4), mask_hi)),
            vorrq_u8(vandq_u8(l1, mask_lo), vandq_u8(vshlq_n_u8(h, 2), mask_hi)),
            vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(h, mask_hi)),
            vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h, 2), mask_hi))};
        for (size_t j = 0; j < 4u; ++j) {
          const size_t group = half * 4u + j;
          const float scale = d * act.scales[b * 8u + group] * static_cast<float>(blk.scales[group * 2u + i]);
          const int8_t* a = act.qs + b * kQuantKBlockSize + group * 32u + i * 16u;
          acc[j & 1u] = vfmaq_n_f32(acc[j & 1u], DotS8x16(vsubq_s8(AsS8(q[j]), bias), a), scale);
        }
      }
    }
  }
  return vaddvq_f32(vaddq_f32(acc[0], acc[1]));
}

// Q2_K, Q3_K, IQ4_XS and the formats of quant_iq.hpp.
template <typename Block>
inline float NeonDotBlocks256(const void* row, const Int8Row& act, size_t k) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  NeonWeights256 u;
  for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
    NeonUnpack256(blocks[b], u);
    for (size_t i = 0; i < 16u; ++i) {
      const int8_t* a = act.qs + b * kQuantKBlockSize + i * 16u;
      const float as = act.scales[b * 8u + i / 2u];
      acc[i & 1u] = vfmaq_n_f32(acc[i & 1u], DotS8x16(u.w[i], a), u.scale[i] * as);
      if constexpr (std::is_same_v<Block, BlockQ2_K>) {
        acc[i & 1u] = vfmaq_n_f32(acc[i & 1u], DotS8x16(vdupq_n_s8(1), a), u.min[i] * as);
      }
    }
  }
  return vaddvq_f32(vaddq_f32(acc[0], acc[1]));
}

inline float VecDotInt8NeonImpl(DataType weight_type, const void* row, const Int8Row& act, size_t k) noexcept {
  switch (weight_type) {
    case DataType::Q8_0:
      return NeonDotBlocks32<BlockQ8_0>(
          row, act, k, [](const BlockQ8_0& b) { return int8x16x2_t{{vld1q_s8(b.qs), vld1q_s8(b.qs + 16)}}; },
          [](const BlockQ8_0&, float) { return 0.0f; });
    case DataType::Q4_0:
      return NeonDotBlocks32<BlockQ4_0>(
          row, act, k, [](const BlockQ4_0& b) { return NeonNibbles(b.qs); },
          [](const BlockQ4_0&, float d) { return -8.0f * d; });
    case DataType::Q4_1:
      return NeonDotBlocks32<BlockQ4_1>(
          row, act, k, [](const BlockQ4_1& b) { return NeonNibbles(b.qs); },
          [](const BlockQ4_1& b, float) { return NeonHalfToFloat(b.m); });
    case DataType::Q5_0:
      return NeonDotBlocks32<BlockQ5_0>(
          row, act, k, [](const BlockQ5_0& b) { return NeonNibblesWithHighBits(b.qs, b.qh); },
          [](const BlockQ5_0&, float d) { return -16.0f * d; });
    case DataType::Q5_1:
      return NeonDotBlocks32<BlockQ5_1>(
          row, act, k, [](const BlockQ5_1& b) { return NeonNibblesWithHighBits(b.qs, b.qh); },
          [](const BlockQ5_1& b, float) { return NeonHalfToFloat(b.m); });
    case DataType::Q4_K:
      return NeonDotBlocksK<BlockQ4_K>(row, act, k);
    case DataType::Q5_K:
      return NeonDotBlocksK<BlockQ5_K>(row, act, k);
    case DataType::Q6_K:
      return NeonDotBlocksQ6K(row, act, k);
    case DataType::Q2_K:
      return NeonDotBlocks256<BlockQ2_K>(row, act, k);
    case DataType::Q3_K:
      return NeonDotBlocks256<BlockQ3_K>(row, act, k);
    case DataType::IQ4_NL:
      return NeonDotBlocks32<BlockIQ4_NL>(
          row, act, k, [](const BlockIQ4_NL& b) { return NeonIq4Lookup(b.qs); },
          [](const BlockIQ4_NL&, float) { return 0.0f; });
    case DataType::MXFP4:
      return NeonDotBlocks32<BlockMXFP4>(
          row, act, k, [](const BlockMXFP4& b) { return NeonLookup32(b); },
          [](const BlockMXFP4&, float) { return 0.0f; });
    case DataType::IQ4_XS:
      return NeonDotBlocks256<BlockIQ4_XS>(row, act, k);
    case DataType::IQ1_S:
    case DataType::IQ1_M:
    case DataType::IQ2_XXS:
    case DataType::IQ2_XS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ3_S:
    case DataType::TQ1_0:
    case DataType::TQ2_0:
      return VisitIqBlock(weight_type, 0.0f, [&](auto* block) {
        return NeonDotBlocks256<std::remove_const_t<std::remove_pointer_t<decltype(block)>>>(row, act, k);
      });
    default:
      return 0.0f;
  }
}

inline void QuantizeInt8RowNeonImpl(const float* src, size_t k, int8_t* qs, float* scales, float* sums) noexcept {
  for (size_t b = 0; b < k / kQuantBlockSize; ++b) {
    float32x4_t v[8];
    float32x4_t vmax = vdupq_n_f32(0.0f);
    uint32x4_t finite = vdupq_n_u32(0xFFFFFFFFu);
    for (size_t i = 0; i < 8u; ++i) {
      v[i] = vld1q_f32(src + b * kQuantBlockSize + i * 4u);
      const float32x4_t a = vabsq_f32(v[i]);
      vmax = vmaxq_f32(vmax, a);
      finite = vandq_u32(finite, vcleq_f32(a, vdupq_n_f32(FLT_MAX)));
    }
    const Int8BlockScale s = ChooseInt8Scale(vmaxvq_f32(vmax), vminvq_u32(finite) != 0u);
    int32x4_t sum = vdupq_n_s32(0);
    int16x8_t q16[4];
    for (size_t i = 0; i < 4u; ++i) {
      int32x4_t q0 = vdupq_n_s32(0);
      int32x4_t q1 = vdupq_n_s32(0);
      if (s.usable) {
        q0 = vcvtnq_s32_f32(vmulq_n_f32(v[2u * i], s.inverse));
        q1 = vcvtnq_s32_f32(vmulq_n_f32(v[2u * i + 1u], s.inverse));
      }
      sum = vaddq_s32(sum, vaddq_s32(q0, q1));
      q16[i] = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
    }
    vst1q_s8(qs + b * kQuantBlockSize, vcombine_s8(vmovn_s16(q16[0]), vmovn_s16(q16[1])));
    vst1q_s8(qs + b * kQuantBlockSize + 16u, vcombine_s8(vmovn_s16(q16[2]), vmovn_s16(q16[3])));
    scales[b] = s.scale;
    sums[b] = s.scale * static_cast<float>(vaddvq_s32(sum));
  }
}

}  // namespace
}  // namespace litenpu::core
