#pragma once

// ARM64 int8 kernels. quant.cpp builds them for baseline ARMv8, quant_int8_neon_dotprod.cpp again with
// the dot-product extension. Everything has internal linkage so the two builds cannot be mixed up.
//
// The kernels work as in quant_int8_avx2.hpp: one floating-point total for each scale in 256 weights, and the same
// operations in the same order for one token and for a panel, so that both give bit-identical results.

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

// 16 bits -> 16 bytes holding 0x10 where the bit is set.
inline uint8x16_t ExpandBitsTo0x10(const uint8_t* bits) noexcept {
  static const uint8_t kMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t bytes = vcombine_u8(vdup_n_u8(bits[0]), vdup_n_u8(bits[1]));
  return vandq_u8(vtstq_u8(bytes, vld1q_u8(kMask)), vdupq_n_u8(0x10));
}

inline int8x16_t AsS8(uint8x16_t v) noexcept { return vreinterpretq_s8_u8(v); }

inline void NeonNibbles(const uint8_t* q, int8x16_t w[2]) noexcept {
  const uint8x16_t raw = vld1q_u8(q);
  w[0] = AsS8(vandq_u8(raw, vdupq_n_u8(0x0F)));
  w[1] = AsS8(vshrq_n_u8(raw, 4));
}

inline void NeonNibblesWithHighBits(const uint8_t* q, const uint8_t* qh, int8x16_t w[2]) noexcept {
  NeonNibbles(q, w);
  w[0] = vorrq_s8(w[0], AsS8(ExpandBitsTo0x10(qh)));
  w[1] = vorrq_s8(w[1], AsS8(ExpandBitsTo0x10(qh + 2)));
}

// Weights 64 * j to 64 * j + 63 of a Q4_K or Q5_K block. high holds the block's high bits and moves on to the next 64.
template <bool kHasHighBits>
inline void NeonUnpack64K(const uint8_t* qs, size_t j, uint8x16_t high[2], int8x16_t w[4]) noexcept {
  for (size_t i = 0; i < 2u; ++i) {
    const uint8x16_t raw = vld1q_u8(qs + j * 32u + i * 16u);
    uint8x16_t lo = vandq_u8(raw, vdupq_n_u8(0x0F));
    uint8x16_t hi = vshrq_n_u8(raw, 4);
    if constexpr (kHasHighBits) {
      lo = vorrq_u8(lo, vshlq_n_u8(vandq_u8(high[i], vdupq_n_u8(1)), 4));
      hi = vorrq_u8(hi, vshlq_n_u8(vandq_u8(high[i], vdupq_n_u8(2)), 3));
      high[i] = vshrq_n_u8(high[i], 2);
    }
    w[i] = AsS8(lo);
    w[2u + i] = AsS8(hi);
  }
}

template <typename Block>
inline void NeonHighBitsK(const Block& blk, uint8x16_t high[2]) noexcept {
  high[0] = high[1] = vdupq_n_u8(0);
  if constexpr (std::is_same_v<Block, BlockQ5_K>) {
    high[0] = vld1q_u8(blk.qh);
    high[1] = vld1q_u8(blk.qh + 16);
  }
}

// Weights i * 16 to i * 16 + 15 of each group of 32 in half of a Q6_K block, as signed values.
inline void NeonUnpackQ6K(const BlockQ6_K& blk, size_t half, size_t i, int8x16_t w[4]) noexcept {
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  const uint8x16_t mask_hi = vdupq_n_u8(0x30);
  const uint8x16_t l0 = vld1q_u8(blk.ql + half * 64u + i * 16u);
  const uint8x16_t l1 = vld1q_u8(blk.ql + half * 64u + 32u + i * 16u);
  const uint8x16_t h = vld1q_u8(blk.qh + half * 32u + i * 16u);
  const uint8x16_t q[4] = {vorrq_u8(vandq_u8(l0, mask_lo), vandq_u8(vshlq_n_u8(h, 4), mask_hi)),
                           vorrq_u8(vandq_u8(l1, mask_lo), vandq_u8(vshlq_n_u8(h, 2), mask_hi)),
                           vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(h, mask_hi)),
                           vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h, 2), mask_hi))};
  for (size_t j = 0; j < 4u; ++j) w[j] = vsubq_s8(AsS8(q[j]), vdupq_n_s8(32));
}

// Adds the products of 16 weights and activations to four sums.
inline int32x4_t AddDot16(int32x4_t sum, int8x16_t w, const int8_t* a) noexcept {
  const int8x16_t va = vld1q_s8(a);
#if defined(__ARM_FEATURE_DOTPROD)
  return vdotq_s32(sum, w, va);
#else
  sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(w), vget_low_s8(va)));
  return vpadalq_s16(sum, vmull_s8(vget_high_s8(w), vget_high_s8(va)));
#endif
}

// Lane i holds the sum of the four lanes of v[i].
inline float32x4_t SumLanes(const int32x4_t v[4]) noexcept {
  return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3])));
}

template <typename Block>
inline void NeonUnpackK(const Block& b, NeonWeights256& out) noexcept {
  uint64_t scales = 0;
  uint64_t mins = 0;
  UnpackScalesMinsK4(b.scales, scales, mins);
  uint8x16_t high[2];
  NeonHighBitsK(b, high);
  for (size_t j = 0; j < 4u; ++j) NeonUnpack64K<std::is_same_v<Block, BlockQ5_K>>(b.qs, j, high, out.w + 4u * j);
  const auto store = [](uint64_t bytes, float factor, float* to) {
    const uint16x8_t v = vmovl_u8(vcreate_u8(bytes));
    vst1q_f32(to, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))), factor));
    vst1q_f32(to + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(v))), factor));
  };
  store(scales, NeonHalfToFloat(b.d), out.scale);
  store(mins, -NeonHalfToFloat(b.dmin), out.min);
}
inline void NeonUnpack256(const BlockQ4_K& b, NeonWeights256& out) noexcept { NeonUnpackK(b, out); }
inline void NeonUnpack256(const BlockQ5_K& b, NeonWeights256& out) noexcept { NeonUnpackK(b, out); }

inline void NeonUnpack256(const BlockQ6_K& b, NeonWeights256& out) noexcept {
  const float d = NeonHalfToFloat(b.d);
  for (size_t half = 0; half < 2u; ++half) {
    for (size_t i = 0; i < 2u; ++i) {
      int8x16_t w[4];
      NeonUnpackQ6K(b, half, i, w);
      for (size_t j = 0; j < 4u; ++j) out.w[(half * 4u + j) * 2u + i] = w[j];
    }
  }
  for (size_t i = 0; i < 16u; ++i) out.scale[i] = d * static_cast<float>(b.scales[i]);
}

// Formats with 32 weights per block.
inline void NeonUnpack32(const BlockQ8_0& b, int8x16_t w[2], float& scale, float&) noexcept {
  w[0] = vld1q_s8(b.qs);
  w[1] = vld1q_s8(b.qs + 16);
  scale = NeonHalfToFloat(b.d);
}
inline void NeonUnpack32(const BlockQ4_0& b, int8x16_t w[2], float& scale, float& min) noexcept {
  NeonNibbles(b.qs, w);
  scale = NeonHalfToFloat(b.d);
  min = -8.0f * scale;
}
inline void NeonUnpack32(const BlockQ4_1& b, int8x16_t w[2], float& scale, float& min) noexcept {
  NeonNibbles(b.qs, w);
  scale = NeonHalfToFloat(b.d);
  min = NeonHalfToFloat(b.m);
}
inline void NeonUnpack32(const BlockQ5_0& b, int8x16_t w[2], float& scale, float& min) noexcept {
  NeonNibblesWithHighBits(b.qs, b.qh, w);
  scale = NeonHalfToFloat(b.d);
  min = -16.0f * scale;
}
inline void NeonUnpack32(const BlockQ5_1& b, int8x16_t w[2], float& scale, float& min) noexcept {
  NeonNibblesWithHighBits(b.qs, b.qh, w);
  scale = NeonHalfToFloat(b.d);
  min = NeonHalfToFloat(b.m);
}
template <typename Block>  // IQ4_NL and MXFP4
inline void NeonUnpack32(const Block& b, int8x16_t w[2], float& scale, float&) noexcept {
  const int8x16x2_t v = NeonLookup32(b);
  w[0] = v.val[0];
  w[1] = v.val[1];
  scale = NeonScale32(b);
}

// Calls fn(u, first, groups) with up to 8 unpacked groups of 32 weights at a time, starting at group first of the row.
template <typename Block, typename Fn>
inline void NeonForEach256(const void* row, size_t k, Fn&& fn) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  NeonWeights256 u;
  if constexpr (sizeof(Block) > sizeof(BlockQ8_0)) {
    for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
      NeonUnpack256(blocks[b], u);
      fn(u, b * 8u, size_t{8});
    }
  } else {
    const size_t n_blocks = k / kQuantBlockSize;
    for (size_t b = 0; b < n_blocks; b += 8u) {
      const size_t groups = n_blocks - b < 8u ? n_blocks - b : 8u;
      for (size_t g = 0; g < groups; ++g) NeonUnpack32(blocks[b + g], u.w + 2u * g, u.scale[g], u.min[g]);
      fn(u, b, groups);
    }
  }
}

// kPer16: the format has a scale (and a min) for each 16 weights instead of 32.
template <typename Block, bool kMins, bool kPer16>
inline float NeonDotRow(const void* row, const Int8Row& act, size_t k) noexcept {
  constexpr size_t kLanes = kPer16 ? 16u : 8u;
  float32x4_t acc[kLanes / 4u];
  for (auto& a : acc) a = vdupq_n_f32(0.0f);
  NeonForEach256<Block>(row, k, [&](NeonWeights256& u, size_t first, size_t groups) {
    const float* act_scales = act.scales + first;
    const float* act_sums = act.sums + first;
    float padded[2][8] = {};
    if (groups < 8u) {
      for (size_t g = 0; g < 8u; ++g) {
        if (g < groups) {
          padded[0][g] = act_scales[g];
          padded[1][g] = act_sums[g];
        } else {
          u.scale[g] = u.min[g] = 0.0f;
        }
      }
      act_scales = padded[0];
      act_sums = padded[1];
    }
    const int8_t* qs = act.qs + first * 32u;
    for (size_t i = 0; i < kLanes; i += 4u) {
      int32x4_t dots[4];
      int32x4_t ones[4];
      for (size_t j = 0; j < 4u; ++j) {
        dots[j] = ones[j] = vdupq_n_s32(0);
        if constexpr (kPer16) {
          dots[j] = AddDot16(dots[j], u.w[i + j], qs + (i + j) * 16u);
          if constexpr (kMins) ones[j] = AddDot16(ones[j], vdupq_n_s8(1), qs + (i + j) * 16u);
        } else if (i + j < groups) {
          dots[j] = AddDot16(dots[j], u.w[2u * (i + j)], qs + (i + j) * 32u);
          dots[j] = AddDot16(dots[j], u.w[2u * (i + j) + 1u], qs + (i + j) * 32u + 16u);
        }
      }
      float32x4_t as;
      if constexpr (kPer16) {  // each activation scale is for two lanes
        const float32x2_t two = vld1_f32(act_scales + i / 2u);
        as = vcombine_f32(vdup_lane_f32(two, 0), vdup_lane_f32(two, 1));
      } else {
        as = vld1q_f32(act_scales + i);
      }
      float32x4_t& total = acc[i / 4u];
      total = vfmaq_f32(total, vmulq_f32(vld1q_f32(u.scale + i), as), SumLanes(dots));
      if constexpr (kMins) {
        const float32x4_t sums = kPer16 ? vmulq_f32(as, SumLanes(ones)) : vld1q_f32(act_sums + i);
        total = vfmaq_f32(total, vld1q_f32(u.min + i), sums);
      }
    }
  });
  if constexpr (kPer16) {
    acc[0] = vaddq_f32(acc[0], acc[2]);
    acc[1] = vaddq_f32(acc[1], acc[3]);
  }
  return vaddvq_f32(vaddq_f32(acc[0], acc[1]));
}

// Adds the products of weights 4 * lane to 4 * lane + 3 of w with 4 activations of each token.
template <int lane, size_t kFours>
inline void NeonAddFour(int32x4_t sum[kFours], int8x16_t w, const int8_t* a) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
  for (size_t h = 0; h < kFours; ++h) sum[h] = vdotq_laneq_s32(sum[h], vld1q_s8(a + 16u * h), w, lane);
#else
  const int8x8_t four = vreinterpret_s8_s32(vdup_laneq_s32(vreinterpretq_s32_s8(w), lane));
  const auto dot = [&](int8x16_t v) {  // for the 4 tokens of v
    return vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(v), four)), vpaddlq_s16(vmull_s8(vget_high_s8(v), four)));
  };
  for (size_t h = 0; h < kFours; ++h) sum[h] = vaddq_s32(sum[h], dot(vld1q_s8(a + 16u * h)));
#endif
}

// kFours is the number of registers for the tokens: 2 for 8 of them, and 1 for 4.
template <typename Block, bool kMins, bool kPer16, size_t kFours>
inline void NeonDotPanel(const void* row, const Int8Panel& act, size_t k, float* out) noexcept {
  constexpr size_t kLanes = kPer16 ? 16u : 8u;
  constexpr size_t kRows = kFours * 4u;
  float32x4_t acc[kLanes][kFours];  // the lanes of NeonDotRow, for all tokens
  for (auto& a : acc) {
    for (auto& v : a) v = vdupq_n_f32(0.0f);
  }
  NeonForEach256<Block>(row, k, [&](const NeonWeights256& u, size_t first, size_t groups) {
    for (size_t i = 0; i < groups * kLanes / 8u; ++i) {
      int32x4_t sum[kFours];
      for (auto& v : sum) v = vdupq_n_s32(0);
      constexpr size_t kHalves = kPer16 ? 1u : 2u;
      for (size_t h = 0; h < kHalves; ++h) {
        const int8x16_t w = u.w[i * kHalves + h];
        const size_t half = i * kHalves + h;
        const int8_t* a = act.qs + (first + half / 2u) * 32u * kRows;
        const auto offset = [&](size_t lane) {
          const size_t four = half % 2u * 4u + lane;
          return kFours == 1u ? HalfPanelOffset(four) : four * 32u;
        };
        NeonAddFour<0, kFours>(sum, w, a + offset(0));
        NeonAddFour<1, kFours>(sum, w, a + offset(1));
        NeonAddFour<2, kFours>(sum, w, a + offset(2));
        NeonAddFour<3, kFours>(sum, w, a + offset(3));
      }
      const float* scales = act.scales + (first + (kPer16 ? i / 2u : i)) * kRows;
      const float* sums = kPer16 ? act.half_sums + (first * 2u + i) * kRows
                                 : act.sums + (first + i) * kRows;
      for (size_t h = 0; h < kFours; ++h) {
        const float32x4_t scale = vmulq_n_f32(vld1q_f32(scales + 4u * h), u.scale[i]);
        acc[i][h] = vfmaq_f32(acc[i][h], scale, vcvtq_f32_s32(sum[h]));
        if constexpr (kMins) acc[i][h] = vfmaq_f32(acc[i][h], vdupq_n_f32(u.min[i]), vld1q_f32(sums + 4u * h));
      }
    }
  });
  for (size_t h = 0; h < kFours; ++h) {
    for (size_t n = kLanes / 2u; n >= 4u; n /= 2u) {
      for (size_t i = 0; i < n; ++i) acc[i][h] = vaddq_f32(acc[i][h], acc[n + i][h]);
    }
    // The order of vaddvq_f32.
    vst1q_f32(out + 4u * h, vaddq_f32(vaddq_f32(acc[0][h], acc[1][h]), vaddq_f32(acc[2][h], acc[3][h])));
  }
}

template <bool kHasMins, bool kIsPer16>
struct NeonTraits {
  static constexpr bool kMins = kHasMins;
  static constexpr bool kPer16 = kIsPer16;
};

// Calls fn with a null pointer to the block type and the traits of a format, or returns otherwise.
template <typename Result, typename Fn>
inline Result VisitNeonFormat(DataType dt, Result otherwise, Fn&& fn) noexcept {
  switch (dt) {
    case DataType::Q8_0:
      return fn(static_cast<const BlockQ8_0*>(nullptr), NeonTraits<false, false>());
    case DataType::Q4_0:
      return fn(static_cast<const BlockQ4_0*>(nullptr), NeonTraits<true, false>());
    case DataType::Q4_1:
      return fn(static_cast<const BlockQ4_1*>(nullptr), NeonTraits<true, false>());
    case DataType::Q5_0:
      return fn(static_cast<const BlockQ5_0*>(nullptr), NeonTraits<true, false>());
    case DataType::Q5_1:
      return fn(static_cast<const BlockQ5_1*>(nullptr), NeonTraits<true, false>());
    case DataType::IQ4_NL:
      return fn(static_cast<const BlockIQ4_NL*>(nullptr), NeonTraits<false, false>());
    case DataType::MXFP4:
      return fn(static_cast<const BlockMXFP4*>(nullptr), NeonTraits<false, false>());
    case DataType::Q4_K:
      return fn(static_cast<const BlockQ4_K*>(nullptr), NeonTraits<true, false>());
    case DataType::Q5_K:
      return fn(static_cast<const BlockQ5_K*>(nullptr), NeonTraits<true, false>());
    case DataType::Q6_K:
      return fn(static_cast<const BlockQ6_K*>(nullptr), NeonTraits<false, true>());
    case DataType::Q2_K:
      return fn(static_cast<const BlockQ2_K*>(nullptr), NeonTraits<true, true>());
    case DataType::Q3_K:
      return fn(static_cast<const BlockQ3_K*>(nullptr), NeonTraits<false, true>());
    case DataType::IQ4_XS:
      return fn(static_cast<const BlockIQ4_XS*>(nullptr), NeonTraits<false, false>());
    default:
      return VisitIqBlock(dt, otherwise, [&](auto* block) { return fn(block, NeonTraits<false, true>()); });
  }
}

inline float VecDotInt8NeonImpl(DataType weight_type, const void* row, const Int8Row& act, size_t k) noexcept {
  return VisitNeonFormat(weight_type, 0.0f, [&](auto* block, auto traits) {
    using Block = std::remove_const_t<std::remove_pointer_t<decltype(block)>>;
    return NeonDotRow<Block, decltype(traits)::kMins, decltype(traits)::kPer16>(row, act, k);
  });
}

inline void VecDotInt8PanelNeonImpl(DataType weight_type, const void* row, const Int8Panel& act, size_t k,
                                    float* out) noexcept {
  VisitNeonFormat(weight_type, false, [&](auto* block, auto traits) {
    using Block = std::remove_const_t<std::remove_pointer_t<decltype(block)>>;
    if (act.rows == kInt8PanelRows) {
      NeonDotPanel<Block, decltype(traits)::kMins, decltype(traits)::kPer16, 2>(row, act, k, out);
    } else {
      NeonDotPanel<Block, decltype(traits)::kMins, decltype(traits)::kPer16, 1>(row, act, k, out);
    }
    return true;
  });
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
