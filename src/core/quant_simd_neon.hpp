#pragma once

#include <cstring>

#include "core/quant.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

#include "core/quant_unpack_neon.hpp"

namespace litenpu::core::detail {

inline void GetScaleMinK4Neon(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline float32x4_t LoadF16x4Neon(const uint16_t* p) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  // MSVC has no float16x4_t conversion from integers.
  const float v[4] = {Fp16ToFp32(p[0]), Fp16ToFp32(p[1]), Fp16ToFp32(p[2]), Fp16ToFp32(p[3])};
  return vld1q_f32(v);
#else
  return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
#endif
}

inline float32x4_t DotS8x16Neon(int8x16_t q16, const float* x) noexcept {
  const int16x8_t q_lo16 = vmovl_s8(vget_low_s8(q16));
  const int16x8_t q_hi16 = vmovl_s8(vget_high_s8(q16));
  const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_lo16)));
  const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_lo16)));
  const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_hi16)));
  const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_hi16)));
  float32x4_t s0 = vmulq_f32(f0, vld1q_f32(x + 0));
  float32x4_t s1 = vmulq_f32(f1, vld1q_f32(x + 4));
  s0 = vfmaq_f32(s0, f2, vld1q_f32(x + 8));
  s1 = vfmaq_f32(s1, f3, vld1q_f32(x + 12));
  return vaddq_f32(s0, s1);
}

inline void DotU8x16WithActSumNeon(uint8x16_t q16,
                                   const float* x,
                                   float32x4_t& sum_q,
                                   float32x4_t& sum_a) noexcept {
  const uint16x8_t q_lo16 = vmovl_u8(vget_low_u8(q16));
  const uint16x8_t q_hi16 = vmovl_u8(vget_high_u8(q16));
  const float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_lo16)));
  const float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_lo16)));
  const float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_hi16)));
  const float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_hi16)));
  const float32x4_t x0 = vld1q_f32(x + 0);
  const float32x4_t x1 = vld1q_f32(x + 4);
  const float32x4_t x2 = vld1q_f32(x + 8);
  const float32x4_t x3 = vld1q_f32(x + 12);
  sum_q = vfmaq_f32(sum_q, f0, x0);
  sum_q = vfmaq_f32(sum_q, f1, x1);
  sum_q = vfmaq_f32(sum_q, f2, x2);
  sum_q = vfmaq_f32(sum_q, f3, x3);
  sum_a = vaddq_f32(sum_a, vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
}

inline uint8x16_t Expand16BitsToMask0x10Neon(uint32_t bits16) noexcept {
  const uint8_t b0 = static_cast<uint8_t>(bits16 & 0xFFu);
  const uint8_t b1 = static_cast<uint8_t>((bits16 >> 8) & 0xFFu);
  const uint8x16_t bytes = vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1));
  alignas(16) static constexpr uint8_t kBitMask[16] = {
      1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t mask = vld1q_u8(kBitMask);
  const uint8x16_t eq = vtstq_u8(bytes, mask);
  return vandq_u8(eq, vdupq_n_u8(0x10));
}

// Q2_K, Q3_K, IQ4_XS and the formats of quant_iq.hpp.
template <typename Block>
inline float VecDotBlocks256Neon(DataType dt, const void* row, const float* x, size_t k) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  const size_t full = k / kQuantKBlockSize;
  float32x4_t acc = vdupq_n_f32(0.0f);
  constexpr size_t kHalvesPerScale = std::is_same_v<Block, BlockIQ4_XS> ? 2u : 1u;
  NeonWeights256 u;
  for (size_t b = 0; b < full; ++b) {
    NeonUnpack256(blocks[b], u);
    for (size_t i = 0; i < 16u; ++i) {
      const float* xi = x + b * kQuantKBlockSize + i * 16u;
      acc = vfmaq_n_f32(acc, DotS8x16Neon(u.w[i], xi), u.scale[i / kHalvesPerScale]);
      if constexpr (std::is_same_v<Block, BlockQ2_K>) {
        const float32x4_t sum = vaddq_f32(vaddq_f32(vld1q_f32(xi), vld1q_f32(xi + 4)),
                                          vaddq_f32(vld1q_f32(xi + 8), vld1q_f32(xi + 12)));
        acc = vfmaq_n_f32(acc, sum, u.min[i]);
      }
    }
  }
  const size_t done = full * kQuantKBlockSize;
  return vaddvq_f32(acc) + (done < k ? VecDotToF32Scalar(dt, blocks + full, x + done, k - done) : 0.0f);
}

// IQ4_NL and MXFP4.
template <typename Block>
inline float VecDotLookup32Neon(DataType dt, const void* row, const float* x, size_t k) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  const size_t full = k / kQuantBlockSize;
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (size_t b = 0; b < full; ++b) {
    const int8x16x2_t w = NeonLookup32(blocks[b]);
    const float* xb = x + b * kQuantBlockSize;
    acc = vfmaq_n_f32(acc, vaddq_f32(DotS8x16Neon(w.val[0], xb), DotS8x16Neon(w.val[1], xb + 16)),
                      NeonScale32(blocks[b]));
  }
  const size_t done = full * kQuantBlockSize;
  return vaddvq_f32(acc) +
         (done < k ? VecDotToF32Scalar(dt, blocks + full, x + done, k - done) : 0.0f);
}

inline float VecDotToF32Neon(DataType weight_type,
                             const void* weight_row,
                             const float* act_row,
                             size_t k_elems) noexcept {
  switch (weight_type) {
    case DataType::F32: {
      const auto* w = static_cast<const float*>(weight_row);
      float32x4_t acc0 = vdupq_n_f32(0.0f);
      float32x4_t acc1 = vdupq_n_f32(0.0f);
      float32x4_t acc2 = vdupq_n_f32(0.0f);
      float32x4_t acc3 = vdupq_n_f32(0.0f);
      size_t i = 0;
      for (; i + 16u <= k_elems; i += 16u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i + 0), vld1q_f32(act_row + i + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(act_row + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(w + i + 8), vld1q_f32(act_row + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(w + i + 12), vld1q_f32(act_row + i + 12));
      }
      acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
      for (; i + 4u <= k_elems; i += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i), vld1q_f32(act_row + i));
      }
      float sum = vaddvq_f32(acc0);
      for (; i < k_elems; ++i) sum += w[i] * act_row[i];
      return sum;
    }
    case DataType::BF16: {
      const auto* w = static_cast<const uint16_t*>(weight_row);
      float32x4_t acc = vdupq_n_f32(0.0f);
      size_t i = 0;
      for (; i + 4u <= k_elems; i += 4u) {
        const uint32x4_t u = vshlq_n_u32(vmovl_u16(vld1_u16(w + i)), 16);
        acc = vfmaq_f32(acc, vreinterpretq_f32_u32(u), vld1q_f32(act_row + i));
      }
      float sum = vaddvq_f32(acc);
      for (; i < k_elems; ++i) sum += Bf16ToFp32(w[i]) * act_row[i];
      return sum;
    }
    case DataType::Q8_0: {
      const auto* blocks = static_cast<const BlockQ8_0*>(weight_row);
      const size_t full = k_elems / kQuantBlockSize;
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const float* xb = act_row + b * kQuantBlockSize;
        const int8x16_t q0 = vld1q_s8(blocks[b].qs);
        const int8x16_t q1 = vld1q_s8(blocks[b].qs + 16);
        const float32x4_t bsum = vaddq_f32(DotS8x16Neon(q0, xb), DotS8x16Neon(q1, xb + 16));
        acc = vfmaq_f32(acc, vdupq_n_f32(d), bsum);
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q8_0, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::Q4_0: {
      const auto* blocks = static_cast<const BlockQ4_0*>(weight_row);
      const size_t full = k_elems / kQuantBlockSize;
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      const int8x16_t bias8 = vdupq_n_s8(8);
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const float* xb = act_row + b * kQuantBlockSize;
        const uint8x16_t raw = vld1q_u8(blocks[b].qs);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias8);
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
        const float32x4_t bsum = vaddq_f32(DotS8x16Neon(lo, xb), DotS8x16Neon(hi, xb + 16));
        acc = vfmaq_f32(acc, vdupq_n_f32(d), bsum);
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q4_0, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::Q4_1: {
      const auto* blocks = static_cast<const BlockQ4_1*>(weight_row);
      const size_t full = k_elems / kQuantBlockSize;
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const float m = Fp16ToFp32(blocks[b].m);
        const float* xb = act_row + b * kQuantBlockSize;
        const uint8x16_t raw = vld1q_u8(blocks[b].qs);
        float32x4_t sq = vdupq_n_f32(0.0f);
        float32x4_t sa = vdupq_n_f32(0.0f);
        DotU8x16WithActSumNeon(vandq_u8(raw, mask_lo), xb, sq, sa);
        DotU8x16WithActSumNeon(vshrq_n_u8(raw, 4), xb + 16, sq, sa);
        acc = vfmaq_f32(acc, vdupq_n_f32(d), sq);
        acc = vfmaq_f32(acc, vdupq_n_f32(m), sa);
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q4_1, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::Q5_0: {
      const auto* blocks = static_cast<const BlockQ5_0*>(weight_row);
      const size_t full = k_elems / kQuantBlockSize;
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      const int8x16_t bias16 = vdupq_n_s8(16);
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        uint32_t qh = 0;
        std::memcpy(&qh, blocks[b].qh, sizeof(qh));
        const float* xb = act_row + b * kQuantBlockSize;
        const uint8x16_t raw = vld1q_u8(blocks[b].qs);
        const uint8x16_t h_lo = Expand16BitsToMask0x10Neon(qh);
        const uint8x16_t h_hi = Expand16BitsToMask0x10Neon(qh >> 16);
        const int8x16_t lo =
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw, mask_lo), h_lo)), bias16);
        const int8x16_t hi =
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw, 4), h_hi)), bias16);
        const float32x4_t bsum = vaddq_f32(DotS8x16Neon(lo, xb), DotS8x16Neon(hi, xb + 16));
        acc = vfmaq_f32(acc, vdupq_n_f32(d), bsum);
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q5_0, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::Q5_1: {
      const auto* blocks = static_cast<const BlockQ5_1*>(weight_row);
      const size_t full = k_elems / kQuantBlockSize;
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const float m = Fp16ToFp32(blocks[b].m);
        uint32_t qh = 0;
        std::memcpy(&qh, blocks[b].qh, sizeof(qh));
        const float* xb = act_row + b * kQuantBlockSize;
        const uint8x16_t raw = vld1q_u8(blocks[b].qs);
        const uint8x16_t h_lo = Expand16BitsToMask0x10Neon(qh);
        const uint8x16_t h_hi = Expand16BitsToMask0x10Neon(qh >> 16);
        float32x4_t sq = vdupq_n_f32(0.0f);
        float32x4_t sa = vdupq_n_f32(0.0f);
        DotU8x16WithActSumNeon(vorrq_u8(vandq_u8(raw, mask_lo), h_lo), xb, sq, sa);
        DotU8x16WithActSumNeon(vorrq_u8(vshrq_n_u8(raw, 4), h_hi), xb + 16, sq, sa);
        acc = vfmaq_f32(acc, vdupq_n_f32(d), sq);
        acc = vfmaq_f32(acc, vdupq_n_f32(m), sa);
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q5_1, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::Q4_K: {
      const auto* blocks = static_cast<const BlockQ4_K*>(weight_row);
      const size_t full = k_elems / kQuantKBlockSize;
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const BlockQ4_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const float dmin = Fp16ToFp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const float* xb = act_row + b * kQuantKBlockSize;
        int is = 0;
        for (size_t j = 0; j < kQuantKBlockSize; j += 64u) {
          uint8_t sc = 0, m = 0;
          GetScaleMinK4Neon(is + 0, blk.scales, sc, m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = dmin * static_cast<float>(m);
          GetScaleMinK4Neon(is + 1, blk.scales, sc, m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = dmin * static_cast<float>(m);

          const uint8x16_t raw0 = vld1q_u8(q);
          const uint8x16_t raw1 = vld1q_u8(q + 16);
          float32x4_t sq1 = vdupq_n_f32(0.0f), sa1 = vdupq_n_f32(0.0f);
          DotU8x16WithActSumNeon(vandq_u8(raw0, mask_lo), xb + j, sq1, sa1);
          DotU8x16WithActSumNeon(vandq_u8(raw1, mask_lo), xb + j + 16, sq1, sa1);
          acc = vfmaq_f32(acc, vdupq_n_f32(d1), sq1);
          acc = vfmsq_f32(acc, vdupq_n_f32(m1), sa1);

          float32x4_t sq2 = vdupq_n_f32(0.0f), sa2 = vdupq_n_f32(0.0f);
          DotU8x16WithActSumNeon(vshrq_n_u8(raw0, 4), xb + j + 32, sq2, sa2);
          DotU8x16WithActSumNeon(vshrq_n_u8(raw1, 4), xb + j + 48, sq2, sa2);
          acc = vfmaq_f32(acc, vdupq_n_f32(d2), sq2);
          acc = vfmsq_f32(acc, vdupq_n_f32(m2), sa2);

          q += 32;
          is += 2;
        }
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantKBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q4_K, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::Q5_K: {
      const auto* blocks = static_cast<const BlockQ5_K*>(weight_row);
      const size_t full = k_elems / kQuantKBlockSize;
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      const uint8x16_t bit16 = vdupq_n_u8(0x10);
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const BlockQ5_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const float dmin = Fp16ToFp32(blk.dmin);
        const uint8_t* ql = blk.qs;
        const uint8x16_t qh0 = vld1q_u8(blk.qh);
        const uint8x16_t qh1 = vld1q_u8(blk.qh + 16);
        const float* xb = act_row + b * kQuantKBlockSize;
        int is = 0;
        uint8_t u1 = 1u, u2 = 2u;
        for (size_t j = 0; j < kQuantKBlockSize; j += 64u) {
          uint8_t sc = 0, m = 0;
          GetScaleMinK4Neon(is + 0, blk.scales, sc, m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = dmin * static_cast<float>(m);
          GetScaleMinK4Neon(is + 1, blk.scales, sc, m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = dmin * static_cast<float>(m);

          const uint8x16_t raw0 = vld1q_u8(ql);
          const uint8x16_t raw1 = vld1q_u8(ql + 16);
          const uint8x16_t vu1 = vdupq_n_u8(u1);
          const uint8x16_t vu2 = vdupq_n_u8(u2);

          float32x4_t sq1 = vdupq_n_f32(0.0f), sa1 = vdupq_n_f32(0.0f);
          DotU8x16WithActSumNeon(
              vorrq_u8(vandq_u8(raw0, mask_lo), vandq_u8(vtstq_u8(qh0, vu1), bit16)),
              xb + j, sq1, sa1);
          DotU8x16WithActSumNeon(
              vorrq_u8(vandq_u8(raw1, mask_lo), vandq_u8(vtstq_u8(qh1, vu1), bit16)),
              xb + j + 16, sq1, sa1);
          acc = vfmaq_f32(acc, vdupq_n_f32(d1), sq1);
          acc = vfmsq_f32(acc, vdupq_n_f32(m1), sa1);

          float32x4_t sq2 = vdupq_n_f32(0.0f), sa2 = vdupq_n_f32(0.0f);
          DotU8x16WithActSumNeon(
              vorrq_u8(vshrq_n_u8(raw0, 4), vandq_u8(vtstq_u8(qh0, vu2), bit16)),
              xb + j + 32, sq2, sa2);
          DotU8x16WithActSumNeon(
              vorrq_u8(vshrq_n_u8(raw1, 4), vandq_u8(vtstq_u8(qh1, vu2), bit16)),
              xb + j + 48, sq2, sa2);
          acc = vfmaq_f32(acc, vdupq_n_f32(d2), sq2);
          acc = vfmsq_f32(acc, vdupq_n_f32(m2), sa2);

          ql += 32;
          is += 2;
          u1 = static_cast<uint8_t>(u1 << 2);
          u2 = static_cast<uint8_t>(u2 << 2);
        }
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantKBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q5_K, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::Q6_K: {
      const auto* blocks = static_cast<const BlockQ6_K*>(weight_row);
      const size_t full = k_elems / kQuantKBlockSize;
      const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
      const uint8x16_t mask_30 = vdupq_n_u8(0x30);
      const int8x16_t bias32 = vdupq_n_s8(32);
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (size_t b = 0; b < full; ++b) {
        const BlockQ6_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        const float* xb = act_row + b * kQuantKBlockSize;
        for (size_t n = 0; n < kQuantKBlockSize; n += 128u) {
          for (size_t is = 0; is < 2u; ++is) {
            const size_t off = is * 16u;
            const uint8x16_t ql0 = vld1q_u8(ql + off);
            const uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
            const uint8x16_t qhv = vld1q_u8(qh + off);

            const uint8x16_t h1 = vandq_u8(vshlq_n_u8(qhv, 4), mask_30);
            const uint8x16_t h2 = vandq_u8(vshlq_n_u8(qhv, 2), mask_30);
            const uint8x16_t h3 = vandq_u8(qhv, mask_30);
            const uint8x16_t h4 = vandq_u8(vshrq_n_u8(qhv, 2), mask_30);

            const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), h1)), bias32);
            const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), h2)), bias32);
            const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), h3)), bias32);
            const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), h4)), bias32);

            const float* xn = xb + n + off;
            acc = vfmaq_f32(acc, vdupq_n_f32(d * static_cast<float>(sc[is + 0])), DotS8x16Neon(q1, xn + 0));
            acc = vfmaq_f32(acc, vdupq_n_f32(d * static_cast<float>(sc[is + 2])), DotS8x16Neon(q2, xn + 32));
            acc = vfmaq_f32(acc, vdupq_n_f32(d * static_cast<float>(sc[is + 4])), DotS8x16Neon(q3, xn + 64));
            acc = vfmaq_f32(acc, vdupq_n_f32(d * static_cast<float>(sc[is + 6])), DotS8x16Neon(q4, xn + 96));
          }
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      float total = vaddvq_f32(acc);
      const size_t done = full * kQuantKBlockSize;
      if (done < k_elems) {
        total += VecDotToF32Scalar(DataType::Q6_K, blocks + full, act_row + done, k_elems - done);
      }
      return total;
    }
    case DataType::F16: {
      const auto* w = static_cast<const uint16_t*>(weight_row);
      float32x4_t acc0 = vdupq_n_f32(0.0f);
      float32x4_t acc1 = vdupq_n_f32(0.0f);
      size_t i = 0;
      for (; i + 8u <= k_elems; i += 8u) {
        acc0 = vfmaq_f32(acc0, LoadF16x4Neon(w + i), vld1q_f32(act_row + i));
        acc1 = vfmaq_f32(acc1, LoadF16x4Neon(w + i + 4), vld1q_f32(act_row + i + 4));
      }
      return vaddvq_f32(vaddq_f32(acc0, acc1)) +
             VecDotToF32Scalar(DataType::F16, w + i, act_row + i, k_elems - i);
    }
    case DataType::Q2_K:
      return VecDotBlocks256Neon<BlockQ2_K>(weight_type, weight_row, act_row, k_elems);
    case DataType::Q3_K:
      return VecDotBlocks256Neon<BlockQ3_K>(weight_type, weight_row, act_row, k_elems);
    case DataType::IQ4_XS:
      return VecDotBlocks256Neon<BlockIQ4_XS>(weight_type, weight_row, act_row, k_elems);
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
        using Block = std::remove_const_t<std::remove_pointer_t<decltype(block)>>;
        return VecDotBlocks256Neon<Block>(weight_type, weight_row, act_row, k_elems);
      });
    case DataType::IQ4_NL:
      return VecDotLookup32Neon<BlockIQ4_NL>(weight_type, weight_row, act_row, k_elems);
    case DataType::MXFP4:
      return VecDotLookup32Neon<BlockMXFP4>(weight_type, weight_row, act_row, k_elems);
    case DataType::I32:
      return VecDotToF32Scalar(weight_type, weight_row, act_row, k_elems);
  }
  return 0.0f;
}

inline void VecScaleAddNeon(DataType row_type, const void* row, float weight, float keep, float* acc,
                            size_t n_elems) noexcept {
  const auto add4 = [&](float32x4_t values, float w, float* a) {
    vst1q_f32(a, vfmaq_n_f32(vmulq_n_f32(vld1q_f32(a), keep), values, w));
  };
  const auto add_s8x16 = [&](int8x16_t q, float w, float* a) {
    const int16x8_t lo = vmovl_s8(vget_low_s8(q));
    const int16x8_t hi = vmovl_s8(vget_high_s8(q));
    add4(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), w, a);
    add4(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), w, a + 4);
    add4(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), w, a + 8);
    add4(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), w, a + 12);
  };

  size_t done = 0;
  const uint8_t* rest = static_cast<const uint8_t*>(row);
  if (row_type == DataType::F16) {
    const auto* v = static_cast<const uint16_t*>(row);
    for (; done + 4u <= n_elems; done += 4u) add4(LoadF16x4Neon(v + done), weight, acc + done);
    rest += done * sizeof(uint16_t);
  } else if (row_type == DataType::Q8_0) {
    const auto* blocks = static_cast<const BlockQ8_0*>(row);
    for (; done + kQuantBlockSize <= n_elems; done += kQuantBlockSize, ++blocks) {
      const float w = weight * Fp16ToFp32(blocks->d);
      add_s8x16(vld1q_s8(blocks->qs), w, acc + done);
      add_s8x16(vld1q_s8(blocks->qs + 16), w, acc + done + 16);
    }
    rest = reinterpret_cast<const uint8_t*>(blocks);
  } else if (row_type == DataType::Q4_0) {
    const auto* blocks = static_cast<const BlockQ4_0*>(row);
    for (; done + kQuantBlockSize <= n_elems; done += kQuantBlockSize, ++blocks) {
      const float w = weight * Fp16ToFp32(blocks->d);
      const uint8x16_t raw = vld1q_u8(blocks->qs);
      const int8x16_t bias = vdupq_n_s8(8);
      add_s8x16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F))), bias), w, acc + done);
      add_s8x16(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias), w, acc + done + 16);
    }
    rest = reinterpret_cast<const uint8_t*>(blocks);
  }
  if (done < n_elems) VecScaleAddScalar(row_type, rest, weight, keep, acc + done, n_elems - done);
}

}  // namespace litenpu::core::detail

#endif
