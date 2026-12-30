#pragma once

// Unpacks Q2_K, Q3_K and IQ weights for the ARM64 kernels. Internal linkage, because
// quant_int8_neon.hpp is built twice (see there).

#include <arm_neon.h>

#include "core/quant.hpp"
#include "core/quant_iq.hpp"

namespace litenpu::core {
namespace {

// 256 weights as bytes: value = scale * w + min. There is one scale and one min per group of 32 or 16 weights, as in
// AvxWeights256.
struct NeonWeights256 {
  int8x16_t w[16];
  float scale[16];
  float min[16];  // only set for formats that have one
};

inline int8x16x2_t NeonIq4Lookup(const uint8_t* q, const int8_t* table = kIq4Levels) noexcept {
  const int8x16_t levels = vld1q_s8(table);
  const uint8x16_t raw = vld1q_u8(q);
  return {{vqtbl1q_s8(levels, vandq_u8(raw, vdupq_n_u8(0x0F))), vqtbl1q_s8(levels, vshrq_n_u8(raw, 4))}};
}

inline int8x16x2_t NeonLookup32(const BlockIQ4_NL& b) noexcept { return NeonIq4Lookup(b.qs); }
inline int8x16x2_t NeonLookup32(const BlockMXFP4& b) noexcept { return NeonIq4Lookup(b.qs, kMxfp4Levels); }
inline float NeonScale32(const BlockIQ4_NL& b) noexcept { return Fp16ToFp32(b.d); }
inline float NeonScale32(const BlockMXFP4& b) noexcept { return Mxfp4Scale(b); }

// The 2-bit fields of weights 16 * i to 16 * i + 15 of a block with 64 bytes of them.
inline int8x16_t NeonUnpack2Bits(const uint8_t* qs, size_t i) noexcept {
  const uint8x16_t raw = vld1q_u8(qs + (i / 8u) * 32u + (i % 2u) * 16u);
  const int8x16_t shift = vdupq_n_s8(static_cast<int8_t>(-static_cast<int>(2u * ((i / 2u) % 4u))));
  return vreinterpretq_s8_u8(vandq_u8(vshlq_u8(raw, shift), vdupq_n_u8(3)));
}

inline void NeonUnpack256(const BlockQ2_K& b, NeonWeights256& out) noexcept {
  const float d = Fp16ToFp32(b.d);
  const float dmin = Fp16ToFp32(b.dmin);
  for (size_t i = 0; i < 16u; ++i) {
    out.w[i] = NeonUnpack2Bits(b.qs, i);
    out.scale[i] = d * static_cast<float>(b.scales[i] & 0x0F);
    out.min[i] = -dmin * static_cast<float>(b.scales[i] >> 4);
  }
}

inline void NeonUnpack256(const BlockQ3_K& b, NeonWeights256& out) noexcept {
  const float d = Fp16ToFp32(b.d);
  for (size_t i = 0; i < 16u; ++i) {
    const uint8x16_t high = vld1q_u8(b.hmask + (i % 2u) * 16u);
    const uint8x16_t set = vtstq_u8(high, vdupq_n_u8(static_cast<uint8_t>(1u << (i / 2u))));
    // Subtract 4 where the high bit is clear.
    out.w[i] = vsubq_s8(NeonUnpack2Bits(b.qs, i), vreinterpretq_s8_u8(vbicq_u8(vdupq_n_u8(4), set)));
    out.scale[i] = d * static_cast<float>(Q3KScale(b, i));
  }
}

inline void NeonUnpack256(const BlockIQ4_XS& b, NeonWeights256& out) noexcept {
  const float d = Fp16ToFp32(b.d);
  for (size_t g = 0; g < 8u; ++g) {
    const int8x16x2_t w = NeonIq4Lookup(b.qs + 16u * g);
    out.w[2u * g] = w.val[0];
    out.w[2u * g + 1u] = w.val[1];
    out.scale[g] = d * static_cast<float>(Iq4XsScale(b, g));
  }
}

// The formats of quant_iq.hpp.
template <typename Block>
inline void NeonUnpack256(const Block& b, NeonWeights256& out) noexcept {
  const float d = Fp16ToFp32(IqScaleBits(b));
  for (size_t g = 0; g < 8u; ++g) {
    uint64_t w[4];
    UnpackIqGroup(b, d, g, w, out.scale + 2u * g);
    out.w[2u * g] = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(w[0]), vcreate_u64(w[1])));
    out.w[2u * g + 1u] = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(w[2]), vcreate_u64(w[3])));
  }
}

}  // namespace
}  // namespace litenpu::core
