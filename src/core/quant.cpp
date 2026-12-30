#include "core/quant.hpp"

#include "core/quant_iq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(LITENPU_HAS_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include "core/quant_int8_neon.hpp"
#include "core/quant_simd_neon.hpp"
#if defined(LITENPU_HAS_DOTPROD_DISPATCH) && defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

namespace litenpu::core {

float Fp16ToFp32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
  uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
  uint32_t bits = 0;

  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal FP16 -> normalized FP32
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

uint16_t Fp32ToFp16(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));

  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;

  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    // Inf or NaN
    if (mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp <= 0) {
    if (exp < -10) {
      return sign;
    }
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t rounded = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (rounded & 1u) != 0)) {
      ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }

  // Round-to-nearest-even
  const uint32_t round_bit = 0x00001000u;
  uint32_t rounded_mant = mant + round_bit;
  int32_t out_exp = exp;
  if ((rounded_mant & 0x00800000u) != 0) {
    rounded_mant = 0;
    ++out_exp;
    if (out_exp >= 31) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(out_exp) << 10) |
                               (rounded_mant >> 13));
}

float Bf16ToFp32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

uint16_t Fp32ToBf16(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding = 0x00007FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

void QuantizeF32ToF16(const float* src, uint16_t* dst, size_t n_elems) noexcept {
  for (size_t i = 0; i < n_elems; ++i) {
    dst[i] = Fp32ToFp16(src[i]);
  }
}

void QuantizeF32ToBf16(const float* src, uint16_t* dst, size_t n_elems) noexcept {
  for (size_t i = 0; i < n_elems; ++i) {
    dst[i] = Fp32ToBf16(src[i]);
  }
}

void QuantizeF32ToQ8_0(const float* src, BlockQ8_0* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    const size_t base = b * kQuantBlockSize;
    float amax = 0.0f;
    for (size_t j = 0; j < kQuantBlockSize; ++j) {
      const float v = (base + j < n_elems) ? src[base + j] : 0.0f;
      amax = std::max(amax, std::fabs(v));
    }
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    dst[b].d = Fp32ToFp16(d);
    for (size_t j = 0; j < kQuantBlockSize; ++j) {
      const float v = (base + j < n_elems) ? src[base + j] : 0.0f;
      int32_t q = static_cast<int32_t>(std::lrint(v * id));
      q = std::clamp(q, -127, 127);
      dst[b].qs[j] = static_cast<int8_t>(q);
    }
  }
}

void QuantizeF32ToQ4_0(const float* src, BlockQ4_0* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    const size_t base = b * kQuantBlockSize;
    float max_val = 0.0f;
    float amax = 0.0f;
    for (size_t j = 0; j < kQuantBlockSize; ++j) {
      const float v = (base + j < n_elems) ? src[base + j] : 0.0f;
      if (std::fabs(v) > amax) {
        amax = std::fabs(v);
        max_val = v;
      }
    }
    const float d = max_val / -8.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst[b].d = Fp32ToFp16(d);
    for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
      const float v0 = (base + j < n_elems) ? src[base + j] : 0.0f;
      const float v1 = (base + j + 16 < n_elems) ? src[base + j + 16] : 0.0f;
      int32_t q0 = static_cast<int32_t>(std::trunc(v0 * id + 8.5f));
      int32_t q1 = static_cast<int32_t>(std::trunc(v1 * id + 8.5f));
      q0 = std::clamp(q0, 0, 15);
      q1 = std::clamp(q1, 0, 15);
      dst[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

void QuantizeF32ToQ4_1(const float* src, BlockQ4_1* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    const size_t base = b * kQuantBlockSize;
    float vmin = std::numeric_limits<float>::max();
    float vmax = std::numeric_limits<float>::lowest();
    for (size_t j = 0; j < kQuantBlockSize; ++j) {
      const float v = (base + j < n_elems) ? src[base + j] : 0.0f;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    const float d = (vmax - vmin) / 15.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst[b].d = Fp32ToFp16(d);
    dst[b].m = Fp32ToFp16(vmin);
    for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
      const float v0 = (base + j < n_elems) ? src[base + j] : 0.0f;
      const float v1 = (base + j + 16 < n_elems) ? src[base + j + 16] : 0.0f;
      const int32_t q0 = std::clamp(static_cast<int32_t>(std::lrint((v0 - vmin) * id)), 0, 15);
      const int32_t q1 = std::clamp(static_cast<int32_t>(std::lrint((v1 - vmin) * id)), 0, 15);
      dst[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

void QuantizeF32ToQ5_0(const float* src, BlockQ5_0* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    const size_t base = b * kQuantBlockSize;
    float max_val = 0.0f;
    float amax = 0.0f;
    for (size_t j = 0; j < kQuantBlockSize; ++j) {
      const float v = (base + j < n_elems) ? src[base + j] : 0.0f;
      if (std::fabs(v) > amax) {
        amax = std::fabs(v);
        max_val = v;
      }
    }
    const float d = max_val / -16.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst[b].d = Fp32ToFp16(d);
    uint32_t qh = 0;
    for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
      const float v0 = (base + j < n_elems) ? src[base + j] : 0.0f;
      const float v1 = (base + j + 16 < n_elems) ? src[base + j + 16] : 0.0f;
      const uint32_t q0 = static_cast<uint32_t>(
          std::clamp(static_cast<int32_t>(std::trunc(v0 * id + 16.5f)), 0, 31));
      const uint32_t q1 = static_cast<uint32_t>(
          std::clamp(static_cast<int32_t>(std::trunc(v1 * id + 16.5f)), 0, 31));
      dst[b].qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
      qh |= ((q0 & 0x10u) >> 4) << j;
      qh |= ((q1 & 0x10u) >> 4) << (j + 16);
    }
    std::memcpy(dst[b].qh, &qh, sizeof(qh));
  }
}

void QuantizeF32ToQ5_1(const float* src, BlockQ5_1* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    const size_t base = b * kQuantBlockSize;
    float vmin = std::numeric_limits<float>::max();
    float vmax = std::numeric_limits<float>::lowest();
    for (size_t j = 0; j < kQuantBlockSize; ++j) {
      const float v = (base + j < n_elems) ? src[base + j] : 0.0f;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    const float d = (vmax - vmin) / 31.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst[b].d = Fp32ToFp16(d);
    dst[b].m = Fp32ToFp16(vmin);
    uint32_t qh = 0;
    for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
      const float v0 = (base + j < n_elems) ? src[base + j] : 0.0f;
      const float v1 = (base + j + 16 < n_elems) ? src[base + j + 16] : 0.0f;
      const uint32_t q0 = static_cast<uint32_t>(
          std::clamp(static_cast<int32_t>(std::lrint((v0 - vmin) * id)), 0, 31));
      const uint32_t q1 = static_cast<uint32_t>(
          std::clamp(static_cast<int32_t>(std::lrint((v1 - vmin) * id)), 0, 31));
      dst[b].qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
      qh |= ((q0 & 0x10u) >> 4) << j;
      qh |= ((q1 & 0x10u) >> 4) << (j + 16);
    }
    std::memcpy(dst[b].qh, &qh, sizeof(qh));
  }
}

namespace {

inline void GetScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
  if (j < 4) {
    d = static_cast<uint8_t>(q[j] & 63u);
    m = static_cast<uint8_t>(q[j + 4] & 63u);
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline void PackScaleMinK4(const uint8_t sc[8], const uint8_t mn[8], uint8_t out[12]) noexcept {
  for (int j = 0; j < 4; ++j) {
    out[j] = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
    out[j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
    out[j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
  }
}

}  // namespace

void QuantizeF32ToQ4_K(const float* src, BlockQ4_K* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    BlockQ4_K& blk = dst[b];
    std::memset(&blk, 0, sizeof(blk));
    const size_t base = b * kQuantKBlockSize;

    float sub_scales[8] = {};
    float sub_mins[8] = {};
    float max_scale = 0.0f;
    float max_min = 0.0f;

    for (int j = 0; j < 8; ++j) {
      float vmin = 0.0f;
      float vmax = 0.0f;
      for (int l = 0; l < 32; ++l) {
        const size_t idx = base + static_cast<size_t>(j * 32 + l);
        const float v = (idx < n_elems) ? src[idx] : 0.0f;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
      }
      sub_scales[j] = (vmax - vmin) / 15.0f;
      sub_mins[j] = -vmin;
      if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
      if (sub_mins[j] > max_min) max_min = sub_mins[j];
    }

    const float d = max_scale / 63.0f;
    const float dmin = max_min / 63.0f;
    blk.d = Fp32ToFp16(d);
    blk.dmin = Fp32ToFp16(dmin);
    const float d_eff = Fp16ToFp32(blk.d);
    const float dmin_eff = Fp16ToFp32(blk.dmin);

    uint8_t sc[8] = {};
    uint8_t mn[8] = {};
    for (int j = 0; j < 8; ++j) {
      const int32_t qs = (d_eff > 0.0f) ? static_cast<int32_t>(std::lrint(sub_scales[j] / d_eff)) : 0;
      const int32_t qm = (dmin_eff > 0.0f) ? static_cast<int32_t>(std::lrint(sub_mins[j] / dmin_eff)) : 0;
      sc[j] = static_cast<uint8_t>(std::clamp(qs, 0, 63));
      mn[j] = static_cast<uint8_t>(std::clamp(qm, 0, 63));
    }
    PackScaleMinK4(sc, mn, blk.scales);

    for (int chunk = 0; chunk < 4; ++chunk) {
      const int is0 = chunk * 2;
      const int is1 = chunk * 2 + 1;
      const float d1 = d_eff * static_cast<float>(sc[is0]);
      const float m1 = dmin_eff * static_cast<float>(mn[is0]);
      const float d2 = d_eff * static_cast<float>(sc[is1]);
      const float m2 = dmin_eff * static_cast<float>(mn[is1]);
      const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
      const float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;

      for (int l = 0; l < 32; ++l) {
        const size_t idx0 = base + static_cast<size_t>(chunk * 64 + l);
        const size_t idx1 = base + static_cast<size_t>(chunk * 64 + 32 + l);
        const float v0 = (idx0 < n_elems) ? src[idx0] : 0.0f;
        const float v1 = (idx1 < n_elems) ? src[idx1] : 0.0f;
        const int32_t q0 = std::clamp(static_cast<int32_t>(std::lrint((v0 + m1) * id1)), 0, 15);
        const int32_t q1 = std::clamp(static_cast<int32_t>(std::lrint((v1 + m2) * id2)), 0, 15);
        blk.qs[chunk * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4));
      }
    }
  }
}

void QuantizeF32ToQ5_K(const float* src, BlockQ5_K* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    BlockQ5_K& blk = dst[b];
    std::memset(&blk, 0, sizeof(blk));
    const size_t base = b * kQuantKBlockSize;

    float sub_scales[8] = {};
    float sub_mins[8] = {};
    float max_scale = 0.0f;
    float max_min = 0.0f;

    for (int j = 0; j < 8; ++j) {
      float vmin = 0.0f;
      float vmax = 0.0f;
      for (int l = 0; l < 32; ++l) {
        const size_t idx = base + static_cast<size_t>(j * 32 + l);
        const float v = (idx < n_elems) ? src[idx] : 0.0f;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
      }
      sub_scales[j] = (vmax - vmin) / 31.0f;
      sub_mins[j] = -vmin;
      if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
      if (sub_mins[j] > max_min) max_min = sub_mins[j];
    }

    const float d = max_scale / 63.0f;
    const float dmin = max_min / 63.0f;
    blk.d = Fp32ToFp16(d);
    blk.dmin = Fp32ToFp16(dmin);
    const float d_eff = Fp16ToFp32(blk.d);
    const float dmin_eff = Fp16ToFp32(blk.dmin);

    uint8_t sc[8] = {};
    uint8_t mn[8] = {};
    for (int j = 0; j < 8; ++j) {
      const int32_t qs = (d_eff > 0.0f) ? static_cast<int32_t>(std::lrint(sub_scales[j] / d_eff)) : 0;
      const int32_t qm = (dmin_eff > 0.0f) ? static_cast<int32_t>(std::lrint(sub_mins[j] / dmin_eff)) : 0;
      sc[j] = static_cast<uint8_t>(std::clamp(qs, 0, 63));
      mn[j] = static_cast<uint8_t>(std::clamp(qm, 0, 63));
    }
    PackScaleMinK4(sc, mn, blk.scales);

    uint8_t u1 = 1u;
    uint8_t u2 = 2u;
    for (int chunk = 0; chunk < 4; ++chunk) {
      const int is0 = chunk * 2;
      const int is1 = chunk * 2 + 1;
      const float d1 = d_eff * static_cast<float>(sc[is0]);
      const float m1 = dmin_eff * static_cast<float>(mn[is0]);
      const float d2 = d_eff * static_cast<float>(sc[is1]);
      const float m2 = dmin_eff * static_cast<float>(mn[is1]);
      const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
      const float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;

      for (int l = 0; l < 32; ++l) {
        const size_t idx0 = base + static_cast<size_t>(chunk * 64 + l);
        const size_t idx1 = base + static_cast<size_t>(chunk * 64 + 32 + l);
        const float v0 = (idx0 < n_elems) ? src[idx0] : 0.0f;
        const float v1 = (idx1 < n_elems) ? src[idx1] : 0.0f;
        const int32_t q0 = std::clamp(static_cast<int32_t>(std::lrint((v0 + m1) * id1)), 0, 31);
        const int32_t q1 = std::clamp(static_cast<int32_t>(std::lrint((v1 + m2) * id2)), 0, 31);
        blk.qs[chunk * 32 + l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        if ((q0 & 0x10) != 0) blk.qh[l] |= u1;
        if ((q1 & 0x10) != 0) blk.qh[l] |= u2;
      }
      u1 = static_cast<uint8_t>(u1 << 2);
      u2 = static_cast<uint8_t>(u2 << 2);
    }
  }
}

void QuantizeF32ToQ6_K(const float* src, BlockQ6_K* dst, size_t n_elems) noexcept {
  const size_t n_blocks = (n_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
  for (size_t b = 0; b < n_blocks; ++b) {
    BlockQ6_K& blk = dst[b];
    std::memset(&blk, 0, sizeof(blk));
    const size_t base = b * kQuantKBlockSize;

    float sub_scales[16] = {};
    float max_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
      float amax = 0.0f;
      for (int l = 0; l < 16; ++l) {
        const size_t idx = base + static_cast<size_t>(ib * 16 + l);
        const float v = (idx < n_elems) ? src[idx] : 0.0f;
        amax = std::max(amax, std::fabs(v));
      }
      sub_scales[ib] = amax / 31.0f;
      if (sub_scales[ib] > max_scale) max_scale = sub_scales[ib];
    }

    const float d = max_scale / 127.0f;
    blk.d = Fp32ToFp16(d);
    const float d_eff = Fp16ToFp32(blk.d);

    uint8_t q_arr[256] = {};
    for (int ib = 0; ib < 16; ++ib) {
      const int32_t isc = (d_eff > 0.0f)
                              ? std::clamp(static_cast<int32_t>(std::lrint(sub_scales[ib] / d_eff)),
                                           -127,
                                           127)
                              : 0;
      blk.scales[ib] = static_cast<int8_t>(isc);
      const float eff = d_eff * static_cast<float>(isc);
      const float inv = (eff != 0.0f) ? (1.0f / eff) : 0.0f;
      for (int l = 0; l < 16; ++l) {
        const size_t idx = base + static_cast<size_t>(ib * 16 + l);
        const float v = (idx < n_elems) ? src[idx] : 0.0f;
        const int32_t q = std::clamp(static_cast<int32_t>(std::lrint(v * inv)) + 32, 0, 63);
        q_arr[ib * 16 + l] = static_cast<uint8_t>(q);
      }
    }

    for (int n = 0; n < 256; n += 128) {
      uint8_t* ql = blk.ql + (n / 2);
      uint8_t* qh = blk.qh + (n / 4);
      for (int l = 0; l < 32; ++l) {
        const uint8_t q1 = q_arr[n + l + 0];
        const uint8_t q2 = q_arr[n + l + 32];
        const uint8_t q3 = q_arr[n + l + 64];
        const uint8_t q4 = q_arr[n + l + 96];
        ql[l + 0] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
        ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
        qh[l] = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                     (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
      }
    }
  }
}

namespace {

// Unpacks 32 weights starting at element 32 * group of a row whose value is scale * w + min. The products are
// exact in double.
struct WeightGroup {
  int32_t w[32];
  double scale[2];  // for the first and last 16 weights
  double min[2];
};

WeightGroup UnpackWeightGroup(DataType dt, const void* row, size_t group) noexcept {
  WeightGroup g{};
  const auto nibble = [](const uint8_t* q, size_t i) { return (i < 16u) ? (q[i] & 0x0F) : (q[i - 16u] >> 4); };
  const auto bit = [](const uint8_t* q, size_t i) { return (q[i / 8u] >> (i % 8u)) & 1; };
  const auto unpack32 = [&](const auto& b, int offset) {
    g.scale[0] = g.scale[1] = static_cast<double>(Fp16ToFp32(b.d));
    for (size_t i = 0; i < 32u; ++i) g.w[i] = nibble(b.qs, i) + offset;
  };
  // Q4_K / Q5_K store the low nibbles of 32 weights, then the high nibbles, in the same 32 bytes.
  const auto unpack_k = [&](const auto& b, const uint8_t* qh) {
    const size_t j = group % 8u;
    uint64_t scales = 0;
    uint64_t mins = 0;
    UnpackScalesMinsK4(b.scales, scales, mins);
    g.scale[0] = g.scale[1] =
        static_cast<double>(Fp16ToFp32(b.d)) * static_cast<double>((scales >> (8u * j)) & 0xFFu);
    g.min[0] = g.min[1] = -static_cast<double>(Fp16ToFp32(b.dmin)) * static_cast<double>((mins >> (8u * j)) & 0xFFu);
    for (size_t i = 0; i < 32u; ++i) {
      g.w[i] = (b.qs[(j / 2u) * 32u + i] >> (4u * (j % 2u))) & 0x0F;
      if (qh != nullptr) g.w[i] |= ((qh[i] >> j) & 1) << 4;
    }
  };
  switch (dt) {
    case DataType::Q8_0: {
      const auto& b = static_cast<const BlockQ8_0*>(row)[group];
      g.scale[0] = g.scale[1] = static_cast<double>(Fp16ToFp32(b.d));
      for (size_t i = 0; i < 32u; ++i) g.w[i] = b.qs[i];
      break;
    }
    case DataType::Q4_0:
      unpack32(static_cast<const BlockQ4_0*>(row)[group], -8);
      break;
    case DataType::Q4_1: {
      const auto& b = static_cast<const BlockQ4_1*>(row)[group];
      unpack32(b, 0);
      g.min[0] = g.min[1] = static_cast<double>(Fp16ToFp32(b.m));
      break;
    }
    case DataType::Q5_0: {
      const auto& b = static_cast<const BlockQ5_0*>(row)[group];
      unpack32(b, -16);
      for (size_t i = 0; i < 32u; ++i) g.w[i] += bit(b.qh, i) << 4;
      break;
    }
    case DataType::Q5_1: {
      const auto& b = static_cast<const BlockQ5_1*>(row)[group];
      unpack32(b, 0);
      for (size_t i = 0; i < 32u; ++i) g.w[i] += bit(b.qh, i) << 4;
      g.min[0] = g.min[1] = static_cast<double>(Fp16ToFp32(b.m));
      break;
    }
    case DataType::Q4_K:
      unpack_k(static_cast<const BlockQ4_K*>(row)[group / 8u], nullptr);
      break;
    case DataType::Q5_K: {
      const auto& b = static_cast<const BlockQ5_K*>(row)[group / 8u];
      unpack_k(b, b.qh);
      break;
    }
    case DataType::Q6_K: {
      const auto& b = static_cast<const BlockQ6_K*>(row)[group / 8u];
      const size_t half = (group % 8u) / 4u;
      const size_t j = group % 4u;
      for (size_t i = 0; i < 32u; ++i) {
        const int lo = (b.ql[half * 64u + (j % 2u) * 32u + i] >> (4u * (j / 2u))) & 0x0F;
        const int hi = (b.qh[half * 32u + i] >> (2u * j)) & 3;
        g.w[i] = (lo | (hi << 4)) - 32;
      }
      const double d = static_cast<double>(Fp16ToFp32(b.d));
      g.scale[0] = d * b.scales[(group % 8u) * 2u];
      g.scale[1] = d * b.scales[(group % 8u) * 2u + 1u];
      break;
    }
    case DataType::Q2_K: {
      const auto& b = static_cast<const BlockQ2_K*>(row)[group / 8u];
      const size_t j = group % 8u;
      for (size_t i = 0; i < 32u; ++i) g.w[i] = (b.qs[(j / 4u) * 32u + i] >> (2u * (j % 4u))) & 3;
      for (size_t h = 0; h < 2u; ++h) {
        const uint8_t s = b.scales[2u * j + h];
        g.scale[h] = static_cast<double>(Fp16ToFp32(b.d)) * (s & 0x0F);
        g.min[h] = -static_cast<double>(Fp16ToFp32(b.dmin)) * (s >> 4);
      }
      break;
    }
    case DataType::Q3_K: {
      const auto& b = static_cast<const BlockQ3_K*>(row)[group / 8u];
      const size_t j = group % 8u;
      for (size_t i = 0; i < 32u; ++i) {
        const int lo = (b.qs[(j / 4u) * 32u + i] >> (2u * (j % 4u))) & 3;
        g.w[i] = (lo | (((b.hmask[i] >> j) & 1) << 2)) - 4;
      }
      for (size_t h = 0; h < 2u; ++h) {
        g.scale[h] = static_cast<double>(Fp16ToFp32(b.d)) * Q3KScale(b, 2u * j + h);
      }
      break;
    }
    case DataType::IQ4_NL: {
      const auto& b = static_cast<const BlockIQ4_NL*>(row)[group];
      g.scale[0] = g.scale[1] = static_cast<double>(Fp16ToFp32(b.d));
      for (size_t i = 0; i < 32u; ++i) g.w[i] = kIq4Levels[nibble(b.qs, i)];
      break;
    }
    case DataType::MXFP4: {
      const auto& b = static_cast<const BlockMXFP4*>(row)[group];
      g.scale[0] = g.scale[1] = static_cast<double>(Mxfp4Scale(b));
      for (size_t i = 0; i < 32u; ++i) g.w[i] = kMxfp4Levels[nibble(b.qs, i)];
      break;
    }
    case DataType::IQ4_XS: {
      const auto& b = static_cast<const BlockIQ4_XS*>(row)[group / 8u];
      const size_t j = group % 8u;
      g.scale[0] = g.scale[1] = static_cast<double>(Fp16ToFp32(b.d)) * Iq4XsScale(b, j);
      for (size_t i = 0; i < 32u; ++i) g.w[i] = kIq4Levels[nibble(b.qs + 16u * j, i)];
      break;
    }
    case DataType::IQ1_S:
    case DataType::IQ1_M:
    case DataType::IQ2_XXS:
    case DataType::IQ2_XS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ3_S:
    case DataType::TQ1_0:
    case DataType::TQ2_0:
      (void)VisitIqBlock(dt, false, [&](auto* type) {
        const auto& b = static_cast<decltype(type)>(row)[group / 8u];
        uint64_t words[4];
        float scale[2];
        UnpackIqGroup(b, Fp16ToFp32(IqScaleBits(b)), group % 8u, words, scale);
        int8_t w[32];
        std::memcpy(w, words, sizeof(w));
        for (size_t i = 0; i < 32u; ++i) g.w[i] = w[i];
        g.scale[0] = static_cast<double>(scale[0]);
        g.scale[1] = static_cast<double>(scale[1]);
        return true;
      });
      break;
    default:
      break;
  }
  return g;
}

}  // namespace

void DequantizeRowToF32(DataType dt, const void* src, float* dst, size_t n_elems) noexcept {
  switch (dt) {
    case DataType::F32: {
      std::memcpy(dst, src, n_elems * sizeof(float));
      return;
    }
    case DataType::F16: {
      const auto* s = static_cast<const uint16_t*>(src);
      for (size_t i = 0; i < n_elems; ++i) {
        dst[i] = Fp16ToFp32(s[i]);
      }
      return;
    }
    case DataType::BF16: {
      const auto* s = static_cast<const uint16_t*>(src);
      for (size_t i = 0; i < n_elems; ++i) {
        dst[i] = Bf16ToFp32(s[i]);
      }
      return;
    }
    case DataType::Q8_0: {
      const auto* blocks = static_cast<const BlockQ8_0*>(src);
      const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const size_t base = b * kQuantBlockSize;
        for (size_t j = 0; j < kQuantBlockSize && base + j < n_elems; ++j) {
          dst[base + j] = static_cast<float>(blocks[b].qs[j]) * d;
        }
      }
      return;
    }
    case DataType::Q4_0: {
      const auto* blocks = static_cast<const BlockQ4_0*>(src);
      const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const size_t base = b * kQuantBlockSize;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          const int32_t x0 = static_cast<int32_t>(packed & 0x0Fu) - 8;
          const int32_t x1 = static_cast<int32_t>(packed >> 4) - 8;
          if (base + j < n_elems) {
            dst[base + j] = static_cast<float>(x0) * d;
          }
          if (base + j + 16 < n_elems) {
            dst[base + j + 16] = static_cast<float>(x1) * d;
          }
        }
      }
      return;
    }
    case DataType::Q4_1: {
      const auto* blocks = static_cast<const BlockQ4_1*>(src);
      const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const float m = Fp16ToFp32(blocks[b].m);
        const size_t base = b * kQuantBlockSize;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          const int32_t x0 = static_cast<int32_t>(packed & 0x0Fu);
          const int32_t x1 = static_cast<int32_t>(packed >> 4);
          if (base + j < n_elems) {
            dst[base + j] = static_cast<float>(x0) * d + m;
          }
          if (base + j + 16 < n_elems) {
            dst[base + j + 16] = static_cast<float>(x1) * d + m;
          }
        }
      }
      return;
    }
    case DataType::Q5_0: {
      const auto* blocks = static_cast<const BlockQ5_0*>(src);
      const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        uint32_t qh = 0;
        std::memcpy(&qh, blocks[b].qh, sizeof(qh));
        const size_t base = b * kQuantBlockSize;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
          const int32_t x0 = static_cast<int32_t>((packed & 0x0Fu) | xh_0) - 16;
          const int32_t x1 = static_cast<int32_t>((packed >> 4) | xh_1) - 16;
          if (base + j < n_elems) {
            dst[base + j] = static_cast<float>(x0) * d;
          }
          if (base + j + 16 < n_elems) {
            dst[base + j + 16] = static_cast<float>(x1) * d;
          }
        }
      }
      return;
    }
    case DataType::Q5_1: {
      const auto* blocks = static_cast<const BlockQ5_1*>(src);
      const size_t n_blocks = (n_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const float m = Fp16ToFp32(blocks[b].m);
        uint32_t qh = 0;
        std::memcpy(&qh, blocks[b].qh, sizeof(qh));
        const size_t base = b * kQuantBlockSize;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
          const int32_t x0 = static_cast<int32_t>((packed & 0x0Fu) | xh_0);
          const int32_t x1 = static_cast<int32_t>((packed >> 4) | xh_1);
          if (base + j < n_elems) {
            dst[base + j] = static_cast<float>(x0) * d + m;
          }
          if (base + j + 16 < n_elems) {
            dst[base + j + 16] = static_cast<float>(x1) * d + m;
          }
        }
      }
      return;
    }
    case DataType::Q4_K: {
      const auto* blocks = static_cast<const BlockQ4_K*>(src);
      const size_t n_blocks = (n_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ4_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const float min = Fp16ToFp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const size_t base = b * kQuantKBlockSize;
        int is = 0;
        for (size_t j = 0; j < kQuantKBlockSize; j += 64) {
          uint8_t sc = 0;
          uint8_t m = 0;
          GetScaleMinK4(is + 0, blk.scales, sc, m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = min * static_cast<float>(m);
          GetScaleMinK4(is + 1, blk.scales, sc, m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = min * static_cast<float>(m);
          for (size_t l = 0; l < 32; ++l) {
            if (base + j + l < n_elems) {
              dst[base + j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
            }
          }
          for (size_t l = 0; l < 32; ++l) {
            if (base + j + 32 + l < n_elems) {
              dst[base + j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
            }
          }
          q += 32;
          is += 2;
        }
      }
      return;
    }
    case DataType::Q5_K: {
      const auto* blocks = static_cast<const BlockQ5_K*>(src);
      const size_t n_blocks = (n_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ5_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const float min = Fp16ToFp32(blk.dmin);
        const uint8_t* ql = blk.qs;
        const uint8_t* qh = blk.qh;
        const size_t base = b * kQuantKBlockSize;
        int is = 0;
        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        for (size_t j = 0; j < kQuantKBlockSize; j += 64) {
          uint8_t sc = 0;
          uint8_t m = 0;
          GetScaleMinK4(is + 0, blk.scales, sc, m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = min * static_cast<float>(m);
          GetScaleMinK4(is + 1, blk.scales, sc, m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = min * static_cast<float>(m);
          for (size_t l = 0; l < 32; ++l) {
            if (base + j + l < n_elems) {
              const uint8_t qv = static_cast<uint8_t>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
              dst[base + j + l] = d1 * static_cast<float>(qv) - m1;
            }
          }
          for (size_t l = 0; l < 32; ++l) {
            if (base + j + 32 + l < n_elems) {
              const uint8_t qv = static_cast<uint8_t>((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
              dst[base + j + 32 + l] = d2 * static_cast<float>(qv) - m2;
            }
          }
          ql += 32;
          is += 2;
          u1 = static_cast<uint8_t>(u1 << 2);
          u2 = static_cast<uint8_t>(u2 << 2);
        }
      }
      return;
    }
    case DataType::Q6_K: {
      const auto* blocks = static_cast<const BlockQ6_K*>(src);
      const size_t n_blocks = (n_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ6_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        const size_t base = b * kQuantKBlockSize;
        for (size_t n = 0; n < kQuantKBlockSize; n += 128) {
          for (size_t l = 0; l < 32; ++l) {
            const size_t is = l / 16;
            const int32_t q1 =
                static_cast<int32_t>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int32_t q2 =
                static_cast<int32_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int32_t q3 =
                static_cast<int32_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int32_t q4 =
                static_cast<int32_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            if (base + n + l + 0 < n_elems) {
              dst[base + n + l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            }
            if (base + n + l + 32 < n_elems) {
              dst[base + n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            }
            if (base + n + l + 64 < n_elems) {
              dst[base + n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            }
            if (base + n + l + 96 < n_elems) {
              dst[base + n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
          }
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return;
    }
    case DataType::Q2_K:
    case DataType::Q3_K:
    case DataType::IQ4_NL:
    case DataType::IQ4_XS:
    case DataType::IQ1_S:
    case DataType::IQ1_M:
    case DataType::IQ2_XXS:
    case DataType::IQ2_XS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ3_S:
    case DataType::TQ1_0:
    case DataType::TQ2_0:
    case DataType::MXFP4:
      for (size_t i = 0; i < n_elems; i += kQuantBlockSize) {
        const WeightGroup g = UnpackWeightGroup(dt, src, i / kQuantBlockSize);
        for (size_t j = 0; j < kQuantBlockSize && i + j < n_elems; ++j) {
          dst[i + j] = static_cast<float>(g.scale[j / 16u] * g.w[j] + g.min[j / 16u]);
        }
      }
      return;
    case DataType::I32: {
      const auto* s = static_cast<const int32_t*>(src);
      for (size_t i = 0; i < n_elems; ++i) {
        dst[i] = static_cast<float>(s[i]);
      }
      return;
    }
  }
}

bool QuantizeRowFromF32(DataType dt, const float* src, void* dst, size_t n_elems) noexcept {
  switch (dt) {
    case DataType::F32:
      std::memcpy(dst, src, n_elems * sizeof(float));
      return true;
    case DataType::F16:
      QuantizeF32ToF16(src, static_cast<uint16_t*>(dst), n_elems);
      return true;
    case DataType::BF16:
      QuantizeF32ToBf16(src, static_cast<uint16_t*>(dst), n_elems);
      return true;
    case DataType::Q8_0:
      QuantizeF32ToQ8_0(src, static_cast<BlockQ8_0*>(dst), n_elems);
      return true;
    case DataType::Q4_0:
      QuantizeF32ToQ4_0(src, static_cast<BlockQ4_0*>(dst), n_elems);
      return true;
    case DataType::Q4_1:
      QuantizeF32ToQ4_1(src, static_cast<BlockQ4_1*>(dst), n_elems);
      return true;
    case DataType::Q5_0:
      QuantizeF32ToQ5_0(src, static_cast<BlockQ5_0*>(dst), n_elems);
      return true;
    case DataType::Q5_1:
      QuantizeF32ToQ5_1(src, static_cast<BlockQ5_1*>(dst), n_elems);
      return true;
    case DataType::Q4_K:
      QuantizeF32ToQ4_K(src, static_cast<BlockQ4_K*>(dst), n_elems);
      return true;
    case DataType::Q5_K:
      QuantizeF32ToQ5_K(src, static_cast<BlockQ5_K*>(dst), n_elems);
      return true;
    case DataType::Q6_K:
      QuantizeF32ToQ6_K(src, static_cast<BlockQ6_K*>(dst), n_elems);
      return true;
    case DataType::Q2_K:
    case DataType::Q3_K:
    case DataType::IQ4_NL:
    case DataType::IQ4_XS:
    case DataType::IQ1_S:
    case DataType::IQ1_M:
    case DataType::IQ2_XXS:
    case DataType::IQ2_XS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ3_S:
    case DataType::TQ1_0:
    case DataType::TQ2_0:
    case DataType::MXFP4:
    case DataType::I32:
      return false;
  }
  return false;
}

float VecDotToF32Scalar(DataType weight_type,
                        const void* weight_row,
                        const float* act_row,
                        size_t k_elems) noexcept {
  double acc = 0.0;
  switch (weight_type) {
    case DataType::F32: {
      const auto* w = static_cast<const float*>(weight_row);
      for (size_t i = 0; i < k_elems; ++i) {
        acc += static_cast<double>(w[i]) * static_cast<double>(act_row[i]);
      }
      return static_cast<float>(acc);
    }
    case DataType::F16: {
      const auto* w = static_cast<const uint16_t*>(weight_row);
      for (size_t i = 0; i < k_elems; ++i) {
        acc += static_cast<double>(Fp16ToFp32(w[i])) * static_cast<double>(act_row[i]);
      }
      return static_cast<float>(acc);
    }
    case DataType::BF16: {
      const auto* w = static_cast<const uint16_t*>(weight_row);
      for (size_t i = 0; i < k_elems; ++i) {
        acc += static_cast<double>(Bf16ToFp32(w[i])) * static_cast<double>(act_row[i]);
      }
      return static_cast<float>(acc);
    }
    case DataType::Q8_0: {
      const auto* blocks = static_cast<const BlockQ8_0*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const size_t base = b * kQuantBlockSize;
        float block_sum = 0.0f;
        for (size_t j = 0; j < kQuantBlockSize && base + j < k_elems; ++j) {
          block_sum += static_cast<float>(blocks[b].qs[j]) * act_row[base + j];
        }
        acc += static_cast<double>(d) * static_cast<double>(block_sum);
      }
      return static_cast<float>(acc);
    }
    case DataType::Q4_0: {
      const auto* blocks = static_cast<const BlockQ4_0*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        const size_t base = b * kQuantBlockSize;
        float block_sum = 0.0f;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          const int32_t x0 = static_cast<int32_t>(packed & 0x0Fu) - 8;
          const int32_t x1 = static_cast<int32_t>(packed >> 4) - 8;
          if (base + j < k_elems) {
            block_sum += static_cast<float>(x0) * act_row[base + j];
          }
          if (base + j + 16 < k_elems) {
            block_sum += static_cast<float>(x1) * act_row[base + j + 16];
          }
        }
        acc += static_cast<double>(d) * static_cast<double>(block_sum);
      }
      return static_cast<float>(acc);
    }
    case DataType::Q4_1: {
      const auto* blocks = static_cast<const BlockQ4_1*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const double d = static_cast<double>(Fp16ToFp32(blocks[b].d));
        const double m = static_cast<double>(Fp16ToFp32(blocks[b].m));
        const size_t base = b * kQuantBlockSize;
        double sum_q = 0.0;
        double sum_a = 0.0;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          if (base + j < k_elems) {
            const double a0 = static_cast<double>(act_row[base + j]);
            sum_q += static_cast<double>(packed & 0x0Fu) * a0;
            sum_a += a0;
          }
          if (base + j + 16 < k_elems) {
            const double a1 = static_cast<double>(act_row[base + j + 16]);
            sum_q += static_cast<double>(packed >> 4) * a1;
            sum_a += a1;
          }
        }
        acc += d * sum_q + m * sum_a;
      }
      return static_cast<float>(acc);
    }
    case DataType::Q5_0: {
      const auto* blocks = static_cast<const BlockQ5_0*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const float d = Fp16ToFp32(blocks[b].d);
        uint32_t qh = 0;
        std::memcpy(&qh, blocks[b].qh, sizeof(qh));
        const size_t base = b * kQuantBlockSize;
        float block_sum = 0.0f;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
          const int32_t x0 = static_cast<int32_t>((packed & 0x0Fu) | xh_0) - 16;
          const int32_t x1 = static_cast<int32_t>((packed >> 4) | xh_1) - 16;
          if (base + j < k_elems) {
            block_sum += static_cast<float>(x0) * act_row[base + j];
          }
          if (base + j + 16 < k_elems) {
            block_sum += static_cast<float>(x1) * act_row[base + j + 16];
          }
        }
        acc += static_cast<double>(d) * static_cast<double>(block_sum);
      }
      return static_cast<float>(acc);
    }
    case DataType::Q5_1: {
      const auto* blocks = static_cast<const BlockQ5_1*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantBlockSize - 1u) / kQuantBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const double d = static_cast<double>(Fp16ToFp32(blocks[b].d));
        const double m = static_cast<double>(Fp16ToFp32(blocks[b].m));
        uint32_t qh = 0;
        std::memcpy(&qh, blocks[b].qh, sizeof(qh));
        const size_t base = b * kQuantBlockSize;
        double sum_q = 0.0;
        double sum_a = 0.0;
        for (size_t j = 0; j < kQuantBlockSize / 2; ++j) {
          const uint8_t packed = blocks[b].qs[j];
          const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
          const uint32_t x0 = (packed & 0x0Fu) | xh_0;
          const uint32_t x1 = (packed >> 4) | xh_1;
          if (base + j < k_elems) {
            const double a0 = static_cast<double>(act_row[base + j]);
            sum_q += static_cast<double>(x0) * a0;
            sum_a += a0;
          }
          if (base + j + 16 < k_elems) {
            const double a1 = static_cast<double>(act_row[base + j + 16]);
            sum_q += static_cast<double>(x1) * a1;
            sum_a += a1;
          }
        }
        acc += d * sum_q + m * sum_a;
      }
      return static_cast<float>(acc);
    }
    case DataType::Q4_K: {
      const auto* blocks = static_cast<const BlockQ4_K*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ4_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const float min = Fp16ToFp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const size_t base = b * kQuantKBlockSize;
        int is = 0;
        for (size_t j = 0; j < kQuantKBlockSize; j += 64) {
          uint8_t sc = 0;
          uint8_t m = 0;
          GetScaleMinK4(is + 0, blk.scales, sc, m);
          const double d1 = static_cast<double>(d) * static_cast<double>(sc);
          const double m1 = static_cast<double>(min) * static_cast<double>(m);
          GetScaleMinK4(is + 1, blk.scales, sc, m);
          const double d2 = static_cast<double>(d) * static_cast<double>(sc);
          const double m2 = static_cast<double>(min) * static_cast<double>(m);

          double sum_q1 = 0.0;
          double sum_a1 = 0.0;
          for (size_t l = 0; l < 32; ++l) {
            const size_t idx = base + j + l;
            if (idx < k_elems) {
              const double a = static_cast<double>(act_row[idx]);
              sum_q1 += static_cast<double>(q[l] & 0x0Fu) * a;
              sum_a1 += a;
            }
          }
          acc += d1 * sum_q1 - m1 * sum_a1;

          double sum_q2 = 0.0;
          double sum_a2 = 0.0;
          for (size_t l = 0; l < 32; ++l) {
            const size_t idx = base + j + 32 + l;
            if (idx < k_elems) {
              const double a = static_cast<double>(act_row[idx]);
              sum_q2 += static_cast<double>(q[l] >> 4) * a;
              sum_a2 += a;
            }
          }
          acc += d2 * sum_q2 - m2 * sum_a2;

          q += 32;
          is += 2;
        }
      }
      return static_cast<float>(acc);
    }
    case DataType::Q5_K: {
      const auto* blocks = static_cast<const BlockQ5_K*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ5_K& blk = blocks[b];
        const float d = Fp16ToFp32(blk.d);
        const float min = Fp16ToFp32(blk.dmin);
        const uint8_t* ql = blk.qs;
        const uint8_t* qh = blk.qh;
        const size_t base = b * kQuantKBlockSize;
        int is = 0;
        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        for (size_t j = 0; j < kQuantKBlockSize; j += 64) {
          uint8_t sc = 0;
          uint8_t m = 0;
          GetScaleMinK4(is + 0, blk.scales, sc, m);
          const double d1 = static_cast<double>(d) * static_cast<double>(sc);
          const double m1 = static_cast<double>(min) * static_cast<double>(m);
          GetScaleMinK4(is + 1, blk.scales, sc, m);
          const double d2 = static_cast<double>(d) * static_cast<double>(sc);
          const double m2 = static_cast<double>(min) * static_cast<double>(m);

          double sum_q1 = 0.0;
          double sum_a1 = 0.0;
          for (size_t l = 0; l < 32; ++l) {
            const size_t idx = base + j + l;
            if (idx < k_elems) {
              const double a = static_cast<double>(act_row[idx]);
              const uint8_t qv = static_cast<uint8_t>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
              sum_q1 += static_cast<double>(qv) * a;
              sum_a1 += a;
            }
          }
          acc += d1 * sum_q1 - m1 * sum_a1;

          double sum_q2 = 0.0;
          double sum_a2 = 0.0;
          for (size_t l = 0; l < 32; ++l) {
            const size_t idx = base + j + 32 + l;
            if (idx < k_elems) {
              const double a = static_cast<double>(act_row[idx]);
              const uint8_t qv = static_cast<uint8_t>((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
              sum_q2 += static_cast<double>(qv) * a;
              sum_a2 += a;
            }
          }
          acc += d2 * sum_q2 - m2 * sum_a2;

          ql += 32;
          is += 2;
          u1 = static_cast<uint8_t>(u1 << 2);
          u2 = static_cast<uint8_t>(u2 << 2);
        }
      }
      return static_cast<float>(acc);
    }
    case DataType::Q6_K: {
      const auto* blocks = static_cast<const BlockQ6_K*>(weight_row);
      const size_t n_blocks = (k_elems + kQuantKBlockSize - 1u) / kQuantKBlockSize;
      for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ6_K& blk = blocks[b];
        const double d = static_cast<double>(Fp16ToFp32(blk.d));
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        const size_t base = b * kQuantKBlockSize;
        for (size_t n = 0; n < kQuantKBlockSize; n += 128) {
          for (size_t l = 0; l < 32; ++l) {
            const size_t is = l / 16;
            const int32_t q1 =
                static_cast<int32_t>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int32_t q2 =
                static_cast<int32_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int32_t q3 =
                static_cast<int32_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int32_t q4 =
                static_cast<int32_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            if (base + n + l + 0 < k_elems) {
              acc += d * static_cast<double>(sc[is + 0]) * static_cast<double>(q1) *
                     static_cast<double>(act_row[base + n + l + 0]);
            }
            if (base + n + l + 32 < k_elems) {
              acc += d * static_cast<double>(sc[is + 2]) * static_cast<double>(q2) *
                     static_cast<double>(act_row[base + n + l + 32]);
            }
            if (base + n + l + 64 < k_elems) {
              acc += d * static_cast<double>(sc[is + 4]) * static_cast<double>(q3) *
                     static_cast<double>(act_row[base + n + l + 64]);
            }
            if (base + n + l + 96 < k_elems) {
              acc += d * static_cast<double>(sc[is + 6]) * static_cast<double>(q4) *
                     static_cast<double>(act_row[base + n + l + 96]);
            }
          }
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return static_cast<float>(acc);
    }
    case DataType::Q2_K:
    case DataType::Q3_K:
    case DataType::IQ4_NL:
    case DataType::IQ4_XS:
    case DataType::IQ1_S:
    case DataType::IQ1_M:
    case DataType::IQ2_XXS:
    case DataType::IQ2_XS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ3_S:
    case DataType::TQ1_0:
    case DataType::TQ2_0:
    case DataType::MXFP4:
      for (size_t i = 0; i < k_elems; i += kQuantBlockSize) {
        const WeightGroup g = UnpackWeightGroup(weight_type, weight_row, i / kQuantBlockSize);
        for (size_t j = 0; j < kQuantBlockSize && i + j < k_elems; ++j) {
          acc += (g.scale[j / 16u] * g.w[j] + g.min[j / 16u]) * static_cast<double>(act_row[i + j]);
        }
      }
      return static_cast<float>(acc);
    case DataType::I32:
      return 0.0f;
  }
  return 0.0f;
}

namespace {

bool IsEnvFlagSet(const char* name) noexcept {
#if defined(_MSC_VER)
  char* env = nullptr;
  size_t len = 0;
  if (_dupenv_s(&env, &len, name) == 0 && env != nullptr) {
    const bool set = (env[0] == '1');
    std::free(env);
    return set;
  }
  return false;
#else
  const char* env = std::getenv(name);
  return env != nullptr && env[0] == '1';
#endif
}

enum class SimdKind : uint8_t {
  Scalar = 0,
  Avx2FmaF16c = 1,
  Arm64Neon = 2,
};

#if defined(LITENPU_HAS_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
bool DetectAvx2FmaF16c() noexcept {
  uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
  int regs[4] = {0, 0, 0, 0};
  __cpuid(regs, 0);
  if (regs[0] < 7) return false;
  __cpuid(regs, 1);
  eax = static_cast<uint32_t>(regs[0]);
  ebx = static_cast<uint32_t>(regs[1]);
  ecx = static_cast<uint32_t>(regs[2]);
  edx = static_cast<uint32_t>(regs[3]);
#else
  const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 7u) return false;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) return false;
#endif
  (void)eax;
  (void)ebx;
  (void)edx;
  // Require FMA (bit 12), OSXSAVE (bit 27), AVX (bit 28), F16C (bit 29).
  constexpr uint32_t kNeedEcx = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
  if ((ecx & kNeedEcx) != kNeedEcx) return false;

  // Verify OS saves XMM (bit 1) and YMM (bit 2) state via XGETBV(0).
#if defined(_MSC_VER)
  const uint64_t xcr0 = _xgetbv(0);
#else
  uint32_t xlo = 0, xhi = 0;
  __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xlo), "=d"(xhi) : "c"(0));
  const uint64_t xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
#endif
  if ((xcr0 & 0x6u) != 0x6u) return false;

#if defined(_MSC_VER)
  __cpuidex(regs, 7, 0);
  ebx = static_cast<uint32_t>(regs[1]);
#else
  if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) return false;
#endif
  // Require AVX2 (bit 5 of EBX in leaf 7 subleaf 0).
  return (ebx & (1u << 5)) != 0u;
}
#endif

SimdKind DetectSimdKind() noexcept {
  if (IsEnvFlagSet("LITENPU_DISABLE_SIMD")) {
    return SimdKind::Scalar;
  }
#if defined(LITENPU_HAS_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
  if (DetectAvx2FmaF16c()) {
    return SimdKind::Avx2FmaF16c;
  }
#elif defined(__aarch64__) || defined(_M_ARM64)
  return SimdKind::Arm64Neon;
#endif
  return SimdKind::Scalar;
}

SimdKind ActiveSimdKind() noexcept {
  static const SimdKind kActive = DetectSimdKind();
  return kActive;
}

#if defined(LITENPU_HAS_DOTPROD_DISPATCH)
bool HasDotProd() noexcept {
#if defined(__APPLE__)
  return true;  // every Apple silicon Mac has it
#else
  static const bool kHas = (getauxval(AT_HWCAP) & (1UL << 20)) != 0;  // HWCAP_ASIMDDP
  return kHas;
#endif
}
#endif

}  // namespace

bool Int8ActivationsEnabled() noexcept {
  static const bool kEnabled = !IsEnvFlagSet("LITENPU_DISABLE_INT8_ACT");
  return kEnabled;
}

void VecScaleAddScalar(DataType row_type, const void* row, float weight, float keep, float* acc,
                       size_t n_elems) noexcept {
  constexpr size_t kChunk = kQuantKBlockSize;  // whole blocks of every type
  float values[kChunk];
  const auto* bytes = static_cast<const uint8_t*>(row);
  for (size_t begin = 0; begin < n_elems; begin += kChunk) {
    const size_t n = std::min(kChunk, n_elems - begin);
    DequantizeRowToF32(row_type, bytes, values, n);
    for (size_t i = 0; i < n; ++i) acc[begin + i] = acc[begin + i] * keep + values[i] * weight;
    bytes += ComputeRowBytes(row_type, kChunk);
  }
}

void VecScaleAdd(DataType row_type, const void* row, float weight, float keep, float* acc, size_t n_elems) noexcept {
  switch (ActiveSimdKind()) {
#if defined(LITENPU_HAS_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
    case SimdKind::Avx2FmaF16c:
      return VecScaleAddAvx2(row_type, row, weight, keep, acc, n_elems);
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    case SimdKind::Arm64Neon:
      return detail::VecScaleAddNeon(row_type, row, weight, keep, acc, n_elems);
#endif
    default:
      return VecScaleAddScalar(row_type, row, weight, keep, acc, n_elems);
  }
}

bool UseInt8Activations(DataType weight_type, size_t k_elems) noexcept {
  switch (weight_type) {
    case DataType::Q8_0:
    case DataType::Q4_0:
    case DataType::Q4_1:
    case DataType::Q5_0:
    case DataType::Q5_1:
    case DataType::IQ4_NL:
    case DataType::MXFP4:
      return Int8ActivationsEnabled() && k_elems % kQuantBlockSize == 0;
    case DataType::Q4_K:
    case DataType::Q5_K:
    case DataType::Q6_K:
    case DataType::Q2_K:
    case DataType::Q3_K:
    case DataType::IQ4_XS:
    case DataType::IQ1_S:
    case DataType::IQ1_M:
    case DataType::IQ2_XXS:
    case DataType::IQ2_XS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ3_S:
    case DataType::TQ1_0:
    case DataType::TQ2_0:
      return Int8ActivationsEnabled() && k_elems % kQuantKBlockSize == 0;
    default:
      return false;
  }
}

void QuantizeInt8RowScalar(const float* src, size_t k_elems, int8_t* qs, float* scales, float* sums) noexcept {
  for (size_t b = 0; b < k_elems / kQuantBlockSize; ++b) {
    const float* x = src + b * kQuantBlockSize;
    float max_abs = 0.0f;
    bool all_finite = true;
    for (size_t i = 0; i < kQuantBlockSize; ++i) {
      all_finite = all_finite && std::isfinite(x[i]);
      max_abs = std::max(max_abs, std::fabs(x[i]));
    }
    const Int8BlockScale s = ChooseInt8Scale(max_abs, all_finite);
    int32_t sum = 0;
    for (size_t i = 0; i < kQuantBlockSize; ++i) {
      const auto q = static_cast<int8_t>(s.usable ? std::nearbyint(x[i] * s.inverse) : 0.0f);
      qs[b * kQuantBlockSize + i] = q;
      sum += q;
    }
    scales[b] = s.scale;
    sums[b] = s.scale * static_cast<float>(sum);
  }
}

float VecDotInt8Scalar(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept {
  double acc = 0.0;
  for (size_t b = 0; b < k_elems / kQuantBlockSize; ++b) {
    const WeightGroup g = UnpackWeightGroup(weight_type, weight_row, b);
    int32_t dot[2] = {0, 0};
    int32_t sum[2] = {0, 0};
    for (size_t i = 0; i < kQuantBlockSize; ++i) {
      const int32_t a = act.qs[b * kQuantBlockSize + i];
      dot[i / 16u] += g.w[i] * a;
      sum[i / 16u] += a;
    }
    acc += static_cast<double>(act.scales[b]) *
           (g.scale[0] * dot[0] + g.scale[1] * dot[1] + g.min[0] * sum[0] + g.min[1] * sum[1]);
  }
  return static_cast<float>(acc);
}

void QuantizeInt8Row(const float* src, size_t k_elems, int8_t* qs, float* scales, float* sums) noexcept {
  switch (ActiveSimdKind()) {
#if defined(LITENPU_HAS_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
    case SimdKind::Avx2FmaF16c:
      return QuantizeInt8RowAvx2(src, k_elems, qs, scales, sums);
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    case SimdKind::Arm64Neon:
      return QuantizeInt8RowNeonImpl(src, k_elems, qs, scales, sums);
#endif
    default:
      return QuantizeInt8RowScalar(src, k_elems, qs, scales, sums);
  }
}

float VecDotInt8(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept {
  switch (ActiveSimdKind()) {
#if defined(LITENPU_HAS_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
    case SimdKind::Avx2FmaF16c:
      return VecDotInt8Avx2(weight_type, weight_row, act, k_elems);
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    case SimdKind::Arm64Neon:
#if defined(LITENPU_HAS_DOTPROD_DISPATCH)
      if (HasDotProd()) return VecDotInt8NeonDotProd(weight_type, weight_row, act, k_elems);
#endif
      return VecDotInt8Neon(weight_type, weight_row, act, k_elems);
#endif
    default:
      return VecDotInt8Scalar(weight_type, weight_row, act, k_elems);
  }
}

#if defined(__aarch64__) || defined(_M_ARM64)
float VecDotInt8Neon(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept {
  return VecDotInt8NeonImpl(weight_type, weight_row, act, k_elems);
}
#endif

const char* ActiveSimdBackendName() noexcept {
  switch (ActiveSimdKind()) {
    case SimdKind::Avx2FmaF16c:
      return "AVX2+FMA+F16C";
    case SimdKind::Arm64Neon:
#if defined(LITENPU_HAS_DOTPROD_DISPATCH)
      if (HasDotProd()) return "ARM64 NEON+DotProd";
#endif
      return "ARM64 NEON";
    case SimdKind::Scalar:
      return "Scalar";
  }
  return "Scalar";
}

float VecDotToF32(DataType weight_type,
                  const void* weight_row,
                  const float* act_row,
                  size_t k_elems) noexcept {
  switch (ActiveSimdKind()) {
#if defined(LITENPU_HAS_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
    case SimdKind::Avx2FmaF16c:
      return VecDotToF32Avx2(weight_type, weight_row, act_row, k_elems);
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    case SimdKind::Arm64Neon:
      return detail::VecDotToF32Neon(weight_type, weight_row, act_row, k_elems);
#endif
    default:
      return VecDotToF32Scalar(weight_type, weight_row, act_row, k_elems);
  }
}

}  // namespace litenpu::core
