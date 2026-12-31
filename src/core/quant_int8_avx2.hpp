#pragma once

// AVX2 int8 activation kernels, included only by quant_simd_avx2.cpp.
//
// Every format becomes groups of whole-number weights with a scale, and for unsigned weights an offset ("min"). The
// kernels add the products of a group as integers, and keep one floating-point total for each of the 8 or 16 groups in
// 256 weights. DotRow handles one token, DotHalfPanel four and DotPanel eight. They do the same floating-point operations in the same
// order, so a prompt gives bit-identical results however it is divided into batches.

#include <immintrin.h>

#include <cfloat>
#include <cstring>

#include "core/quant.hpp"
#include "core/quant_iq.hpp"

namespace litenpu::core {
namespace {

inline float HsumPs8(__m256 v) noexcept {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

inline float AvxHalfToFloat(uint16_t h) noexcept {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

// While generating, every weight is read from memory once per token. The hardware prefetcher stops at
// page boundaries, so fetch one page ahead. Prefetching an invalid address is harmless.
inline void PrefetchWeights(const void* block, size_t bytes) noexcept {
  const uintptr_t p = reinterpret_cast<uintptr_t>(block) + 4096u;
  for (size_t i = 0; i < bytes; i += 64u) _mm_prefetch(reinterpret_cast<const char*>(p + i), _MM_HINT_T0);
}

// 16 packed bytes -> 32 nibbles: low nibbles are elements 0-15, high nibbles are elements 16-31.
inline __m256i UnpackNibbles(const uint8_t* q) noexcept {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
  return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), _mm256_set1_epi8(0x0F));
}

// 32 bits -> 32 bytes holding 0x10 where the bit is set.
inline __m256i ExpandHighBits(const uint8_t* qh) noexcept {
  int32_t bits = 0;
  std::memcpy(&bits, qh, sizeof(bits));
  const __m256i shuf = _mm256_setr_epi64x(0, 0x0101010101010101LL, 0x0202020202020202LL, 0x0303030303030303LL);
  const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
  const __m256i bytes = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(bits), shuf), mask);
  return _mm256_and_si256(_mm256_cmpeq_epi8(bytes, mask), _mm256_set1_epi8(0x10));
}

// Weights 64 * j to 64 * j + 63 of a Q4_K or Q5_K block. high holds the block's high bits and moves on to the next 64.
template <bool kHasHighBits>
inline void Unpack64K(const uint8_t* qs, size_t j, __m256i& high, __m256i& q0, __m256i& q1) noexcept {
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + j * 32u));
  q0 = _mm256_and_si256(raw, mask_lo);
  q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
  if constexpr (kHasHighBits) {
    q0 = _mm256_or_si256(q0, _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(1)), 4));
    q1 = _mm256_or_si256(q1, _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(2)), 3));
    high = _mm256_srli_epi16(high, 2);
  }
}

template <typename Block>
inline __m256i HighBitsK(const Block& blk) noexcept {
  if constexpr (std::is_same_v<Block, BlockQ5_K>) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
  } else {
    return _mm256_setzero_si256();
  }
}

// Half of a Q6_K block: 128 signed 6-bit weights.
inline void Unpack128Q6K(const BlockQ6_K& blk, size_t half, __m256i w[4]) noexcept {
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  const __m256i mask_hi = _mm256_set1_epi8(0x30);
  const __m256i bias = _mm256_set1_epi8(32);
  const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64u));
  const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64u + 32u));
  const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh + half * 32u));
  w[0] = _mm256_or_si256(_mm256_and_si256(l0, mask_lo), _mm256_and_si256(_mm256_slli_epi16(h, 4), mask_hi));
  w[1] = _mm256_or_si256(_mm256_and_si256(l1, mask_lo), _mm256_and_si256(_mm256_slli_epi16(h, 2), mask_hi));
  w[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), mask_lo), _mm256_and_si256(h, mask_hi));
  w[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), mask_lo),
                         _mm256_and_si256(_mm256_srli_epi16(h, 2), mask_hi));
  for (size_t j = 0; j < 4u; ++j) w[j] = _mm256_sub_epi8(w[j], bias);
}

// 256 weights as bytes: value = scale * w + min. There is one scale and one min per group of 32 or 16 weights.
struct AvxWeights256 {
  __m256i w[8];
  alignas(32) float scale[16];
  alignas(32) float min[16];
};

inline __m256i Iq4Lookup(const uint8_t* q, const int8_t* table = kIq4Levels) noexcept {
  const __m256i levels = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(table)));
  return _mm256_shuffle_epi8(levels, UnpackNibbles(q));
}

// The 2-bit fields of 32 weights, for group g of a block with 64 bytes of them.
inline __m256i Unpack2Bits(const uint8_t* qs, size_t g) noexcept {
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (g / 4u) * 32u));
  return _mm256_and_si256(_mm256_srli_epi16(raw, static_cast<int>(2u * (g % 4u))), _mm256_set1_epi8(3));
}

inline void Unpack256(const BlockQ2_K& b, AvxWeights256& out) noexcept {
  const float d = AvxHalfToFloat(b.d);
  const float dmin = AvxHalfToFloat(b.dmin);
  for (size_t g = 0; g < 8u; ++g) out.w[g] = Unpack2Bits(b.qs, g);
  for (size_t i = 0; i < 16u; ++i) {
    out.scale[i] = d * static_cast<float>(b.scales[i] & 0x0F);
    out.min[i] = -dmin * static_cast<float>(b.scales[i] >> 4);
  }
}

inline void Unpack256(const BlockQ3_K& b, AvxWeights256& out) noexcept {
  const float d = AvxHalfToFloat(b.d);
  const __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.hmask));
  for (size_t g = 0; g < 8u; ++g) {
    const __m256i bit = _mm256_set1_epi8(static_cast<char>(1u << g));
    // Subtract 4 where the high bit is clear.
    const __m256i clear = _mm256_cmpeq_epi8(_mm256_and_si256(high, bit), _mm256_setzero_si256());
    out.w[g] = _mm256_sub_epi8(Unpack2Bits(b.qs, g), _mm256_and_si256(clear, _mm256_set1_epi8(4)));
  }
  for (size_t i = 0; i < 16u; ++i) out.scale[i] = d * static_cast<float>(Q3KScale(b, i));
}

inline void Unpack256(const BlockIQ4_XS& b, AvxWeights256& out) noexcept {
  const float d = AvxHalfToFloat(b.d);
  for (size_t g = 0; g < 8u; ++g) {
    out.w[g] = Iq4Lookup(b.qs + 16u * g);
    out.scale[g] = d * static_cast<float>(Iq4XsScale(b, g));
  }
}

// The formats of quant_iq.hpp.
template <typename Block>
inline void Unpack256(const Block& b, AvxWeights256& out) noexcept {
  const float d = AvxHalfToFloat(IqScaleBits(b));
  for (size_t g = 0; g < 8u; ++g) {
    uint64_t w[4];
    UnpackIqGroup(b, d, g, w, out.scale + 2u * g);
    out.w[g] = _mm256_set_epi64x(static_cast<int64_t>(w[3]), static_cast<int64_t>(w[2]), static_cast<int64_t>(w[1]),
                                 static_cast<int64_t>(w[0]));
  }
}

template <typename Block>
inline void UnpackK(const Block& b, AvxWeights256& out) noexcept {
  uint64_t scales = 0;
  uint64_t mins = 0;
  UnpackScalesMinsK4(b.scales, scales, mins);
  __m256i high = HighBitsK(b);
  for (size_t j = 0; j < 4u; ++j) {
    Unpack64K<std::is_same_v<Block, BlockQ5_K>>(b.qs, j, high, out.w[2u * j], out.w[2u * j + 1u]);
  }
  const auto store = [](uint64_t bytes, float factor, float* to) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(bytes)));
    _mm256_store_ps(to, _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(factor)));
  };
  store(scales, AvxHalfToFloat(b.d), out.scale);
  store(mins, -AvxHalfToFloat(b.dmin), out.min);
}
inline void Unpack256(const BlockQ4_K& b, AvxWeights256& out) noexcept { UnpackK(b, out); }
inline void Unpack256(const BlockQ5_K& b, AvxWeights256& out) noexcept { UnpackK(b, out); }

inline void Unpack256(const BlockQ6_K& b, AvxWeights256& out) noexcept {
  const __m256 d = _mm256_set1_ps(AvxHalfToFloat(b.d));
  for (size_t half = 0; half < 2u; ++half) {
    Unpack128Q6K(b, half, out.w + 4u * half);
    const __m128i scales = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b.scales + 8u * half));
    _mm256_store_ps(out.scale + 8u * half, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(scales))));
  }
}

// Formats with 32 weights per block.
inline void Unpack32(const BlockQ8_0& b, __m256i& w, float& scale, float&) noexcept {
  w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.qs));
  scale = AvxHalfToFloat(b.d);
}
inline void Unpack32(const BlockQ4_0& b, __m256i& w, float& scale, float& min) noexcept {
  w = UnpackNibbles(b.qs);
  scale = AvxHalfToFloat(b.d);
  min = -8.0f * scale;
}
inline void Unpack32(const BlockQ4_1& b, __m256i& w, float& scale, float& min) noexcept {
  w = UnpackNibbles(b.qs);
  scale = AvxHalfToFloat(b.d);
  min = AvxHalfToFloat(b.m);
}
inline void Unpack32(const BlockQ5_0& b, __m256i& w, float& scale, float& min) noexcept {
  w = _mm256_or_si256(UnpackNibbles(b.qs), ExpandHighBits(b.qh));
  scale = AvxHalfToFloat(b.d);
  min = -16.0f * scale;
}
inline void Unpack32(const BlockQ5_1& b, __m256i& w, float& scale, float& min) noexcept {
  w = _mm256_or_si256(UnpackNibbles(b.qs), ExpandHighBits(b.qh));
  scale = AvxHalfToFloat(b.d);
  min = AvxHalfToFloat(b.m);
}
inline void Unpack32(const BlockIQ4_NL& b, __m256i& w, float& scale, float&) noexcept {
  w = Iq4Lookup(b.qs);
  scale = AvxHalfToFloat(b.d);
}
inline void Unpack32(const BlockMXFP4& b, __m256i& w, float& scale, float&) noexcept {
  w = Iq4Lookup(b.qs, kMxfp4Levels);
  scale = Mxfp4Scale(b);
}

// What the kernels need to know about a format. kMax is the largest absolute value of a weight.
template <int kMaxValue, bool kIsSigned, size_t kPerScale>
struct AvxTraits {
  static constexpr int kMax = kMaxValue;
  static constexpr bool kSigned = kIsSigned;             // otherwise the format has mins
  static constexpr size_t kWeightsPerScale = kPerScale;  // 16 or 32, also for the mins
  static constexpr bool kPer16 = kPerScale == 16u;
};

// Products of 32 weights and activations, added in pairs. They fit in 16 bits: 2 * 128 * 127 < 32768.
template <bool kSigned>
inline __m256i PairProducts(__m256i w, __m256i a) noexcept {
  if constexpr (kSigned) return _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
  return _mm256_maddubs_epi16(w, a);
}

// Adds up the pair products p[g] of 8 groups of 32. In sum[i], lane j holds the total for the first 16 weights of group
// 4 * i + j, and lane 4 + j the total for its other 16.
template <int kMax>
inline void SumGroups(const __m256i p[8], __m256i sum[2]) noexcept {
  const __m256i ones = _mm256_set1_epi16(1);
  for (size_t i = 0; i < 2u; ++i) {
    const __m256i* q = p + 4u * i;
    if constexpr (4 * 2 * 127 * kMax <= 32767) {
      const __m256i s = _mm256_hadd_epi16(_mm256_hadd_epi16(q[0], q[1]), _mm256_hadd_epi16(q[2], q[3]));
      sum[i] = _mm256_madd_epi16(s, ones);
    } else {
      sum[i] = _mm256_hadd_epi32(_mm256_hadd_epi32(_mm256_madd_epi16(q[0], ones), _mm256_madd_epi16(q[1], ones)),
                                 _mm256_hadd_epi32(_mm256_madd_epi16(q[2], ones), _mm256_madd_epi16(q[3], ones)));
    }
  }
}

// Calls fn(u, first, groups) with up to 8 unpacked groups of 32 weights at a time, starting at group first of the row.
template <typename Block, typename Fn>
inline void ForEach256(const void* row, size_t k, Fn&& fn) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  AvxWeights256 u;
  if constexpr (sizeof(Block) > sizeof(BlockQ8_0)) {
    for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
      PrefetchWeights(blocks + b, sizeof(Block));
      Unpack256(blocks[b], u);
      fn(u, b * 8u, size_t{8});
    }
  } else {
    const size_t n_blocks = k / kQuantBlockSize;
    size_t b = 0;
    for (; b + 8u <= n_blocks; b += 8u) {
      PrefetchWeights(blocks + b, 8u * sizeof(Block));
      for (size_t g = 0; g < 8u; ++g) Unpack32(blocks[b + g], u.w[g], u.scale[g], u.min[g]);
      fn(u, b, size_t{8});
    }
    if (b < n_blocks) {
      for (size_t g = 0; g < n_blocks - b; ++g) Unpack32(blocks[b + g], u.w[g], u.scale[g], u.min[g]);
      fn(u, b, n_blocks - b);
    }
  }
}

template <typename Block, typename Traits>
inline float DotRow(const void* row, const Int8Row& act, size_t k) noexcept {
  __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};  // lanes as in SumGroups, or one per group of 32
  ForEach256<Block>(row, k, [&](AvxWeights256& u, size_t first, size_t groups) {
    const float* act_scales = act.scales + first;
    const float* act_sums = act.sums + first;
    alignas(32) float padded[2][8] = {};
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
    const auto load_act = [&](size_t g) {
      return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.qs + (first + g) * 32u));
    };
    __m256i pairs[8];
    for (size_t g = 0; g < 8u; ++g) {
      pairs[g] = g < groups ? PairProducts<Traits::kSigned>(u.w[g], load_act(g)) : _mm256_setzero_si256();
    }
    __m256i sum[2];
    SumGroups<Traits::kMax>(pairs, sum);
    if constexpr (Traits::kPer16) {
      const __m256i order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
      __m256i act_sum[2];
      if constexpr (!Traits::kSigned) {
        for (size_t g = 0; g < 8u; ++g) pairs[g] = PairProducts<false>(_mm256_set1_epi8(1), load_act(g));
        SumGroups<1>(pairs, act_sum);
      }
      for (size_t i = 0; i < 2u; ++i) {
        const __m256 as = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(act_scales + 4u * i));
        const __m256 scale = _mm256_permutevar8x32_ps(_mm256_load_ps(u.scale + 8u * i), order);
        acc[i] = _mm256_fmadd_ps(_mm256_mul_ps(scale, as), _mm256_cvtepi32_ps(sum[i]), acc[i]);
        if constexpr (!Traits::kSigned) {
          const __m256 min = _mm256_permutevar8x32_ps(_mm256_load_ps(u.min + 8u * i), order);
          acc[i] = _mm256_fmadd_ps(min, _mm256_mul_ps(as, _mm256_cvtepi32_ps(act_sum[i])), acc[i]);
        }
      }
    } else {
      const __m256i total = _mm256_add_epi32(_mm256_permute2x128_si256(sum[0], sum[1], 0x20),
                                             _mm256_permute2x128_si256(sum[0], sum[1], 0x31));
      const __m256 scale = _mm256_mul_ps(_mm256_load_ps(u.scale), _mm256_loadu_ps(act_scales));
      acc[0] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(total), acc[0]);
      if constexpr (!Traits::kSigned) {
        acc[0] = _mm256_fmadd_ps(_mm256_load_ps(u.min), _mm256_loadu_ps(act_sums), acc[0]);
      }
    }
  });
  return HsumPs8(Traits::kPer16 ? _mm256_add_ps(acc[0], acc[1]) : acc[0]);
}

template <typename Block, typename Traits>
inline void DotPanel(const void* row, const Int8Panel& act, size_t k, float* out) noexcept {
  constexpr size_t kPerGroup = 32u / Traits::kWeightsPerScale;
  // Products of 4 weights with 4 activations of each token are added as 16-bit numbers for as long as those fit.
  constexpr size_t kChunks = Traits::kWeightsPerScale / 4u;
  constexpr size_t kFit = 32767u / static_cast<size_t>(2 * 127 * Traits::kMax);
  constexpr size_t kStep = kFit >= kChunks ? kChunks : kFit >= 4u ? 4u : kFit >= 2u ? 2u : 1u;
  static_assert(kFit >= 1u);
  __m256 acc[8u * kPerGroup];  // the lanes of DotRow, for 8 tokens each
  for (auto& a : acc) a = _mm256_setzero_ps();
  ForEach256<Block>(row, k, [&](const AvxWeights256& u, size_t first, size_t groups) {
    const __m256i ones = _mm256_set1_epi16(1);
    const auto* w = reinterpret_cast<const char*>(u.w);
    for (size_t g = 0; g < groups; ++g) {
      const int8_t* a = act.qs + (first + g) * 32u * kInt8PanelRows;
      const __m256 act_scale = _mm256_loadu_ps(act.scales + (first + g) * kInt8PanelRows);
      for (size_t p = 0; p < kPerGroup; ++p) {
        __m256i sum32 = _mm256_setzero_si256();
        for (size_t c = 0; c < kChunks; c += kStep) {
          __m256i sum16 = _mm256_setzero_si256();
          for (size_t s = p * 4u + c; s < p * 4u + c + kStep; ++s) {
            // Read from memory: with a plain load, GCC takes the values out of vector registers one by one.
            const auto* four = reinterpret_cast<const float*>(w + g * 32u + s * 4u);
            const __m256i vw = _mm256_castps_si256(_mm256_broadcast_ss(four));
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + s * 4u * kInt8PanelRows));
            sum16 = _mm256_add_epi16(sum16, PairProducts<Traits::kSigned>(vw, va));
          }
          sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16, ones));
        }
        const size_t i = g * kPerGroup + p;
        __m256& total = acc[kPerGroup == 1u ? g : g / 4u * 8u + p * 4u + g % 4u];
        const __m256 scale = _mm256_mul_ps(_mm256_set1_ps(u.scale[i]), act_scale);
        total = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sum32), total);
        if constexpr (!Traits::kSigned) {
          const float* sums = kPerGroup == 1u ? act.sums : act.half_sums;
          const __m256 sum = _mm256_loadu_ps(sums + (first * kPerGroup + i) * kInt8PanelRows);
          total = _mm256_fmadd_ps(_mm256_set1_ps(u.min[i]), sum, total);
        }
      }
    }
  });
  if constexpr (kPerGroup == 2u) {
    for (size_t i = 0; i < 8u; ++i) acc[i] = _mm256_add_ps(acc[i], acc[8u + i]);
  }
  // The order of HsumPs8.
  for (size_t i = 0; i < 4u; ++i) acc[i] = _mm256_add_ps(acc[i], acc[4u + i]);
  _mm256_storeu_ps(out, _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3])));
}

// A register holds 4 products of each token for weights of the first 16 of a group in its low half, and for those of the
// other 16 in its high half.
template <typename Block, typename Traits>
inline void DotHalfPanel(const void* row, const Int8Panel& act, size_t k, float* out) noexcept {
  constexpr size_t kRows = kInt8HalfPanelRows;
  constexpr size_t kFit = 32767u / static_cast<size_t>(2 * 127 * Traits::kMax);
  constexpr size_t kStep = kFit >= 4u ? 4u : kFit >= 2u ? 2u : 1u;  // as in DotPanel
  static_assert(kFit >= 1u);
  // The lanes of DotRow, for 4 tokens each: one per group, or one for each half of it.
  __m256 halves[Traits::kPer16 ? 8 : 1];
  __m128 acc[Traits::kPer16 ? 1 : 8];
  for (auto& a : halves) a = _mm256_setzero_ps();
  for (auto& a : acc) a = _mm_setzero_ps();
  ForEach256<Block>(row, k, [&](const AvxWeights256& u, size_t first, size_t groups) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (size_t g = 0; g < groups; ++g) {
      const int8_t* a = act.qs + (first + g) * 32u * kRows;
      const __m256i vw[4] = {_mm256_shuffle_epi32(u.w[g], 0x00), _mm256_shuffle_epi32(u.w[g], 0x55),
                             _mm256_shuffle_epi32(u.w[g], 0xAA), _mm256_shuffle_epi32(u.w[g], 0xFF)};
      __m256i sum32 = _mm256_setzero_si256();
      for (size_t c = 0; c < 4u; c += kStep) {
        __m256i sum16 = _mm256_setzero_si256();
        for (size_t s = c; s < c + kStep; ++s) {
          const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + s * 32u));
          sum16 = _mm256_add_epi16(sum16, PairProducts<Traits::kSigned>(vw[s], va));
        }
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16, ones));
      }
      const __m128 act_scale = _mm_loadu_ps(act.scales + (first + g) * kRows);
      if constexpr (Traits::kPer16) {
        const auto both = [](const float* two) {
          return _mm256_set_m128(_mm_set1_ps(two[1]), _mm_set1_ps(two[0]));
        };
        const __m256 scale = _mm256_mul_ps(both(u.scale + 2u * g), _mm256_set_m128(act_scale, act_scale));
        halves[g] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sum32), halves[g]);
        if constexpr (!Traits::kSigned) {
          const __m256 sums = _mm256_loadu_ps(act.half_sums + (first + g) * 2u * kRows);
          halves[g] = _mm256_fmadd_ps(both(u.min + 2u * g), sums, halves[g]);
        }
      } else {
        const __m128i total = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
        acc[g] = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(u.scale[g]), act_scale), _mm_cvtepi32_ps(total), acc[g]);
        if constexpr (!Traits::kSigned) {
          acc[g] = _mm_fmadd_ps(_mm_set1_ps(u.min[g]), _mm_loadu_ps(act.sums + (first + g) * kRows), acc[g]);
        }
      }
    }
  });
  // The order of HsumPs8.
  __m128 four[4];
  for (size_t i = 0; i < 4u; ++i) {
    if constexpr (Traits::kPer16) {
      const __m256 lanes = _mm256_add_ps(halves[i], halves[4u + i]);
      four[i] = _mm_add_ps(_mm256_castps256_ps128(lanes), _mm256_extractf128_ps(lanes, 1));
    } else {
      four[i] = _mm_add_ps(acc[i], acc[4u + i]);
    }
  }
  _mm_storeu_ps(out, _mm_add_ps(_mm_add_ps(four[0], four[2]), _mm_add_ps(four[1], four[3])));
}

// Calls fn with a null pointer to the block type and the traits of a format, or returns otherwise.
template <typename Result, typename Fn>
inline Result VisitAvxFormat(DataType dt, Result otherwise, Fn&& fn) noexcept {
  switch (dt) {
    case DataType::Q8_0:
      return fn(static_cast<const BlockQ8_0*>(nullptr), AvxTraits<128, true, 32>());
    case DataType::Q4_0:
      return fn(static_cast<const BlockQ4_0*>(nullptr), AvxTraits<15, false, 32>());
    case DataType::Q4_1:
      return fn(static_cast<const BlockQ4_1*>(nullptr), AvxTraits<15, false, 32>());
    case DataType::Q5_0:
      return fn(static_cast<const BlockQ5_0*>(nullptr), AvxTraits<31, false, 32>());
    case DataType::Q5_1:
      return fn(static_cast<const BlockQ5_1*>(nullptr), AvxTraits<31, false, 32>());
    case DataType::IQ4_NL:
      return fn(static_cast<const BlockIQ4_NL*>(nullptr), AvxTraits<127, true, 32>());
    case DataType::MXFP4:
      return fn(static_cast<const BlockMXFP4*>(nullptr), AvxTraits<12, true, 32>());
    case DataType::Q4_K:
      return fn(static_cast<const BlockQ4_K*>(nullptr), AvxTraits<15, false, 32>());
    case DataType::Q5_K:
      return fn(static_cast<const BlockQ5_K*>(nullptr), AvxTraits<31, false, 32>());
    case DataType::Q6_K:
      return fn(static_cast<const BlockQ6_K*>(nullptr), AvxTraits<32, true, 16>());
    case DataType::Q2_K:
      return fn(static_cast<const BlockQ2_K*>(nullptr), AvxTraits<3, false, 16>());
    case DataType::Q3_K:
      return fn(static_cast<const BlockQ3_K*>(nullptr), AvxTraits<4, true, 16>());
    case DataType::IQ4_XS:
      return fn(static_cast<const BlockIQ4_XS*>(nullptr), AvxTraits<127, true, 32>());
    default:
      return VisitIqBlock(dt, otherwise, [&](auto* block) { return fn(block, AvxTraits<kIqMaxWeight, true, 16>()); });
  }
}

template <typename Pointer>
using BlockOf = std::remove_const_t<std::remove_pointer_t<Pointer>>;

inline float VecDotInt8Avx2Impl(DataType weight_type, const void* row, const Int8Row& act, size_t k) noexcept {
  return VisitAvxFormat(weight_type, 0.0f, [&](auto* block, auto traits) {
    return DotRow<BlockOf<decltype(block)>, decltype(traits)>(row, act, k);
  });
}

inline void VecDotInt8PanelAvx2Impl(DataType weight_type, const void* row, const Int8Panel& act, size_t k,
                                    float* out) noexcept {
  VisitAvxFormat(weight_type, false, [&](auto* block, auto traits) {
    if (act.rows == kInt8PanelRows) {
      DotPanel<BlockOf<decltype(block)>, decltype(traits)>(row, act, k, out);
    } else {
      DotHalfPanel<BlockOf<decltype(block)>, decltype(traits)>(row, act, k, out);
    }
    return true;
  });
}

inline void QuantizeInt8RowAvx2Impl(const float* src, size_t k, int8_t* qs, float* scales, float* sums) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 max_finite = _mm256_set1_ps(FLT_MAX);
  const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (size_t b = 0; b < k / kQuantBlockSize; ++b) {
    __m256 v[4];
    __m256 vmax = _mm256_setzero_ps();
    __m256 finite = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for (size_t i = 0; i < 4u; ++i) {
      v[i] = _mm256_loadu_ps(src + b * kQuantBlockSize + i * 8u);
      const __m256 a = _mm256_and_ps(v[i], abs_mask);
      vmax = _mm256_max_ps(vmax, a);
      finite = _mm256_and_ps(finite, _mm256_cmp_ps(a, max_finite, _CMP_LE_OQ));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    float max_abs = 0.0f;
    for (float x : lanes) max_abs = x > max_abs ? x : max_abs;
    const Int8BlockScale s = ChooseInt8Scale(max_abs, _mm256_movemask_ps(finite) == 0xFF);
    __m256i q[4];
    for (size_t i = 0; i < 4u; ++i) {
      q[i] = s.usable ? _mm256_cvtps_epi32(_mm256_mul_ps(v[i], _mm256_set1_ps(s.inverse))) : _mm256_setzero_si256();
    }
    const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(q[0], q[1]), _mm256_add_epi32(q[2], q[3]));
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    t = _mm_hadd_epi32(t, t);
    t = _mm_hadd_epi32(t, t);
    const __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs + b * kQuantBlockSize),
                        _mm256_permutevar8x32_epi32(packed, order));
    scales[b] = s.scale;
    sums[b] = s.scale * static_cast<float>(_mm_cvtsi128_si32(t));
  }
}

}  // namespace
}  // namespace litenpu::core
