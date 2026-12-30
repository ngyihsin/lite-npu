#pragma once

// AVX2 int8 activation kernels, included only by quant_simd_avx2.cpp.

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

// Pairwise dot of 32 unsigned weights (<= 128) and 32 activations (-127..127) into 8 lanes. In-order:
// lanes 0-3 cover elements 0-15 and lanes 4-7 cover elements 16-31. The 16-bit intermediate cannot
// saturate: 2 * 128 * 127 < 32768.
inline __m256 DotU8S8(__m256i u, __m256i s) noexcept {
  return _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
}

inline __m256 DotS8S8(__m256i w, __m256i a) noexcept {
  return DotU8S8(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
}

// While generating, every weight is read from memory once per token. The hardware prefetcher stops at
// page boundaries, so fetch one page ahead. Prefetching an invalid address is harmless.
inline void PrefetchWeights(const void* block, size_t bytes) noexcept {
  const uintptr_t p = reinterpret_cast<uintptr_t>(block) + 4096u;
  for (size_t i = 0; i < bytes; i += 64u) _mm_prefetch(reinterpret_cast<const char*>(p + i), _MM_HINT_T0);
}

inline __m256i LoadAct(const Int8Row& act, size_t i) noexcept {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.qs + i));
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

// Shared shape of the 32-weight formats: value = d * (q + offset) + m, with unsigned q.
template <typename Block, typename Unpack, typename Bias>
inline float DotBlocks32(const void* row, const Int8Row& act, size_t k, Unpack unpack, Bias bias) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};  // two chains hide the FMA latency
  float bias_sum = 0.0f;
  for (size_t b = 0; b < k / kQuantBlockSize; ++b) {
    PrefetchWeights(blocks + b, sizeof(blocks[b]));
    const float d = AvxHalfToFloat(blocks[b].d);
    const __m256 dot = DotU8S8(unpack(blocks[b]), LoadAct(act, b * kQuantBlockSize));
    acc[b & 1u] = _mm256_fmadd_ps(_mm256_set1_ps(d * act.scales[b]), dot, acc[b & 1u]);
    bias_sum += bias(blocks[b], d) * act.sums[b];
  }
  return HsumPs8(_mm256_add_ps(acc[0], acc[1])) + bias_sum;
}

// Q4_K / Q5_K: eight groups of 32 unsigned weights with 6-bit scales and mins.
template <typename Block>
inline float DotBlocksK(const void* row, const Int8Row& act, size_t k) noexcept {
  constexpr bool kHasHighBits = sizeof(Block) == sizeof(BlockQ5_K);
  const auto* blocks = static_cast<const Block*>(row);
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
  __m256 acc_min = _mm256_setzero_ps();
  for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
    PrefetchWeights(blocks + b, sizeof(blocks[b]));
    const Block& blk = blocks[b];
    uint64_t scales = 0;
    uint64_t mins = 0;
    UnpackScalesMinsK4(blk.scales, scales, mins);
    const __m256 vs = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(scales))));
    const __m256 vm = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(mins))));
    alignas(32) float d[8];
    _mm256_store_ps(d, _mm256_mul_ps(_mm256_mul_ps(vs, _mm256_set1_ps(AvxHalfToFloat(blk.d))),
                                     _mm256_loadu_ps(act.scales + b * 8u)));
    acc_min = _mm256_fmadd_ps(_mm256_mul_ps(vm, _mm256_set1_ps(AvxHalfToFloat(blk.dmin))),
                              _mm256_loadu_ps(act.sums + b * 8u), acc_min);
    __m256i high = _mm256_setzero_si256();
    if constexpr (kHasHighBits) {
      high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
    }
    for (size_t j = 0; j < 4u; ++j) {
      const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32u));
      __m256i q0 = _mm256_and_si256(raw, mask_lo);
      __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
      if constexpr (kHasHighBits) {
        const __m256i one = _mm256_set1_epi8(1);
        const __m256i two = _mm256_set1_epi8(2);
        q0 = _mm256_or_si256(q0, _mm256_slli_epi16(_mm256_and_si256(high, one), 4));
        q1 = _mm256_or_si256(q1, _mm256_slli_epi16(_mm256_and_si256(high, two), 3));
        high = _mm256_srli_epi16(high, 2);
      }
      const size_t base = b * kQuantKBlockSize + j * 64u;
      acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(d[2u * j]), DotU8S8(q0, LoadAct(act, base)), acc[0]);
      acc[1] = _mm256_fmadd_ps(_mm256_set1_ps(d[2u * j + 1u]), DotU8S8(q1, LoadAct(act, base + 32u)), acc[1]);
    }
  }
  return HsumPs8(_mm256_sub_ps(_mm256_add_ps(acc[0], acc[1]), acc_min));
}

// Q6_K: signed 6-bit weights with one scale per 16.
inline float DotBlocksQ6K(const void* row, const Int8Row& act, size_t k) noexcept {
  const auto* blocks = static_cast<const BlockQ6_K*>(row);
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  const __m256i mask_hi = _mm256_set1_epi8(0x30);
  const __m256i bias = _mm256_set1_epi8(32);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
    PrefetchWeights(blocks + b, sizeof(blocks[b]));
    const BlockQ6_K& blk = blocks[b];
    const float d = AvxHalfToFloat(blk.d);
    for (size_t half = 0; half < 2u; ++half) {
      const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64u));
      const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64u + 32u));
      const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh + half * 32u));
      const __m256i q[4] = {
          _mm256_or_si256(_mm256_and_si256(l0, mask_lo), _mm256_and_si256(_mm256_slli_epi16(h, 4), mask_hi)),
          _mm256_or_si256(_mm256_and_si256(l1, mask_lo), _mm256_and_si256(_mm256_slli_epi16(h, 2), mask_hi)),
          _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), mask_lo), _mm256_and_si256(h, mask_hi)),
          _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), mask_lo),
                          _mm256_and_si256(_mm256_srli_epi16(h, 2), mask_hi))};
      for (size_t j = 0; j < 4u; ++j) {
        const size_t group = half * 4u + j;
        const float da = d * act.scales[b * 8u + group];
        const __m256 scale = _mm256_set_m128(_mm_set1_ps(da * static_cast<float>(blk.scales[group * 2u + 1u])),
                                             _mm_set1_ps(da * static_cast<float>(blk.scales[group * 2u])));
        const __m256 dot = DotS8S8(_mm256_sub_epi8(q[j], bias),
                                          LoadAct(act, b * kQuantKBlockSize + group * 32u));
        acc = _mm256_fmadd_ps(scale, dot, acc);
      }
    }
  }
  return HsumPs8(acc);
}

// 256 weights as signed bytes, with a scale and an offset for every 16: value = scale * w + min.
struct AvxWeights256 {
  __m256i w[8];
  alignas(32) float scale[16];
  alignas(32) float min[16];  // only set for Q2_K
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

inline __m256i Lookup32(const BlockIQ4_NL& b) noexcept { return Iq4Lookup(b.qs); }
inline __m256i Lookup32(const BlockMXFP4& b) noexcept { return Iq4Lookup(b.qs, kMxfp4Levels); }
inline float Scale32(const BlockIQ4_NL& b) noexcept { return AvxHalfToFloat(b.d); }
inline float Scale32(const BlockMXFP4& b) noexcept { return Mxfp4Scale(b); }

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
    out.scale[2u * g] = out.scale[2u * g + 1u] = d * static_cast<float>(Iq4XsScale(b, g));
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

// Q2_K, Q3_K, IQ4_XS and the formats of quant_iq.hpp.
template <typename Block>
inline float DotBlocks256(const void* row, const Int8Row& act, size_t k) noexcept {
  constexpr bool kHasMins = std::is_same_v<Block, BlockQ2_K>;
  const auto* blocks = static_cast<const Block*>(row);
  __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
  AvxWeights256 u;
  for (size_t b = 0; b < k / kQuantKBlockSize; ++b) {
    PrefetchWeights(blocks + b, sizeof(blocks[b]));
    Unpack256(blocks[b], u);
    for (size_t g = 0; g < 8u; ++g) {
      const __m256i a = LoadAct(act, b * kQuantKBlockSize + g * 32u);
      const auto per_half = [&](const float* v) {  // v[0] for the first 16 weights, v[1] for the others
        return _mm256_set_m128(_mm_set1_ps(v[2u * g + 1u]), _mm_set1_ps(v[2u * g]));
      };
      __m256 sum = _mm256_mul_ps(per_half(u.scale), DotS8S8(u.w[g], a));
      if constexpr (kHasMins) sum = _mm256_fmadd_ps(per_half(u.min), DotU8S8(_mm256_set1_epi8(1), a), sum);
      acc[g & 1u] = _mm256_fmadd_ps(_mm256_set1_ps(act.scales[b * 8u + g]), sum, acc[g & 1u]);
    }
  }
  return HsumPs8(_mm256_add_ps(acc[0], acc[1]));
}

// IQ4_NL and MXFP4.
template <typename Block>
inline float DotLookup32(const void* row, const Int8Row& act, size_t k) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
  for (size_t b = 0; b < k / kQuantBlockSize; ++b) {
    PrefetchWeights(blocks + b, sizeof(blocks[b]));
    const __m256 dot = DotS8S8(Lookup32(blocks[b]), LoadAct(act, b * kQuantBlockSize));
    acc[b & 1u] = _mm256_fmadd_ps(_mm256_set1_ps(Scale32(blocks[b]) * act.scales[b]), dot, acc[b & 1u]);
  }
  return HsumPs8(_mm256_add_ps(acc[0], acc[1]));
}

inline float DotBlocksQ8_0(const void* row, const Int8Row& act, size_t k) noexcept {
  const auto* blocks = static_cast<const BlockQ8_0*>(row);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < k / kQuantBlockSize; ++b) {
    PrefetchWeights(blocks + b, sizeof(blocks[b]));
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blocks[b].qs));
    const __m256 dot = DotS8S8(w, LoadAct(act, b * kQuantBlockSize));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(AvxHalfToFloat(blocks[b].d) * act.scales[b]), dot, acc);
  }
  return HsumPs8(acc);
}

inline float VecDotInt8Avx2Impl(DataType weight_type, const void* row, const Int8Row& act, size_t k) noexcept {
  switch (weight_type) {
    case DataType::Q8_0:
      return DotBlocksQ8_0(row, act, k);
    case DataType::Q4_0:
      return DotBlocks32<BlockQ4_0>(
          row, act, k, [](const BlockQ4_0& b) { return UnpackNibbles(b.qs); },
          [](const BlockQ4_0&, float d) { return -8.0f * d; });
    case DataType::Q4_1:
      return DotBlocks32<BlockQ4_1>(
          row, act, k, [](const BlockQ4_1& b) { return UnpackNibbles(b.qs); },
          [](const BlockQ4_1& b, float) { return AvxHalfToFloat(b.m); });
    case DataType::Q5_0:
      return DotBlocks32<BlockQ5_0>(
          row, act, k, [](const BlockQ5_0& b) { return _mm256_or_si256(UnpackNibbles(b.qs), ExpandHighBits(b.qh)); },
          [](const BlockQ5_0&, float d) { return -16.0f * d; });
    case DataType::Q5_1:
      return DotBlocks32<BlockQ5_1>(
          row, act, k, [](const BlockQ5_1& b) { return _mm256_or_si256(UnpackNibbles(b.qs), ExpandHighBits(b.qh)); },
          [](const BlockQ5_1& b, float) { return AvxHalfToFloat(b.m); });
    case DataType::Q4_K:
      return DotBlocksK<BlockQ4_K>(row, act, k);
    case DataType::Q5_K:
      return DotBlocksK<BlockQ5_K>(row, act, k);
    case DataType::Q6_K:
      return DotBlocksQ6K(row, act, k);
    case DataType::Q2_K:
      return DotBlocks256<BlockQ2_K>(row, act, k);
    case DataType::Q3_K:
      return DotBlocks256<BlockQ3_K>(row, act, k);
    case DataType::IQ4_NL:
      return DotLookup32<BlockIQ4_NL>(row, act, k);
    case DataType::MXFP4:
      return DotLookup32<BlockMXFP4>(row, act, k);
    case DataType::IQ4_XS:
      return DotBlocks256<BlockIQ4_XS>(row, act, k);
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
        return DotBlocks256<std::remove_const_t<std::remove_pointer_t<decltype(block)>>>(row, act, k);
      });
    default:
      return 0.0f;
  }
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
