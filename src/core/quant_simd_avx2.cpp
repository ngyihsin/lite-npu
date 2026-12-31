#include "core/quant.hpp"

#include <cstring>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>

#include "core/quant_int8_avx2.hpp"

namespace litenpu::core {

namespace {

inline float Hsum256(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

inline float Fp16ToFp32Fast(uint16_t h) noexcept {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline void GetScaleMinK4Avx2(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

// Accumulates dot(s8[0..15], x[0..15]) into two __m256 accumulators (sum0, sum1).
inline __m256 DotS8x16(const __m128i q16, const float* x) noexcept {
  const __m256 q_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
  const __m256 q_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16, 8)));
  const __m256 x_lo = _mm256_loadu_ps(x);
  const __m256 x_hi = _mm256_loadu_ps(x + 8);
  return _mm256_fmadd_ps(q_hi, x_hi, _mm256_mul_ps(q_lo, x_lo));
}

// Accumulates dot(u8[0..15], x[0..15]) and sum(x[0..15]).
inline void DotU8x16WithActSum(const __m128i q16,
                               const float* x,
                               __m256& sum_q,
                               __m256& sum_a) noexcept {
  const __m256 q_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q16));
  const __m256 q_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q16, 8)));
  const __m256 x_lo = _mm256_loadu_ps(x);
  const __m256 x_hi = _mm256_loadu_ps(x + 8);
  sum_q = _mm256_fmadd_ps(q_lo, x_lo, sum_q);
  sum_q = _mm256_fmadd_ps(q_hi, x_hi, sum_q);
  sum_a = _mm256_add_ps(sum_a, _mm256_add_ps(x_lo, x_hi));
}

// Expands 16 bits in the low 16 bits of `bits16` into 16 bytes: 0x10 if bit is 1, else 0x00.
inline __m128i Expand16BitsToMask0x10(uint32_t bits16) noexcept {
  const __m128i v = _mm_set1_epi16(static_cast<short>(bits16 & 0xFFFFu));
  const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m128i bitmask = _mm_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
  const __m128i bytes = _mm_shuffle_epi8(v, shuf);
  const __m128i eq = _mm_cmpeq_epi8(_mm_and_si128(bytes, bitmask), bitmask);
  return _mm_and_si128(eq, _mm_set1_epi8(0x10));
}

float VecDotF32Avx2(const float* w, const float* x, size_t k) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 32u <= k; i += 32u) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 0), _mm256_loadu_ps(x + i + 0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), _mm256_loadu_ps(x + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), _mm256_loadu_ps(x + i + 24), acc3);
  }
  acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
  for (; i + 8u <= k; i += 8u) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
  }
  float sum = Hsum256(acc0);
  for (; i < k; ++i) {
    sum += w[i] * x[i];
  }
  return sum;
}

float VecDotF16Avx2(const uint16_t* w, const float* x, size_t k) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16u <= k; i += 16u) {
    const __m256 wf0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    const __m256 wf1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8)));
    acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), acc0);
    acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x + i + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i + 8u <= k; i += 8u) {
    const __m256 wf0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), acc0);
  }
  float sum = Hsum256(acc0);
  for (; i < k; ++i) {
    sum += Fp16ToFp32Fast(w[i]) * x[i];
  }
  return sum;
}

float VecDotBf16Avx2(const uint16_t* w, const float* x, size_t k) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16u <= k; i += 16u) {
    const __m256i u0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    const __m256i u1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8)));
    const __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(u0, 16));
    const __m256 wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(u1, 16));
    acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), acc0);
    acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x + i + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i + 8u <= k; i += 8u) {
    const __m256i u0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
    const __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(u0, 16));
    acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), acc0);
  }
  float sum = Hsum256(acc0);
  for (; i < k; ++i) {
    sum += Bf16ToFp32(w[i]) * x[i];
  }
  return sum;
}

float VecDotQ8_0Avx2(const BlockQ8_0* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantBlockSize;
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const float d = Fp16ToFp32Fast(blocks[b].d);
    const float* xb = x + b * kQuantBlockSize;
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs + 16));
    const __m256 bsum = _mm256_add_ps(DotS8x16(q0, xb), DotS8x16(q1, xb + 16));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bsum, acc);
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q8_0, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

float VecDotQ4_0Avx2(const BlockQ4_0* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantBlockSize;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m128i bias8 = _mm_set1_epi8(8);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const float d = Fp16ToFp32Fast(blocks[b].d);
    const float* xb = x + b * kQuantBlockSize;
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
    const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias8);
    const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias8);
    const __m256 bsum = _mm256_add_ps(DotS8x16(lo, xb), DotS8x16(hi, xb + 16));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bsum, acc);
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q4_0, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

float VecDotQ4_1Avx2(const BlockQ4_1* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantBlockSize;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const float d = Fp16ToFp32Fast(blocks[b].d);
    const float m = Fp16ToFp32Fast(blocks[b].m);
    const float* xb = x + b * kQuantBlockSize;
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
    const __m128i lo = _mm_and_si128(raw, mask_lo);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
    __m256 sum_q = _mm256_setzero_ps();
    __m256 sum_a = _mm256_setzero_ps();
    DotU8x16WithActSum(lo, xb, sum_q, sum_a);
    DotU8x16WithActSum(hi, xb + 16, sum_q, sum_a);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), sum_q, acc);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(m), sum_a, acc);
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q4_1, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

float VecDotQ5_0Avx2(const BlockQ5_0* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantBlockSize;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m128i bias16 = _mm_set1_epi8(16);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const float d = Fp16ToFp32Fast(blocks[b].d);
    uint32_t qh = 0;
    std::memcpy(&qh, blocks[b].qh, sizeof(qh));
    const float* xb = x + b * kQuantBlockSize;
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
    const __m128i h_lo = Expand16BitsToMask0x10(qh);
    const __m128i h_hi = Expand16BitsToMask0x10(qh >> 16);
    const __m128i lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, mask_lo), h_lo), bias16);
    const __m128i hi =
        _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), h_hi), bias16);
    const __m256 bsum = _mm256_add_ps(DotS8x16(lo, xb), DotS8x16(hi, xb + 16));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bsum, acc);
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q5_0, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

float VecDotQ5_1Avx2(const BlockQ5_1* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantBlockSize;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const float d = Fp16ToFp32Fast(blocks[b].d);
    const float m = Fp16ToFp32Fast(blocks[b].m);
    uint32_t qh = 0;
    std::memcpy(&qh, blocks[b].qh, sizeof(qh));
    const float* xb = x + b * kQuantBlockSize;
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
    const __m128i h_lo = Expand16BitsToMask0x10(qh);
    const __m128i h_hi = Expand16BitsToMask0x10(qh >> 16);
    const __m128i lo = _mm_or_si128(_mm_and_si128(raw, mask_lo), h_lo);
    const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), h_hi);
    __m256 sum_q = _mm256_setzero_ps();
    __m256 sum_a = _mm256_setzero_ps();
    DotU8x16WithActSum(lo, xb, sum_q, sum_a);
    DotU8x16WithActSum(hi, xb + 16, sum_q, sum_a);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), sum_q, acc);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(m), sum_a, acc);
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q5_1, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

float VecDotQ4_KAvx2(const BlockQ4_K* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantKBlockSize;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const BlockQ4_K& blk = blocks[b];
    const float d = Fp16ToFp32Fast(blk.d);
    const float dmin = Fp16ToFp32Fast(blk.dmin);
    const uint8_t* q = blk.qs;
    const float* xb = x + b * kQuantKBlockSize;
    int is = 0;
    for (size_t j = 0; j < kQuantKBlockSize; j += 64u) {
      uint8_t sc = 0;
      uint8_t m = 0;
      GetScaleMinK4Avx2(is + 0, blk.scales, sc, m);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = dmin * static_cast<float>(m);
      GetScaleMinK4Avx2(is + 1, blk.scales, sc, m);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = dmin * static_cast<float>(m);

      const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
      const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));

      __m256 sq1 = _mm256_setzero_ps();
      __m256 sa1 = _mm256_setzero_ps();
      DotU8x16WithActSum(_mm_and_si128(raw0, mask_lo), xb + j, sq1, sa1);
      DotU8x16WithActSum(_mm_and_si128(raw1, mask_lo), xb + j + 16, sq1, sa1);
      acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), sq1, acc);
      acc = _mm256_fnmadd_ps(_mm256_set1_ps(m1), sa1, acc);

      __m256 sq2 = _mm256_setzero_ps();
      __m256 sa2 = _mm256_setzero_ps();
      DotU8x16WithActSum(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo), xb + j + 32, sq2, sa2);
      DotU8x16WithActSum(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_lo), xb + j + 48, sq2, sa2);
      acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), sq2, acc);
      acc = _mm256_fnmadd_ps(_mm256_set1_ps(m2), sa2, acc);

      q += 32;
      is += 2;
    }
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantKBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q4_K, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

float VecDotQ5_KAvx2(const BlockQ5_K* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantKBlockSize;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m128i bit16 = _mm_set1_epi8(0x10);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const BlockQ5_K& blk = blocks[b];
    const float d = Fp16ToFp32Fast(blk.d);
    const float dmin = Fp16ToFp32Fast(blk.dmin);
    const uint8_t* ql = blk.qs;
    const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qh));
    const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qh + 16));
    const float* xb = x + b * kQuantKBlockSize;
    int is = 0;
    uint8_t u1 = 1u;
    uint8_t u2 = 2u;
    for (size_t j = 0; j < kQuantKBlockSize; j += 64u) {
      uint8_t sc = 0;
      uint8_t m = 0;
      GetScaleMinK4Avx2(is + 0, blk.scales, sc, m);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = dmin * static_cast<float>(m);
      GetScaleMinK4Avx2(is + 1, blk.scales, sc, m);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = dmin * static_cast<float>(m);

      const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql));
      const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 16));
      const __m128i v_u1 = _mm_set1_epi8(static_cast<char>(u1));
      const __m128i v_u2 = _mm_set1_epi8(static_cast<char>(u2));

      const __m128i h0_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, v_u1), v_u1), bit16);
      const __m128i h1_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, v_u1), v_u1), bit16);
      __m256 sq1 = _mm256_setzero_ps();
      __m256 sa1 = _mm256_setzero_ps();
      DotU8x16WithActSum(_mm_or_si128(_mm_and_si128(raw0, mask_lo), h0_1), xb + j, sq1, sa1);
      DotU8x16WithActSum(_mm_or_si128(_mm_and_si128(raw1, mask_lo), h1_1), xb + j + 16, sq1, sa1);
      acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), sq1, acc);
      acc = _mm256_fnmadd_ps(_mm256_set1_ps(m1), sa1, acc);

      const __m128i h0_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, v_u2), v_u2), bit16);
      const __m128i h1_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, v_u2), v_u2), bit16);
      __m256 sq2 = _mm256_setzero_ps();
      __m256 sa2 = _mm256_setzero_ps();
      DotU8x16WithActSum(
          _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo), h0_2),
          xb + j + 32, sq2, sa2);
      DotU8x16WithActSum(
          _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_lo), h1_2),
          xb + j + 48, sq2, sa2);
      acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), sq2, acc);
      acc = _mm256_fnmadd_ps(_mm256_set1_ps(m2), sa2, acc);

      ql += 32;
      is += 2;
      u1 = static_cast<uint8_t>(u1 << 2);
      u2 = static_cast<uint8_t>(u2 << 2);
    }
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantKBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q5_K, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

// Q2_K, Q3_K, IQ4_XS and the formats of quant_iq.hpp.
template <typename Block>
float VecDotBlocks256Avx2(DataType dt, const void* row, const float* x, size_t k) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  const size_t full_blocks = k / kQuantKBlockSize;
  __m256 acc = _mm256_setzero_ps();
  constexpr size_t kHalvesPerScale = std::is_same_v<Block, BlockIQ4_XS> ? 2u : 1u;
  AvxWeights256 u;
  for (size_t b = 0; b < full_blocks; ++b) {
    Unpack256(blocks[b], u);
    for (size_t i = 0; i < 16u; ++i) {
      const float* xi = x + b * kQuantKBlockSize + i * 16u;
      const __m128i w = (i % 2u == 0) ? _mm256_castsi256_si128(u.w[i / 2u]) : _mm256_extracti128_si256(u.w[i / 2u], 1);
      acc = _mm256_fmadd_ps(_mm256_set1_ps(u.scale[i / kHalvesPerScale]), DotS8x16(w, xi), acc);
      if constexpr (std::is_same_v<Block, BlockQ2_K>) {
        acc = _mm256_fmadd_ps(_mm256_set1_ps(u.min[i]), _mm256_add_ps(_mm256_loadu_ps(xi), _mm256_loadu_ps(xi + 8)),
                              acc);
      }
    }
  }
  const size_t done = full_blocks * kQuantKBlockSize;
  return Hsum256(acc) + (done < k ? VecDotToF32Scalar(dt, blocks + full_blocks, x + done, k - done) : 0.0f);
}

// IQ4_NL and MXFP4.
template <typename Block>
float VecDotLookup32Avx2(DataType dt, const void* row, const float* x, size_t k) noexcept {
  const auto* blocks = static_cast<const Block*>(row);
  const size_t full_blocks = k / kQuantBlockSize;
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    __m256i w;
    float scale = 0.0f;
    float min = 0.0f;  // not used by these formats
    Unpack32(blocks[b], w, scale, min);
    const float* xb = x + b * kQuantBlockSize;
    const __m256 sum = _mm256_add_ps(DotS8x16(_mm256_castsi256_si128(w), xb),
                                     DotS8x16(_mm256_extracti128_si256(w, 1), xb + 16));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(scale), sum, acc);
  }
  const size_t done = full_blocks * kQuantBlockSize;
  return Hsum256(acc) +
         (done < k ? VecDotToF32Scalar(dt, blocks + full_blocks, x + done, k - done) : 0.0f);
}

float VecDotQ6_KAvx2(const BlockQ6_K* blocks, const float* x, size_t k) noexcept {
  const size_t full_blocks = k / kQuantKBlockSize;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m128i mask_30 = _mm_set1_epi8(0x30);
  const __m128i bias32 = _mm_set1_epi8(32);
  __m256 acc = _mm256_setzero_ps();
  for (size_t b = 0; b < full_blocks; ++b) {
    const BlockQ6_K& blk = blocks[b];
    const float d = Fp16ToFp32Fast(blk.d);
    const uint8_t* ql = blk.ql;
    const uint8_t* qh = blk.qh;
    const int8_t* sc = blk.scales;
    const float* xb = x + b * kQuantKBlockSize;
    for (size_t n = 0; n < kQuantKBlockSize; n += 128u) {
      for (size_t is = 0; is < 2u; ++is) {
        const size_t off = is * 16u;
        const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off));
        const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32 + off));
        const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off));

        const __m128i h1 = _mm_and_si128(_mm_slli_epi16(qhv, 4), mask_30);
        const __m128i h2 = _mm_and_si128(_mm_slli_epi16(qhv, 2), mask_30);
        const __m128i h3 = _mm_and_si128(qhv, mask_30);
        const __m128i h4 = _mm_and_si128(_mm_srli_epi16(qhv, 2), mask_30);

        const __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, mask_lo), h1), bias32);
        const __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, mask_lo), h2), bias32);
        const __m128i q3 =
            _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_lo), h3), bias32);
        const __m128i q4 =
            _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_lo), h4), bias32);

        const float* xn = xb + n + off;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[is + 0])), DotS8x16(q1, xn + 0), acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[is + 2])), DotS8x16(q2, xn + 32), acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[is + 4])), DotS8x16(q3, xn + 64), acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * static_cast<float>(sc[is + 6])), DotS8x16(q4, xn + 96), acc);
      }
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
  float total = Hsum256(acc);
  const size_t done = full_blocks * kQuantKBlockSize;
  if (done < k) {
    total += VecDotToF32Scalar(DataType::Q6_K, blocks + full_blocks, x + done, k - done);
  }
  return total;
}

}  // namespace

float VecDotToF32Avx2(DataType weight_type,
                      const void* weight_row,
                      const float* act_row,
                      size_t k_elems) noexcept {
  switch (weight_type) {
    case DataType::F32:
      return VecDotF32Avx2(static_cast<const float*>(weight_row), act_row, k_elems);
    case DataType::F16:
      return VecDotF16Avx2(static_cast<const uint16_t*>(weight_row), act_row, k_elems);
    case DataType::BF16:
      return VecDotBf16Avx2(static_cast<const uint16_t*>(weight_row), act_row, k_elems);
    case DataType::Q8_0:
      return VecDotQ8_0Avx2(static_cast<const BlockQ8_0*>(weight_row), act_row, k_elems);
    case DataType::Q4_0:
      return VecDotQ4_0Avx2(static_cast<const BlockQ4_0*>(weight_row), act_row, k_elems);
    case DataType::Q4_1:
      return VecDotQ4_1Avx2(static_cast<const BlockQ4_1*>(weight_row), act_row, k_elems);
    case DataType::Q5_0:
      return VecDotQ5_0Avx2(static_cast<const BlockQ5_0*>(weight_row), act_row, k_elems);
    case DataType::Q5_1:
      return VecDotQ5_1Avx2(static_cast<const BlockQ5_1*>(weight_row), act_row, k_elems);
    case DataType::Q4_K:
      return VecDotQ4_KAvx2(static_cast<const BlockQ4_K*>(weight_row), act_row, k_elems);
    case DataType::Q5_K:
      return VecDotQ5_KAvx2(static_cast<const BlockQ5_K*>(weight_row), act_row, k_elems);
    case DataType::Q6_K:
      return VecDotQ6_KAvx2(static_cast<const BlockQ6_K*>(weight_row), act_row, k_elems);
    case DataType::Q2_K:
      return VecDotBlocks256Avx2<BlockQ2_K>(weight_type, weight_row, act_row, k_elems);
    case DataType::Q3_K:
      return VecDotBlocks256Avx2<BlockQ3_K>(weight_type, weight_row, act_row, k_elems);
    case DataType::IQ4_XS:
      return VecDotBlocks256Avx2<BlockIQ4_XS>(weight_type, weight_row, act_row, k_elems);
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
        return VecDotBlocks256Avx2<Block>(weight_type, weight_row, act_row, k_elems);
      });
    case DataType::IQ4_NL:
      return VecDotLookup32Avx2<BlockIQ4_NL>(weight_type, weight_row, act_row, k_elems);
    case DataType::MXFP4:
      return VecDotLookup32Avx2<BlockMXFP4>(weight_type, weight_row, act_row, k_elems);
    case DataType::I32:
      return 0.0f;
  }
  return 0.0f;
}

void VecScaleAddAvx2(DataType row_type, const void* row, float weight, float keep, float* acc,
                     size_t n_elems) noexcept {
  const __m256 vk = _mm256_set1_ps(keep);
  const auto add8 = [&](__m256 values, __m256 w, float* a) {
    _mm256_storeu_ps(a, _mm256_fmadd_ps(values, w, _mm256_mul_ps(_mm256_loadu_ps(a), vk)));
  };
  const auto add_s8x16 = [&](__m128i q, __m256 w, float* a) {
    add8(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), w, a);
    add8(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), w, a + 8);
  };

  size_t done = 0;
  const uint8_t* rest = static_cast<const uint8_t*>(row);
  if (row_type == DataType::F16) {
    const auto* v = static_cast<const uint16_t*>(row);
    const __m256 w = _mm256_set1_ps(weight);
    for (; done + 8u <= n_elems; done += 8u) {
      add8(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + done))), w, acc + done);
    }
    rest += done * sizeof(uint16_t);
  } else if (row_type == DataType::Q8_0) {
    const auto* blocks = static_cast<const BlockQ8_0*>(row);
    for (; done + kQuantBlockSize <= n_elems; done += kQuantBlockSize, ++blocks) {
      const __m256 w = _mm256_set1_ps(weight * Fp16ToFp32Fast(blocks->d));
      add_s8x16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks->qs)), w, acc + done);
      add_s8x16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks->qs + 16)), w, acc + done + 16);
    }
    rest = reinterpret_cast<const uint8_t*>(blocks);
  } else if (row_type == DataType::Q4_0) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i bias = _mm_set1_epi8(8);
    const auto* blocks = static_cast<const BlockQ4_0*>(row);
    for (; done + kQuantBlockSize <= n_elems; done += kQuantBlockSize, ++blocks) {
      const __m256 w = _mm256_set1_ps(weight * Fp16ToFp32Fast(blocks->d));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks->qs));
      add_s8x16(_mm_sub_epi8(_mm_and_si128(raw, mask), bias), w, acc + done);
      add_s8x16(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias), w, acc + done + 16);
    }
    rest = reinterpret_cast<const uint8_t*>(blocks);
  }
  if (done < n_elems) VecScaleAddScalar(row_type, rest, weight, keep, acc + done, n_elems - done);
}

float VecUpdateStateAvx2(float* state, const float* keep, bool one_keep, const float* add, float weight,
                         const float* out, size_t n_elems) noexcept {
  const __m256 w = _mm256_set1_ps(weight);
  const __m256 factor = n_elems > 0u ? _mm256_set1_ps(keep[0]) : _mm256_setzero_ps();
  __m256 sums[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
  const auto update8 = [&](size_t i, __m256& sum) {
    const __m256 k = one_keep ? factor : _mm256_loadu_ps(keep + i);
    const __m256 s = _mm256_fmadd_ps(_mm256_loadu_ps(state + i), k, _mm256_mul_ps(_mm256_loadu_ps(add + i), w));
    _mm256_storeu_ps(state + i, s);
    sum = _mm256_fmadd_ps(s, _mm256_loadu_ps(out + i), sum);
  };
  size_t done = 0;
  for (; done + 16u <= n_elems; done += 16u) {
    update8(done, sums[0]);
    update8(done + 8u, sums[1]);
  }
  if (done + 8u <= n_elems) {
    update8(done, sums[0]);
    done += 8u;
  }
  const float sum = Hsum256(_mm256_add_ps(sums[0], sums[1]));
  if (done == n_elems) return sum;
  return sum + VecUpdateStateScalar(state + done, one_keep ? keep : keep + done, one_keep, add + done, weight,
                                    out + done, n_elems - done);
}

void QuantizeInt8RowAvx2(const float* src, size_t k_elems, int8_t* qs, float* scales, float* sums) noexcept {
  QuantizeInt8RowAvx2Impl(src, k_elems, qs, scales, sums);
}

float VecDotInt8Avx2(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept {
  return VecDotInt8Avx2Impl(weight_type, weight_row, act, k_elems);
}

void VecDotInt8PanelAvx2(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                         float out[kInt8PanelRows]) noexcept {
  VecDotInt8PanelAvx2Impl(weight_type, weight_row, act, k_elems, out);
}

}  // namespace litenpu::core

#else

namespace litenpu::core {

float VecDotToF32Avx2(DataType weight_type,
                      const void* weight_row,
                      const float* act_row,
                      size_t k_elems) noexcept {
  return VecDotToF32Scalar(weight_type, weight_row, act_row, k_elems);
}

void VecScaleAddAvx2(DataType row_type, const void* row, float weight, float keep, float* acc,
                     size_t n_elems) noexcept {
  VecScaleAddScalar(row_type, row, weight, keep, acc, n_elems);
}

float VecUpdateStateAvx2(float* state, const float* keep, bool one_keep, const float* add, float weight,
                         const float* out, size_t n_elems) noexcept {
  return VecUpdateStateScalar(state, keep, one_keep, add, weight, out, n_elems);
}

void QuantizeInt8RowAvx2(const float* src, size_t k_elems, int8_t* qs, float* scales, float* sums) noexcept {
  QuantizeInt8RowScalar(src, k_elems, qs, scales, sums);
}

float VecDotInt8Avx2(DataType weight_type, const void* weight_row, const Int8Row& act, size_t k_elems) noexcept {
  return VecDotInt8Scalar(weight_type, weight_row, act, k_elems);
}

void VecDotInt8PanelAvx2(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                         float out[kInt8PanelRows]) noexcept {
  VecDotInt8PanelScalar(weight_type, weight_row, act, k_elems, out);
}

}  // namespace litenpu::core

#endif
