// Encoders that use an importance matrix, which tells how much each column of a matrix matters, and those for IQ4_NL
// and IQ4_XS, which can do without one. They follow the encoders of llama.cpp (quantize_row_*_impl in ggml-quants.c,
// see THIRD_PARTY_NOTICES) step by step, so that both write the same bytes.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/quant_encode.hpp"

namespace litenpu::core {

namespace {

// Finds a scale so that x, with values >= 0, is close to scale * level with levels from 0 to nmax. Tries 9 scales, then
// changes one level at a time while that lowers the error. n is at most 16.
float FitPositiveScale(const float* x, const float* weights, int n, int nmax, int32_t* levels) noexcept {
  float max = 0.0f;
  for (int i = 0; i < n; ++i) max = std::max(max, x[i]);
  if (max < kTinyGroup) {
    std::fill(levels, levels + n, 0);
    return 0.0f;
  }
  const auto steps = static_cast<float>(nmax);
  const auto level_at = [&](float inverse, int i) { return std::min(Nearest(inverse * x[i]), nmax); };
  const auto error = [&](float inverse) {
    const float scale = 1.0f / inverse;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
      const float diff = x[i] - scale * static_cast<float>(level_at(inverse, i));
      sum += weights[i] * diff * diff;
    }
    return sum;
  };
  float inverse = steps / max;
  float best = error(inverse);
  for (int step = -4; step <= 4; ++step) {
    if (step == 0) continue;
    const float trial = (0.1f * static_cast<float>(step) + steps) / max;
    const float trial_error = error(trial);
    if (trial_error < best) {
      best = trial_error;
      inverse = trial;
    }
  }

  float sum_xl = 0.0f;
  float sum_l2 = 0.0f;
  for (int i = 0; i < n; ++i) {
    levels[i] = std::max(level_at(inverse, i), 0);
    const auto l = static_cast<float>(levels[i]);
    sum_xl += weights[i] * x[i] * l;
    sum_l2 += weights[i] * l * l;
  }
  for (int round = 0; round < 5; ++round) {
    bool changed = false;
    for (int i = 0; i < n; ++i) {
      const float w = weights[i];
      const auto old = static_cast<float>(levels[i]);
      float rest_xl = sum_xl - w * x[i] * old;
      float rest_l2 = sum_l2 - w * old * old;
      if (!(rest_xl > 0.0f && rest_l2 > 0.0f)) continue;
      const int32_t level = std::clamp(Nearest(x[i] * rest_l2 / rest_xl), 0, nmax);
      if (level == levels[i]) continue;
      const auto l = static_cast<float>(level);
      rest_xl += w * x[i] * l;
      rest_l2 += w * l * l;
      if (rest_xl * rest_xl * sum_l2 > sum_xl * sum_xl * rest_l2) {
        levels[i] = level;
        sum_xl = rest_xl;
        sum_l2 = rest_l2;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return sum_l2 > 0.0f ? sum_xl / sum_l2 : 0.0f;
}

float SumOfSquares(const float* x, size_t n) noexcept {
  float sum = 0.0f;
  for (size_t i = 0; i < n; ++i) sum += x[i] * x[i];
  return sum;
}

float MeanSquare(const float* x, size_t n) noexcept { return SumOfSquares(x, n) / static_cast<float>(n); }

// The weights of the error in one group: importance, and more for large values. Returns their sum.
float WeighGroup(const float* x, const float* importance, float mean_square, int n, float* weights) noexcept {
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    weights[i] = importance[i] * std::sqrt(mean_square + x[i] * x[i]);
    sum += weights[i];
  }
  return sum;
}

constexpr ScaleSearch FineSearch(int nmax) noexcept { return {nmax, -0.9f, 0.05f, 36, false}; }

void EncodeBlock(const float* x, const float* importance, BlockQ2_K& out) noexcept {
  const float mean_square = MeanSquare(x, 256);
  uint8_t levels[256];
  float scales[16];
  float mins[16];
  float sums[16];
  for (int j = 0; j < 16; ++j) {
    float weights[16];
    sums[j] = WeighGroup(x + 16 * j, importance + 16 * j, mean_square, 16, weights);
    const auto [scale, neg_min] = FitScaleAndMin(x + 16 * j, weights, 16, FineSearch(3), levels + 16 * j);
    scales[j] = scale;
    mins[j] = neg_min;
  }
  int32_t s[16];
  int32_t m[16];
  out.d = Fp32ToFp16(FitPositiveScale(scales, sums, 16, 15, s));
  out.dmin = Fp32ToFp16(FitPositiveScale(mins, sums, 16, 15, m));
  const float d_all = Fp16ToFp32(out.d);
  const float dmin_all = Fp16ToFp32(out.dmin);
  for (int j = 0; j < 16; ++j) {
    out.scales[j] = static_cast<uint8_t>(s[j] | (m[j] << 4));
    const float d = d_all * static_cast<float>(s[j]);
    if (d == 0.0f) continue;
    const float dm = dmin_all * static_cast<float>(m[j]);
    for (int i = 16 * j; i < 16 * (j + 1); ++i) levels[i] = static_cast<uint8_t>(NearestIn((x[i] + dm) / d, 0, 3));
  }
  PackTwoBits(levels, out.qs);
}

void EncodeBlock(const float* x, const float* importance, BlockQ3_K& out) noexcept {
  const float mean_square = 2.0f * MeanSquare(x, 256);
  uint8_t levels[256];
  float scales[16];
  float sums[16];
  for (int j = 0; j < 16; ++j) {
    float weights[16];
    sums[j] = WeighGroup(x + 16 * j, importance + 16 * j, mean_square, 16, weights);
    scales[j] = FitScale(x + 16 * j, weights, 16, 4, levels + 16 * j);
  }
  uint8_t stored[16];
  out.d = Fp32ToFp16(FitScale(scales, sums, 16, 32, stored));
  const float d_all = Fp16ToFp32(out.d);
  std::memset(out.scales, 0, sizeof(out.scales));
  for (int j = 0; j < 16; ++j) {
    out.scales[j % 8] = static_cast<uint8_t>(out.scales[j % 8] | ((stored[j] & 15) << (j < 8 ? 0 : 4)));
    out.scales[8 + j % 4] = static_cast<uint8_t>(out.scales[8 + j % 4] | ((stored[j] >> 4) << (2 * (j / 4))));
    const float d = d_all * static_cast<float>(stored[j] - 32);
    if (d == 0.0f) continue;
    for (int i = 16 * j; i < 16 * (j + 1); ++i) levels[i] = static_cast<uint8_t>(NearestIn(x[i] / d, -4, 3) + 4);
  }
  PackLevels(levels, out);
}

// Q4_K and Q5_K.
template <typename Block>
void EncodeGroups32(const float* x, const float* importance, int nmax, Block& out) noexcept {
  const float mean_square = 2.0f * MeanSquare(x, 256);
  uint8_t levels[256];
  float scales[8];
  float mins[8];
  float sums[8];
  for (int j = 0; j < 8; ++j) {
    float weights[32];
    sums[j] = WeighGroup(x + 32 * j, importance + 32 * j, mean_square, 32, weights);
    const auto [scale, neg_min] = FitScaleAndMin(x + 32 * j, weights, 32, FineSearch(nmax), levels + 32 * j);
    scales[j] = scale;
    mins[j] = neg_min;
  }
  int32_t s[8];
  int32_t m[8];
  out.d = Fp32ToFp16(FitPositiveScale(scales, sums, 8, 63, s));
  out.dmin = Fp32ToFp16(FitPositiveScale(mins, sums, 8, 63, m));
  PackScales(s, m, out.scales);
  const float d_all = Fp16ToFp32(out.d);
  const float dmin_all = Fp16ToFp32(out.dmin);
  for (int j = 0; j < 8; ++j) {
    const float d = d_all * static_cast<float>(s[j]);
    if (d == 0.0f) continue;
    const float dm = dmin_all * static_cast<float>(m[j]);
    for (int i = 32 * j; i < 32 * (j + 1); ++i) {
      levels[i] = static_cast<uint8_t>(NearestIn((x[i] + dm) / d, 0, nmax));
    }
  }
  PackLevels(levels, out);
}

void EncodeBlock(const float* x, const float* importance, BlockQ4_K& out) noexcept {
  EncodeGroups32(x, importance, 15, out);
}
void EncodeBlock(const float* x, const float* importance, BlockQ5_K& out) noexcept {
  EncodeGroups32(x, importance, 31, out);
}

// The formats with one scale per 32 weights. Their mean square is that of the whole row.
void EncodeBlock(const float* x, const float* weights, BlockQ4_0& out) noexcept {
  uint8_t levels[32];
  out.d = Fp32ToFp16(FitScale(x, weights, 32, 8, levels));
  for (int i = 0; i < 16; ++i) out.qs[i] = static_cast<uint8_t>(levels[i] | (levels[i + 16] << 4));
}

void EncodeBlock(const float* x, const float* weights, BlockQ4_1& out) noexcept {
  uint8_t levels[32];
  const auto [scale, neg_min] = FitScaleAndMin(x, weights, 32, FineSearch(15), levels);
  out.d = Fp32ToFp16(scale);
  out.m = Fp32ToFp16(-neg_min);
  for (int i = 0; i < 16; ++i) out.qs[i] = static_cast<uint8_t>(levels[i] | (levels[i + 16] << 4));
}

template <typename Block>
void PackFiveBits(const uint8_t levels[32], Block& out) noexcept {
  uint32_t high = 0;
  for (int i = 0; i < 16; ++i) {
    out.qs[i] = static_cast<uint8_t>((levels[i] & 15) | ((levels[i + 16] & 15) << 4));
    high |= static_cast<uint32_t>(levels[i] >> 4) << i;
    high |= static_cast<uint32_t>(levels[i + 16] >> 4) << (i + 16);
  }
  std::memcpy(&out.qh, &high, sizeof(high));
}

void EncodeBlock(const float* x, const float* weights, BlockQ5_0& out) noexcept {
  uint8_t levels[32];
  out.d = Fp32ToFp16(FitScale(x, weights, 32, 16, levels));
  PackFiveBits(levels, out);
}

void EncodeBlock(const float* x, const float* weights, BlockQ5_1& out) noexcept {
  uint8_t levels[32];
  const auto [scale, neg_min] = FitScaleAndMin(x, weights, 32, FineSearch(31), levels);
  out.d = Fp32ToFp16(scale);
  out.m = Fp32ToFp16(-neg_min);
  PackFiveBits(levels, out);
}

void EncodeBlock(const float* x, const float* importance, BlockQ6_K& out) noexcept {
  EncodeQ6K(x, importance, out);
}

// The index of the level in kIq4Levels that is closest to v.
inline uint8_t NearestIq4Level(float v) noexcept {
  int index = 15;
  for (int k = 0; k < 15; ++k) index -= v < 0.5f * static_cast<float>(kIq4Levels[k] + kIq4Levels[k + 1]) ? 1 : 0;
  return static_cast<uint8_t>(index);
}

// Finds a scale so that 32 weights are close to scale * a level of IQ4. Tries 16 scales.
float FitIq4Scale(const float* x, const float* importance, float mean_square) noexcept {
  const float max = LargestByMagnitude(x, 32);
  if (std::fabs(max) < kTinyGroup) return 0.0f;
  float weights[32];
  if (importance != nullptr) {
    WeighGroup(x, importance, mean_square, 32, weights);
  } else {
    for (int i = 0; i < 32; ++i) weights[i] = x[i] * x[i];
  }
  constexpr int kSteps = 7;
  const auto lowest = static_cast<float>(kIq4Levels[0]);
  float scale = 0.0f;
  float best = 0.0f;
  const auto attempt = [&](float inverse, bool first) {
    float sum_xl = 0.0f;
    float sum_l2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const auto l = static_cast<float>(kIq4Levels[NearestIq4Level(inverse * x[i])]);
      sum_xl += weights[i] * l * x[i];
      sum_l2 += weights[i] * l * l;
    }
    if (sum_l2 > 0.0f && (first || sum_xl * sum_xl > best * sum_l2)) {
      scale = sum_xl / sum_l2;
      best = scale * sum_xl;
    }
  };
  attempt(1.0f / (-max / lowest), true);
  for (int step = -kSteps; step <= kSteps; ++step) attempt((static_cast<float>(step) + lowest) / max, false);
  return scale;
}

void PackIq4Group(const float* x, float scale, uint8_t qs[16]) noexcept {
  const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
  for (int i = 0; i < 16; ++i) {
    qs[i] = static_cast<uint8_t>(NearestIq4Level(inverse * x[i]) | (NearestIq4Level(inverse * x[i + 16]) << 4));
  }
}

// The importance may be null here.
void EncodeBlock(const float* x, const float* importance, BlockIQ4_NL& out) noexcept {
  const float scale = FitIq4Scale(x, importance, SumOfSquares(x, 32) * (2.0f / 32.0f));
  out.d = Fp32ToFp16(scale);
  PackIq4Group(x, scale, out.qs);
}

void EncodeBlock(const float* x, const float* importance, BlockIQ4_XS& out) noexcept {
  const float mean_square = SumOfSquares(x, 256) * (2.0f / 256.0f);
  float scales[8];
  for (int j = 0; j < 8; ++j) {
    scales[j] = FitIq4Scale(x + 32 * j, importance != nullptr ? importance + 32 * j : nullptr, mean_square);
  }
  const float d = -LargestByMagnitude(scales, 8) / 32.0f;
  const float inverse = d != 0.0f ? 1.0f / d : 0.0f;
  std::memset(&out, 0, sizeof(out));
  out.d = Fp32ToFp16(d);
  for (int j = 0; j < 8; ++j) {
    const int32_t s = NearestIn(inverse * scales[j], -32, 31);
    PackIq4Group(x + 32 * j, d * static_cast<float>(s), out.qs + 16 * j);
    const auto stored = static_cast<uint32_t>(s + 32);
    out.scales_l[j / 2] = static_cast<uint8_t>(out.scales_l[j / 2] | ((stored & 15u) << (4 * (j % 2))));
    out.scales_h = static_cast<uint16_t>(out.scales_h | ((stored >> 4) << (2 * j)));
  }
}

template <typename Block>
bool EncodeRow(const float* src, const float* importance, void* dst, size_t n_elems, size_t block_size) noexcept {
  if (n_elems % block_size != 0u) return false;
  auto* out = static_cast<Block*>(dst);
  for (size_t at = 0; at < n_elems; at += block_size, ++out) {
    EncodeBlock(src + at, importance != nullptr ? importance + at : nullptr, *out);
  }
  return true;
}

template <typename Block>
bool EncodeRowOf32(const float* src, const float* importance, void* dst, size_t n_elems) noexcept {
  if (n_elems % kQuantBlockSize != 0u) return false;
  const float mean_square = MeanSquare(src, n_elems);
  auto* out = static_cast<Block*>(dst);
  for (size_t at = 0; at < n_elems; at += kQuantBlockSize, ++out) {
    float weights[kQuantBlockSize];
    WeighGroup(src + at, importance + at, mean_square, static_cast<int>(kQuantBlockSize), weights);
    EncodeBlock(src + at, weights, *out);
  }
  return true;
}

}  // namespace

void QuantizeF32ToIQ4_NL(const float* src, BlockIQ4_NL* dst, size_t n_elems) noexcept {
  PadAndEncode(src, dst, n_elems, kQuantBlockSize, [](const float* x, BlockIQ4_NL& b) { EncodeBlock(x, nullptr, b); });
}
void QuantizeF32ToIQ4_XS(const float* src, BlockIQ4_XS* dst, size_t n_elems) noexcept {
  PadAndEncode(src, dst, n_elems, kQuantKBlockSize, [](const float* x, BlockIQ4_XS& b) { EncodeBlock(x, nullptr, b); });
}

bool QuantizeRowWithImportance(DataType dt, const float* src, const float* importance, void* dst,
                               size_t n_elems) noexcept {
  if (importance == nullptr) return QuantizeRowFromF32(dt, src, dst, n_elems);
  switch (dt) {
    case DataType::Q4_0: return EncodeRowOf32<BlockQ4_0>(src, importance, dst, n_elems);
    case DataType::Q4_1: return EncodeRowOf32<BlockQ4_1>(src, importance, dst, n_elems);
    case DataType::Q5_0: return EncodeRowOf32<BlockQ5_0>(src, importance, dst, n_elems);
    case DataType::Q5_1: return EncodeRowOf32<BlockQ5_1>(src, importance, dst, n_elems);
    case DataType::Q2_K: return EncodeRow<BlockQ2_K>(src, importance, dst, n_elems, kQuantKBlockSize);
    case DataType::Q3_K: return EncodeRow<BlockQ3_K>(src, importance, dst, n_elems, kQuantKBlockSize);
    case DataType::Q4_K: return EncodeRow<BlockQ4_K>(src, importance, dst, n_elems, kQuantKBlockSize);
    case DataType::Q5_K: return EncodeRow<BlockQ5_K>(src, importance, dst, n_elems, kQuantKBlockSize);
    case DataType::Q6_K: return EncodeRow<BlockQ6_K>(src, importance, dst, n_elems, kQuantKBlockSize);
    case DataType::IQ4_NL: return EncodeRow<BlockIQ4_NL>(src, importance, dst, n_elems, kQuantBlockSize);
    case DataType::IQ4_XS: return EncodeRow<BlockIQ4_XS>(src, importance, dst, n_elems, kQuantKBlockSize);
    default: return QuantizeRowFromF32(dt, src, dst, n_elems);
  }
}

}  // namespace litenpu::core
