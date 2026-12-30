// Encoders for the K-quant formats. They follow the reference encoders of llama.cpp (quantize_row_*_ref in
// ggml-quants.c, see THIRD_PARTY_NOTICES) step by step, so that both write the same bytes.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/quant_encode.hpp"

namespace litenpu::core {

namespace {

// Scale for 16 weights of Q3_K, with levels from -4 to 3 stored as 0 to 7. Changes one level at a time while that
// lowers the error.
float FitScaleQ3(const float* x, uint8_t* stored) noexcept {
  int8_t levels[16];
  const float max = LargestByMagnitude(x, 16);
  if (std::fabs(max) < kTinyGroup) {
    std::memset(stored, 0, 16);
    return 0.0f;
  }
  const float inverse = -4.0f / max;
  float sum_xl = 0.0f;
  float sum_l2 = 0.0f;
  for (int i = 0; i < 16; ++i) {
    const int32_t level = NearestIn(inverse * x[i], -4, 3);
    levels[i] = static_cast<int8_t>(level);
    const auto l = static_cast<float>(level);
    const float w = x[i] * x[i];
    sum_xl += w * x[i] * l;
    sum_l2 += w * l * l;
  }
  for (int round = 0; round < 5; ++round) {
    bool changed = false;
    for (int i = 0; i < 16; ++i) {
      const float w = x[i] * x[i];
      const auto old = static_cast<float>(levels[i]);
      float rest_xl = sum_xl - w * x[i] * old;
      if (!(rest_xl > 0.0f)) continue;
      float rest_l2 = sum_l2 - w * old * old;
      const int32_t level = NearestIn(x[i] * rest_l2 / rest_xl, -4, 3);
      if (level == levels[i]) continue;
      const auto l = static_cast<float>(level);
      rest_xl += w * x[i] * l;
      rest_l2 += w * l * l;
      if (rest_l2 > 0.0f && rest_xl * rest_xl * sum_l2 > sum_xl * sum_xl * rest_l2) {
        levels[i] = static_cast<int8_t>(level);
        sum_xl = rest_xl;
        sum_l2 = rest_l2;
        changed = true;
      }
    }
    if (!changed) break;
  }
  for (int i = 0; i < 16; ++i) stored[i] = static_cast<uint8_t>(levels[i] + 4);
  return sum_l2 > 0.0f ? sum_xl / sum_l2 : 0.0f;
}

void EncodeBlock(const float* x, BlockQ2_K& out) noexcept {
  uint8_t levels[256];
  float scales[16];
  float mins[16];
  float max_scale = 0.0f;
  float max_min = 0.0f;
  for (int j = 0; j < 16; ++j) {
    const float* group = x + 16 * j;
    float weights[16];
    for (int i = 0; i < 16; ++i) weights[i] = std::fabs(group[i]);
    const auto [scale, neg_min] = FitScaleAndMin(group, weights, 16, {3, -0.5f, 0.1f, 15, true}, levels + 16 * j);
    scales[j] = scale;
    mins[j] = neg_min;
    max_scale = std::max(max_scale, scale);
    max_min = std::max(max_min, neg_min);
  }

  const float inv_scale = max_scale > 0.0f ? 15.0f / max_scale : 0.0f;
  const float inv_min = max_min > 0.0f ? 15.0f / max_min : 0.0f;
  out.d = Fp32ToFp16(max_scale / 15.0f);
  out.dmin = Fp32ToFp16(max_min / 15.0f);
  const float d_all = Fp16ToFp32(out.d);
  const float dmin_all = Fp16ToFp32(out.dmin);
  for (int j = 0; j < 16; ++j) {
    const int32_t s = NearestIn(inv_scale * scales[j], 0, 15);
    const int32_t m = NearestIn(inv_min * mins[j], 0, 15);
    out.scales[j] = static_cast<uint8_t>(s | (m << 4));
    const float d = d_all * static_cast<float>(s);
    if (d == 0.0f) continue;
    const float dm = dmin_all * static_cast<float>(m);
    for (int i = 16 * j; i < 16 * (j + 1); ++i) levels[i] = static_cast<uint8_t>(NearestIn((x[i] + dm) / d, 0, 3));
  }
  PackTwoBits(levels, out.qs);
}

void EncodeBlock(const float* x, BlockQ3_K& out) noexcept {
  uint8_t levels[256];
  float scales[16];
  for (int j = 0; j < 16; ++j) scales[j] = FitScaleQ3(x + 16 * j, levels + 16 * j);
  const float max_scale = LargestByMagnitude(scales, 16);

  std::memset(&out, 0, sizeof(out));
  if (max_scale != 0.0f) {
    const float inverse = -32.0f / max_scale;
    out.d = Fp32ToFp16(1.0f / inverse);
    const float d_all = Fp16ToFp32(out.d);
    for (int j = 0; j < 16; ++j) {
      const int32_t s = NearestIn(inverse * scales[j], -32, 31);
      const int32_t stored = s + 32;
      out.scales[j % 8] = static_cast<uint8_t>(out.scales[j % 8] | ((stored & 15) << (j < 8 ? 0 : 4)));
      out.scales[8 + j % 4] = static_cast<uint8_t>(out.scales[8 + j % 4] | ((stored >> 4) << (2 * (j / 4))));
      const float d = d_all * static_cast<float>(s);
      if (d == 0.0f) continue;
      for (int i = 16 * j; i < 16 * (j + 1); ++i) levels[i] = static_cast<uint8_t>(NearestIn(x[i] / d, -4, 3) + 4);
    }
  }

  PackLevels(levels, out);
}

// The scales, mins and levels that Q4_K and Q5_K share.
template <typename Block>
void EncodeGroups32(const float* x, const ScaleSearch& search, Block& out, uint8_t levels[256]) noexcept {
  float scales[8];
  float mins[8];
  float max_scale = 0.0f;
  float max_min = 0.0f;
  for (int j = 0; j < 8; ++j) {
    const float* group = x + 32 * j;
    float sum_x2 = 0.0f;
    for (int i = 0; i < 32; ++i) sum_x2 += group[i] * group[i];
    const float rms = std::sqrt(sum_x2 / 32.0f);
    float weights[32];
    for (int i = 0; i < 32; ++i) weights[i] = rms + std::fabs(group[i]);
    const auto [scale, neg_min] = FitScaleAndMin(group, weights, 32, search, levels + 32 * j);
    scales[j] = scale;
    mins[j] = neg_min;
    max_scale = std::max(max_scale, scale);
    max_min = std::max(max_min, neg_min);
  }

  const float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
  const float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
  out.d = Fp32ToFp16(max_scale / 63.0f);
  out.dmin = Fp32ToFp16(max_min / 63.0f);
  const float d_all = Fp16ToFp32(out.d);
  const float dmin_all = Fp16ToFp32(out.dmin);
  int32_t s[8];
  int32_t m[8];
  for (int j = 0; j < 8; ++j) {
    s[j] = NearestIn(inv_scale * scales[j], 0, 63);
    m[j] = NearestIn(inv_min * mins[j], 0, 63);
    const float d = d_all * static_cast<float>(s[j]);
    if (d == 0.0f) continue;
    const float dm = dmin_all * static_cast<float>(m[j]);
    for (int i = 32 * j; i < 32 * (j + 1); ++i) {
      levels[i] = static_cast<uint8_t>(NearestIn((x[i] + dm) / d, 0, search.nmax));
    }
  }
  PackScales(s, m, out.scales);
}

void EncodeBlock(const float* x, BlockQ4_K& out) noexcept {
  uint8_t levels[256];
  EncodeGroups32(x, {15, -1.0f, 0.1f, 20, false}, out, levels);
  PackLevels(levels, out);
}

void EncodeBlock(const float* x, BlockQ5_K& out) noexcept {
  uint8_t levels[256];
  EncodeGroups32(x, {31, -0.5f, 0.1f, 15, false}, out, levels);
  PackLevels(levels, out);
}

void EncodeBlock(const float* x, BlockQ6_K& out) noexcept {
  float weights[256];
  for (int i = 0; i < 256; ++i) weights[i] = x[i] * x[i];
  EncodeQ6K(x, weights, out);
}

template <typename Block>
void EncodeRow(const float* src, Block* dst, size_t n_elems) noexcept {
  PadAndEncode(src, dst, n_elems, kQuantKBlockSize, [](const float* x, Block& out) { EncodeBlock(x, out); });
}

}  // namespace

void QuantizeF32ToQ2_K(const float* src, BlockQ2_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ3_K(const float* src, BlockQ3_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ4_K(const float* src, BlockQ4_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ5_K(const float* src, BlockQ5_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ6_K(const float* src, BlockQ6_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }

}  // namespace litenpu::core
