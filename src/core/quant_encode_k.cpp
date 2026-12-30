// Encoders for the K-quant formats. They follow the reference encoders of llama.cpp (quantize_row_*_ref in
// ggml-quants.c, see THIRD_PARTY_NOTICES) step by step, so that both write the same bytes.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/quant.hpp"

namespace litenpu::core {

namespace {

constexpr float kTinyGroup = 1e-15f;  // a group with only smaller values counts as zero

// Rounds half to even. Far values only need to stay far, because every caller clamps the result.
inline int32_t Nearest(float v) noexcept {
  const float shifted = std::clamp(v, -4194303.0f, 4194303.0f) + 12582912.0f;
  int32_t bits = 0;
  std::memcpy(&bits, &shifted, sizeof(bits));
  return (bits & 0x007FFFFF) - 0x00400000;
}

inline int32_t NearestIn(float v, int32_t lo, int32_t hi) noexcept { return std::clamp(Nearest(v), lo, hi); }

float LargestByMagnitude(const float* x, int n) noexcept {
  float amax = 0.0f;
  float max = 0.0f;
  for (int i = 0; i < n; ++i) {
    if (std::fabs(x[i]) > amax) {
      amax = std::fabs(x[i]);
      max = x[i];
    }
  }
  return max;
}

// Finds scale and min (<= 0) so that x is close to scale * level + min with levels from 0 to nmax. Tries steps + 1
// scales and solves for the best scale and min of each. Returns the scale and -min.
struct ScaleAndMin {
  float scale;
  float neg_min;
};

struct ScaleSearch {
  int nmax;
  float first;
  int steps;
  bool absolute_error;  // instead of squared
};

ScaleAndMin FitScaleAndMin(const float* x,
                           const float* weights,
                           int n,
                           const ScaleSearch& search,
                           uint8_t* levels) noexcept {
  const auto nmax = static_cast<float>(search.nmax);
  float min = x[0];
  float max = x[0];
  float sum_w = weights[0];
  float sum_x = sum_w * x[0];
  for (int i = 1; i < n; ++i) {
    if (x[i] < min) min = x[i];
    if (x[i] > max) max = x[i];
    sum_w += weights[i];
    sum_x += weights[i] * x[i];
  }
  if (min > 0.0f) min = 0.0f;
  if (max == min) {
    std::memset(levels, 0, static_cast<size_t>(n));
    return {0.0f, -min};
  }

  const auto error = [&](const uint8_t* l, float scale, float offset) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
      float diff = scale * static_cast<float>(l[i]) + offset - x[i];
      diff = search.absolute_error ? std::fabs(diff) : diff * diff;
      sum += weights[i] * diff;
    }
    return sum;
  };

  float inverse = nmax / (max - min);
  float scale = 1.0f / inverse;
  for (int i = 0; i < n; ++i) levels[i] = static_cast<uint8_t>(NearestIn(inverse * (x[i] - min), 0, search.nmax));
  float best = error(levels, scale, min);

  uint8_t trial[32];
  for (int step = 0; step <= search.steps; ++step) {
    inverse = (search.first + 0.1f * static_cast<float>(step) + nmax) / (max - min);
    float sum_l = 0.0f;
    float sum_l2 = 0.0f;
    float sum_xl = 0.0f;
    for (int i = 0; i < n; ++i) {
      const int32_t level = NearestIn(inverse * (x[i] - min), 0, search.nmax);
      trial[i] = static_cast<uint8_t>(level);
      const auto l = static_cast<float>(level);
      const float w = weights[i];
      sum_l += w * l;
      sum_l2 += w * l * l;
      sum_xl += w * l * x[i];
    }
    const float det = sum_w * sum_l2 - sum_l * sum_l;
    if (!(det > 0.0f)) continue;
    float trial_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
    float trial_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
    if (trial_min > 0.0f) {
      trial_min = 0.0f;
      trial_scale = sum_xl / sum_l2;
    }
    const float trial_error = error(trial, trial_scale, trial_min);
    if (trial_error < best) {
      std::memcpy(levels, trial, static_cast<size_t>(n));
      best = trial_error;
      scale = trial_scale;
      min = trial_min;
    }
  }
  return {scale, -min};
}

// Scale for 16 weights of Q3_K, with levels from -4 to 3 stored as 0 to 7. Changes one level at a time while that
// lowers the error.
float FitScaleQ3(const float* x, int8_t* levels) noexcept {
  const float max = LargestByMagnitude(x, 16);
  if (std::fabs(max) < kTinyGroup) {
    std::memset(levels, 0, 16);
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
  for (int i = 0; i < 16; ++i) levels[i] = static_cast<int8_t>(levels[i] + 4);
  return sum_l2 > 0.0f ? sum_xl / sum_l2 : 0.0f;
}

// Scale for 16 weights of Q6_K, with levels from -32 to 31 stored as 0 to 63.
float FitScaleQ6(const float* x, uint8_t* levels) noexcept {
  const float max = LargestByMagnitude(x, 16);
  if (std::fabs(max) < kTinyGroup) {
    std::memset(levels, 0, 16);
    return 0.0f;
  }
  float scale = 0.0f;
  float best = 0.0f;
  const auto attempt = [&](float inverse, bool first) {
    float sum_xl = 0.0f;
    float sum_l2 = 0.0f;
    uint8_t trial[16];
    for (int i = 0; i < 16; ++i) {
      const int32_t level = NearestIn(inverse * x[i], -32, 31);
      trial[i] = static_cast<uint8_t>(level + 32);
      const auto l = static_cast<float>(level);
      const float w = x[i] * x[i];
      sum_xl += w * x[i] * l;
      sum_l2 += w * l * l;
    }
    if (first || (sum_l2 > 0.0f && sum_xl * sum_xl > best * sum_l2)) {
      scale = sum_l2 != 0.0f ? sum_xl / sum_l2 : 0.0f;
      best = scale * sum_xl;
      std::memcpy(levels, trial, sizeof(trial));
    }
  };
  attempt(-32.0f / max, true);
  for (int step = -9; step <= 9; ++step) {
    if (step != 0) attempt(-(32.0f + 0.1f * static_cast<float>(step)) / max, false);
  }
  return scale;
}

// Four 2-bit levels per byte, as in Q2_K and Q3_K.
void PackTwoBits(const uint8_t* levels, uint8_t qs[64]) noexcept {
  for (int half = 0; half < 2; ++half) {
    const uint8_t* l = levels + 128 * half;
    for (int i = 0; i < 32; ++i) {
      qs[32 * half + i] = static_cast<uint8_t>(l[i] | (l[i + 32] << 2) | (l[i + 64] << 4) | (l[i + 96] << 6));
    }
  }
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
    const auto [scale, neg_min] = FitScaleAndMin(group, weights, 16, {3, -0.5f, 15, true}, levels + 16 * j);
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
  int8_t levels[256];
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
      for (int i = 16 * j; i < 16 * (j + 1); ++i) levels[i] = static_cast<int8_t>(NearestIn(x[i] / d, -4, 3) + 4);
    }
  }

  uint8_t low[256];
  for (int i = 0; i < 256; ++i) {
    const auto level = static_cast<uint32_t>(levels[i]);
    low[i] = static_cast<uint8_t>(level & 3u);
    out.hmask[i % 32] = static_cast<uint8_t>(out.hmask[i % 32] | ((level >> 2) << (i / 32)));
  }
  PackTwoBits(low, out.qs);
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
  for (int j = 0; j < 4; ++j) {
    out.scales[j] = static_cast<uint8_t>(s[j] | ((s[j + 4] >> 4) << 6));
    out.scales[j + 4] = static_cast<uint8_t>(m[j] | ((m[j + 4] >> 4) << 6));
    out.scales[j + 8] = static_cast<uint8_t>((s[j + 4] & 15) | ((m[j + 4] & 15) << 4));
  }
}

void EncodeBlock(const float* x, BlockQ4_K& out) noexcept {
  uint8_t levels[256];
  EncodeGroups32(x, {15, -1.0f, 20, false}, out, levels);
  for (int part = 0; part < 4; ++part) {
    const uint8_t* l = levels + 64 * part;
    for (int i = 0; i < 32; ++i) out.qs[32 * part + i] = static_cast<uint8_t>(l[i] | (l[i + 32] << 4));
  }
}

void EncodeBlock(const float* x, BlockQ5_K& out) noexcept {
  uint8_t levels[256];
  EncodeGroups32(x, {31, -0.5f, 15, false}, out, levels);
  std::memset(out.qh, 0, sizeof(out.qh));
  for (int part = 0; part < 4; ++part) {
    const uint8_t* l = levels + 64 * part;
    for (int i = 0; i < 32; ++i) {
      out.qs[32 * part + i] = static_cast<uint8_t>((l[i] & 15) | ((l[i + 32] & 15) << 4));
      const int high = (l[i] >> 4) | ((l[i + 32] >> 4) << 1);
      out.qh[i] = static_cast<uint8_t>(out.qh[i] | (high << (2 * part)));
    }
  }
}

void EncodeBlock(const float* x, BlockQ6_K& out) noexcept {
  uint8_t levels[256];
  float scales[16];
  for (int j = 0; j < 16; ++j) scales[j] = FitScaleQ6(x + 16 * j, levels + 16 * j);
  const float max_scale = LargestByMagnitude(scales, 16);
  if (std::fabs(max_scale) < kTinyGroup) {
    std::memset(&out, 0, sizeof(out));
    return;
  }
  const float inverse = -128.0f / max_scale;
  out.d = Fp32ToFp16(1.0f / inverse);
  const float d_all = Fp16ToFp32(out.d);
  for (int j = 0; j < 16; ++j) {
    const int32_t s = NearestIn(inverse * scales[j], -128, 127);
    out.scales[j] = static_cast<int8_t>(s);
    const float d = d_all * static_cast<float>(s);
    if (d == 0.0f) continue;
    for (int i = 16 * j; i < 16 * (j + 1); ++i) levels[i] = static_cast<uint8_t>(NearestIn(x[i] / d, -32, 31) + 32);
  }
  for (int half = 0; half < 2; ++half) {
    const uint8_t* l = levels + 128 * half;
    for (int i = 0; i < 32; ++i) {
      out.ql[64 * half + i] = static_cast<uint8_t>((l[i] & 15) | ((l[i + 64] & 15) << 4));
      out.ql[64 * half + 32 + i] = static_cast<uint8_t>((l[i + 32] & 15) | ((l[i + 96] & 15) << 4));
      out.qh[32 * half + i] = static_cast<uint8_t>((l[i] >> 4) | ((l[i + 32] >> 4) << 2) | ((l[i + 64] >> 4) << 4) |
                                                   ((l[i + 96] >> 4) << 6));
    }
  }
}

template <typename Block>
void EncodeRow(const float* src, Block* dst, size_t n_elems) noexcept {
  size_t b = 0;
  for (; (b + 1u) * kQuantKBlockSize <= n_elems; ++b) EncodeBlock(src + b * kQuantKBlockSize, dst[b]);
  const size_t done = b * kQuantKBlockSize;
  if (done < n_elems) {
    float padded[kQuantKBlockSize] = {};
    std::copy(src + done, src + n_elems, padded);
    EncodeBlock(padded, dst[b]);
  }
}

}  // namespace

void QuantizeF32ToQ2_K(const float* src, BlockQ2_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ3_K(const float* src, BlockQ3_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ4_K(const float* src, BlockQ4_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ5_K(const float* src, BlockQ5_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }
void QuantizeF32ToQ6_K(const float* src, BlockQ6_K* dst, size_t n_elems) noexcept { EncodeRow(src, dst, n_elems); }

}  // namespace litenpu::core
