#pragma once

// What the encoders with and without an importance matrix share. The steps and their order are those of the encoders
// in llama.cpp (ggml-quants.c, see THIRD_PARTY_NOTICES), so that both write the same bytes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "core/quant.hpp"

namespace litenpu::core {

constexpr float kTinyGroup = 1e-15f;  // a group with only smaller values counts as zero

// Rounds half to even. Far values only need to stay far, because every caller clamps the result.
inline int32_t Nearest(float v) noexcept {
  const float shifted = std::clamp(v, -4194303.0f, 4194303.0f) + 12582912.0f;
  int32_t bits = 0;
  std::memcpy(&bits, &shifted, sizeof(bits));
  return (bits & 0x007FFFFF) - 0x00400000;
}

inline int32_t NearestIn(float v, int32_t lo, int32_t hi) noexcept { return std::clamp(Nearest(v), lo, hi); }

inline float LargestByMagnitude(const float* x, int n) noexcept {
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
  float stride;
  int steps;
  bool absolute_error;  // instead of squared
};

inline ScaleAndMin FitScaleAndMin(const float* x,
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
    inverse = (search.first + search.stride * static_cast<float>(step) + nmax) / (max - min);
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

// Finds a scale so that x is close to scale * level with levels from -nmax to nmax - 1, which are stored as 0 to
// 2 * nmax - 1. Tries 19 scales. n is at most 32.
inline float FitScale(const float* x, const float* weights, int n, int nmax, uint8_t* levels) noexcept {
  const auto steps = static_cast<float>(nmax);
  const float max = LargestByMagnitude(x, n);
  if (std::fabs(max) < kTinyGroup) {
    std::memset(levels, 0, static_cast<size_t>(n));
    return 0.0f;
  }
  float scale = 0.0f;
  float best = 0.0f;
  const auto attempt = [&](float inverse, bool first) {
    float sum_xl = 0.0f;
    float sum_l2 = 0.0f;
    uint8_t trial[32];
    for (int i = 0; i < n; ++i) {
      const int32_t level = NearestIn(inverse * x[i], -nmax, nmax - 1);
      trial[i] = static_cast<uint8_t>(level + nmax);
      const auto l = static_cast<float>(level);
      const float w = weights[i];
      sum_xl += w * x[i] * l;
      sum_l2 += w * l * l;
    }
    if (first || (sum_l2 > 0.0f && sum_xl * sum_xl > best * sum_l2)) {
      scale = sum_l2 != 0.0f ? sum_xl / sum_l2 : 0.0f;
      best = scale * sum_xl;
      std::memcpy(levels, trial, static_cast<size_t>(n));
    }
  };
  attempt(-steps / max, true);
  for (int step = -9; step <= 9; ++step) {
    if (step != 0) attempt(-(steps + 0.1f * static_cast<float>(step)) / max, false);
  }
  return scale;
}

// Four 2-bit levels per byte, as in Q2_K and Q3_K.
inline void PackTwoBits(const uint8_t* levels, uint8_t qs[64]) noexcept {
  for (int half = 0; half < 2; ++half) {
    const uint8_t* l = levels + 128 * half;
    for (int i = 0; i < 32; ++i) {
      qs[32 * half + i] = static_cast<uint8_t>(l[i] | (l[i + 32] << 2) | (l[i + 64] << 4) | (l[i + 96] << 6));
    }
  }
}

inline void PackLevels(const uint8_t* levels, BlockQ3_K& out) noexcept {
  std::memset(out.hmask, 0, sizeof(out.hmask));
  uint8_t low[256];
  for (int i = 0; i < 256; ++i) {
    const auto level = static_cast<uint32_t>(levels[i]);
    low[i] = static_cast<uint8_t>(level & 3u);
    out.hmask[i % 32] = static_cast<uint8_t>(out.hmask[i % 32] | ((level >> 2) << (i / 32)));
  }
  PackTwoBits(low, out.qs);
}

// The 6-bit scales and mins of Q4_K and Q5_K.
inline void PackScales(const int32_t s[8], const int32_t m[8], uint8_t packed[12]) noexcept {
  for (int j = 0; j < 4; ++j) {
    packed[j] = static_cast<uint8_t>(s[j] | ((s[j + 4] >> 4) << 6));
    packed[j + 4] = static_cast<uint8_t>(m[j] | ((m[j + 4] >> 4) << 6));
    packed[j + 8] = static_cast<uint8_t>((s[j + 4] & 15) | ((m[j + 4] & 15) << 4));
  }
}

inline void PackLevels(const uint8_t* levels, BlockQ4_K& out) noexcept {
  for (int part = 0; part < 4; ++part) {
    const uint8_t* l = levels + 64 * part;
    for (int i = 0; i < 32; ++i) out.qs[32 * part + i] = static_cast<uint8_t>(l[i] | (l[i + 32] << 4));
  }
}

inline void PackLevels(const uint8_t* levels, BlockQ5_K& out) noexcept {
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

inline void PackLevels(const uint8_t* levels, BlockQ6_K& out) noexcept {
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

// weights: how much the error of each value counts.
inline void EncodeQ6K(const float* x, const float* weights, BlockQ6_K& out) noexcept {
  uint8_t levels[256];
  float scales[16];
  for (int j = 0; j < 16; ++j) scales[j] = FitScale(x + 16 * j, weights + 16 * j, 16, 32, levels + 16 * j);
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
  PackLevels(levels, out);
}

// Encodes a row block by block. If the last block is not full, zeros are added.
template <typename Block, typename Encode>
void PadAndEncode(const float* src, Block* dst, size_t n_elems, size_t block_size, const Encode& encode) noexcept {
  size_t at = 0;
  for (; at + block_size <= n_elems; at += block_size) encode(src + at, *dst++);
  if (at < n_elems) {
    float padded[kQuantKBlockSize] = {};
    std::copy(src + at, src + n_elems, padded);
    encode(padded, *dst);
  }
}

}  // namespace litenpu::core
