#include "core/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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
    case DataType::I32:
      return false;
  }
  return false;
}

float VecDotToF32(DataType weight_type,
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
    case DataType::I32:
      return 0.0f;
  }
  return 0.0f;
}

}  // namespace litenpu::core
