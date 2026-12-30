#pragma once

// The GGML formats IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. Weights are stored as indexes into fixed
// tables of groups of 8 or 4 weights. Also TQ1_0 and TQ2_0, whose weights are -1, 0 or 1. Every format becomes whole numbers with one scale for each 16 weights.

#include <cstring>
#include <type_traits>

#include "core/quant.hpp"

namespace litenpu::core {

#pragma pack(push, 1)
struct BlockIQ1_S {
  uint16_t d;  // FP16 super-block scale, as in the formats below
  uint8_t qs[32];
  uint16_t qh[8];
};

struct BlockIQ1_M {
  uint8_t qs[32];
  uint8_t qh[16];
  uint8_t scales[8];  // four times 12 bits of scales and 4 bits of the FP16 super-block scale
};

struct BlockIQ2_XXS {
  uint16_t d;
  uint8_t qs[64];  // per 32 weights: 4 indexes, then 4 times 7 bits of signs and a 4-bit scale
};

struct BlockIQ2_XS {
  uint16_t d;
  uint16_t qs[32];  // 9-bit index and 7 bits of signs
  uint8_t scales[8];
};

struct BlockIQ2_S {
  uint16_t d;
  uint8_t qs[32];
  uint8_t signs[32];
  uint8_t qh[8];
  uint8_t scales[8];
};

struct BlockIQ3_XXS {
  uint16_t d;
  uint8_t qs[64];
  uint8_t signs[32];  // per 32 weights: 4 times 7 bits of signs and a 4-bit scale
};

struct BlockIQ3_S {
  uint16_t d;
  uint8_t qs[64];
  uint8_t qh[8];
  uint8_t signs[32];
  uint8_t scales[4];
};

struct BlockTQ1_0 {
  uint8_t qs[48];  // 5 weights per byte, as digits in base 3
  uint8_t qh[4];   // the last 16 weights, 4 per byte
  uint16_t d;
};

struct BlockTQ2_0 {
  uint8_t qs[64];
  uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockIQ1_S) == 50, "BlockIQ1_S must be 50 bytes");
static_assert(sizeof(BlockIQ1_M) == 56, "BlockIQ1_M must be 56 bytes");
static_assert(sizeof(BlockIQ2_XXS) == 66, "BlockIQ2_XXS must be 66 bytes");
static_assert(sizeof(BlockIQ2_XS) == 74, "BlockIQ2_XS must be 74 bytes");
static_assert(sizeof(BlockIQ2_S) == 82, "BlockIQ2_S must be 82 bytes");
static_assert(sizeof(BlockIQ3_XXS) == 98, "BlockIQ3_XXS must be 98 bytes");
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S must be 110 bytes");

static_assert(sizeof(BlockTQ1_0) == 54, "BlockTQ1_0 must be 54 bytes");
static_assert(sizeof(BlockTQ2_0) == 66, "BlockTQ2_0 must be 66 bytes");

// One byte per weight. The IQ1 values are multiplied by 8, because the format adds or subtracts 1/8.
struct IqTables {
  uint64_t iq2_xxs[256];
  uint64_t iq2_xs[512];
  uint64_t iq2_s[1024];
  uint64_t iq1[2048];
  uint32_t iq3_xxs[256];
  uint32_t iq3_s[512];
  uint64_t signs[256];  // 0xFF for each weight whose bit is set
};
const IqTables& GetIqTables() noexcept;

// No weight in these formats is larger than this.
constexpr int kIqMaxWeight = 62;

// Internal linkage, because this header is also used in files built for newer CPUs.
namespace {

// Changes the sign of the bytes selected by mask. No byte of v is 0, so nothing carries over.
inline uint64_t NegateBytes(uint64_t v, uint64_t mask) noexcept {
  return (v ^ mask) + (mask & 0x0101010101010101u);
}

// Eight signs from 7 bits: the number of negative weights is always even.
inline uint64_t EvenSigns(const IqTables& tables, uint32_t bits7) noexcept {
  uint32_t parity = bits7 ^ (bits7 >> 4);
  parity ^= parity >> 2;
  parity ^= parity >> 1;
  return tables.signs[bits7 | ((parity & 1u) << 7)];
}

inline uint64_t Iq3Pair(uint32_t first, uint32_t second) noexcept { return first | (uint64_t{second} << 32); }

// Adds bytes without carrying into the next one.
inline uint64_t AddBytes(uint64_t a, uint64_t b) noexcept {
  constexpr uint64_t kLow7 = 0x7F7F7F7F7F7F7F7Fu;
  return ((a & kLow7) + (b & kLow7)) ^ ((a ^ b) & ~kLow7);
}

// Eight bytes of -1 or 1.
inline uint64_t Iq1Shift(bool negative) noexcept { return negative ? ~uint64_t{0} : 0x0101010101010101u; }

template <typename Block>
inline uint16_t IqScaleBits(const Block& b) noexcept {
  return b.d;
}
inline uint16_t IqScaleBits(const BlockIQ1_M& b) noexcept {
  return static_cast<uint16_t>((b.scales[1] >> 4) | (b.scales[3] & 0xF0) | ((b.scales[5] & 0xF0) << 4) |
                               ((b.scales[7] & 0xF0) << 8));
}

// Each of these unpacks weights 32 * g to 32 * g + 31 of a block, whose scale is d. value = scale * w, where scale[0]
// is for the first 16 weights and scale[1] for the others.
inline void UnpackIqGroup(const BlockIQ1_S& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const IqTables& tables = GetIqTables();
  const uint32_t qh = b.qh[g];
  const uint64_t shift = Iq1Shift((qh & 0x8000u) != 0u);
  for (uint32_t l = 0; l < 4u; ++l) {
    w[l] = AddBytes(tables.iq1[b.qs[4u * g + l] | (((qh >> (3u * l)) & 7u) << 8)], shift);
  }
  scale[0] = scale[1] = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u) * 0.125f;
}

inline void UnpackIqGroup(const BlockIQ1_M& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const IqTables& tables = GetIqTables();
  const uint32_t scales = (b.scales[g / 2u * 2u] | (uint32_t{b.scales[g / 2u * 2u + 1u]} << 8)) >> (6u * (g % 2u));
  for (uint32_t l = 0; l < 4u; ++l) {
    const uint32_t high = (b.qh[2u * g + l / 2u] >> (4u * (l % 2u))) & 15u;
    w[l] = AddBytes(tables.iq1[b.qs[4u * g + l] | ((high & 7u) << 8)], Iq1Shift((high & 8u) != 0u));
  }
  for (uint32_t h = 0; h < 2u; ++h) {
    scale[h] = d * static_cast<float>(2u * ((scales >> (3u * h)) & 7u) + 1u) * 0.125f;
  }
}

inline void UnpackIqGroup(const BlockIQ2_XXS& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const IqTables& tables = GetIqTables();
  uint32_t signs = 0;
  std::memcpy(&signs, b.qs + 8u * g + 4u, 4);
  for (uint32_t l = 0; l < 4u; ++l) {
    w[l] = NegateBytes(tables.iq2_xxs[b.qs[8u * g + l]], EvenSigns(tables, (signs >> (7u * l)) & 127u));
  }
  scale[0] = scale[1] = d * (0.5f + static_cast<float>(signs >> 28)) * 0.25f;
}

inline void Iq2Scales(uint8_t scales, float d, float scale[2]) noexcept {
  scale[0] = d * (0.5f + static_cast<float>(scales & 0x0F)) * 0.25f;
  scale[1] = d * (0.5f + static_cast<float>(scales >> 4)) * 0.25f;
}

inline void UnpackIqGroup(const BlockIQ2_XS& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const IqTables& tables = GetIqTables();
  for (uint32_t l = 0; l < 4u; ++l) {
    const uint32_t q = b.qs[4u * g + l];
    w[l] = NegateBytes(tables.iq2_xs[q & 511u], EvenSigns(tables, q >> 9));
  }
  Iq2Scales(b.scales[g], d, scale);
}

inline void UnpackIqGroup(const BlockIQ2_S& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const IqTables& tables = GetIqTables();
  for (uint32_t l = 0; l < 4u; ++l) {
    const uint32_t index = b.qs[4u * g + l] | (((uint32_t{b.qh[g]} >> (2u * l)) & 3u) << 8);
    w[l] = NegateBytes(tables.iq2_s[index], tables.signs[b.signs[4u * g + l]]);
  }
  Iq2Scales(b.scales[g], d, scale);
}

inline void UnpackIqGroup(const BlockIQ3_XXS& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const IqTables& tables = GetIqTables();
  uint32_t signs = 0;
  std::memcpy(&signs, b.signs + 4u * g, 4);
  const uint8_t* qs = b.qs + 8u * g;
  for (uint32_t l = 0; l < 4u; ++l) {
    const uint64_t v = Iq3Pair(tables.iq3_xxs[qs[2u * l]], tables.iq3_xxs[qs[2u * l + 1u]]);
    w[l] = NegateBytes(v, EvenSigns(tables, (signs >> (7u * l)) & 127u));
  }
  scale[0] = scale[1] = d * (0.5f + static_cast<float>(signs >> 28)) * 0.5f;
}

inline void UnpackIqGroup(const BlockIQ3_S& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const IqTables& tables = GetIqTables();
  const uint8_t* qs = b.qs + 8u * g;
  const auto index = [&](uint32_t i) { return qs[i] | (((uint32_t{b.qh[g]} >> i) & 1u) << 8); };
  for (uint32_t l = 0; l < 4u; ++l) {
    const uint64_t v = Iq3Pair(tables.iq3_s[index(2u * l)], tables.iq3_s[index(2u * l + 1u)]);
    w[l] = NegateBytes(v, tables.signs[b.signs[4u * g + l]]);
  }
  scale[0] = scale[1] = d * static_cast<float>(1u + 2u * ((b.scales[g / 2u] >> (4u * (g % 2u))) & 15u));
}

// Weights from digit n (0 = first) of count bytes. A byte holds the digits as a fraction of 256, so multiplying by 3^n
// brings digit n to the top.
template <size_t count>
inline void UnpackBase3(const uint8_t* qs, uint32_t n, int8_t* w) noexcept {
  constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
  for (size_t i = 0; i < count; ++i) {
    const auto q = static_cast<uint8_t>(qs[i] * kPow3[n]);
    w[i] = static_cast<int8_t>(((q * 3) >> 8) - 1);
  }
}

inline void UnpackIqGroup(const BlockTQ1_0& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  const auto n = static_cast<uint32_t>(g);
  int8_t v[32];
  if (g < 5u) {
    UnpackBase3<32>(b.qs, n, v);
  } else if (g < 7u) {
    UnpackBase3<16>(b.qs + 32, 2u * (n - 5u), v);
    UnpackBase3<16>(b.qs + 32, 2u * (n - 5u) + 1u, v + 16);
  } else {
    UnpackBase3<16>(b.qs + 32, 4, v);
    for (uint32_t i = 0; i < 4u; ++i) UnpackBase3<4>(b.qh, i, v + 16u + 4u * i);
  }
  std::memcpy(w, v, sizeof(v));
  scale[0] = scale[1] = d;
}

inline void UnpackIqGroup(const BlockTQ2_0& b, float d, size_t g, uint64_t w[4], float scale[2]) noexcept {
  int8_t v[32];
  for (size_t i = 0; i < 32u; ++i) {
    v[i] = static_cast<int8_t>(((b.qs[(g / 4u) * 32u + i] >> (2u * (g % 4u))) & 3) - 1);
  }
  std::memcpy(w, v, sizeof(v));
  scale[0] = scale[1] = d;
}

// Calls fn with a null pointer to the block type of a format in this file, or returns otherwise.
template <typename Result, typename Fn>
inline Result VisitIqBlock(DataType dt, Result otherwise, Fn&& fn) noexcept {
  switch (dt) {
    case DataType::IQ1_S:
      return fn(static_cast<const BlockIQ1_S*>(nullptr));
    case DataType::IQ1_M:
      return fn(static_cast<const BlockIQ1_M*>(nullptr));
    case DataType::IQ2_XXS:
      return fn(static_cast<const BlockIQ2_XXS*>(nullptr));
    case DataType::IQ2_XS:
      return fn(static_cast<const BlockIQ2_XS*>(nullptr));
    case DataType::IQ2_S:
      return fn(static_cast<const BlockIQ2_S*>(nullptr));
    case DataType::IQ3_XXS:
      return fn(static_cast<const BlockIQ3_XXS*>(nullptr));
    case DataType::IQ3_S:
      return fn(static_cast<const BlockIQ3_S*>(nullptr));
    case DataType::TQ1_0:
      return fn(static_cast<const BlockTQ1_0*>(nullptr));
    case DataType::TQ2_0:
      return fn(static_cast<const BlockTQ2_0*>(nullptr));
    default:
      return otherwise;
  }
}

}  // namespace
}  // namespace litenpu::core
