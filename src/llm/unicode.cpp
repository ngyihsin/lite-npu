#include "llm/unicode.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>

namespace litenpu::llm::unicode {

namespace {

template <size_t N>
uint32_t Map(const Mapping (&table)[N], uint32_t cp) noexcept {
  const auto* it = std::lower_bound(std::begin(table), std::end(table), cp,
                                    [](const Mapping& m, uint32_t value) { return m.from < value; });
  return it != std::end(table) && it->from == cp ? it->to : cp;
}

}  // namespace

CharClass ClassOf(uint32_t cp) noexcept {
  const auto* it = std::upper_bound(std::begin(kClassRanges), std::end(kClassRanges), cp << 4 | 15u);
  return static_cast<CharClass>(*(it - 1) & 15u);
}

uint32_t ToLower(uint32_t cp) noexcept { return Map(kLowercase, cp); }

uint32_t BaseOf(uint32_t cp) noexcept {
  if (cp >= 0xAC00u && cp <= 0xD7A3u) return 0x1100u + (cp - 0xAC00u) / 588u;
  return Map(kBase, cp);
}

}  // namespace litenpu::llm::unicode
