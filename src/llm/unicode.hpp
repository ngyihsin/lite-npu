#pragma once

#include <cstdint>

#include "llm/unicode_tables.hpp"

namespace litenpu::llm::unicode {

CharClass ClassOf(uint32_t cp) noexcept;

// The lowercase form of a character, if that is a single character.
uint32_t ToLower(uint32_t cp) noexcept;

// The first character of the canonical decomposition, which is the character without its accents. For a Hangul syllable
// that is its first consonant, as in llama.cpp.
uint32_t BaseOf(uint32_t cp) noexcept;

}  // namespace litenpu::llm::unicode
