#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace litenpu::llm {

using CharacterRanges = std::vector<std::pair<uint32_t, uint32_t>>;

// How strings are written.
struct StringStyle {
  bool raw = false;           // each character as it is, without the escapes of JSON
  std::string any = "char";   // the rule for any character
  CharacterRanges forbidden;  // cannot be written; only for raw text
};

// A text in GBNF for one of these characters as it is written in a string: "a", but in JSON also "\\n" for a newline.
// Empty if there is no such character. The result can be used anywhere in a sequence.
std::string CharactersToGbnf(CharacterRanges characters, const StringStyle& style = {});

// A literal in GBNF, with its quotes.
std::string LiteralToGbnf(std::string_view text);

struct SchemaPattern {
  static constexpr size_t kUnlimited = static_cast<size_t>(-1);

  std::string gbnf;       // for the inside of a string; may use the rule for any character
  size_t min_length = 0;  // in characters
  size_t max_length = 0;
};

// Translates a regular expression of JSON Schema (ECMA 262). As the standard says, it may match any part of the
// string unless it has ^ and $. Returns why that is not possible, or nothing.
std::string TranslatePattern(std::string_view pattern,
                             const StringStyle& style,
                             const std::function<std::string(const std::string&)>& add_rule,
                             SchemaPattern& out);

}  // namespace litenpu::llm
