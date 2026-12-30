#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace litenpu::llm {

// Decodes the UTF-8 character at s[pos], which must exist. An invalid byte gives U+FFFD and a length of 1.
void DecodeUtf8(std::string_view s, size_t pos, uint32_t& out_cp, size_t& out_len) noexcept;

// How a family of byte-level BPE vocabularies expects text to be split before merging.
struct PreTokenizerRules {
  // Regular expressions. Each one splits the pieces that the one before it left: a match is a piece, and so is the
  // text between two matches.
  std::vector<const char*> patterns;
  bool whole_words = false;  // a piece that is a token itself is not merged from its bytes
  bool add_bos = false;      // unless tokenizer.ggml.add_bos_token says otherwise
};

// Returns the rules for a tokenizer.ggml.pre name, or nullptr if the name is unknown.
const PreTokenizerRules* FindPreTokenizer(std::string_view name);

// Splits text into pieces. Takes time and memory linear in the length of the text, for any text.
class PreTokenizer {
 public:
  PreTokenizer() = default;
  explicit PreTokenizer(const PreTokenizerRules& rules);

  std::vector<std::string_view> Split(std::string_view text) const;

  struct Program;  // a compiled pattern

 private:
  std::shared_ptr<const std::vector<Program>> programs_;
};

}  // namespace litenpu::llm
