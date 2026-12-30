#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace litenpu::llm {

// Finds the tokens that a text starts with, one byte at a time. The pieces are the spellings of all tokens by ID. They
// are passed to every call, so that the owner of both can be copied and moved.
class PieceIndex {
 public:
  // Tokens whose spelling starts with the bytes seen so far.
  struct Cursor {
    size_t begin = 0;
    size_t end = 0;
    size_t depth = 0;
  };

  // Indexes the tokens in ids. Empty pieces must not be among them.
  void Build(const std::vector<std::string>& pieces, std::vector<int32_t> ids) {
    ids_ = std::move(ids);
    std::sort(ids_.begin(), ids_.end(), [&](int32_t a, int32_t b) {
      const int order = Text(pieces, a).compare(Text(pieces, b));
      return order != 0 ? order < 0 : a < b;
    });
    size_t at = 0;
    for (size_t byte = 0; byte < 256u; ++byte) {
      first_[byte] = at;
      while (at < ids_.size() && static_cast<uint8_t>(Text(pieces, ids_[at])[0]) == byte) ++at;
    }
    first_[256] = at;
  }

  // Reads the next byte. Returns false if no token goes on like that.
  bool Next(const std::vector<std::string>& pieces, Cursor& c, char next) const {
    const uint8_t byte = static_cast<uint8_t>(next);
    if (c.depth == 0u) {
      c.begin = first_[byte];
      c.end = first_[byte + 1u];
    } else {
      // A piece that ends here sorts before those that go on.
      const auto value = [&](int32_t id) {
        const std::string& text = Text(pieces, id);
        return text.size() == c.depth ? -1 : static_cast<int>(static_cast<uint8_t>(text[c.depth]));
      };
      const auto first = ids_.begin() + static_cast<std::ptrdiff_t>(c.begin);
      const auto last = ids_.begin() + static_cast<std::ptrdiff_t>(c.end);
      const auto low = std::partition_point(first, last, [&](int32_t id) { return value(id) < byte; });
      const auto high = std::partition_point(low, last, [&](int32_t id) { return value(id) == byte; });
      c.begin = static_cast<size_t>(low - ids_.begin());
      c.end = static_cast<size_t>(high - ids_.begin());
    }
    ++c.depth;
    return c.begin < c.end;
  }

  // The token that consists of the bytes seen so far, or -1.
  int32_t Token(const std::vector<std::string>& pieces, const Cursor& c) const {
    return c.begin < c.end && Text(pieces, ids_[c.begin]).size() == c.depth ? ids_[c.begin] : -1;
  }

 private:
  static const std::string& Text(const std::vector<std::string>& pieces, int32_t id) {
    return pieces[static_cast<size_t>(id)];
  }

  std::vector<int32_t> ids_;  // sorted by spelling
  size_t first_[257] = {};    // where the pieces that start with each byte begin
};

}  // namespace litenpu::llm
