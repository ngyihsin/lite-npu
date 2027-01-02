// Turns the pieces of tokens into text that can be sent.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace litenpu::server {

// How many bytes the UTF-8 character at the start of text has, or 0 if it is not valid. incomplete is set if more bytes
// could make it valid.
inline size_t Utf8Length(std::string_view text, bool& incomplete) noexcept {
  incomplete = false;
  const auto byte = [&](size_t i) { return static_cast<unsigned char>(text[i]); };
  const unsigned char c = byte(0);
  if (c < 0x80u) return 1;
  const size_t n = c >= 0xC2u && c < 0xE0u ? 2 : (c & 0xF0u) == 0xE0u ? 3 : c >= 0xF0u && c < 0xF5u ? 4 : 0;
  for (size_t i = 1; i < n; ++i) {
    if (i >= text.size()) {
      incomplete = true;
      return 0;
    }
    // Not longer than needed, no surrogates, and not above U+10FFFF.
    const unsigned char low = i > 1 ? 0x80u : c == 0xE0u ? 0xA0u : c == 0xF0u ? 0x90u : 0x80u;
    const unsigned char high = i > 1 ? 0xBFu : c == 0xEDu ? 0x9Fu : c == 0xF4u ? 0x8Fu : 0xBFu;
    if (byte(i) < low || byte(i) > high) return 0;
  }
  return n;
}

inline bool IsValidUtf8(std::string_view text) noexcept {
  bool incomplete = false;
  while (!text.empty()) {
    const size_t n = Utf8Length(text, incomplete);
    if (n == 0u) return false;
    text.remove_prefix(n);
  }
  return true;
}

// Replaces what is not UTF-8, since JSON can't contain it.
inline std::string ToValidUtf8(std::string_view text) {
  std::string out;
  bool incomplete = false;
  while (!text.empty()) {
    const size_t n = Utf8Length(text, incomplete);
    if (n > 0u) {
      out += text.substr(0, n);
    } else {
      out += "\xEF\xBF\xBD";
      if (incomplete) break;  // one for the whole rest
    }
    text.remove_prefix(std::max<size_t>(n, 1u));
  }
  return out;
}

// Only what can't confuse a terminal or a log.
inline std::string Printable(const std::string& text) {
  std::string out = text.substr(0, 200);
  for (char& c : out) {
    if (c < ' ' || c > '~') c = '?';
  }
  return out;
}

// Holds text back while it could still become a stop string, or is only a part of a character.
class TextStream {
 public:
  TextStream() = default;
  explicit TextStream(std::vector<std::string> stops) : stops_(std::move(stops)) {}

  // Returns the text that can be sent now. Nothing may be appended after Stopped().
  std::string Append(std::string_view piece) {
    held_ += piece;
    size_t stop = std::string::npos;
    for (const std::string& s : stops_) stop = std::min(stop, held_.find(s));
    if (stop != std::string::npos) {
      stopped_ = true;
      held_.resize(stop);
      return Finish();
    }
    size_t ready = held_.size();
    for (const std::string& s : stops_) {
      for (size_t n = std::min(held_.size(), s.size() - 1u); n > 0u; --n) {
        if (held_.compare(held_.size() - n, n, s, 0, n) == 0) {
          ready = std::min(ready, held_.size() - n);
          break;
        }
      }
    }
    // A character has at most 3 more bytes after its first one.
    for (size_t back = 1; back <= std::min<size_t>(ready, 3u); ++back) {
      const auto c = static_cast<unsigned char>(held_[ready - back]);
      if (c < 0x80u) break;
      if (c < 0xC0u) continue;
      bool incomplete = false;
      (void)Utf8Length(std::string_view(held_).substr(ready - back, back), incomplete);
      if (incomplete) ready -= back;
      break;
    }
    std::string out = ToValidUtf8(std::string_view(held_).substr(0, ready));
    held_.erase(0, ready);
    return out;
  }

  // Returns the rest.
  std::string Finish() {
    std::string out = ToValidUtf8(held_);
    held_.clear();
    return out;
  }

  bool Stopped() const noexcept { return stopped_; }

 private:
  std::vector<std::string> stops_;  // none is empty
  std::string held_;
  bool stopped_ = false;
};

}  // namespace litenpu::server
