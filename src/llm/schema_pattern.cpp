#include "llm/schema_pattern.hpp"

#include <algorithm>
#include <optional>

#include "llm/json.hpp"
#include "llm/pre_tokenizer.hpp"

namespace litenpu::llm {

namespace {

constexpr uint32_t kLastCharacter = 0x10FFFF;
constexpr int kMaxDepth = 64;
constexpr size_t kMaxRepetitions = 100000;
constexpr size_t kUnlimited = SchemaPattern::kUnlimited;

size_t Times(size_t a, size_t b) {
  if (a == 0u || b == 0u) return 0u;
  return a == kUnlimited || b == kUnlimited || a > kUnlimited / b ? kUnlimited : a * b;
}

size_t Plus(size_t a, size_t b) { return a > kUnlimited - b ? kUnlimited : a + b; }

// Sorts the ranges and joins those that touch.
void Normalize(CharacterRanges& ranges) {
  std::sort(ranges.begin(), ranges.end());
  CharacterRanges merged;
  for (const auto& r : ranges) {
    if (!merged.empty() && r.first <= merged.back().second + 1u) {
      merged.back().second = std::max(merged.back().second, r.second);
    } else {
      merged.push_back(r);
    }
  }
  ranges = std::move(merged);
}

CharacterRanges Without(CharacterRanges from, CharacterRanges removed) {
  Normalize(from);
  Normalize(removed);
  CharacterRanges out;
  size_t next = 0;
  for (auto [first, last] : from) {
    while (next < removed.size() && removed[next].second < first) ++next;
    for (size_t i = next; i < removed.size() && removed[i].first <= last && first <= last; ++i) {
      if (removed[i].first > first) out.emplace_back(first, removed[i].first - 1u);
      first = removed[i].second + 1u;
    }
    if (first <= last) out.emplace_back(first, last);
  }
  return out;
}

CharacterRanges Inverted(const CharacterRanges& ranges) { return Without({{0u, kLastCharacter}}, ranges); }

std::string Escaped(uint32_t c) {
  constexpr std::string_view kHex = "0123456789ABCDEF";
  if (c < 0x7Fu && c >= 0x20u) {
    const char text = static_cast<char>(c);
    return std::string_view("\"\\[]-^").find(text) == std::string_view::npos || text == '^' ? std::string(1, text)
                                                                                           : std::string{'\\', text};
  }
  std::string out = c < 0x100u ? "\\x" : c < 0x10000u ? "\\u" : "\\U";
  for (int shift = c < 0x100u ? 4 : c < 0x10000u ? 12 : 28; shift >= 0; shift -= 4) out += kHex[(c >> shift) & 15u];
  return out;
}

std::string Class(const CharacterRanges& ranges) {
  std::string out = "[";
  for (const auto& [first, last] : ranges) {
    // ^ would invert the class if it came first.
    out += first == '^' ? "\\x5E" : Escaped(first);
    if (last > first) out += "-" + Escaped(last);
  }
  return out + "]";
}

struct Error {
  std::string text;
};

class PatternParser {
 public:
  PatternParser(std::string_view text,
                const StringStyle& style,
                const std::function<std::string(const std::string&)>& add_rule)
      : text_(text), style_(style), add_rule_(add_rule) {}

  SchemaPattern Run() {
    std::optional<SchemaPattern> all;
    do {
      const bool from_start = Take('^');
      SchemaPattern one = Sequence(0);
      const bool to_end = Take('$');
      if (to_end && !AtEnd() && Peek() != '|') throw Error{"$ is only supported at the end"};
      if (!from_start) one.gbnf = style_.any + "* " + one.gbnf;
      if (!to_end) one.gbnf += " " + style_.any + "*";
      if (!from_start || !to_end) one.max_length = kUnlimited;
      Join(all, one);
    } while (Take('|'));
    if (!AtEnd()) throw Error{"there is a ) without a ("};
    return *all;
  }

 private:
  bool AtEnd() const { return pos_ >= text_.size(); }
  char Peek(size_t ahead = 0) const { return pos_ + ahead < text_.size() ? text_[pos_ + ahead] : '\0'; }
  bool Take(char c) {
    if (AtEnd() || Peek() != c) return false;
    ++pos_;
    return true;
  }

  static void Join(std::optional<SchemaPattern>& all, const SchemaPattern& one) {
    if (!all) {
      all = one;
      return;
    }
    all->gbnf += " | " + one.gbnf;
    all->min_length = std::min(all->min_length, one.min_length);
    all->max_length = std::max(all->max_length, one.max_length);
  }

  uint32_t Character() {
    uint32_t c = 0;
    size_t length = 0;
    DecodeUtf8(text_, pos_, c, length);
    pos_ += length;
    return c;
  }

  SchemaPattern Alternatives(int depth) {
    std::optional<SchemaPattern> all;
    do {
      Join(all, Sequence(depth));
    } while (Take('|'));
    return *all;
  }

  SchemaPattern Sequence(int depth) {
    SchemaPattern all;
    while (!AtEnd() && Peek() != '|' && Peek() != ')' && !(depth == 0 && Peek() == '$')) {
      SchemaPattern item = Item(depth);
      Repeat(item);
      if (!all.gbnf.empty()) all.gbnf += ' ';
      all.gbnf += item.gbnf;
      all.min_length = Plus(all.min_length, item.min_length);
      all.max_length = Plus(all.max_length, item.max_length);
    }
    if (all.gbnf.empty()) all.gbnf = "\"\"";
    return all;
  }

  SchemaPattern Item(int depth) {
    if (Take('(')) {
      if (Take('?')) {
        if (Peek() == '<' && Peek(1) != '=' && Peek(1) != '!') {
          const size_t end = text_.find('>', pos_);
          if (end == std::string_view::npos) throw Error{"the name of a group has no end"};
          pos_ = end + 1u;
        } else if (!Take(':')) {
          throw Error{"(?= and similar groups are not supported"};
        }
      }
      if (depth >= kMaxDepth) throw Error{"it is nested too deeply"};
      SchemaPattern group = Alternatives(depth + 1);
      if (!Take(')')) throw Error{"a ) is missing"};
      group.gbnf = "(" + group.gbnf + ")";
      return group;
    }
    CharacterRanges set;
    const char c = Peek();
    if (c == '^' || c == '$') throw Error{std::string(1, c) + " is only supported at the start or end"};
    if (c == '*' || c == '+' || c == '?') throw Error{"there is nothing to repeat"};
    if (c == '.') {
      ++pos_;
      set = Inverted({{'\n', '\n'}, {'\r', '\r'}, {0x2028u, 0x2029u}});
    } else if (c == '[') {
      set = Set();
    } else if (c == '\\') {
      set = Escape(false);
    } else {
      const uint32_t one = Character();
      set = {{one, one}};
    }
    const std::string text = CharactersToGbnf(std::move(set), style_);
    if (text.empty()) throw Error{"a part of it matches no character"};
    return {text[0] == '(' ? add_rule_(text) : text, 1u, 1u};
  }

  std::optional<size_t> Number() {
    if (Peek() < '0' || Peek() > '9') return std::nullopt;
    size_t value = 0;
    for (; Peek() >= '0' && Peek() <= '9'; ++pos_) {
      value = value * 10u + static_cast<size_t>(Peek() - '0');
      if (value > kMaxRepetitions) throw Error{"a number of repetitions is too large"};
    }
    return value;
  }

  // Applies *, +, ? or {n,m} after an item.
  void Repeat(SchemaPattern& item) {
    size_t min = 0;
    size_t max = kUnlimited;
    const size_t before = pos_;
    if (Take('+')) {
      min = 1;
    } else if (Take('?')) {
      max = 1;
    } else if (Take('{')) {
      const std::optional<size_t> first = Number();
      std::optional<size_t> last = first;
      if (first && Take(',')) last = Peek() == '}' ? kUnlimited : Number();
      if (!first || !last || !Take('}')) {
        pos_ = before;  // an ordinary {
        return;
      }
      min = *first;
      max = *last;
      if (max < min) throw Error{"the largest number of repetitions is below the smallest"};
    } else if (!Take('*')) {
      return;
    }
    Take('?');  // It matches the same strings, only in another order.
    if (Peek() == '*' || Peek() == '+' || Peek() == '?' || Peek() == '{') throw Error{"there is nothing to repeat"};
    if (max == 0u) {
      item.gbnf = "\"\"";
    } else {
      item.gbnf += "{" + std::to_string(min) + "," + (max == kUnlimited ? std::string() : std::to_string(max)) + "}";
    }
    item.min_length = Times(item.min_length, min);
    item.max_length = Times(item.max_length, max);
  }

  uint32_t Hex(size_t digits) {
    uint32_t value = 0;
    for (size_t i = 0; i < digits; ++i, ++pos_) {
      const char c = Peek();
      const int digit = c >= '0' && c <= '9'   ? c - '0'
                        : c >= 'a' && c <= 'f' ? c - 'a' + 10
                        : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                               : -1;
      if (digit < 0) throw Error{"hexadecimal digits are missing"};
      value = value * 16u + static_cast<uint32_t>(digit);
    }
    return value;
  }

  uint32_t UnicodeEscape() {
    if (Take('{')) {
      const size_t end = text_.find('}', pos_);
      if (end == std::string_view::npos || end == pos_ || end - pos_ > 6u) throw Error{"\\u{ is not complete"};
      const uint32_t c = Hex(end - pos_);
      ++pos_;
      if (c > kLastCharacter) throw Error{"there is no such character"};
      return c;
    }
    const uint32_t c = Hex(4);
    if (c >= 0xD800u && c < 0xDC00u && Peek() == '\\' && Peek(1) == 'u') {
      const size_t before = pos_;
      pos_ += 2u;
      const uint32_t low = Hex(4);
      if (low >= 0xDC00u && low < 0xE000u) return 0x10000u + ((c - 0xD800u) << 10) + (low - 0xDC00u);
      pos_ = before;
    }
    return c;
  }

  // What follows a backslash. It is one character except for \d and the like.
  CharacterRanges Escape(bool in_class) {
    ++pos_;
    if (AtEnd()) throw Error{"it ends with a backslash"};
    const CharacterRanges digits = {{'0', '9'}};
    const CharacterRanges word = {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}};
    const CharacterRanges space = {{0x09u, 0x0Du},     {0x20u, 0x20u},     {0xA0u, 0xA0u},     {0x1680u, 0x1680u},
                                   {0x2000u, 0x200Au}, {0x2028u, 0x2029u}, {0x202Fu, 0x202Fu}, {0x205Fu, 0x205Fu},
                                   {0x3000u, 0x3000u}, {0xFEFFu, 0xFEFFu}};
    const uint32_t c = Character();
    uint32_t one = c;
    switch (c) {
      case 'd': return digits;
      case 'D': return Inverted(digits);
      case 'w': return word;
      case 'W': return Inverted(word);
      case 's': return space;
      case 'S': {
        // Python counts some more as space. Without them, the string is right for both.
        CharacterRanges all = space;
        all.insert(all.end(), {{0x1Cu, 0x1Fu}, {0x85u, 0x85u}});
        return Inverted(all);
      }
      case 't': one = '\t'; break;
      case 'n': one = '\n'; break;
      case 'r': one = '\r'; break;
      case 'f': one = '\f'; break;
      case 'v': one = '\v'; break;
      case 'x': one = Hex(2); break;
      case 'u': one = UnicodeEscape(); break;
      case '0':
        if (Peek() >= '0' && Peek() <= '9') throw Error{"octal escapes are not supported"};
        one = 0;
        break;
      default:
        if (in_class && c == 'b') {
          one = '\b';
        } else if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80u) {
          std::string name;
          AppendUtf8(c, name);
          throw Error{"\\" + name + " is not supported"};
        }
    }
    return {{one, one}};
  }

  CharacterRanges Set() {
    ++pos_;
    const bool inverted = Take('^');
    CharacterRanges all;
    const auto next = [this]() -> CharacterRanges {
      if (AtEnd()) throw Error{"a ] is missing"};
      if (Peek() == '\\') return Escape(true);
      const uint32_t c = Character();
      return {{c, c}};
    };
    const auto is_one = [](const CharacterRanges& r) { return r.size() == 1u && r[0].first == r[0].second; };
    while (!Take(']')) {
      CharacterRanges part = next();
      if (Peek() == '-' && Peek(1) != ']') {
        ++pos_;
        const CharacterRanges end = next();
        if (!is_one(part) || !is_one(end)) throw Error{"a range in [] needs one character on each side"};
        if (end[0].first < part[0].first) throw Error{"the end of a range is before its start"};
        part[0].second = end[0].first;
      }
      all.insert(all.end(), part.begin(), part.end());
    }
    return inverted ? Inverted(all) : all;
  }

  std::string_view text_;
  const StringStyle& style_;
  const std::function<std::string(const std::string&)>& add_rule_;
  size_t pos_ = 0;
};

}  // namespace

std::string CharactersToGbnf(CharacterRanges characters, const StringStyle& style) {
  if (style.raw) {
    CharacterRanges forbidden = style.forbidden;
    forbidden.emplace_back(0xD800u, 0xDFFFu);
    const CharacterRanges left = Without(std::move(characters), std::move(forbidden));
    return left.empty() ? std::string() : Class(left);
  }
  Normalize(characters);
  const auto contains = [&](uint32_t c) {
    return std::any_of(characters.begin(), characters.end(),
                       [&](const auto& r) { return c >= r.first && c <= r.second; });
  };
  // There is no way to write half of a surrogate pair in valid UTF-8.
  const CharacterRanges plain = Without(characters, {{0u, 0x1Fu}, {'"', '"'}, {'\\', '\\'}, {0xD800u, 0xDFFFu}});
  std::vector<std::string> ways;
  if (!plain.empty()) ways.push_back(Class(plain));
  constexpr std::string_view kFrom = "\"\\\b\f\n\r\t";
  constexpr std::string_view kTo = "\"\\bfnrt";
  for (size_t i = 0; i < kFrom.size(); ++i) {
    if (contains(static_cast<uint32_t>(kFrom[i]))) ways.push_back(LiteralToGbnf(std::string{'\\', kTo[i]}));
  }
  for (uint32_t c = 0; c < 0x20u; ++c) {
    if (kFrom.find(static_cast<char>(c)) != std::string_view::npos || !contains(c)) continue;
    constexpr std::string_view kHex = "0123456789abcdef";
    ways.push_back(LiteralToGbnf(std::string("\\u00") + kHex[c >> 4] + kHex[c & 15u]));
  }
  if (ways.empty()) return {};
  if (ways.size() == 1u) return ways[0];
  std::string out = "(" + ways[0];
  for (size_t i = 1; i < ways.size(); ++i) out += " | " + ways[i];
  return out + ")";
}

std::string LiteralToGbnf(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}

std::string TranslatePattern(std::string_view pattern,
                             const StringStyle& style,
                             const std::function<std::string(const std::string&)>& add_rule,
                             SchemaPattern& out) {
  try {
    out = PatternParser(pattern, style, add_rule).Run();
    return {};
  } catch (const Error& e) {
    return e.text;
  }
}

}  // namespace litenpu::llm
