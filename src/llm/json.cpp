#include "llm/json.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <locale>
#include <sstream>
#include <unordered_map>

namespace litenpu::llm {

namespace {

constexpr int kMaxDepth = 64;

class Parser {
 public:
  explicit Parser(std::string_view text) : text_(text) {}

  bool Run(Json& out, std::string& error) {
    bool ok = Value(out, 0);
    SkipSpace();
    if (ok && pos_ != text_.size()) ok = Fail("text after the end of the value");
    if (!ok) error = "invalid JSON at byte " + std::to_string(pos_) + ": " + error_;
    return ok;
  }

 private:
  bool Fail(const char* what) {
    if (error_.empty()) error_ = what;
    return false;
  }

  void SkipSpace() {
    while (pos_ < text_.size() && std::string_view(" \t\r\n").find(text_[pos_]) != std::string_view::npos) ++pos_;
  }

  bool Take(char c) {
    SkipSpace();
    if (pos_ >= text_.size() || text_[pos_] != c) return false;
    ++pos_;
    return true;
  }

  bool Word(std::string_view word) {
    if (text_.compare(pos_, word.size(), word) != 0) return Fail("unknown value");
    pos_ += word.size();
    return true;
  }

  bool Value(Json& out, int depth) {
    if (depth > kMaxDepth) return Fail("nested too deeply");
    SkipSpace();
    if (pos_ >= text_.size()) return Fail("a value is missing");
    switch (text_[pos_]) {
      case '{':
        return Object(out, depth);
      case '[':
        ++pos_;
        out.type = Json::Type::Array;
        if (Take(']')) return true;
        do {
          out.array.emplace_back();
          if (!Value(out.array.back(), depth + 1)) return false;
        } while (Take(','));
        return Take(']') || Fail("expected , or ]");
      case '"':
        out.type = Json::Type::String;
        return Text(out.string);
      case 't':
        out = Json::Bool(true);
        return Word("true");
      case 'f':
        out = Json::Bool(false);
        return Word("false");
      case 'n':
        return Word("null");
      default:
        return Number(out);
    }
  }

  bool Object(Json& out, int depth) {
    ++pos_;
    out.type = Json::Type::Object;
    if (Take('}')) return true;
    std::unordered_map<std::string, size_t> places;
    do {
      SkipSpace();
      std::string key;
      if (pos_ >= text_.size() || text_[pos_] != '"') return Fail("expected a key");
      if (!Text(key)) return false;
      if (!Take(':')) return Fail("expected :");
      Json value;
      if (!Value(value, depth + 1)) return false;
      const auto place = places.emplace(key, out.object.size());
      if (place.second) {
        out.object.emplace_back(std::move(key), std::move(value));
      } else {
        out.object[place.first->second].second = std::move(value);
      }
    } while (Take(','));
    return Take('}') || Fail("expected , or }");
  }

  bool Hex4(uint32_t& out) {
    out = 0;
    for (int i = 0; i < 4; ++i, ++pos_) {
      const char c = pos_ < text_.size() ? text_[pos_] : '\0';
      const int digit = c >= '0' && c <= '9'   ? c - '0'
                        : c >= 'a' && c <= 'f' ? c - 'a' + 10
                        : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                               : -1;
      if (digit < 0) return Fail("bad \\u escape");
      out = out * 16u + static_cast<uint32_t>(digit);
    }
    return true;
  }

  bool Text(std::string& out) {
    for (++pos_; pos_ < text_.size();) {
      const char c = text_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20u) return Fail("control character in a string");
      if (c != '\\') {
        out += c;
        continue;
      }
      const char e = pos_ < text_.size() ? text_[pos_++] : '\0';
      constexpr std::string_view kFrom = "\"\\/bfnrt";
      constexpr std::string_view kTo = "\"\\/\b\f\n\r\t";
      if (const size_t at = kFrom.find(e); e != '\0' && at != std::string_view::npos) {
        out += kTo[at];
        continue;
      }
      if (e != 'u') return Fail("bad escape");
      uint32_t cp = 0;
      if (!Hex4(cp)) return false;
      if (cp >= 0xD800u && cp < 0xDC00u && text_.compare(pos_, 2, "\\u") == 0) {
        const size_t before = pos_;
        uint32_t low = 0;
        pos_ += 2;
        if (!Hex4(low)) return false;
        if (low >= 0xDC00u && low < 0xE000u) {
          cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
        } else {
          pos_ = before;
        }
      }
      AppendUtf8(cp >= 0xD800u && cp < 0xE000u ? 0xFFFDu : cp, out);
    }
    return Fail("unterminated string");
  }

  size_t Digits() {
    const size_t start = pos_;
    while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    return pos_ - start;
  }

  bool Number(Json& out) {
    const size_t start = pos_;
    if (text_[pos_] == '-') ++pos_;
    const size_t first = pos_;
    const size_t digits = Digits();
    if (digits == 0 || (digits > 1 && text_[first] == '0')) return Fail("unknown value");
    bool integer = true;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      ++pos_;
      integer = false;
      if (Digits() == 0) return Fail("bad number");
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      ++pos_;
      integer = false;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      if (Digits() == 0) return Fail("bad number");
    }
    const std::string_view text = text_.substr(start, pos_ - start);
    if (integer && digits <= 18) {
      out.type = Json::Type::Int;
      for (const char c : text) out.integer = c == '-' ? 0 : out.integer * 10 + (c - '0');
      if (text[0] == '-') out.integer = -out.integer;
      return true;
    }
    out.type = Json::Type::Float;
    out.literal = text;
    return ParseDouble(text, out.number) || Fail("bad number");
  }

  std::string_view text_;
  size_t pos_ = 0;
  std::string error_;
};

void WriteString(std::string_view text, std::string& out) {
  out += '"';
  for (const char c : text) {
    constexpr std::string_view kFrom = "\"\\\b\f\n\r\t";
    constexpr std::string_view kTo = "\"\\bfnrt";
    if (const size_t at = kFrom.find(c); at != std::string_view::npos) {
      out += '\\';
      out += kTo[at];
    } else if (static_cast<unsigned char>(c) < 0x20u) {
      constexpr std::string_view kHex = "0123456789abcdef";
      out += "\\u00";
      out += kHex[static_cast<unsigned char>(c) >> 4];
      out += kHex[static_cast<unsigned char>(c) & 15u];
    } else {
      out += c;
    }
  }
  out += '"';
}

void Write(const Json& j, std::string& out) {
  switch (j.type) {
    case Json::Type::Null:
      out += "null";
      break;
    case Json::Type::Bool:
      out += j.boolean ? "true" : "false";
      break;
    case Json::Type::Int:
      out += std::to_string(j.integer);
      break;
    case Json::Type::Float:
      out += std::isfinite(j.number) ? DoubleToString(j.number) : j.number < 0 ? "-1e999" : "1e999";
      break;
    case Json::Type::String:
      WriteString(j.string, out);
      break;
    case Json::Type::Array:
      out += '[';
      for (size_t i = 0; i < j.array.size(); ++i) {
        if (i > 0) out += ", ";
        Write(j.array[i], out);
      }
      out += ']';
      break;
    case Json::Type::Object:
      out += '{';
      for (size_t i = 0; i < j.object.size(); ++i) {
        if (i > 0) out += ", ";
        WriteString(j.object[i].first, out);
        out += ": ";
        Write(j.object[i].second, out);
      }
      out += '}';
      break;
  }
}

}  // namespace

std::string JsonToString(const Json& value) {
  std::string out;
  Write(value, out);
  return out;
}

Json Json::String(std::string_view text) {
  Json j;
  j.type = Type::String;
  j.string = text;
  return j;
}

Json Json::Bool(bool value) {
  Json j;
  j.type = Type::Bool;
  j.boolean = value;
  return j;
}

const Json* Json::Find(std::string_view key) const noexcept {
  for (const auto& [name, value] : object) {
    if (name == key) return &value;
  }
  return nullptr;
}

Json& Json::Set(std::string_view key, Json value) {
  type = Type::Object;
  for (auto& [name, old] : object) {
    if (name == key) return old = std::move(value);
  }
  return object.emplace_back(std::string(key), std::move(value)).second;
}

bool ParseJson(std::string_view text, Json& out, std::string& error) {
  out = Json{};
  return Parser(text).Run(out, error);
}

void AppendUtf8(uint32_t cp, std::string& out) {
  if (cp < 0x80u) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800u) {
    out += static_cast<char>(0xC0u | (cp >> 6));
    out += static_cast<char>(0x80u | (cp & 0x3Fu));
  } else if (cp < 0x10000u) {
    out += static_cast<char>(0xE0u | (cp >> 12));
    out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    out += static_cast<char>(0x80u | (cp & 0x3Fu));
  } else {
    out += static_cast<char>(0xF0u | (cp >> 18));
    out += static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
    out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    out += static_cast<char>(0x80u | (cp & 0x3Fu));
  }
}

bool ParseDouble(std::string_view text, double& out) {
  // strtod and from_chars would be simpler, but one depends on the locale and the other is missing in some
  // standard libraries.
  size_t i = !text.empty() && (text[0] == '-' || text[0] == '+') ? 1u : 0u;
  bool digits = false;
  int64_t exponent = 0;
  int64_t magnitude = 0;  // power of ten of the first digit that is not 0
  bool nonzero = false;
  for (bool fraction = false; i < text.size(); ++i) {
    if (text[i] == '.' && !fraction) {
      fraction = true;
    } else if (text[i] >= '0' && text[i] <= '9') {
      digits = true;
      if (text[i] != '0') nonzero = true;
      if (nonzero && !fraction) ++magnitude;
      if (!nonzero && fraction) --magnitude;
    } else {
      break;
    }
  }
  if (!digits) return false;
  if (i < text.size()) {
    if (text[i] != 'e' && text[i] != 'E') return false;
    const bool negative = i + 1u < text.size() && text[i + 1u] == '-';
    i += negative || (i + 1u < text.size() && text[i + 1u] == '+') ? 2u : 1u;
    if (i == text.size()) return false;
    for (; i < text.size(); ++i) {
      if (text[i] < '0' || text[i] > '9') return false;
      if (exponent < 100000) exponent = exponent * 10 + (text[i] - '0');
    }
    if (negative) exponent = -exponent;
  }
  // Streams report overflow and underflow as errors.
  const double sign = text[0] == '-' ? -1.0 : 1.0;
  if (!nonzero || magnitude + exponent < -330) {
    out = sign * 0.0;
    return true;
  }
  if (magnitude + exponent > 310) {
    out = sign * std::numeric_limits<double>::infinity();
    return true;
  }
  std::istringstream in{std::string(text)};
  in.imbue(std::locale::classic());
  in >> out;
  return true;
}

std::string DoubleToString(double value) {
  if (std::isnan(value)) return "nan";
  if (std::isinf(value)) return value < 0 ? "-inf" : "inf";
  std::string text;
  for (int precision = 0; precision <= 16; ++precision) {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s.precision(precision);
    s << std::scientific << value;
    text = s.str();
    double back = 0.0;
    if (ParseDouble(text, back) && back == value) break;
  }
  const size_t e = text.find('e');
  const int exponent = std::atoi(text.c_str() + e + 1);
  std::string sign;
  std::string digits;
  for (const char c : text.substr(0, e)) {
    if (c == '-') sign = "-";
    if (c >= '0' && c <= '9') digits += c;
  }
  if (exponent < -4 || exponent >= 16) {
    if (digits.size() > 1) digits.insert(1, ".");
    const std::string power = std::to_string(std::abs(exponent));
    return sign + digits + (exponent < 0 ? "e-" : "e+") + (power.size() < 2 ? "0" : "") + power;
  }
  if (exponent < 0) return sign + "0." + std::string(static_cast<size_t>(-exponent - 1), '0') + digits;
  const size_t whole = static_cast<size_t>(exponent) + 1u;
  if (digits.size() <= whole) return sign + digits + std::string(whole - digits.size(), '0') + ".0";
  return sign + digits.substr(0, whole) + "." + digits.substr(whole);
}

}  // namespace litenpu::llm
