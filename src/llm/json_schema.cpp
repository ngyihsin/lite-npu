#include "llm/json_schema.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llm/json.hpp"
#include "llm/chat_reply.hpp"
#include "llm/pre_tokenizer.hpp"
#include "llm/schema_pattern.hpp"

namespace litenpu::llm {

namespace {

// Limits for schemas that would take very long.
constexpr size_t kMaxSteps = 200000;           // schemas that are looked at, all combinations together
constexpr size_t kMaxGrammarBytes = 16u << 20;
constexpr int kMaxOneOfDepth = 8;
constexpr int kMaxChoices = 200;               // anyOf and oneOf that apply to the same value
// The longest strings and arrays that are written if the schema allows even longer ones.
constexpr size_t kMaxCount = 100000;
constexpr size_t kUnlimited = static_cast<size_t>(-1);

// Integers of this size are exact in a double, which is all that many JSON parsers have.
constexpr int64_t kLargestInteger = 999999999999999;
constexpr int kDigits = 15;

enum TypeBit : uint32_t {
  kNull = 1u,
  kBoolean = 2u,
  kInteger = 4u,
  kFraction = 8u,  // a number that is no integer
  kString = 16u,
  kArray = 32u,
  kObject = 64u,
  kAll = 127u,
};
constexpr uint32_t kNumber = kInteger | kFraction;

struct Error {
  std::string text;
};

// All of these apply to a value.
using Schemas = std::vector<const Json*>;

struct Limit {
  bool set = false;
  bool exclusive = false;
  double value = 0.0;
};

struct ObjectPart {
  const Json* properties = nullptr;
  const Json* additional = nullptr;
};

struct ArrayPart {
  const Json* first = nullptr;  // an array of schemas for the first items
  const Json* rest = nullptr;
};

// What a list of schemas says about a value, after one of the alternatives was chosen in each anyOf and oneOf.
struct Shape {
  uint32_t types = kAll;
  uint32_t mentioned = 0;  // types that some keyword is about
  bool has_values = false;
  std::vector<const Json*> values;  // of enum and const
  Limit low;
  Limit high;
  size_t min_length = 0;
  size_t max_length = kUnlimited;
  std::vector<const Json*> patterns;
  std::vector<const Json*> formats;
  std::optional<size_t> min_items;
  size_t max_items = kUnlimited;
  std::vector<ArrayPart> arrays;
  const Json* unique_items = nullptr;
  bool no_more_items = false;
  size_t min_properties = 0;
  size_t max_properties = kUnlimited;
  std::vector<ObjectPart> objects;
  std::vector<const Json*> required;
  bool no_more_properties = false;
  std::vector<std::pair<const Json*, uint32_t>> unsupported;  // the value of the keyword, and which types it is about
  std::vector<std::pair<const Json*, size_t>> chosen;         // for each oneOf: its alternatives and which one it is
};

uint32_t TypeOf(const Json& value) {
  switch (value.type) {
    case Json::Type::Null: return kNull;
    case Json::Type::Bool: return kBoolean;
    case Json::Type::Int: return kInteger;
    case Json::Type::Float: return std::floor(value.number) == value.number ? kInteger : kFraction;
    case Json::Type::String: return kString;
    case Json::Type::Array: return kArray;
    case Json::Type::Object: return kObject;
  }
  return 0u;
}

double NumberOf(const Json& value) {
  return value.type == Json::Type::Int ? static_cast<double>(value.integer) : value.number;
}

// The same text for all values that JSON Schema considers equal.
std::string Canonical(const Json& value) {
  switch (value.type) {
    case Json::Type::Int:
    case Json::Type::Float: return DoubleToString(NumberOf(value));
    case Json::Type::Array: {
      std::string out = "[";
      for (const Json& item : value.array) out += Canonical(item) + ",";
      return out + "]";
    }
    case Json::Type::Object: {
      std::map<std::string, std::string> sorted;
      for (const auto& [key, item] : value.object) sorted[JsonToString(Json::String(key))] = Canonical(item);
      std::string out = "{";
      for (const auto& [key, item] : sorted) out += key + ":" + item + ",";
      return out + "}";
    }
    default: return JsonToString(value);
  }
}

size_t CountCharacters(std::string_view text) {
  return static_cast<size_t>(
      std::count_if(text.begin(), text.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0u) != 0x80u; }));
}

std::string Digits(size_t min, size_t max) {
  if (min == 1u && max == 1u) return "[0-9]";
  return "[0-9]{" + std::to_string(min) + (max == min ? "" : "," + std::to_string(max)) + "}";
}

std::string DigitClass(char first, char last) {
  return first == last ? std::string{'"', first, '"'} : std::string{'[', first, '-', last, ']'};
}

// The numbers between two texts with the same count of digits.
std::string SameLength(std::string_view from, std::string_view to) {
  const std::string zeros(from.size(), '0');
  const std::string nines(from.size(), '9');
  if (from == to) return LiteralToGbnf(from);
  if (from == zeros && to == nines) return Digits(from.size(), from.size());
  if (from.size() == 1u) return DigitClass(from[0], to[0]);
  const std::string_view from_rest = from.substr(1);
  const std::string_view to_rest = to.substr(1);
  if (from[0] == to[0]) return DigitClass(from[0], from[0]) + " " + SameLength(from_rest, to_rest);
  char first = from[0];
  char last = to[0];
  std::string out;
  const auto add = [&](const std::string& way) { out += (out.empty() ? "(" : " | ") + way; };
  if (from_rest != std::string_view(zeros).substr(1)) {
    add(DigitClass(first, first) + " " + SameLength(from_rest, std::string_view(nines).substr(1)));
    ++first;
  }
  const bool whole_last = to_rest == std::string_view(nines).substr(1);
  if (!whole_last) --last;
  if (first <= last) add(DigitClass(first, last) + " " + Digits(from.size() - 1u, from.size() - 1u));
  if (!whole_last) add(DigitClass(to[0], to[0]) + " " + SameLength(std::string_view(zeros).substr(1), to_rest));
  return out + ")";
}

// The integers from low to high, both at least 0. Alternatives without brackets.
std::string PositiveIntegers(int64_t low, int64_t high) {
  std::string out;
  while (true) {
    const std::string from = std::to_string(low);
    const std::string to = std::to_string(high);
    const std::string nines(from.size(), '9');
    if (!out.empty()) out += " | ";
    if (from.size() == to.size()) return out + SameLength(from, to);
    out += SameLength(from, nines);
    low = std::stoll(nines) + 1;
  }
}

std::string Integers(int64_t low, int64_t high) {
  if (low > high) return {};
  std::string out;
  if (low < 0) out = "\"-\" (" + PositiveIntegers(std::max<int64_t>(1, -high), -low) + ")";
  if (high >= 0) out += (out.empty() ? "" : " | ") + PositiveIntegers(std::max<int64_t>(0, low), high);
  return out;
}

// The size of a limit for numbers with a fraction, without its sign.
struct Decimal {
  int64_t whole = 0;
  std::string fraction;  // without zeros at the end
  bool exclusive = false;
};

// Sizes above kLargestInteger become that. This is only right for the larger of two limits.
Decimal ToDecimal(double value, bool exclusive) {
  value = std::abs(value);
  if (value > static_cast<double>(kLargestInteger)) return {kLargestInteger, "", false};
  std::string text = DoubleToString(value);
  int exponent = 0;
  if (const size_t e = text.find('e'); e != std::string::npos) {
    exponent = std::atoi(text.c_str() + e + 1);
    text.resize(e);
  }
  const size_t point = std::min(text.find('.'), text.size());
  std::string digits = text.substr(0, point) + (point < text.size() ? text.substr(point + 1u) : "");
  int before = static_cast<int>(point) + exponent;  // how many of the digits are before the point
  if (before < 1) {
    digits.insert(0, static_cast<size_t>(1 - before), '0');
    before = 1;
  }
  Decimal out;
  out.exclusive = exclusive;
  if (digits.size() < static_cast<size_t>(before)) digits.resize(static_cast<size_t>(before), '0');
  out.whole = std::stoll(digits.substr(0, static_cast<size_t>(before)));
  out.fraction = digits.substr(static_cast<size_t>(before));
  while (!out.fraction.empty() && out.fraction.back() == '0') out.fraction.pop_back();
  return out;
}

// The digits after a point that are still between the limits. A limit is null once all that follows is within it.
struct Fractions {
  bool may_end = false;
  std::string more;  // at least one digit, without brackets if it is only one way; empty if impossible
};

Fractions FractionsBetween(const Decimal* low, size_t low_at, const Decimal* high, size_t high_at, size_t left) {
  const bool low_done = low != nullptr && low_at >= low->fraction.size();
  const bool high_done = high != nullptr && high_at >= high->fraction.size();
  Fractions out;
  out.may_end = (low == nullptr || (low_done && !low->exclusive)) &&
                (high == nullptr || !high_done || !high->exclusive);
  if (left == 0u) return out;
  if (low == nullptr && high == nullptr) {
    out.more = Digits(1, left);
    return out;
  }
  const char low_digit = low == nullptr || low_done ? '0' : low->fraction[low_at];
  const char high_digit = high == nullptr ? '9' : high_done ? '0' : high->fraction[high_at];
  std::vector<std::string> ways;
  const auto add = [&](char first, char last, const Decimal* next_low, const Decimal* next_high) {
    const Fractions rest = FractionsBetween(next_low, low_at + 1u, next_high, high_at + 1u, left - 1u);
    std::string way = DigitClass(first, last);
    if (!rest.more.empty()) {
      way += " (" + rest.more + ")" + (rest.may_end ? "?" : "");
    } else if (!rest.may_end) {
      return;
    }
    ways.push_back(std::move(way));
  };
  if (low_digit > high_digit) return out;
  if (low_digit == high_digit) {
    add(low_digit, low_digit, low, high);
  } else {
    char first = low_digit;
    char last = high_digit;
    if (low != nullptr) add(first++, low_digit, low, nullptr);
    if (high != nullptr) --last;
    if (first <= last) add(first, last, nullptr, nullptr);
    if (high != nullptr) add(high_digit, high_digit, nullptr, high);
  }
  for (const std::string& way : ways) out.more += (out.more.empty() ? "" : " | ") + way;
  return out;
}

// The numbers between two limits of at least 0. Alternatives without brackets, or empty.
std::string PositiveNumbers(const Decimal& low, const Decimal& high, bool high_is_set) {
  std::string out;
  const auto add = [&](const std::string& way) { out += (out.empty() ? "" : " | ") + way; };
  // So few digits that a double can still tell the number from the limits.
  const auto digits_after = [&](int64_t whole) {
    const int left = kDigits - static_cast<int>(std::to_string(whole).size());
    return std::max({static_cast<size_t>(std::max(1, left)), low.fraction.size(), high.fraction.size()});
  };
  const auto at = [&](int64_t whole, const Decimal* from, const Decimal* to) {
    const size_t left = digits_after(whole);
    const Fractions f = FractionsBetween(from, 0, to, 0, left);
    const std::string more = f.more.empty() ? "" : " (\".\" (" + f.more + "))" + (f.may_end ? "?" : "");
    if (f.may_end || !more.empty()) add(LiteralToGbnf(std::to_string(whole)) + more);
  };
  if (low.whole > high.whole) return {};
  if (low.whole == high.whole) {
    at(low.whole, &low, &high);
    return out;
  }
  at(low.whole, &low, nullptr);
  if (low.whole + 1 < high.whole) {
    add("(" + PositiveIntegers(low.whole + 1, high.whole - 1) + ") (\".\" " +
        Digits(1, high_is_set ? digits_after(high.whole) : kDigits) + ")?");
  }
  at(high.whole, nullptr, &high);
  return out;
}

std::string Numbers(const Limit& low, const Limit& high) {
  const Decimal most{kLargestInteger, "", false};
  const Decimal zero{};
  // No number that we write is that far from 0.
  const double largest = static_cast<double>(kLargestInteger);
  const bool no_negative = high.set && high.value < -largest;
  const bool no_positive = low.set && low.value > largest;
  std::string out;
  if ((!low.set || low.value < 0.0) && !no_negative) {
    const Decimal from = high.set && high.value <= 0.0 ? ToDecimal(-high.value, high.exclusive) : zero;
    const std::string ways = PositiveNumbers(from, low.set ? ToDecimal(-low.value, low.exclusive) : most, low.set);
    if (!ways.empty()) out = "\"-\" (" + ways + ")";
  }
  if ((!high.set || high.value >= 0.0) && !no_positive) {
    const Decimal from = low.set && low.value >= 0.0 ? ToDecimal(low.value, low.exclusive) : zero;
    const std::string ways = PositiveNumbers(from, high.set ? ToDecimal(high.value, high.exclusive) : most, high.set);
    if (!ways.empty()) out += (out.empty() ? "" : " | ") + ways;
  }
  return out;
}

// The integers within the limits, as far as they are written at all.
std::pair<int64_t, int64_t> IntegerRange(const Shape& s) {
  const double most = static_cast<double>(kLargestInteger);
  double low = s.low.set ? std::ceil(s.low.value) : -most;
  double high = s.high.set ? std::floor(s.high.value) : most;
  if (s.low.set && s.low.exclusive && low == s.low.value) low += 1.0;
  if (s.high.set && s.high.exclusive && high == s.high.value) high -= 1.0;
  if (low > most || high < -most) return {1, 0};
  return {static_cast<int64_t>(std::max(low, -most)), static_cast<int64_t>(std::min(high, most))};
}

const std::unordered_map<std::string_view, const char*>& NamedRules() {
  static const std::unordered_map<std::string_view, const char*> rules = {
      {"space", R"(| " " | "\n"{1,2} [ \t]{0,20})"},
      {"hex", "[0-9a-fA-F]"},
      // All but quotes, backslashes and control characters, or an escape. Half a surrogate pair is no character.
      {"char", R"([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" ([0-9a-cefA-CEF] hex{3} | [dD] [0-7] hex{2} | )"
               R"([dD] [89abAB] hex{2} "\\u" [dD] [c-fC-F] hex{2})))"},
      {"string", R"("\"" char* "\"")"},
      {"boolean", R"("true" | "false")"},
      {"null", R"("null")"},
      {"integer", R"("-"? ("0" | [1-9] [0-9]{0,14}))"},
      {"number", R"("-"? ("0" | [1-9] [0-9]{0,14}) ("." [0-9]{1,15})? ([eE] [-+]? [0-9]{1,2})?)"},
      {"value", "object | array | string | number | boolean | null"},
      {"pair", R"(string ":" space value)"},
      {"object", R"("{" space (pair ("," space pair)*)? space "}")"},
      {"array", R"("[" space (value ("," space value)*)? space "]")"},
      // For Gemma 4.
      {"rawvalue", "rawobject | rawarray | rawstring | number | boolean | null"},
      {"rawstring", "quote rawtext quote"},
      {"rawpair", R"([a-zA-Z0-9_.-]{1,64} ":" space rawvalue)"},
      {"rawobject", R"("{" space (rawpair ("," space rawpair)*)? space "}")"},
      {"rawarray", R"("[" space (rawvalue ("," space rawvalue)*)? space "]")"},
      // With the right number of days, and without the year 0.
      {"year", R"("000" [1-9] | "00" [1-9] [0-9] | "0" [1-9] [0-9]{2} | [1-9] [0-9]{3})"},
      {"leapyear", R"([0-9]{2} ("0" [48] | [2468] [048] | [13579] [26]) | )"
                   R"(("0" [48] | [2468] [048] | [13579] [26]) "00")"},
      {"date", R"(year "-" (("0" [13578] | "1" [02]) "-" ("0" [1-9] | [12] [0-9] | "3" [01]) | )"
               R"(("0" [469] | "11") "-" ("0" [1-9] | [12] [0-9] | "30") | "02-" ("0" [1-9] | "1" [0-9] | "2" [0-8])) | )"
               R"(leapyear "-02-29")"},
      {"hour", R"([01] [0-9] | "2" [0-3])"},
      {"time", R"(hour ":" [0-5] [0-9] ":" [0-5] [0-9] ("." [0-9]{1,6})? ("Z" | [-+] hour ":" [0-5] [0-9]))"},
      {"datetime", R"(date "T" time)"},
      {"uuid", R"(hex{8} "-" hex{4} "-" hex{4} "-" hex{4} "-" hex{12})"},
      {"byte", R"("25" [0-5] | "2" [0-4] [0-9] | "1" [0-9]{2} | [1-9]? [0-9])"},
      {"ipv4", R"(byte "." byte "." byte "." byte)"},
      {"label", R"([a-zA-Z0-9] ([-a-zA-Z0-9]{0,30} [a-zA-Z0-9])?)"},
      {"atom", R"([a-zA-Z0-9_+-]{1,20})"},
      {"email", R"(atom ("." atom){0,2} "@" label ("." label){0,2} "." [a-zA-Z]{2,10})"},
  };
  return rules;
}

class SchemaCompiler {
 public:
  SchemaCompiler(const Json& root, const JsonSchemaOptions& options)
      : root_(root), options_(options), ignore_unsupported_(options.ignore_unsupported) {
    raw_.raw = true;
    raw_.any = "rawchar";
    raw_.forbidden = options.forbidden;
  }

  std::string Run() {
    static const Json only_object = [] {
      Json schema;
      schema.Set("type", Json::String("object"));
      return schema;
    }();
    Schemas schemas{&root_};
    const Json* type = root_.Find("type");
    if (options_.only_objects && (type == nullptr || type->string != "object")) schemas.push_back(&only_object);
    // In XML, the same schema would be written in another way inside a value, so its rule is not one of the others.
    const std::string start =
        options_.style == JsonStyle::Xml ? Translate(schemas, true) : RuleFor(std::move(schemas), &root_);
    // Children are translated from a list, so that a long chain of them does not need a deep stack.
    while (!waiting_.empty()) {
      const Waiting next = std::move(waiting_.front());
      waiting_.pop_front();
      Define(next.name, Translate(next.schemas));
    }
    out_ += options_.root + " ::= " + start + "\n";
    std::vector<std::string_view> names(used_.begin(), used_.end());
    for (size_t i = 0; i < names.size(); ++i) {
      const std::string_view body = NamedRules().at(names[i]);
      for (const auto& [name, unused] : NamedRules()) {
        if (used_.count(name) == 0u && Mentions(body, name)) {
          used_.insert(name);
          names.push_back(name);
        }
      }
      if (options_.named_rules != nullptr && !options_.named_rules->insert(names[i]).second) continue;
      Define(std::string(names[i]), std::string(body));
    }
    return std::move(out_);
  }

 private:
  struct Waiting {
    std::string name;
    Schemas schemas;
  };

  // ---- Errors ----

  // Where a part of the schema is, as a JSON pointer.
  bool FindPath(const Json& from, const Json* to, std::string& path) const {
    if (&from == to) return true;
    const size_t size = path.size();
    for (size_t i = 0; i < from.array.size(); ++i) {
      path += "/" + std::to_string(i);
      if (FindPath(from.array[i], to, path)) return true;
      path.resize(size);
    }
    for (const auto& [key, value] : from.object) {
      path += "/";
      for (const char c : key) path += c == '~' ? "~0" : c == '/' ? "~1" : std::string(1, c);
      if (FindPath(value, to, path)) return true;
      path.resize(size);
    }
    return false;
  }

  [[noreturn]] void Fail(const Json* where, const std::string& what) const {
    std::string path;
    if (!FindPath(root_, where, path)) path.clear();
    throw Error{(path.empty() ? std::string("schema") : path) + ": " + what};
  }

  void Unsupported(const Json* where, const std::string& what) const {
    if (!ignore_unsupported_) Fail(where, what);
  }

  void Step(const Json* where) {
    if (++steps_ > kMaxSteps) Fail(where, "the schema has too many combinations");
  }

  // ---- Rules ----

  static bool Mentions(std::string_view body, std::string_view name) {
    const auto is_name = [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); };
    for (size_t i = 0; i < body.size(); ++i) {
      if (body[i] == '"' || body[i] == '[') {  // skip a text or character class
        const char end = body[i] == '"' ? '"' : ']';
        for (++i; i < body.size() && body[i] != end; ++i) {
          if (body[i] == '\\') ++i;
        }
      } else if (is_name(body[i])) {
        const size_t begin = i;
        while (i < body.size() && is_name(body[i])) ++i;
        if (body.substr(begin, i - begin) == name) return true;
        --i;
      }
    }
    return false;
  }

  std::string Use(std::string_view name) {
    used_.insert(NamedRules().find(name)->first);
    return std::string(name);
  }

  void Define(const std::string& name, const std::string& body) {
    out_ += name + " ::= " + body + "\n";
    if (out_.size() > kMaxGrammarBytes) throw Error{"schema: its grammar is too large"};
  }

  std::string NewName() { return options_.prefix + "r" + std::to_string(++rule_count_); }

  // The same text gives the same rule.
  std::string AddRule(const std::string& body) {
    const auto [it, added] = rules_.emplace(body, "");
    if (added) {
      it->second = NewName();
      Define(it->second, body);
    }
    return it->second;
  }

  // Keeps the order, because it is also that of the properties.
  static void RemoveRepeated(Schemas& schemas) {
    Schemas out;
    for (const Json* schema : schemas) {
      if (std::find(out.begin(), out.end(), schema) == out.end()) out.push_back(schema);
    }
    schemas = std::move(out);
  }

  // The rule for a value, which is translated later if it is new.
  std::string RuleFor(Schemas schemas, const Json* where) {
    RemoveRepeated(schemas);
    if (ShapesOf(schemas).empty()) Fail(where, "no value is valid for this");
    const auto [it, added] = rule_for_.emplace(schemas, "");
    if (added) {
      it->second = NewName();
      waiting_.push_back({it->second, std::move(schemas)});
    }
    return it->second;
  }

  // ---- Reading schemas ----

  const Json* Resolve(const Json* ref) const {
    if (!ref->IsString()) Fail(ref, "$ref must be a string");
    const std::string& text = ref->string;
    if (text.empty() || text[0] != '#' || (text.size() > 1u && text[1] != '/')) {
      Fail(ref, "only references such as #/$defs/name are supported, not " + text.substr(0, 100));
    }
    const Json* at = &root_;
    for (size_t pos = 1; pos < text.size();) {
      const size_t end = std::min(text.find('/', pos + 1u), text.size());
      std::string key;
      for (size_t i = pos + 1u; i < end; ++i) {
        if (text[i] == '~' && i + 1u < end && (text[i + 1u] == '0' || text[i + 1u] == '1')) {
          key += text[++i] == '0' ? '~' : '/';
        } else if (text[i] == '%' && i + 2u < end && IsHex(text[i + 1u]) && IsHex(text[i + 2u])) {
          key += static_cast<char>(std::stoi(text.substr(i + 1u, 2u), nullptr, 16));
          i += 2u;
        } else {
          key += text[i];
        }
      }
      const Json* next = at->Find(key);
      if (at->IsArray() && !key.empty() && key.size() < 9u &&
          key.find_first_not_of("0123456789") == std::string::npos) {
        const size_t index = std::stoul(key);
        next = index < at->array.size() ? &at->array[index] : nullptr;
      }
      if (next == nullptr) Fail(ref, "there is nothing at " + text.substr(0, 100));
      at = next;
      pos = end;
    }
    return at;
  }

  static bool IsHex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
  }

  uint32_t TypeNamed(const Json& name) const {
    if (name.IsString()) {
      const std::string& s = name.string;
      if (s == "null") return kNull;
      if (s == "boolean") return kBoolean;
      if (s == "integer") return kInteger;
      if (s == "number") return kNumber;
      if (s == "string") return kString;
      if (s == "array") return kArray;
      if (s == "object") return kObject;
    }
    Fail(&name, "there is no such type");
  }

  size_t Count(const Json& value) const {
    if ((TypeOf(value) & kInteger) == 0u || NumberOf(value) < 0.0) Fail(&value, "this must be an integer of at least 0");
    return NumberOf(value) > 1e15 ? static_cast<size_t>(kLargestInteger) : static_cast<size_t>(NumberOf(value));
  }

  void CheckList(const Json& value) const {
    if (!value.IsArray() || value.array.empty()) Fail(&value, "this must be a list that is not empty");
  }

  void CheckSchema(const Json& value) const {
    if (!value.IsObject() && value.type != Json::Type::Bool) Fail(&value, "a schema must be an object, true or false");
  }

  // Makes a limit stricter. sign is 1 for a lower limit and -1 for an upper one.
  void AddLimit(Limit& limit, const Json& value, bool exclusive, double sign) const {
    if ((TypeOf(value) & kNumber) == 0u) Fail(&value, "this must be a number");
    const double number = NumberOf(value);
    if (!limit.set || number * sign > limit.value * sign) {
      limit = {true, exclusive, number};
    } else if (number == limit.value) {
      limit.exclusive = limit.exclusive || exclusive;
    }
  }

  // A shape that is not finished.
  struct Partial {
    Shape shape;
    std::vector<std::pair<const Json*, bool>> todo;           // schemas to add; true = it is done, all inside it too
    std::vector<const Json*> open;                            // those that are being added
    std::vector<std::pair<const Json*, bool>> choices;        // lists of alternatives; true = oneOf
    int choice_count = 0;                                     // how many were made
    bool may_say_unevaluated = false;                         // the next schema holds all others for this value
  };

  void Add(const Json& schema, Partial& p) {
    CheckSchema(schema);
    Shape& s = p.shape;
    if (schema.type == Json::Type::Bool) {
      if (!schema.boolean) s.types = 0;
      return;
    }
    ObjectPart object;
    ArrayPart array;
    const Json* additional_items = nullptr;
    const auto about = [&s](uint32_t types) { s.mentioned |= types; };
    for (const auto& [key, value] : schema.object) {
      if (key == "type") {
        uint32_t types = 0;
        if (value.IsArray()) {
          CheckList(value);
          for (const Json& one : value.array) types |= TypeNamed(one);
        } else {
          types = TypeNamed(value);
        }
        s.types &= types;
      } else if (key == "$ref") {
        p.todo.emplace_back(Resolve(&value), false);
      } else if (key == "allOf") {
        CheckList(value);
        for (size_t i = value.array.size(); i-- > 0u;) p.todo.emplace_back(&value.array[i], false);
      } else if (key == "anyOf" || key == "oneOf") {
        CheckList(value);
        p.choices.emplace_back(&value, key == "oneOf");
      } else if (key == "enum" || key == "const") {
        AddValues(key == "enum", value, s);
      } else if (key == "minimum" || key == "maximum") {
        about(kNumber);
        const Json* exclusive = schema.Find(key == "minimum" ? "exclusiveMinimum" : "exclusiveMaximum");
        const bool is_exclusive = exclusive != nullptr && exclusive->type == Json::Type::Bool && exclusive->boolean;
        AddLimit(key == "minimum" ? s.low : s.high, value, is_exclusive, key == "minimum" ? 1.0 : -1.0);
      } else if (key == "exclusiveMinimum" || key == "exclusiveMaximum") {
        about(kNumber);
        if (value.type == Json::Type::Bool) continue;  // Draft 4: see above.
        AddLimit(key == "exclusiveMinimum" ? s.low : s.high, value, true, key == "exclusiveMinimum" ? 1.0 : -1.0);
      } else if (key == "multipleOf") {
        about(kNumber);
        if ((TypeOf(value) & kNumber) == 0u || NumberOf(value) <= 0.0) Fail(&value, "this must be a number above 0");
        if (NumberOf(value) == 1.0) {
          s.types &= ~static_cast<uint32_t>(kFraction);
        } else {
          s.unsupported.emplace_back(&value, kNumber);
        }
      } else if (key == "minLength") {
        about(kString);
        s.min_length = std::max(s.min_length, Count(value));
      } else if (key == "maxLength") {
        about(kString);
        s.max_length = std::min(s.max_length, Count(value));
      } else if (key == "pattern" || key == "format") {
        about(kString);
        if (!value.IsString()) Fail(&value, "this must be a string");
        (key == "pattern" ? s.patterns : s.formats).push_back(&value);
      } else if (key == "minItems") {
        about(kArray);
        s.min_items = std::max(s.min_items.value_or(0u), Count(value));
      } else if (key == "maxItems") {
        about(kArray);
        s.max_items = std::min(s.max_items, Count(value));
      } else if (key == "items") {
        about(kArray);
        if (!value.IsArray()) CheckSchema(value);
        (value.IsArray() ? array.first : array.rest) = &value;
      } else if (key == "prefixItems") {
        about(kArray);
        CheckList(value);
        array.first = &value;
      } else if (key == "additionalItems") {
        CheckSchema(value);
        additional_items = &value;
      } else if (key == "uniqueItems") {
        about(kArray);
        if (value.type != Json::Type::Bool) Fail(&value, "this must be true or false");
        if (value.boolean) s.unique_items = &value;
      } else if (key == "properties") {
        about(kObject);
        if (!value.IsObject()) Fail(&value, "this must be an object");
        for (const auto& property : value.object) CheckSchema(property.second);
        object.properties = &value;
      } else if (key == "additionalProperties") {
        about(kObject);
        CheckSchema(value);
        object.additional = &value;
      } else if (key == "required") {
        about(kObject);
        if (!value.IsArray()) Fail(&value, "this must be a list");
        for (const Json& name : value.array) {
          if (!name.IsString()) Fail(&name, "this must be a string");
          s.required.push_back(&name);
        }
      } else if (key == "minProperties") {
        about(kObject);
        s.min_properties = std::max(s.min_properties, Count(value));
      } else if (key == "maxProperties") {
        about(kObject);
        s.max_properties = std::min(s.max_properties, Count(value));
      } else if (key == "patternProperties" || key == "propertyNames" || key == "dependencies" ||
                 key == "dependentRequired" || key == "dependentSchemas") {
        about(kObject);
        if (!value.object.empty() || !value.IsObject()) s.unsupported.emplace_back(&value, kObject);
      } else if (key == "contains") {
        about(kArray);
        s.unsupported.emplace_back(&value, kArray);
      } else if (key == "unevaluatedProperties" || key == "unevaluatedItems") {
        const bool items = key == "unevaluatedItems";
        about(items ? kArray : kObject);
        CheckSchema(value);
        // Only what the schema names is written then.
        if (value.type != Json::Type::Bool || (!value.boolean && !p.may_say_unevaluated)) {
          s.unsupported.emplace_back(&value, items ? kArray : kObject);
        } else if (!value.boolean) {
          (items ? s.no_more_items : s.no_more_properties) = true;
        }
      } else if (key == "if") {
        if (schema.Find("then") != nullptr || schema.Find("else") != nullptr) s.unsupported.emplace_back(&value, kAll);
      } else if (key == "$id" || key == "id") {
        // References inside it would start there.
        if (&schema != &root_ && value.IsString()) s.unsupported.emplace_back(&value, kAll);
      } else if (!IsAnnotation(key)) {
        s.unsupported.emplace_back(&value, kAll);
      }
    }
    if (array.first != nullptr && array.first->IsArray() && schema.Find("prefixItems") == nullptr) {
      array.rest = additional_items;
    }
    if (array.first != nullptr || array.rest != nullptr) s.arrays.push_back(array);
    if (object.properties != nullptr || object.additional != nullptr) s.objects.push_back(object);
  }

  static bool IsAnnotation(const std::string& key) {
    static const std::unordered_set<std::string_view> known = {
        "title",    "description", "default",       "examples",         "example",          "$schema",       "$comment",
        "readOnly", "writeOnly",   "deprecated",    "$anchor",          "$defs",
        "$vocabulary", "definitions", "$dynamicAnchor", "contentEncoding", "contentMediaType", "contentSchema", "then",
        "else",     "minContains", "maxContains"};
    return known.count(key) != 0u || key.compare(0, 2, "x-") == 0;
  }

  static void AddValues(bool is_list, const Json& value, Shape& s) {
    std::vector<const Json*> values;
    if (is_list) {
      for (const Json& one : value.array) values.push_back(&one);
    } else {
      values.push_back(&value);
    }
    if (s.has_values) {
      std::unordered_set<std::string> before;
      for (const Json* one : s.values) before.insert(Canonical(*one));
      values.erase(std::remove_if(values.begin(), values.end(),
                                  [&](const Json* one) { return before.count(Canonical(*one)) == 0u; }),
                   values.end());
    }
    s.has_values = true;
    s.values = std::move(values);
  }

  // Removes the types for which no value is left, and values of other types.
  static void Finish(Shape& s) {
    if (IntegerRange(s).first > IntegerRange(s).second) s.types &= ~static_cast<uint32_t>(kInteger);
    if (s.low.set && s.high.set &&
        (s.low.value > s.high.value || (s.low.value == s.high.value && (s.low.exclusive || s.high.exclusive)))) {
      s.types &= ~kNumber;
    }
    if (s.min_length > s.max_length) s.types &= ~static_cast<uint32_t>(kString);
    if (s.min_items.value_or(0u) > s.max_items) s.types &= ~static_cast<uint32_t>(kArray);
    if (std::max(s.min_properties, s.required.empty() ? size_t{0} : size_t{1}) > s.max_properties) {
      s.types &= ~static_cast<uint32_t>(kObject);
    }
    if (!s.has_values) return;
    uint32_t types = 0;
    std::vector<const Json*> values;
    for (const Json* value : s.values) {
      const uint32_t type = TypeOf(*value);
      if ((type & s.types) == 0u) continue;
      if ((type & kNumber) != 0u) {
        const double n = NumberOf(*value);
        if (s.low.set && (n < s.low.value || (n == s.low.value && s.low.exclusive))) continue;
        if (s.high.set && (n > s.high.value || (n == s.high.value && s.high.exclusive))) continue;
      }
      if (type == kString) {
        const size_t length = CountCharacters(value->string);
        if (length < s.min_length || length > s.max_length) continue;
      }
      types |= type;
      values.push_back(value);
    }
    s.types = types;
    s.values = std::move(values);
  }

  // All shapes that a value can have, one for each combination of alternatives.
  const std::vector<Shape>& ShapesOf(Schemas schemas) {
    RemoveRepeated(schemas);
    const auto known = shapes_.find(schemas);
    if (known != shapes_.end()) return known->second;

    std::vector<Shape> done;
    std::vector<Partial> partials(1);
    for (size_t i = schemas.size(); i-- > 0u;) partials[0].todo.emplace_back(schemas[i], false);
    partials[0].may_say_unevaluated = schemas.size() == 1u;
    while (!partials.empty()) {
      Partial p = std::move(partials.back());
      partials.pop_back();
      while (!p.todo.empty()) {
        const auto [schema, finished] = p.todo.back();
        p.todo.pop_back();
        if (finished) {
          p.open.pop_back();
          continue;
        }
        Step(schema);
        if (std::find(p.open.begin(), p.open.end(), schema) != p.open.end()) Fail(schema, "this refers to itself");
        p.open.push_back(schema);
        p.todo.emplace_back(schema, true);
        Add(*schema, p);
        p.may_say_unevaluated = false;
      }
      if (p.shape.types == 0u) continue;
      if (p.choices.empty()) {
        Finish(p.shape);
        if (p.shape.types != 0u) done.push_back(std::move(p.shape));
        continue;
      }
      const auto [list, only_one] = p.choices.back();
      p.choices.pop_back();
      if (++p.choice_count > kMaxChoices) Fail(list, "too many anyOf and oneOf apply to the same value");
      for (size_t i = list->array.size(); i-- > 0u;) {
        Step(list);
        Partial next = p;
        next.todo.emplace_back(&list->array[i], false);
        if (only_one) next.shape.chosen.emplace_back(list, i);
        partials.push_back(std::move(next));
      }
    }
    return shapes_.emplace(std::move(schemas), std::move(done)).first->second;
  }

  // ---- oneOf ----

  static const Json* Property(const ObjectPart& part, const std::string& name) {
    const Json* own = part.properties != nullptr ? part.properties->Find(name) : nullptr;
    return own != nullptr ? own : part.additional;
  }

  static Schemas PropertySchemas(const Shape& s, const std::string& name) {
    Schemas out;
    for (const ObjectPart& part : s.objects) {
      if (const Json* schema = Property(part, name)) out.push_back(schema);
    }
    return out;
  }

  // Whether we write other properties than those that the schemas name.
  static bool WritesMore(const Shape& s) {
    bool named = false;
    bool more = false;
    for (const ObjectPart& part : s.objects) {
      named = named || (part.properties != nullptr && !part.properties->object.empty());
      const Json* more_of_part = part.additional;
      if (more_of_part != nullptr && more_of_part->type == Json::Type::Bool && !more_of_part->boolean) return false;
      more = more || part.additional != nullptr;
    }
    return more || (!named && s.required.empty() && !s.no_more_properties);
  }

  bool Names(const Shape& s, const std::string& name) const {
    return std::any_of(s.required.begin(), s.required.end(), [&](const Json* r) { return r->string == name; }) ||
           std::any_of(s.objects.begin(), s.objects.end(), [&](const ObjectPart& part) {
             return part.properties != nullptr && part.properties->Find(name) != nullptr;
           });
  }

  // True if it is sure that no value which is valid for the first list is valid for the second one.
  bool NothingInCommon(const Schemas& a, const Schemas& b, int depth) {
    if (depth > kMaxOneOfDepth) return false;
    const std::vector<Shape>& first = ShapesOf(a);
    const std::vector<Shape>& second = ShapesOf(b);
    for (const Shape& x : first) {
      for (const Shape& y : second) {
        Step(&root_);
        if (!NothingInCommon(x, y, depth, false)) return false;
      }
    }
    return true;
  }

  // The same for two shapes. If a is written, it only has the properties that we write.
  bool NothingInCommon(const Shape& a, const Shape& b, int depth, bool a_is_written) {
    uint32_t common = a.types & b.types;
    if (a_is_written) common &= WrittenTypes(a);
    if (common == 0u) return true;
    if (a.has_values && b.has_values) {
      std::unordered_set<std::string> values;
      for (const Json* value : b.values) values.insert(Canonical(*value));
      return std::none_of(a.values.begin(), a.values.end(),
                          [&](const Json* value) { return values.count(Canonical(*value)) != 0u; });
    }
    if ((common & kNumber) != 0u) {
      const auto below = [](const Limit& high, const Limit& low) {
        return high.set && low.set &&
               (high.value < low.value || (high.value == low.value && (high.exclusive || low.exclusive)));
      };
      if (below(a.high, b.low) || below(b.high, a.low)) common &= ~kNumber;
    }
    if (a.max_length < b.min_length || b.max_length < a.min_length) common &= ~static_cast<uint32_t>(kString);
    if (a.max_items < b.min_items.value_or(0u) || b.max_items < a.min_items.value_or(0u)) {
      common &= ~static_cast<uint32_t>(kArray);
    }
    if ((common & kObject) != 0u && !a.has_values && !b.has_values) {
      const auto differ = [&](const std::string& name) {
        return NothingInCommon(PropertySchemas(a, name), PropertySchemas(b, name), depth + 1);
      };
      bool apart = std::any_of(a.required.begin(), a.required.end(), [&](const Json* r) { return differ(r->string); });
      for (size_t i = 0; i < b.required.size() && !apart; ++i) {
        const std::string& name = b.required[i]->string;
        apart = (a_is_written && !WritesMore(a) && !Names(a, name)) || differ(name);
      }
      if (apart) common &= ~static_cast<uint32_t>(kObject);
    }
    return common == 0u;
  }

  void CheckOneOf(const Shape& s) {
    if (ignore_unsupported_) return;
    for (const auto& [list, index] : s.chosen) {
      for (size_t i = 0; i < list->array.size(); ++i) {
        if (i == index) continue;
        for (const Shape& other : ShapesOf({&list->array[i]})) {
          Step(list);
          if (NothingInCommon(s, other, 0, true)) continue;
          Fail(list, "a value could be valid for both alternatives " + std::to_string(std::min(i, index)) + " and " +
                         std::to_string(std::max(i, index)) + ", which oneOf forbids; use anyOf if that is fine");
        }
      }
    }
  }

  // ---- Writing the grammar ----

  // Without a type, we only write values of the types that the keywords are about.
  static uint32_t WrittenTypes(const Shape& s) {
    return s.types == kAll && !s.has_values && s.mentioned != 0u ? s.mentioned : s.types;
  }

  // Reports what cannot be enforced, and returns the types that are written.
  uint32_t CheckShape(const Shape& s) {
    CheckOneOf(s);
    const uint32_t types = WrittenTypes(s);
    for (const auto& [where, about] : s.unsupported) {
      if ((about & types) != 0u) Unsupported(where, "this keyword is not supported");
    }
    if (s.unique_items != nullptr && (types & kArray) != 0u && s.max_items > 1u) {
      Unsupported(s.unique_items, "this keyword is not supported");
    }
    return types;
  }

  bool IsGemma() const { return options_.style == JsonStyle::Gemma4; }

  std::string Translate(const Schemas& schemas, bool as_xml = false) {
    const std::vector<Shape>& shapes = ShapesOf(schemas);
    std::vector<std::string> ways;
    std::unordered_set<std::string> seen;
    const auto add = [&](const std::string& way) {
      if (!way.empty() && seen.insert(way).second) ways.push_back(way);
    };
    for (const Shape& s : shapes) {
      const uint32_t types = CheckShape(s);
      if (as_xml) {
        if (s.has_values) Fail(schemas[0], "enum and const are not supported for all parameters together");
        if ((types & kObject) != 0u) add(Object(s, schemas[0], true));
        continue;
      }
      if (s.has_values) {
        CheckValues(s, schemas[0]);
        for (const Json* value : s.values) add(ConstantRule(*value));
        continue;
      }
      if (types == kAll && s.mentioned == 0u) {
        add(Use(IsGemma() ? "rawvalue" : "value"));
        continue;
      }
      if ((types & kNull) != 0u) add(Use("null"));
      if ((types & kBoolean) != 0u) add(Use("boolean"));
      if ((types & kNumber) != 0u) add(Number(s, types));
      if ((types & kString) != 0u) add(String(s, IsGemma() ? &raw_ : nullptr));
      if ((types & kArray) != 0u) add(Array(s, schemas[0]));
      if ((types & kObject) != 0u) add(Object(s, schemas[0]));
    }
    if (ways.empty()) Fail(schemas[0], "no value is valid for this");
    std::string out;
    for (const std::string& way : ways) out += (out.empty() ? "" : " | ") + way;
    return out;
  }

  // Values that a list names are only compared with simple keywords.
  void CheckValues(const Shape& s, const Json* where) const {
    const Json* keyword = nullptr;
    if ((s.types & kString) != 0u) {
      if (!s.patterns.empty()) keyword = s.patterns[0];
      if (!s.formats.empty()) keyword = s.formats[0];
    }
    const bool objects = (s.types & kObject) != 0u && (s.mentioned & kObject) != 0u;
    const bool arrays = (s.types & kArray) != 0u && (s.mentioned & kArray) != 0u;
    if (objects || arrays) keyword = where;
    if (keyword != nullptr) Unsupported(keyword, "this is not supported together with enum or const");
  }

  // The value itself, with the usual space. A part that is no simple value gets rules of its own.
  std::string ConstantRule(const Json& value) {
    if (value.IsArray()) {
      std::string out;
      for (const Json& item : value.array) out += (out.empty() ? "" : " \",\" space ") + ConstantRule(item);
      Use("space");
      return AddRule("\"[\" space " + out + (out.empty() ? "" : " space ") + "\"]\"");
    }
    if (value.IsObject()) {
      std::string out;
      for (const auto& [key, item] : value.object) {
        out += (out.empty() ? "" : " \",\" space ") + Key(key) + ConstantRule(item);
      }
      Use("space");
      return AddRule("\"{\" space " + out + (out.empty() ? "" : " space ") + "\"}\"");
    }
    if (IsGemma() && value.IsString()) return Quoted(value);
    return LiteralToGbnf(value.type == Json::Type::Float ? value.literal : JsonToString(value));
  }

  std::string Quoted(const Json& text) const {
    if (text.string.find("<|\"|>") != std::string::npos) Fail(&text, "this contains the marker around strings");
    return "quote " + LiteralToGbnf(text.string) + " quote";
  }

  static bool IsNameCharacter(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
  }

  std::string Key(const std::string& name) {
    Use("space");
    if (IsGemma()) {
      const bool plain = !name.empty() && std::all_of(name.begin(), name.end(), IsNameCharacter);
      return (plain ? LiteralToGbnf(name) : Quoted(Json::String(name))) + " \":\" space ";
    }
    return LiteralToGbnf(JsonToString(Json::String(name)) + ":") + " space ";
  }

  std::string Number(const Shape& s, uint32_t types) {
    if ((types & kFraction) == 0u) {
      if (!s.low.set && !s.high.set) return Use("integer");
      const auto [low, high] = IntegerRange(s);
      return AddRule(Integers(low, high));
    }
    if (!s.low.set && !s.high.set) return Use("number");
    const std::string ways = Numbers(s.low, s.high);
    return ways.empty() ? ways : AddRule(ways);
  }

  // Without a style, it is a string of JSON.
  std::string String(const Shape& s, const StringStyle* raw = nullptr) {
    const StringStyle json;
    const StringStyle& style = raw != nullptr ? *raw : json;
    const std::string quote = raw == nullptr ? "\"\\\"\"" : IsGemma() ? "quote" : "";

    std::string inside;
    size_t min = 0;
    size_t max = kUnlimited;
    const Json* source = nullptr;
    for (const Json* format : s.formats) {
      if (source != nullptr && source->string == format->string) continue;
      static const std::unordered_map<std::string_view, std::pair<const char*, std::pair<size_t, size_t>>> known = {
          {"date", {"date", {10, 10}}}, {"time", {"time", {9, 21}}}, {"date-time", {"datetime", {20, 32}}},
          {"uuid", {"uuid", {36, 36}}}, {"ipv4", {"ipv4", {7, 15}}}, {"email", {"email", {6, 174}}}};
      const auto it = known.find(format->string);
      if (it == known.end()) {
        Unsupported(format, "the format " + format->string.substr(0, 100) + " is not supported");
      } else if (source != nullptr) {
        Unsupported(format, "two different formats are not supported together");
      } else {
        source = format;
        inside = Use(it->second.first);
        min = it->second.second.first;
        max = it->second.second.second;
      }
    }
    for (const Json* pattern : s.patterns) {
      if (source != nullptr && source->string == pattern->string) continue;
      if (source != nullptr) {
        Unsupported(pattern, "a pattern together with another pattern or a format is not supported");
        continue;
      }
      SchemaPattern p;
      const std::string error =
          TranslatePattern(pattern->string, style, [this](const std::string& body) { return AddRule(body); }, p);
      if (!error.empty()) {
        Unsupported(pattern, "this pattern is not supported: " + error);
        continue;
      }
      source = pattern;
      inside = AddRule(p.gbnf);
      min = p.min_length;
      max = p.max_length;
      if (raw == nullptr) Use("char");
    }
    if (source != nullptr) {
      if (min < s.min_length || max > s.max_length) {
        Unsupported(source, "minLength or maxLength is not supported together with this pattern or format");
      }
      return AddRule(quote + " " + inside + " " + quote);
    }
    if (s.min_length == 0u && s.max_length == kUnlimited) {
      return raw == nullptr ? Use("string") : IsGemma() ? Use("rawstring") : std::string("rawtext");
    }
    return AddRule(quote + " " + Repeated(raw == nullptr ? Use("char") : style.any, s.min_length, s.max_length) + " " +
                   quote);
  }

  // min to max of an item, which is a name or in brackets. GBNF has no counters: each repetition takes some space, so
  // that many of them are put together from blocks.
  std::string Repeated(const std::string& item, size_t min, size_t max) {
    constexpr size_t kBlock = 100;
    if (min > kMaxCount) throw Error{"schema: a minimum length is too large"};
    if (max != kUnlimited) max = std::max(min, std::min(max, kMaxCount));
    const auto text = [](size_t n) { return std::to_string(n); };
    if (min <= kBlock && (max == kUnlimited || max <= 2u * kBlock)) {
      return item + "{" + text(min) + "," + (max == kUnlimited ? "" : text(max)) + "}";
    }
    const std::string block = AddRule(item + "{" + text(kBlock) + "}");
    std::string out;
    if (min > 0u) out = block + "{" + text(min / kBlock) + "} " + item + "{" + text(min % kBlock) + "} ";
    if (max == kUnlimited) return out + item + "*";
    const size_t blocks = (max - min) / kBlock;
    const size_t left = (max - min) % kBlock;
    if (blocks == 0u) return out + item + "{0," + text(left) + "}";
    const std::string part = AddRule(item + "{0," + text(kBlock - 1u) + "}");
    return out + "(" + block + "{0," + text(blocks - 1u) + "} " + part + " | " + block + "{" + text(blocks) + "} " + item + "{0," + text(left) + "})";
  }

  std::string Array(const Shape& s, const Json* where) {
    size_t named = 0;
    bool says_more = false;
    for (const ArrayPart& part : s.arrays) {
      if (part.first != nullptr) named = std::max(named, part.first->array.size());
      says_more = says_more || part.rest != nullptr;
    }
    // Items after a list of first items are only written if the schema has something about them.
    const bool more = says_more || (!s.no_more_items && (named == 0u || s.min_items.value_or(0u) > named));
    const auto item = [&](size_t i) {
      Schemas out;
      for (const ArrayPart& part : s.arrays) {
        const size_t size = part.first != nullptr ? part.first->array.size() : 0u;
        if (i < size) {
          out.push_back(&part.first->array[i]);
        } else if (part.rest != nullptr) {
          out.push_back(part.rest);
        }
      }
      return out;
    };
    size_t max = more ? s.max_items : std::min(s.max_items, named);
    named = std::min(named, max);
    for (size_t i = 0; i <= named && i < max; ++i) {
      if (ShapesOf(item(i)).empty()) max = i;
    }
    named = std::min(named, max);
    const size_t min = s.min_items.value_or(std::min(named, max));
    if (min > max) Fail(where, "there is no valid array with so many items");
    Use("space");
    if (max == 0u) return AddRule("\"[\" space \"]\"");

    std::string rest;
    if (max > named) {
      const std::string rule = RuleFor(item(named), where);
      const std::string next = AddRule("\",\" space " + rule);
      const size_t least = min > named ? min - named : 0u;
      const size_t most = max == kUnlimited ? kUnlimited : max - named;
      if (named == 0u) {
        rest = rule + " " +
               Repeated(next, least > 0u ? least - 1u : 0u, most == kUnlimited ? kUnlimited : most - 1u);
      } else {
        rest = Repeated(next, least, most);
      }
    }
    // From the last item to the first, each with all that follows it.
    for (size_t i = named; i-- > 0u;) {
      std::string one = (i > 0u ? "\",\" space " : "") + RuleFor(item(i), where) + " " + rest;
      if (i > 0u && i >= min) one = "(" + one + ")?";
      rest = i > 0u ? AddRule(one) : one;
    }
    if (min == 0u) rest = "(" + rest + ")?";
    return AddRule("\"[\" space " + rest + " space \"]\"");
  }

  // The value of a parameter as a line of text. ChatReply only sees the text, and decides on the type by itself.
  std::string XmlValue(const Schemas& schemas, unsigned read_types) {
    std::vector<std::string> ways;
    const auto add = [&](const std::string& way) {
      if (!way.empty() && std::find(ways.begin(), ways.end(), way) == ways.end()) ways.push_back(way);
    };
    const std::vector<Shape> shapes = ShapesOf(schemas);
    // Types of which every value is valid. It does not matter if a string is taken for one of them.
    unsigned harmless = 0;
    for (const Shape& s : shapes) {
      if (s.types == kAll && !s.has_values && s.mentioned == 0u && s.unsupported.empty()) harmless = kAnyValue;
      if (s.has_values) continue;
      if ((s.types & kNull) != 0u) harmless |= kNullValue;
      if ((s.types & kBoolean) != 0u) harmless |= kBoolValue;
      if ((s.types & kNumber) == kNumber && !s.low.set && !s.high.set) harmless |= kNumberValue;
    }
    const unsigned harmful = read_types & ~kStringValue & ~harmless;
    for (const Shape& s : shapes) {
      const uint32_t types = CheckShape(s);
      if (s.has_values) {
        CheckValues(s, schemas[0]);
        for (const Json* value : s.values) {
          if (!value->IsString()) {
            add(ConstantRule(*value));
          } else if (XmlValueToJson(value->string, read_types) == JsonToString(*value) &&
                     ("\n" + value->string + "\n").find("\n</parameter>") == std::string::npos) {
            add(LiteralToGbnf(value->string));
          }
        }
        continue;
      }
      if ((types & kNull) != 0u) add(Use("null"));
      if ((types & kBoolean) != 0u) add(Use("boolean"));
      if ((types & kNumber) != 0u) add(Number(s, types));
      if ((types & kArray) != 0u) add(Array(s, schemas[0]));
      if ((types & kObject) != 0u) add(Object(s, schemas[0]));
      if ((types & kString) == 0u) continue;
      if (harmful == 0u) {
        add(String(s, &raw_));
        continue;
      }
      // The text must not look like the start of another type.
      const bool plain = s.patterns.empty() && s.formats.empty();
      if (!plain) {
        Unsupported(schemas[0], "a pattern or format is not supported for a parameter that can also have another type");
      }
      std::string first = "[^<\\x00-\\x20\\x7F-\\xA0";
      if ((harmful & kNullValue) != 0u) first += "nN";
      if ((harmful & kBoolValue) != 0u) first += "tfTF";
      if ((harmful & kNumberValue) != 0u) first += "0-9\\-";
      if ((harmful & kArrayValue) != 0u) first += "\\[";
      if ((harmful & kObjectValue) != 0u) first += "{";
      first += "] ";
      if (s.min_length == 0u) add("\"\"");
      if (s.max_length == 0u) continue;
      const size_t min = s.min_length > 0u ? s.min_length - 1u : 0u;
      const bool limited = min > 0u || s.max_length != kUnlimited;
      add(first + (limited ? "(" + Repeated(raw_.any, min, s.max_length == kUnlimited ? kUnlimited : s.max_length - 1u) + ")"
                           : "rawrest"));
    }
    if (ways.empty()) Fail(schemas.empty() ? &root_ : schemas[0], "this model cannot write a valid value for this");
    std::string out;
    for (const std::string& way : ways) out += (out.empty() ? "" : " | ") + way;
    return AddRule(out);
  }

  std::string Object(const Shape& s, const Json* where, bool as_xml = false) {
    const std::string comma = as_xml ? "ws " : "\",\" space ";
    // A property. The key is in GBNF, and the name is only known for those that the schema names.
    const auto pair = [&](const std::string& key, const std::string* name, const Schemas& schemas) {
      const Json* at = schemas.empty() ? where : schemas[0];
      if (as_xml) {
        const unsigned types = name != nullptr ? XmlValueTypes(root_, *name) : kAnyValue;
        return "\"<parameter=\" " + key + " \">\\n\" " + XmlValue(schemas, types) + " \"\\n</parameter>\"";
      }
      return key + RuleFor(schemas, at);
    };
    // The properties in the order of the schema. That is also the order in which a model expects them.
    std::vector<std::string> names;
    std::unordered_set<std::string> known;
    std::unordered_set<std::string> required;
    for (const ObjectPart& part : s.objects) {
      if (part.properties == nullptr) continue;
      for (const auto& property : part.properties->object) {
        if (known.insert(property.first).second) names.push_back(property.first);
      }
    }
    if (s.max_properties == 0u) names.clear();
    const size_t in_order = names.size();
    for (const Json* name : s.required) {
      required.insert(name->string);
      if (known.insert(name->string).second) names.push_back(name->string);
    }
    std::vector<std::unordered_map<std::string_view, const Json*>> maps;
    for (const ObjectPart& part : s.objects) {
      maps.emplace_back();
      if (part.properties == nullptr) continue;
      for (const auto& [name, schema] : part.properties->object) maps.back().emplace(name, &schema);
    }

    struct Item {
      std::string pair;
      bool required;
    };
    std::vector<Item> items;
    for (size_t i = 0; i < names.size(); ++i) {
      Schemas schemas;
      for (size_t p = 0; p < maps.size(); ++p) {
        const auto it = maps[p].find(names[i]);
        if (it != maps[p].end()) {
          schemas.push_back(it->second);
        } else if (s.objects[p].additional != nullptr) {
          schemas.push_back(s.objects[p].additional);
        }
      }
      const bool needed = required.count(names[i]) != 0u;
      if (!needed && ShapesOf(schemas).empty()) continue;  // It must not be there.
      if (i >= in_order && (ShapesOf(schemas).empty() || (s.no_more_properties && schemas.empty()))) {
        Fail(where, "the property " + names[i].substr(0, 100) + " is required but not allowed");
      }
      if (as_xml && (names[i].empty() || names[i].find_first_of(">\n") != std::string::npos)) {
        Fail(where, "this model cannot write the name " + names[i].substr(0, 100));
      }
      items.push_back({pair(as_xml ? LiteralToGbnf(names[i]) : Key(names[i]), &names[i], schemas), needed});
    }

    std::string more;
    if (WritesMore(s)) {
      Schemas schemas;
      for (const ObjectPart& part : s.objects) {
        if (part.additional != nullptr) schemas.push_back(part.additional);
      }
      if (!ShapesOf(schemas).empty()) {
        if (as_xml || IsGemma()) {
          more = AddRule(pair(OtherPlainNames(names) + (as_xml ? "" : " \":\" space "), nullptr, schemas));
        } else {
          more = AddRule((names.empty() ? Use("string") : OtherNames(names)) + " \":\" space " + RuleFor(schemas, where));
        }
      }
    }
    size_t max_more = kUnlimited;
    if (s.max_properties != kUnlimited) {
      if (items.empty()) {
        max_more = s.max_properties;
        if (max_more == 0u) more.clear();
      } else if (!more.empty() || items.size() > s.max_properties) {
        Unsupported(where, "maxProperties is only supported without properties");
      }
    }
    const size_t least = std::max<size_t>(required.size(), 1u);
    if (s.min_properties > least) {
      Unsupported(where, "minProperties is only supported up to 1 or the number of required properties");
    }
    const bool may_be_empty = s.min_properties == 0u;

    Use("space");
    // after[i] is what can follow from property i on if there was one before, first[i] if there was none.
    const std::string many = more.empty()             ? ""
                             : max_more == kUnlimited ? " (" + comma + more + ")*"
                                                      : " " + Repeated(AddRule(comma + more), 0, max_more - 1u);
    std::string after = more.empty() ? "" : AddRule("(" + comma + more + ")*");
    std::string first = more.empty() ? "" : more + many;
    bool possible = !more.empty();
    bool empty = may_be_empty;
    for (size_t i = items.size(); i-- > 0u;) {
      const std::string with = items[i].pair + (after.empty() ? "" : " " + after);
      if (items[i].required) {
        first = with;
        empty = false;
      } else {
        // Each rule adds one way, so that the size stays linear.
        first = with + (possible ? " | " + AddRule(first) : "");
      }
      possible = true;
      if (i == 0u) break;
      after = AddRule(items[i].required ? comma + with
                                        : "(" + comma + items[i].pair + ")?" + (after.empty() ? "" : " " + after));
    }
    if (!possible) {
      if (!empty) Fail(where, "no object is valid for this");
      return as_xml ? std::string("\"\"") : AddRule("\"{\" space \"}\"");
    }
    const std::string inside = "(" + first + ")" + (empty ? "?" : "");
    return AddRule(as_xml ? inside : "\"{\" space " + inside + " space \"}\"");
  }

  // The same without quotes, only with letters, digits and _.-
  std::string OtherPlainNames(const std::vector<std::string>& names) {
    constexpr std::string_view kCharacters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz.-";
    // All starts of names, with whether a name ends there.
    std::map<std::string, bool> starts{{"", true}};
    for (const std::string& name : names) {
      if (!std::all_of(name.begin(), name.end(), IsNameCharacter)) continue;
      for (size_t i = 1; i < name.size(); ++i) starts.emplace(name.substr(0, i), false);
      starts[name] = true;
    }
    std::map<std::string, std::string> rules;
    // Longer ones come later, so their rules are made first.
    for (auto it = starts.rbegin(); it != starts.rend(); ++it) {
      const auto& [start, is_name] = *it;
      std::string others;
      std::string body = is_name ? "" : "\"\" | ";
      for (const char c : kCharacters) {
        const auto next = rules.find(start + c);
        if (next != rules.end()) {
          body += LiteralToGbnf(std::string(1, c)) + " " + next->second + " | ";
        } else {
          others += c == '-' ? "\\-" : std::string(1, c);
        }
      }
      rules[start] = AddRule(body + "[" + others + "] [a-zA-Z0-9_.\\-]*");
    }
    return rules[""];
  }

  // A string that is none of the names. It follows them through a tree. As long as the text could still become one of
  // them, \u is only allowed for control characters, because it is another way to write any other one.
  std::string OtherNames(const std::vector<std::string>& names) {
    struct Node {
      std::map<uint32_t, size_t> next;
      bool is_name = false;
    };
    std::vector<Node> nodes(1);
    for (const std::string& name : names) {
      size_t at = 0;
      for (size_t pos = 0; pos < name.size();) {
        uint32_t c = 0;
        size_t length = 0;
        DecodeUtf8(name, pos, c, length);
        pos += length;
        const auto [it, added] = nodes[at].next.emplace(c, nodes.size());
        const size_t next = it->second;
        if (added) nodes.emplace_back();
        at = next;
      }
      nodes[at].is_name = true;
    }
    Use("char");
    std::vector<std::string> rules(nodes.size());
    for (size_t i = nodes.size(); i-- > 0u;) {
      const Node& node = nodes[i];
      if (node.next.empty()) {
        rules[i] = AddRule("char+ \"\\\"\"");
        continue;
      }
      // Either on with a name, or any other character.
      std::string body;
      CharacterRanges others;
      uint32_t from = 0;
      for (const auto& [c, next] : node.next) {
        body += CharactersToGbnf({{c, c}}) + " " + rules[next] + " | ";
        if (c > from) others.emplace_back(from, c - 1u);
        from = c + 1u;
      }
      if (from <= 0x10FFFFu) others.emplace_back(from, 0x10FFFFu);
      body += CharactersToGbnf(others) + " char* \"\\\"\"";
      if (!node.is_name) body += " | \"\\\"\"";
      rules[i] = AddRule(body);
    }
    return "\"\\\"\" " + rules[0];
  }

  const Json& root_;
  const JsonSchemaOptions& options_;
  const bool ignore_unsupported_;
  StringStyle raw_;  // of strings that are not JSON
  size_t steps_ = 0;
  std::string out_;
  size_t rule_count_ = 0;
  std::unordered_set<std::string_view> used_;               // of the named rules
  std::unordered_map<std::string, std::string> rules_;      // by their text
  std::map<Schemas, std::string> rule_for_;
  std::map<Schemas, std::vector<Shape>> shapes_;
  std::deque<Waiting> waiting_;
};

}  // namespace

std::string JsonSchemaToGbnf(std::string_view schema, bool ignore_unsupported, std::string& out_gbnf) {
  Json root;
  std::string error;
  if (!ParseJson(schema, root, error)) return error;
  JsonSchemaOptions options;
  options.ignore_unsupported = ignore_unsupported;
  return JsonSchemaToGbnf(root, options, out_gbnf);
}

std::string JsonSchemaToGbnf(const Json& root, const JsonSchemaOptions& options, std::string& out_gbnf) {
  try {
    out_gbnf = SchemaCompiler(root, options).Run();
    return {};
  } catch (const Error& e) {
    return e.text;
  }
}

}  // namespace litenpu::llm
