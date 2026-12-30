#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace litenpu::llm {

// A JSON value. Objects keep the order of their keys; a repeated key keeps its first place and its last value.
struct Json {
  enum class Type : uint8_t { Null, Bool, Int, Float, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  int64_t integer = 0;
  double number = 0.0;
  std::string string;
  std::string literal;   // for a Float that was parsed: how it was written
  bool has_text = false;  // an object that a template shows as string when it uses it as text
  std::vector<Json> array;
  std::vector<std::pair<std::string, Json>> object;

  static Json String(std::string_view text);
  static Json Bool(bool value);

  bool IsString() const noexcept { return type == Type::String; }
  bool IsArray() const noexcept { return type == Type::Array; }
  bool IsObject() const noexcept { return type == Type::Object; }
  const Json* Find(std::string_view key) const noexcept;  // null if this is no object or lacks the key
  Json& Set(std::string_view key, Json value);
};

// Fails for anything but exactly one valid value, and for nesting deeper than 64 levels.
bool ParseJson(std::string_view text, Json& out, std::string& error);

// Writes a value the way Python's json.dumps does, with ", " and ": ".
std::string JsonToString(const Json& value);

void AppendUtf8(uint32_t code_point, std::string& out);

// Independent of the locale. ParseDouble needs the whole text to be a number such as "-1.5e3".
bool ParseDouble(std::string_view text, double& out);
// The shortest digits that read back as the same number, written as Python does: 1.0, 1e-05, 1e+16, inf, nan.
std::string DoubleToString(double value);

}  // namespace litenpu::llm
