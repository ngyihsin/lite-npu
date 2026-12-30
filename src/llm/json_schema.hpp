#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "llm/json.hpp"

namespace litenpu::llm {

// Translates a JSON Schema to a grammar in GBNF. All JSON that fits the grammar is valid for the schema. The opposite is
// not true: where a schema allows more than a model needs, such as unknown properties, the grammar is narrower.
//
// Returns why that is not possible, or nothing. A keyword that a grammar cannot enforce is an error, unless
// ignore_unsupported is set. Then the text may break that keyword.
std::string JsonSchemaToGbnf(std::string_view schema, bool ignore_unsupported, std::string& out_gbnf);

// How values are written. The other two styles are those of tool calls. They need rules that are not made here:
// "rawchar" is one character of a string that has a pattern or limits. It leaves out those in forbidden.
enum class JsonStyle {
  Json,
  // {key:1,other:<|"|>text<|"|>}. "quote" is the marker around a string and "rawtext" any text without it.
  Gemma4,
  // Only for an object. Each property is <parameter=key>, a line with its value, and </parameter>. Strings are raw text,
  // all other values are JSON. "rawtext" is any text on such a line, without what ends it, and "rawrest" the same after
  // the first character. "ws" is space between properties.
  Xml,
};

// To make a part of a larger grammar.
struct JsonSchemaOptions {
  JsonStyle style = JsonStyle::Json;
  std::vector<std::pair<uint32_t, uint32_t>> forbidden;  // characters
  bool ignore_unsupported = false;
  bool only_objects = false;                         // whatever the schema says about the type
  std::string root = "root";                         // the name of the first rule
  std::string prefix;                                // of the names of all rules that depend on the schema
  std::set<std::string_view>* named_rules = nullptr;  // the other rules that are already there; new ones are added
};
std::string JsonSchemaToGbnf(const Json& schema, const JsonSchemaOptions& options, std::string& out_gbnf);

}  // namespace litenpu::llm
