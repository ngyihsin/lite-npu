#pragma once

#include <set>
#include <string>
#include <string_view>

#include "llm/json.hpp"

namespace litenpu::llm {

// Translates a JSON Schema to a grammar in GBNF. All JSON that fits the grammar is valid for the schema. The opposite is
// not true: where a schema allows more than a model needs, such as unknown properties, the grammar is narrower.
//
// Returns why that is not possible, or nothing. A keyword that a grammar cannot enforce is an error, unless
// ignore_unsupported is set. Then the text may break that keyword.
std::string JsonSchemaToGbnf(std::string_view schema, bool ignore_unsupported, std::string& out_gbnf);

// To make a part of a larger grammar.
struct JsonSchemaOptions {
  bool ignore_unsupported = false;
  bool only_objects = false;                         // whatever the schema says about the type
  std::string root = "root";                         // the name of the first rule
  std::string prefix;                                // of the names of all rules that depend on the schema
  std::set<std::string_view>* named_rules = nullptr;  // the other rules that are already there; new ones are added
};
std::string JsonSchemaToGbnf(const Json& schema, const JsonSchemaOptions& options, std::string& out_gbnf);

}  // namespace litenpu::llm
