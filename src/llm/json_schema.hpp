#pragma once

#include <string>
#include <string_view>

namespace litenpu::llm {

// Translates a JSON Schema to a grammar in GBNF. All JSON that fits the grammar is valid for the schema. The opposite is
// not true: where a schema allows more than a model needs, such as unknown properties, the grammar is narrower.
//
// Returns why that is not possible, or nothing. A keyword that a grammar cannot enforce is an error, unless
// ignore_unsupported is set. Then the text may break that keyword.
std::string JsonSchemaToGbnf(std::string_view schema, bool ignore_unsupported, std::string& out_gbnf);

}  // namespace litenpu::llm
