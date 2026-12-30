// Tests of SamplerParams::json_schema.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using xpcom::Result;

namespace {

constexpr int32_t kEnd = 2;
constexpr int32_t kFirstByte = 3;

struct Session {
  xpcom::ComPtr<IRuntime> rt = sdk::AcquireRuntime();
  xpcom::ComPtr<INpuDevice> dev;
  xpcom::ComPtr<IModel> model;

  Session() {
    // The vocabulary is <unk>, <s>, </s> and one token per byte.
    llm::SyntheticLlamaConfig cfg{};
    cfg.n_layers = 1;
    cfg.n_embd = 32;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.n_ff = 64;
    cfg.weight_type = DataType::F32;
    cfg.tokenizer_model = "llama";
    cfg.custom_vocab = {"<unk>", "<s>", "</s>"};
    cfg.custom_token_types = {2, 3, 3};
    for (int c = 0; c < 256; ++c) {
      char name[8];
      std::snprintf(name, sizeof(name), "<0x%02X>", c);
      cfg.custom_vocab.emplace_back(name);
      cfg.custom_token_types.push_back(6);
    }
    cfg.custom_scores.assign(cfg.custom_vocab.size(), -1.0f);
    cfg.add_space_prefix = false;
    dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
  }

  xpcom::ComPtr<ISampler> Schema(const std::string& schema, bool lenient = false) {
    std::string error;
    auto grammar = sdk::CreateJsonGrammar(model.Get(), schema, nullptr, &error, lenient);
    if (!grammar) std::fprintf(stderr, "%.300s: %s\n", schema.c_str(), error.c_str());
    EXPECT_TRUE(grammar != nullptr);
    return grammar;
  }

  std::string ErrorOf(const std::string& schema) {
    Result hr = Result::Ok;
    std::string error;
    const auto grammar = sdk::CreateJsonGrammar(model.Get(), schema, &hr, &error);
    EXPECT_TRUE(grammar == nullptr);
    EXPECT_EQ(hr, Result::ErrInvalidArg);
    return error;
  }
};

bool Accepts(ISampler* grammar, const std::string& text) {
  EXPECT_EQ(grammar->Reset(), Result::Ok);
  for (char c : text) {
    if (xpcom::Failed(grammar->Accept(kFirstByte + static_cast<uint8_t>(c)))) return false;
  }
  TokenCandidate end{kEnd, 1.0f, 0.0f};
  TokenCandidates list{};
  list.data = &end;
  list.size = 1;
  EXPECT_EQ(grammar->Apply(&list), Result::Ok);
  return end.logit == 1.0f;
}

void ExpectContains(const std::string& text, const std::string& part) {
  const bool contains = text.find(part) != std::string::npos;
  if (!contains) std::fprintf(stderr, "\"%s\" is not in: %.300s\n", part.c_str(), text.c_str());
  EXPECT_TRUE(contains);
}

struct Example {
  std::string schema;
  std::vector<std::string> yes;
  std::vector<std::string> no;
};

void Check(Session& s, const std::vector<Example>& examples) {
  for (const Example& e : examples) {
    const auto grammar = s.Schema(e.schema);
    if (!grammar) continue;
    for (const auto* list : {&e.yes, &e.no}) {
      for (const std::string& text : *list) {
        const bool fits = Accepts(grammar.Get(), text);
        if (fits != (list == &e.yes)) std::fprintf(stderr, "%s: %s\n", e.schema.c_str(), text.c_str());
        EXPECT_EQ(fits, list == &e.yes);
      }
    }
  }
}

std::string Limits(const std::string& limits, const char* type) {
  return "{\"type\": \"" + std::string(type) + "\", " + limits + "}";
}

}  // namespace

TEST_CASE(SimpleValues) {
  Session s;
  Check(s, {
      {"{}", {"1", "null", "[1, {\"a\": []}]", "\"x\"", "{}", "-0.5e+10"}, {"", "01", "[1,]", "{a:1}", "tru", "1 1"}},
      {"true", {"[]"}, {"]"}},
      {R"({"type": "null"})", {"null"}, {"0", "\"null\""}},
      {R"({"type": "boolean"})", {"true", "false"}, {"True", "0"}},
      {R"({"type": ["string", "null"]})", {"\"\"", "null"}, {"1", "{}"}},
      {R"({"type": "integer"})", {"0", "-12", "999999999999999"}, {"1.0", "01", "1e3", "\"1\""}},
      {R"({"type": "number"})", {"0", "-1.5", "2E-3", "1e5"}, {".5", "1.", "+1", "NaN"}},
      {R"({"type": "number", "multipleOf": 1})", {"3"}, {"3.5"}},
      {R"({"type": "string"})",
       {R"("a\"b\\\n\u00e9")", R"("\ud83d\uDE00")", "\"\xC3\xA9\"", "\"/\""},
       {"\"a", "\"\n\"", R"("\x")", R"("\ud83d")", R"("\ude00")", R"("\u12")", "'a'"}},
      {R"({"type": "string", "minLength": 1, "maxLength": 2})",
       {"\"a\"", "\"\xC3\xA9\xC3\xA9\"", R"("\ud83d\ude00b")", R"("\n\"")"},
       {"\"\"", "\"abc\""}},
      {R"({"enum": ["a", 1, null, 2.50, {"x": [1, "é"]}]})",
       {"\"a\"", "1", "null", "2.50", "{\"x\":[1,\"\xC3\xA9\"]}", "{ \"x\": [1, \"\xC3\xA9\"] }"},
       {"\"b\"", "2", "{}", "{\"x\":[1]}"}},
      {R"({"type": "string", "enum": ["a", 1, "abc"], "maxLength": 2})", {"\"a\""}, {"1", "\"abc\""}},
      {R"({"enum": [1, 2, 3], "allOf": [{"enum": [3.0, 2, 5]}], "minimum": 2.5})", {"3.0"}, {"1", "2", "5"}},
      {"{\"enum\": [\"\xC3\xA9\xC3\xA9\", \"abc\"], \"maxLength\": 2}", {"\"\xC3\xA9\xC3\xA9\""}, {"\"abc\""}},
      {R"({"const": 123456789012345678901234567890})", {"123456789012345678901234567890"}, {"1.2345678901234568e+29"}},
      {R"({"const": "\u0001\"/"})", {R"("\u0001\"/")"}, {"\"\""}},
  });
}

TEST_CASE(NumbersStayWithinTheirLimits) {
  Session s;
  Check(s, {
      {Limits(R"("minimum": 0, "maximum": 1)", "number"),
       {"0", "1", "0.5", "0.999", "1.0", "0.0"}, {"-0.1", "1.01", "2", "1e-1", "-1"}},
      {Limits(R"("exclusiveMinimum": 0, "exclusiveMaximum": 1)", "number"), {"0.001", "0.9"}, {"0", "1", "0.0", "1.0"}},
      {Limits(R"("minimum": 0, "exclusiveMinimum": true)", "number"), {"0.1"}, {"0"}},
      {Limits(R"("minimum": -1.25, "maximum": 10.5)", "number"),
       {"-1.25", "-1.2", "-0.3", "9.75", "10.5", "10.50", "10"}, {"-1.26", "-1.3", "-2", "10.51", "10.6", "11"}},
      {Limits(R"("maximum": -3.5)", "number"), {"-3.5", "-3.51", "-4", "-100.25"}, {"-3.4", "-3", "0", "3.5"}},
      {Limits(R"("minimum": 0.00001)", "number"), {"0.00001", "0.1", "7.123456789"}, {"0", "0.000009", "-1"}},
      {Limits(R"("maximum": 0, "exclusiveMaximum": 0)", "number"), {"-0.5"}, {"0", "0.0", "-0"}},
      // Numbers have up to 15 digits, also if larger ones would be allowed.
      {Limits(R"("minimum": -1e16, "maximum": 1e16)", "number"), {"-999999999999999", "0.5", "999999999999999"}, {"1e16"}},
      {Limits(R"("minimum": 999999999999998.5)", "number"), {"999999999999999"}, {"999999999999998", "-999999999999999"}},
      {Limits(R"("maximum": -0.0)", "number"), {"-0.5", "0"}, {"0.5"}},
      {Limits(R"("minimum": 1.5, "maximum": 3.5)", "integer"), {"2", "3"}, {"1", "4", "2.0"}},
      {Limits(R"("exclusiveMinimum": 1, "exclusiveMaximum": 4)", "integer"), {"2", "3"}, {"1", "4"}},
      {Limits(R"("minimum": 1e3)", "integer"), {"1000", "123456789"}, {"999", "1"}},
  });

  // Every integer range agrees with a comparison.
  std::mt19937 rng(5);
  for (int round = 0; round < 60; ++round) {
    int a = static_cast<int>(rng() % 2400u) - 1200;
    int b = static_cast<int>(rng() % 2400u) - 1200;
    if (a > b) std::swap(a, b);
    if (round % 3 == 0) b = a + static_cast<int>(rng() % 12u);
    const std::string range = "\"minimum\": " + std::to_string(a) + ", \"maximum\": " + std::to_string(b);
    const auto grammar = s.Schema(Limits(range, "integer"));
    ASSERT_TRUE(grammar != nullptr);
    for (int i = -1300; i <= 1300; i += (i > a - 15 && i < a + 15) || (i > b - 15 && i < b + 15) ? 1 : 7) {
      EXPECT_EQ(Accepts(grammar.Get(), std::to_string(i)), i >= a && i <= b);
    }
  }
}

TEST_CASE(StringsFollowPatternsAndFormats) {
  Session s;
  const auto pattern = [](const std::string& p) { return "{\"type\": \"string\", \"pattern\": \"" + p + "\"}"; };
  Check(s, {
      {pattern("^[A-Z]{2}-\\\\d{3,4}$"), {"\"AB-123\"", "\"AB-1234\""}, {"\"AB-12\"", "\"xAB-123\"", "\"AB-123x\""}},
      {pattern("b"), {"\"b\"", "\"abc\"", R"("\"b")"}, {"\"\"", "\"a\""}},
      {pattern("^a|b$"), {"\"ax\"", "\"xb\""}, {"\"xa\"", "\"bx\""}},
      {pattern("^(a|bc)*d?""?$"), {"\"\"", "\"abcad\""}, {"\"b\"", "\"dd\""}},
      {pattern("^(?:x|(?<n>y))+$"), {"\"xy\""}, {"\"\""}},
      {pattern("^[^a-c\\\\]]$"), {"\"d\"", "\"\xE2\x82\xAC\"", R"("\"")", R"("\\")", R"("\n")", R"("\u001f")"},
       {"\"a\"", "\"]\"", "\"\n\"", "\"\"\""}},
      {pattern("^.$"), {"\"x\"", R"("\t")", R"("\"")"}, {R"("\n")", "\"xx\""}},
      {pattern("^\\\\s\\\\S\\\\w\\\\W\\\\D$"), {R"("\tx_-a")"}, {"\"axx-a\"", R"("\tx-_a")", R"("\tx_-1")"}},
      {pattern("^\\\\u00e9\\\\x41\\\\u{1F600}\\\\ud83d\\\\ude00$"), {"\"\xC3\xA9" "A\xF0\x9F\x98\x80\xF0\x9F\x98\x80\""}, {"\"A\""}},
      {pattern("^[\\\\^-]{0}[-+^]$"), {"\"^\"", "\"-\"", "\"+\""}, {"\"a\"", "\"\""}},
      {pattern("^{a}x{b}$"), {"\"{a}x{b}\""}, {"\"a\""}},
      {pattern("^[\\\\^a]\\\\n{2}[\\\\b]$"), {R"("^\n\n\b")", R"("a\n\n\b")"}, {R"("b\n\n\b")", R"("^\n\b")", R"("^\n\nb")"}},
      {pattern("^\\\\S$"), {"\"a\""}, {"\"\xC2\x85\"", "\"\xC2\xA0\"", R"("\u001c")"}},
      {R"({"pattern": "^(ab|cd){2}$", "minLength": 4, "maxLength": 4})", {"\"abcd\""}, {"\"ab\""}},
      {R"({"pattern": "^[a-z]+$", "minLength": 1})", {"\"abc\""}, {"\"\""}},
      {R"({"format": "date"})", {"\"2024-02-29\"", "\"2000-02-29\"", "\"1999-12-31\""},
       {"\"2023-02-29\"", "\"1900-02-29\"", "\"2024-04-31\"", "\"2024-13-01\"", "\"0000-01-01\"", "\"24-1-1\""}},
      {R"({"format": "time"})", {"\"23:59:59Z\"", "\"00:00:00.123+05:30\""}, {"\"24:00:00Z\"", "\"12:00:00\""}},
      {R"({"format": "date-time"})", {"\"2024-01-31T10:00:00Z\""}, {"\"2024-01-31\"", "\"2024-01-31 10:00:00Z\""}},
      {R"({"format": "uuid"})", {"\"123e4567-E89b-12d3-a456-426614174000\""}, {"\"123e4567\""}},
      {R"({"format": "ipv4"})", {"\"0.10.199.255\""}, {"\"256.1.1.1\"", "\"01.1.1.1\"", "\"1.1.1\""}},
      {R"({"format": "email"})", {"\"a.b+c@mail.example.org\""}, {"\"a@b\"", "\"@b.org\"", "\"a b@c.org\""}},
  });
  ExpectContains(s.ErrorOf(pattern("^(?=a)")), "/pattern: this pattern is not supported: (?=");
  ExpectContains(s.ErrorOf(pattern("(a)\\\\1")), "\\1 is not supported");
  ExpectContains(s.ErrorOf(pattern("a^b")), "^ is only supported at the start or end");
  ExpectContains(s.ErrorOf(pattern("(a")), "a ) is missing");
  ExpectContains(s.ErrorOf(pattern("a)")), "a ) without a (");
  ExpectContains(s.ErrorOf(pattern("[z-a]")), "the end of a range is before its start");
  ExpectContains(s.ErrorOf(pattern("*a")), "nothing to repeat");
  ExpectContains(s.ErrorOf(pattern("a{2}{3}")), "nothing to repeat");
  for (const char* both : {R"({"pattern": "^a+$", "maxLength": 3})", R"({"pattern": "a", "maxLength": 3})",
                           R"({"pattern": "^a*$", "minLength": 2})", R"({"pattern": "^(a|bbb)$", "minLength": 2})",
                           R"({"pattern": "^(bbb|a)$", "maxLength": 2})", R"({"format": "date", "maxLength": 9})"}) {
    ExpectContains(s.ErrorOf(both), "minLength or maxLength is not supported together with");
  }
  ExpectContains(s.ErrorOf(R"({"format": "uri"})"), "/format: the format uri is not supported");
}

TEST_CASE(ArraysAndObjects) {
  Session s;
  Check(s, {
      {R"({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3})",
       {"[1]", "[1, 2,3]", "[ 1,\n  2 ]"}, {"[]", "[1,2,3,4]", "[\"a\"]", "[1 2]"}},
      {R"({"type": "array", "maxItems": 0})", {"[]"}, {"[1]"}},
      {R"({"items": {"type": "null"}, "maxItems": 1, "uniqueItems": true})", {"[]", "[null]"}, {"[null,null]"}},
      {R"({"prefixItems": [{"type": "integer"}, {"type": "string"}]})", {"[1,\"a\"]"}, {"[1]", "[1,\"a\",2]", "[\"a\",1]"}},
      {R"({"prefixItems": [{"const": 1}, {"const": 2}, {"const": 3}], "minItems": 1, "items": {"const": 4}})",
       {"[1]", "[1,2]", "[1,2,3]", "[1,2,3,4,4]"}, {"[]", "[1,3]", "[1,2,4]"}},
      {R"({"items": [{"const": 1}], "additionalItems": {"const": 2}, "maxItems": 2})", {"[1]", "[1,2]"}, {"[1,2,2]", "[2]"}},
      {R"({"prefixItems": [{"const": 1}], "minItems": 2})", {"[1,null]"}, {"[1]"}},
      {R"({"properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {}}, "required": ["b"]})",
       {R"({"b": "x"})", R"({"a": 1, "b": "x"})", R"({"b":"","c":[]})", "{\n  \"a\": 1,\n  \"b\": \"x\"\n}"},
       {"{}", R"({"a": 1})", R"({"b": 1})", R"({"b": "x", "a": 1})", R"({"b": "x", "d": 1})", R"({"b": "x",})", "1"}},
      {R"({"properties": {"a": {}, "b": {}}})", {"{}", R"({"a":1})", R"({"b":1})", R"({"a":1,"b":1})"}, {R"({,"b":1})"}},
      {R"({"prefixItems": [{"const": 1}, false]})", {"[1]"}, {"[]", "[1,1]"}},
      {R"({"type": "array", "unevaluatedItems": false})", {"[]"}, {"[1]"}},
      {R"({"type": "object", "unevaluatedProperties": false})", {"{}"}, {R"({"a":1})"}},
      {R"({"properties": {"a": {}, "b": {}}, "minProperties": 1})", {R"({"b":1})"}, {"{}"}},
      {R"({"type": "object"})", {"{}", R"({"x": {"y": null}})"}, {"[]"}},
      {R"({"type": "object", "additionalProperties": false})", {"{}"}, {R"({"a":1})"}},
      {R"({"additionalProperties": {"type": "integer"}, "minProperties": 1, "maxProperties": 2})",
       {R"({"a": 1, "b": 2})"}, {"{}", R"({"a": "x"})", R"({"a":1,"b":2,"c":3})"}},
      {R"({"properties": {"ab": {"const": 1}, "a": {"const": 2}, "/\"": {"const": 5}, "\u0001": {}},
           "additionalProperties": {"const": 0}})",
       {R"({"a": 2, "x": 0})", R"({"abc": 0, "": 0})", R"({"b": 0, "\n": 0, "\u0002": 0, "a\\": 0, "/": 0})", R"({"ab": 1})"},
       {R"({"ab": 0})", R"({"a": 0})", R"({"\u0061": 0})", R"({"a\u0062": 0})", R"({"/\"": 0})", R"({"\/\"": 0})"}},
      {R"({"required": ["x"], "additionalProperties": {"const": 3}})", {R"({"x": 3})", R"({"x":3,"y":3})"},
       {"{}", R"({"x": 4})", R"({"y":3})"}},
      {R"({"properties": {"a": false, "b": {"const": 1}}})", {"{}", R"({"b":1})"}, {R"({"a":1})"}},
      {R"({"properties": {"a": {"const": 1}}, "unevaluatedProperties": false})", {R"({"a":1})"}, {R"({"b":1})"}},
  });
}

TEST_CASE(SchemasCanBeCombined) {
  Session s;
  Check(s, {
      {R"({"anyOf": [{"type": "integer"}, {"type": "array", "items": {"const": 1}}]})", {"5", "[1]"}, {"\"a\"", "[2]"}},
      {R"({"type": "object", "properties": {"k": {"type": "string"}}, "anyOf": [{"required": ["k"]}, {"maxProperties": 0}]})",
       {"{}", R"({"k":"v"})"}, {R"({"k":1})"}},
      {R"({"allOf": [{"properties": {"a": {"type": "integer"}}, "required": ["a"]},
                     {"properties": {"b": {"const": 1}, "a": {"minimum": 5}}}]})",
       {R"({"a":5})", R"({"a":7,"b":1})"}, {R"({"a":4})", R"({"b":1})", R"({"a":5,"b":2})"}},
      {R"({"allOf": [{"minimum": 2}, {"minimum": 4, "type": "integer"}], "maximum": 5})", {"4", "5"}, {"3", "6", "4.5"}},
      // The first schema has something to say about b, too.
      {R"({"allOf": [{"properties": {"a": {}}, "additionalProperties": {"type": "integer"}}, {"properties": {"b": {"maximum": 3}}}]})",
       {R"({"b": 3})"}, {R"({"b": "x"})", R"({"b": 4})"}},
      {R"({"allOf": [{"properties": {"a": {}}, "additionalProperties": false}, {"properties": {"b": {}}}]})",
       {R"({"a": 3})"}, {R"({"b": 1})"}},
      {R"({"$ref": "#/$defs/list", "$defs": {"list": {"properties": {"v": {"type": "integer"},
           "next": {"anyOf": [{"$ref": "#/$defs/list"}, {"type": "null"}]}}, "required": ["v", "next"]}}})",
       {R"({"v": 1, "next": {"v": 2, "next": null}})"}, {R"({"v": 1, "next": {"v": 2}})", "null"}},
      {R"({"properties": {"child": {"$ref": "#"}}, "additionalProperties": false})", {R"({"child":{"child":{}}})"}, {R"({"child":1})"}},
      {R"({"$ref": "#/definitions/a~1b%20c/items/1", "definitions": {"a/b c": {"items": [{}, {"const": 9}]}}})", {"9"}, {"8"}},
      {R"({"$ref": "#/$defs/n", "maximum": 5, "$defs": {"n": {"type": "integer", "minimum": 4}}})", {"4", "5"}, {"3", "6"}},
      // oneOf, if it is clear that only one can be valid.
      {R"({"oneOf": [{"type": "integer"}, {"type": "string"}, {"type": "number", "exclusiveMaximum": 0, "enum": [-1.5]}]})",
       {"1", "\"\"", "-1.5"}, {"1.5"}},
      {R"({"oneOf": [{"properties": {"t": {"const": "a"}, "x": {"const": 1}}, "required": ["t", "x"]},
                     {"properties": {"t": {"enum": ["b", "c"]}}, "required": ["t"]}]})",
       {R"({"t":"a","x":1})", R"({"t":"c"})"}, {R"({"t":"a"})", R"({"t":"b","x":1})"}},
      {R"({"oneOf": [{"properties": {"a": {}}, "required": ["a"]}, {"properties": {"b": {}}, "required": ["b"]}]})",
       {R"({"a":1})", R"({"b":1})"}, {"{}", R"({"a":1,"b":1})"}},
      {R"({"oneOf": [{"type": "integer", "maximum": 3}, {"type": "number", "exclusiveMinimum": 3}]})", {"3", "3.5"}, {"2.5"}},
      {R"({"oneOf": [false, {"type": "null"}, {"type": "string", "maxLength": 1}, {"type": "string", "minLength": 2}]})",
       {"null", "\"a\"", "\"abc\""}, {"1"}},
  });
  for (const char* overlap : {R"({"oneOf": [{"type": "integer"}, {"type": "number"}]})",
                              R"({"oneOf": [{"type": "number", "maximum": 3}, {"type": "number", "minimum": 3}]})",
                              R"({"oneOf": [{"enum": [1, 2]}, {"enum": [3, 1.0]}]})",
                              R"({"oneOf": [{"properties": {"a": {}, "b": {}}, "required": ["a"]}, {"required": ["b"], "type": "object"}]})",
                              R"({"oneOf": [{"type": "string"}, {"minLength": 2}]})",
                              R"({"oneOf": [{"type": "string", "maxLength": 2}, {"type": "string", "minLength": 2}]})",
                              R"({"oneOf": [{"type": "object"}, {"type": "object", "required": ["b"]}]})",
                              R"({"oneOf": [{"$ref": "#/$defs/a"}, {"$ref": "#/$defs/b"}], "$defs": {
                                  "a": {"properties": {"n": {"$ref": "#/$defs/a"}}, "required": ["n"]},
                                  "b": {"properties": {"n": {"$ref": "#/$defs/b"}}, "required": ["n"]}}})",
                              R"({"oneOf": [{"type": "array", "items": {"type": "null"}}, {"type": "array", "items": {"type": "string"}}]})"}) {
    ExpectContains(s.ErrorOf(overlap), "/oneOf: a value could be valid for both alternatives 0 and 1");
    EXPECT_TRUE(s.Schema(overlap, true) != nullptr);
  }
}

TEST_CASE(WhatCannotBeEnforcedIsAnError) {
  Session s;
  const std::pair<const char*, const char*> cases[] = {
      {R"({"type": "object", "properties": {"a/b": {"type": "integer", "multipleOf": 5}}})", "/properties/a~1b/multipleOf: this keyword"},
      {R"({"type": "array", "uniqueItems": true})", "/uniqueItems: "},
      {R"({"type": "array", "contains": true, "maxItems": 1})", "/contains: "},
      {R"({"allOf": [{"type": "array", "maxItems": 1, "unevaluatedItems": false}]})", "/allOf/0/unevaluatedItems: "},
      {R"({"allOf": [{"unevaluatedProperties": false}, {"properties": {"a": {}}}]})", "/allOf/0/unevaluatedProperties: "},
      {R"({"unevaluatedProperties": false, "required": ["a"]})", "the property a is required but not allowed"},
      {R"({"allOf": [{"properties": {"a": {"unevaluatedProperties": false}}}, {"properties": {"a": {"properties": {"x": {}}}}}]})",
       "/a/unevaluatedProperties: "},
      {R"({"properties": {"a": {"$id": "https://example.com/a"}}})", "/properties/a/$id: "},
      {R"({"patternProperties": {"^a": {}}})", "/patternProperties: "},
      {R"({"propertyNames": {"maxLength": 3}})", "/propertyNames: "},
      {R"({"not": {}})", "/not: "},
      {R"({"if": {}, "then": {}})", "/if: "},
      {R"({"dependentRequired": {"a": ["b"]}})", "/dependentRequired: "},
      {R"({"type": "string", "minLenght": 3})", "/minLenght: "},
      {R"({"properties": {"a": {}}, "minProperties": 2})", "minProperties is only supported up to 1"},
      {R"({"properties": {"a": {}, "b": {}}, "maxProperties": 1})", "maxProperties is only supported without properties"},
      {R"({"enum": ["a"], "pattern": "a"})", "/pattern: this is not supported together with enum or const"},
      {R"({"enum": [[1]], "items": {"type": "string"}})", "enum or const"},
      {R"({"pattern": "a", "format": "date"})", "/pattern: a pattern together with"},
  };
  for (const auto& [schema, error] : cases) {
    const std::string text = s.ErrorOf(schema);
    ExpectContains(text, error);
    ExpectContains(text, "json_schema: ");
    if (text.find("not allowed") == std::string::npos) EXPECT_TRUE(s.Schema(schema, true) != nullptr);
  }
  // Without effect, or only a remark.
  Check(s, {
      {R"({"type": "integer", "uniqueItems": true, "patternProperties": {"a": {}}, "minLength": 3})", {"1"}, {"\"abc\""}},
      {R"({"title": "t", "description": "d", "default": 1, "examples": [], "$schema": "s", "$id": "i", "$comment": "c",
           "readOnly": true, "writeOnly": true, "deprecated": true, "x-y": 1, "type": "null"})", {"null"}, {"1"}},
      {R"({"properties": {"default": {"const": 1}, "not": {"const": 2}}})", {R"({"default":1,"not":2})"}, {R"({"not":1})"}},
  });
}

TEST_CASE(BadSchemasAreExplained) {
  Session s;
  const std::pair<const char*, const char*> cases[] = {
      {"{", "invalid JSON at byte 1"},
      {"[]", "schema: a schema must be an object, true or false"},
      {"false", "schema: no value is valid for this"},
      {R"({"type": "text"})", "/type: there is no such type"},
      {R"({"type": []})", "/type: this must be a list that is not empty"},
      {R"({"properties": {"a": 1}})", "/properties/a: a schema must be"},
      {R"({"minLength": -1})", "/minLength: this must be an integer of at least 0"},
      {R"({"minimum": "1"})", "/minimum: this must be a number"},
      {R"({"enum": []})", "no value is valid"},
      {R"({"type": "string", "enum": [1]})", "no value is valid"},
      {R"({"type": "integer", "minimum": 5, "maximum": 4})", "no value is valid"},
      {R"({"type": "integer", "exclusiveMinimum": 4, "exclusiveMaximum": 5})", "no value is valid"},
      {R"({"type": "number", "minimum": 1e16})", "no value is valid"},
      {R"({"type": "number", "minimum": 1e16, "maximum": 2e16})", "no value is valid"},
      {R"({"type": "number", "maximum": -1e16})", "no value is valid"},
      {R"({"type": "number", "exclusiveMinimum": 999999999999999})", "no value is valid"},
      {R"({"type": "number", "exclusiveMaximum": -999999999999999})", "no value is valid"},
      {R"({"type": "integer", "minimum": 1e16})", "no value is valid"},
      {R"({"properties": {"a": false}, "required": ["a"]})", "/properties/a: no value is valid"},
      {R"({"additionalProperties": false, "required": ["a"]})", "the property a is required but not allowed"},
      {R"({"$ref": "#/$defs/a"})", "/$ref: there is nothing at #/$defs/a"},
      {R"({"$ref": "https://example.com/a"})", "/$ref: only references such as #/$defs/name"},
      {R"({"$ref": "#"})", "this refers to itself"},
  };
  for (const auto& [schema, error] : cases) {
    const std::string text = s.ErrorOf(schema);
    ExpectContains(text, error);
  }

  Result hr = Result::Ok;
  std::string error;
  SamplerParams both{};
  both.grammar = "root ::= \"a\"";
  both.json_schema = "{}";
  EXPECT_TRUE(sdk::CreateGrammar(s.model.Get(), both, &hr, &error) == nullptr);
  ExpectContains(error, "only one of grammar and json_schema");
  for (auto field : {&SamplerParams::grammar, &SamplerParams::json_schema}) {
    SamplerParams no_data{};
    (no_data.*field).length = 3;
    EXPECT_TRUE(sdk::CreateGrammar(s.model.Get(), no_data, &hr, &error) == nullptr);
    EXPECT_EQ(hr, Result::ErrInvalidArg);
    ExpectContains(error, "has no data");
  }
  // An application that was built before these fields existed.
  both.struct_size = offsetof(SamplerParams, json_schema);
  EXPECT_TRUE(sdk::CreateGrammar(s.model.Get(), both, &hr, &error) != nullptr);
}

TEST_CASE(LargeSchemasAreHandledQuickly) {
  Session s;
  const auto start = std::chrono::steady_clock::now();
  const auto repeat = [](int n, const std::function<std::string(int)>& one) {
    std::string out;
    for (int i = 0; i < n; ++i) out += (i > 0 ? "," : "") + one(i);
    return out;
  };
  const auto quoted = [](const std::string& name) { return "\"" + name + "\""; };

  // Many optional properties.
  auto grammar = s.Schema("{\"properties\":{" + repeat(3000, [&](int i) {
                            return quoted("p" + std::to_string(i)) + ":{\"type\":\"integer\"}";
                          }) + "},\"additionalProperties\":true}");
  ASSERT_TRUE(grammar != nullptr);
  EXPECT_TRUE(Accepts(grammar.Get(), R"({"p7": 1, "p2999": 2, "p3000": null})"));
  EXPECT_FALSE(Accepts(grammar.Get(), R"({"p7": null})"));

  // Many values, and a long chain of references.
  grammar = s.Schema("{\"enum\":[" + repeat(5000, [](int i) { return std::to_string(i); }) + "]}");
  ASSERT_TRUE(grammar != nullptr);
  EXPECT_TRUE(Accepts(grammar.Get(), "4999"));
  for (const char* link : {"{\"$ref\":\"#/$defs/%d\"}", "{\"properties\":{\"a\":{\"$ref\":\"#/$defs/%d\"}}}",
                           "{\"items\":{\"anyOf\":[{\"$ref\":\"#/$defs/%d\"}]}}"}) {
    grammar = s.Schema("{\"$ref\":\"#/$defs/0\",\"$defs\":{" + repeat(3000, [&](int i) {
                         char text[80];
                         std::snprintf(text, sizeof(text), link, i + 1);
                         return quoted(std::to_string(i)) + ":" + text;
                       }) + ",\"3000\":{\"type\":\"null\"}}}");
    EXPECT_TRUE(grammar != nullptr);
  }

  // Long strings and arrays do not need much space.
  grammar = s.Schema("{\"prefixItems\":[" + repeat(20, [](int i) {
                       return "{\"type\":\"string\",\"minLength\":" + std::to_string(130 + i) +
                              ",\"maxLength\":" + std::to_string(20000 + i) + "}";
                     }) + "]}");
  ASSERT_TRUE(grammar != nullptr);
  for (const auto& [min, max] : {std::pair<int, int>{0, 250}, {90, 330}, {250, 250}, {250, 270}, {130, 512}}) {
    grammar = s.Schema("{\"minLength\":" + std::to_string(min) + ",\"maxLength\":" + std::to_string(max) + "}");
    ASSERT_TRUE(grammar != nullptr);
    for (int n : {0, 1, min - 1, min, min + 1, min + 99, min + 100, min + 101, max - 1, max, max + 1, max + 100}) {
      if (n >= 0) EXPECT_EQ(Accepts(grammar.Get(), quoted(std::string(static_cast<size_t>(n), 'x'))), n >= min && n <= max);
    }
  }

  // Too many combinations are an error.
  const std::string choice = R"({"anyOf":[{"minimum":1},{"maximum":2},{"type":"string"}]})";
  ExpectContains(s.ErrorOf("{\"allOf\":[" + repeat(40, [&](int) { return choice; }) + "]}"), "too many combinations");
  ExpectContains(s.ErrorOf(R"({"oneOf":[{"$ref":"#"},{"$ref":"#"}]})"), "too many");
  ExpectContains(s.ErrorOf("{\"pattern\":\"" + std::string(50000, '(') + "\"}"), "nested too deeply");
  ExpectContains(s.ErrorOf(R"({"pattern":"^a{100001}$"})"), "too large");
  ExpectContains(s.ErrorOf("{\"pattern\":\"" + repeat(20, [](int i) { return "a{" + std::to_string(50000 + i) + "}"; }) + "\"}"),
                 "too large");
  ExpectContains(s.ErrorOf(R"({"type":"string","minLength":4000000000})"), "too large");
  EXPECT_TRUE(std::chrono::steady_clock::now() - start < std::chrono::seconds(60));
}

TEST_CASE(GenerateExWritesValidJson) {
  Session s;
  const auto grammar = s.Schema(R"({"properties": {"name": {"type": "string", "maxLength": 4},
      "size": {"enum": ["S", "M"]}, "n": {"type": "integer", "minimum": 1, "maximum": 20}},
      "required": ["name", "size", "n"], "additionalProperties": false})");
  ASSERT_TRUE(grammar != nullptr);
  ContextExParams context{};
  context.max_seq_len = 256;
  const auto ctx = sdk::CreateContextEx(s.model.Get(), context);
  ASSERT_TRUE(ctx != nullptr);
  int ended = 0;
  for (uint64_t seed = 0; seed < 20; ++seed) {
    GenerationExParams p{};
    p.max_new_tokens = 200;
    p.temperature = 1.0f;
    p.top_k = 0;
    p.top_p = 1.0f;
    p.seed = seed;
    p.grammar = grammar.Get();
    std::string text;
    EXPECT_EQ(sdk::GenerateExWithCallback(ctx.Get(), {1, 5, 6}, p, [](int32_t, xpcom::StringView) {}, text), Result::Ok);
    // This model writes random text, also a lot of space, so it may not get to the end.
    if (text.empty() || text.back() != '}') continue;
    ++ended;
    EXPECT_TRUE(Accepts(grammar.Get(), text));
    ExpectContains(text, "\"size\":");
  }
  EXPECT_TRUE(ended > 0);
}

TEST_CASE(ShutdownIsClean) { EXPECT_EQ(ShutdownRuntime(), Result::Ok); }

int main() { return litenpu_test::RunAll("test_json_schema"); }
