// Tests of SamplerParams::tool_calls.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/json.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using xpcom::Result;

namespace {

constexpr int32_t kEnd = 2;
constexpr int32_t kFirstByte = 3;
constexpr int32_t kFirstControl = kFirstByte + 256;

const char kCitySchema[] =
    R"({"type": "object", "properties": {"city": {"type": "string", "maxLength": 8}, "days": {"type": "integer", "minimum": 1, "maximum": 7}},
        "required": ["city"], "additionalProperties": false})";
const std::string kTools = std::string(R"([{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": )") + kCitySchema +
                           R"(}}, {"type": "function", "function": {"name": "noop", "description": "Nothing"}}])";

struct Session {
  xpcom::ComPtr<IRuntime> rt = sdk::AcquireRuntime();
  xpcom::ComPtr<INpuDevice> dev;
  xpcom::ComPtr<IModel> model;
  std::vector<std::string> control;
  std::vector<int32_t> prompt;
  ChatReplyParams params{};

  // The vocabulary is <unk>, <s>, </s>, one token per byte, and the control tokens.
  Session(ChatReplyFormat format, ChatReasoningFormat reasoning, std::vector<std::string> markers, const std::string& before = "")
      : control(std::move(markers)) {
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
    for (const std::string& c : control) {
      cfg.custom_vocab.push_back(c);
      cfg.custom_token_types.push_back(3);
    }
    cfg.custom_scores.assign(cfg.custom_vocab.size(), -1.0f);
    cfg.add_space_prefix = false;
    dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    EXPECT_TRUE(model != nullptr);
    prompt = Tokens(before);
    params.tool_format = format;
    params.reasoning_format = reasoning;
    params.tools_json = kTools;
    params.prompt_tokens = Int32Slice(prompt.data(), prompt.size());
  }

  std::vector<int32_t> Tokens(const std::string& text) const {
    std::vector<int32_t> out;
    for (size_t i = 0; i < text.size();) {
      const auto it = std::find_if(control.begin(), control.end(), [&](const std::string& c) { return text.compare(i, c.size(), c) == 0; });
      if (it != control.end()) {
        out.push_back(kFirstControl + static_cast<int32_t>(it - control.begin()));
        i += it->size();
      } else {
        out.push_back(kFirstByte + static_cast<uint8_t>(text[i++]));
      }
    }
    return out;
  }

  xpcom::ComPtr<ISampler> Make(ToolChoice choice, bool single = false) {
    SamplerParams p{};
    p.tool_calls = &params;
    p.tool_choice = choice;
    p.single_tool_call = single ? 1u : 0u;
    std::string error;
    auto grammar = sdk::CreateGrammar(model.Get(), p, nullptr, &error);
    if (!grammar) std::fprintf(stderr, "%s\n", error.c_str());
    EXPECT_TRUE(grammar != nullptr);
    return grammar;
  }

  std::string ErrorOf(ToolChoice choice = ToolChoice::Auto) {
    Result hr = Result::Ok;
    std::string error;
    EXPECT_TRUE(sdk::CreateToolGrammar(model.Get(), params, choice, &hr, &error) == nullptr);
    EXPECT_EQ(hr, Result::ErrInvalidArg);
    return error;
  }

  // The message that the parser makes of a reply.
  llm::Json Parse(const std::vector<int32_t>& tokens) {
    auto parser = sdk::CreateReplyParser(model.Get(), params);
    xpcom::ComPtr<xpcom::IBuffer> message;
    EXPECT_EQ(parser->AddTokens(Int32Slice(tokens.data(), tokens.size()), nullptr), Result::Ok);
    EXPECT_EQ(parser->Finish(nullptr, message.Put()), Result::Ok);
    llm::Json out;
    std::string error;
    EXPECT_TRUE(llm::ParseJson(message->ToString(), out, error));
    return out;
  }
};

bool CanEnd(ISampler* grammar) {
  TokenCandidate end{kEnd, 1.0f, 0.0f};
  TokenCandidates list{};
  list.data = &end;
  list.size = 1;
  EXPECT_EQ(grammar->Apply(&list), Result::Ok);
  return end.logit == 1.0f;
}

bool Fits(Session& s, ISampler* grammar, const std::string& text) {
  EXPECT_EQ(grammar->Reset(), Result::Ok);
  for (const int32_t id : s.Tokens(text)) {
    if (xpcom::Failed(grammar->Accept(id))) return false;
  }
  return CanEnd(grammar);
}

size_t CountCalls(const llm::Json& message) {
  const llm::Json* calls = message.Find("tool_calls");
  return calls != nullptr ? calls->array.size() : 0u;
}

void Check(Session& s, ISampler* grammar, const std::vector<std::string>& yes, const std::vector<std::string>& no) {
  if (grammar == nullptr) return;
  for (const auto* list : {&yes, &no}) {
    for (const std::string& text : *list) {
      const bool fits = Fits(s, grammar, text);
      if (fits != (list == &yes)) std::fprintf(stderr, "%s: %s\n", fits ? "fits" : "does not fit", text.c_str());
      EXPECT_EQ(fits, list == &yes);
    }
  }
}

// Writes random replies. The parser has to find valid calls in all of them.
void CheckRandomReplies(Session& s, uint32_t seed) {
  std::string error;
  const auto city = sdk::CreateJsonGrammar(s.model.Get(), kCitySchema, nullptr, &error);
  std::mt19937 rng(seed);
  size_t finished = 0;
  size_t calls_found = 0;
  const std::vector<int32_t> likely = s.Tokens("\"}],: abc1");
  const size_t vocab = static_cast<size_t>(kFirstControl) + s.control.size();
  for (const ToolChoice choice : {ToolChoice::Required, ToolChoice::Auto}) {
    const auto grammar = s.Make(choice);
    if (!grammar) return;
    for (int round = 0; round < 60; ++round) {
      EXPECT_EQ(grammar->Reset(), Result::Ok);
      std::vector<int32_t> tokens;
      bool ended = false;
      while (!ended && tokens.size() < 600u) {
        std::vector<TokenCandidate> all;
        for (size_t i = 0; i < vocab; ++i) all.push_back({static_cast<int32_t>(i), 0.0f, 0.0f});
        TokenCandidates list{};
        list.data = all.data();
        list.size = all.size();
        EXPECT_EQ(grammar->Apply(&list), Result::Ok);
        std::vector<int32_t> allowed;
        for (size_t i = 0; i < list.size; ++i) {
          const int32_t id = list.data[i].id;
          // These end the text too.
          const std::string name = id >= kFirstControl ? s.control[static_cast<size_t>(id - kFirstControl)] : std::string();
          if (list.data[i].logit == 0.0f && name != "<|call|>" && name != "<|return|>") allowed.push_back(id);
        }
        EXPECT_FALSE(allowed.empty());
        if (allowed.empty()) return;
        std::vector<int32_t> good;
        for (const int32_t id : allowed) {
          if (id == kEnd || id >= kFirstControl || std::find(likely.begin(), likely.end(), id) != likely.end()) good.push_back(id);
        }
        const std::vector<int32_t>& from = !good.empty() && rng() % 8u != 0u ? good : allowed;
        const int32_t id = from[rng() % from.size()];
        ended = id == kEnd;
        if (ended) break;
        EXPECT_EQ(grammar->Accept(id), Result::Ok);
        tokens.push_back(id);
      }
      if (!ended) continue;
      ++finished;
      const llm::Json message = s.Parse(tokens);
      const size_t count = CountCalls(message);
      calls_found += count;
      if (choice == ToolChoice::Required) {
        EXPECT_TRUE(count > 0u);
        EXPECT_TRUE(message.Find("content")->string.empty() || s.params.tool_format == ChatReplyFormat::Harmony);
      }
      for (size_t i = 0; i < count; ++i) {
        const llm::Json* function = message.Find("tool_calls")->array[i].Find("function");
        const std::string& name = function->Find("name")->string;
        const std::string& arguments = function->Find("arguments")->string;
        llm::Json value;
        EXPECT_TRUE(llm::ParseJson(arguments, value, error));
        EXPECT_TRUE(name == "noop" || name == "get_weather");
        if (name == "noop") {
          EXPECT_TRUE(value.IsObject() && value.object.empty());
        } else {
          const bool valid = Fits(s, city.Get(), arguments);
          if (!valid) std::fprintf(stderr, "not valid: %s\n", arguments.c_str());
          EXPECT_TRUE(valid);
        }
      }
    }
  }
  if (finished < 60u || calls_found < 40u) std::fprintf(stderr, "only %zu finished, with %zu calls\n", finished, calls_found);
  EXPECT_TRUE(finished >= 60u && calls_found >= 40u);
}

const std::string kParis = R"({"city": "Paris"})";
const std::string kAtlantis = R"({"city": "Atlantis!"})";  // too long

void ExpectContains(const std::string& text, const std::string& part) {
  const bool contains = text.find(part) != std::string::npos;
  if (!contains) std::fprintf(stderr, "\"%s\" is not in: %.300s\n", part.c_str(), text.c_str());
  EXPECT_TRUE(contains);
}

}  // namespace

TEST_CASE(HermesCalls) {
  Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::None, {});
  const auto call = [](const std::string& name, const std::string& arguments) {
    return "<tool_call>\n{\"name\": \"" + name + "\", \"arguments\": " + arguments + "}\n</tool_call>";
  };
  const std::string good = call("get_weather", kParis);
  const auto automatic = s.Make(ToolChoice::Auto);
  Check(s, automatic.Get(),
        {"", "Hello <tool", "a <tool_<tool_ b", good, "Let me see.\n\n" + good, good + "\n" + call("noop", "{}") + "\n",
         call("get_weather", R"({"city": "Rome", "days": 7})"), "<tool_call>{\"name\":\"noop\",\"arguments\":{}}</tool_call>"},
        {"<tool_call>", "<<tool_call>\nfoo", call("get_weather", kAtlantis), call("get_weather", "{}"), call("delete", "{}"),
         call("noop", kParis), call("get_weather", R"({"city": "Rome", "days": 8})"), good + " and more", good + good.substr(0, 40)});
  const auto required = s.Make(ToolChoice::Required);
  Check(s, required.Get(), {good, "\n" + good, good + good}, {"", "\n", "Hello", "Hello " + good});
  const auto single = s.Make(ToolChoice::Required, true);
  Check(s, single.Get(), {good, good + "\n"}, {good + good});
  const auto one = s.Make(ToolChoice::Auto, true);
  Check(s, one.Get(), {"", "Hi " + good}, {good + good});
  EXPECT_EQ(s.Parse(s.Tokens("a " + good + call("noop", "{}"))).Find("tool_calls")->array.size(), 2u);
  CheckRandomReplies(s, 1);
}

TEST_CASE(CallsAfterReasoning) {
  const std::string call = "<tool_call>\n{\"name\": \"noop\", \"arguments\": {}}\n</tool_call>";
  {
    Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::Think, {}, "<think>\n");
    // Reasoning may say anything about calls.
    const std::string thought = "I could use <tool_call> or </tool_call>\n</think>";
    const auto automatic = s.Make(ToolChoice::Auto);
    Check(s, automatic.Get(), {"cut off", thought, thought + "\n\nHi", thought + "\n\n" + call},
          {thought + "\n<tool_call>\nno"});
    const auto required = s.Make(ToolChoice::Required);
    Check(s, required.Get(), {thought + "\n\n" + call, "</think>" + call}, {"cut off", thought, thought + "Hi", thought + " Hi " + call, call});
    EXPECT_EQ(CountCalls(s.Parse(s.Tokens(thought + "\n\n" + call))), 1u);
  }
  {
    Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::Think, {}, "assistant\n");
    const auto required = s.Make(ToolChoice::Required);
    Check(s, required.Get(), {call, "<think>\nHm\n</think>\n\n" + call}, {"<think>" + call, "Hm</think>" + call});
    const auto automatic = s.Make(ToolChoice::Auto);
    Check(s, automatic.Get(), {"<think> <tool_call> </think> Hi", "Hi"}, {"Hi <tool_call> "});
  }
  Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::Think, {"<think>", "</think>", "<tool_call>", "</tool_call>"}, "<think>");
  CheckRandomReplies(s, 2);
}

TEST_CASE(LlamaCalls) {
  Session s(ChatReplyFormat::Llama, ChatReasoningFormat::None, {"<|python_tag|>"});
  const std::string good = "{\"name\": \"get_weather\", \"parameters\": " + kParis + "}";
  const std::string typed = "{\"type\": \"function\", \"name\": \"noop\", \"parameters\": {}}";
  const auto automatic = s.Make(ToolChoice::Auto);
  Check(s, automatic.Get(),
        {"Hi", good, typed, "<|python_tag|>" + good, good + "; " + typed, "See {\"name\": \"Bob\"}", "{\"names\": 1}", "{{{ {\n\"name\"\n: \"get"},
        {"{\"name\": \"get_weather\"}", "{\n \"name\"  : \"get_weather\", \"parameters\": {}}", "{{\"name\":\"noop\", 1",
         "{\"type\": \"function\", \"name\": \"noop\"}", "{\"name\": \"get_weather\", \"parameters\": " + kAtlantis + "}",
         "<|python_tag|>print(1)"});
  const auto required = s.Make(ToolChoice::Required);
  Check(s, required.Get(), {good, typed, "<|python_tag|>" + good}, {"Hi", "", "{\"name\": \"Bob\"}"});
  CheckRandomReplies(s, 3);
}

TEST_CASE(MistralCalls) {
  const std::string list = "[TOOL_CALLS][{\"name\": \"noop\", \"arguments\": {}}, {\"name\": \"get_weather\", \"arguments\": " + kParis +
                           ", \"id\": \"abcDEF123\"}]";
  {
    Session s(ChatReplyFormat::Mistral, ChatReasoningFormat::Mistral,
              {"[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]"});
    const std::string one = "[TOOL_CALLS]get_weather[ARGS]" + kParis;
    const auto automatic = s.Make(ToolChoice::Auto);
    Check(s, automatic.Get(), {"Hi", list, one, "Hi" + one + "[TOOL_CALLS]noop[CALL_ID]abcDEF123[ARGS]{}", "[THINK]Hm[/THINK]" + one},
          {"[TOOL_CALLS]", "[TOOL_CALLS]get_weather" + kParis, "[TOOL_CALLS]get_weather[ARGS]{}", "[TOOL_CALLS]nothing[ARGS]{}",
           "[THINK]Hm" + one, "[TOOL_CALLS][]"});
    const auto single = s.Make(ToolChoice::Required, true);
    Check(s, single.Get(), {one}, {list, one + one, "Hi"});
    CheckRandomReplies(s, 4);
    // This name is only possible in the list.
    s.params.tools_json = R"([{"name": "a b"}])";
    const auto quoted = s.Make(ToolChoice::Auto);
    Check(s, quoted.Get(), {"[TOOL_CALLS][{\"name\": \"a b\", \"arguments\": {}}]"}, {"[TOOL_CALLS]a b[ARGS]{}"});
  }
  Session s(ChatReplyFormat::Mistral, ChatReasoningFormat::None, {"[TOOL_CALLS]"});
  const auto old = s.Make(ToolChoice::Auto);
  Check(s, old.Get(), {list, "[ARGS]"}, {"[TOOL_CALLS]noop[ARGS]{}"});
  CheckRandomReplies(s, 5);
}

TEST_CASE(DeepSeekCalls) {
  const std::vector<std::string> markers = {"<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "<｜tool▁sep｜>", "<｜tool▁call▁end｜>",
                                            "<｜tool▁calls▁end｜>"};
  const auto call = [&](const std::string& inside) { return markers[1] + inside + markers[3]; };
  const std::string new_form = markers[0] + call("get_weather" + markers[2] + kParis) + call("noop" + markers[2] + "{}") + markers[4];
  const std::string old_form = markers[0] + call("function" + markers[2] + "get_weather\n```json\n" + kParis + "\n```") + markers[4];
  for (const bool control : {true, false}) {
    Session s(ChatReplyFormat::DeepSeek, ChatReasoningFormat::Think, control ? markers : std::vector<std::string>{}, "<think>\n");
    const auto automatic = s.Make(ToolChoice::Auto);
    Check(s, automatic.Get(), {"Hm</think>" + new_form, "Hm</think>Hi " + old_form, "</think><｜tool▁calls"},
          {"</think>" + call("noop" + markers[2] + kParis), "</think>" + markers[0] + "x",
           "</think>" + markers[0] + call("function" + markers[2] + "noop {}") + markers[4]});
    EXPECT_EQ(CountCalls(s.Parse(s.Tokens("Hm</think>" + new_form))), 2u);
    EXPECT_EQ(CountCalls(s.Parse(s.Tokens("Hm</think>" + old_form))), 1u);
  }
  std::vector<std::string> all = markers;
  all.push_back("<think>");
  all.push_back("</think>");
  Session s(ChatReplyFormat::DeepSeek, ChatReasoningFormat::Think, all, "<think>");
  CheckRandomReplies(s, 6);
}

TEST_CASE(HarmonyCalls) {
  const std::vector<std::string> markers = {"<|start|>", "<|channel|>", "<|message|>", "<|constrain|>", "<|end|>", "<|call|>", "<|return|>"};
  Session s(ChatReplyFormat::Harmony, ChatReasoningFormat::Harmony, markers, "<|start|>assistant");
  const std::string thought = "<|channel|>analysis<|message|>Use to=functions.noop?<|end|><|start|>assistant";
  const std::string good = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>" + kParis;
  const std::string other = " to=functions.noop<|channel|>commentary<|message|>{}";
  const std::string answer = "<|channel|>final<|message|>Hi";
  const auto automatic = s.Make(ToolChoice::Auto);
  Check(s, automatic.Get(), {answer, good, other, thought + good, thought + answer, " to=functions.noop<|channel|>commentary json<|message|>{}", "<|channel|>commentary<|message|>I look.<|end|><|start|>assistant" + good},
        {"Hi", "", "<|channel|>commentary to=python<|message|>1", "<|channel|>commentary to=functions.get_weather<|message|>{}",
         "<|channel|>other<|message|>Hi", good + "<|end|>"});
  const auto required = s.Make(ToolChoice::Required);
  Check(s, required.Get(), {good, thought + good, thought + other}, {answer, thought, thought + answer});
  EXPECT_EQ(CountCalls(s.Parse(s.Tokens(thought + good))), 1u);
  CheckRandomReplies(s, 7);

  Session inside(ChatReplyFormat::Harmony, ChatReasoningFormat::Harmony, markers, "<|start|>assistant<|channel|>analysis<|message|>");
  const auto middle = inside.Make(ToolChoice::Required);
  Check(inside, middle.Get(), {"Hm<|end|><|start|>assistant" + good}, {good, "Hm"});
}

// Only the control token starts a call. The same text, which has other tokens, is content.
TEST_CASE(MarkersAsText) {
  const auto fits_as_text = [](Session& s, const std::string& text) {
    const auto grammar = s.Make(ToolChoice::Auto);
    bool fits = grammar != nullptr;
    for (const char c : text) fits = fits && xpcom::Succeeded(grammar->Accept(kFirstByte + static_cast<uint8_t>(c)));
    return fits && CanEnd(grammar.Get());
  };
  const std::vector<std::string> markers = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|python_tag|>"};
  for (const bool control : {true, false}) {
    Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::None, control ? markers : std::vector<std::string>{});
    EXPECT_EQ(fits_as_text(s, "Say <tool_call> to call"), control);
    s.params.tool_format = ChatReplyFormat::Llama;
    EXPECT_EQ(fits_as_text(s, "Say <|python_tag|> to call"), control);
  }
  Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::Think, markers, "<think>");
  const auto grammar = s.Make(ToolChoice::Auto);
  // The end of the reasoning as text, and then the token for a call: that is still inside the reasoning.
  for (const char c : std::string("</think>")) EXPECT_EQ(grammar->Accept(kFirstByte + static_cast<uint8_t>(c)), Result::Ok);
  EXPECT_EQ(grammar->Accept(kFirstControl + 2), Result::ErrInvalidArg);
  EXPECT_EQ(grammar->Accept(kFirstControl + 1), Result::Ok);
  EXPECT_EQ(grammar->Accept(kFirstControl + 2), Result::Ok);
}

TEST_CASE(Errors) {
  Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::None, {});
  const auto with_tools = [&](const char* tools) {
    s.params.tools_json = tools;
    return s.ErrorOf();
  };
  ExpectContains(with_tools(""), "tool_calls: there are no tools");
  ExpectContains(with_tools("[]"), "there are no tools");
  ExpectContains(with_tools("{}"), "tools_json is not a list in JSON");
  ExpectContains(with_tools("[1"), "tools_json is not a list in JSON: ");
  ExpectContains(with_tools(R"([{"name": "a"}, {"name": "a"}])"), "two tools with the name a");
  ExpectContains(with_tools(R"([{"name": ""}])"), "has no name");
  ExpectContains(with_tools(R"([{"name": "a", "parameters": {"properties": {"n": {"multipleOf": 5}}}}])"),
                 "parameters of a: /properties/n/multipleOf: this keyword is not supported");
  ExpectContains(with_tools(R"([{"name": "a", "parameters": {"type": "string"}}])"), "parameters of a: schema: no value is valid");
  ExpectContains(with_tools(R"([{"name": "a", "parameters": {"$ref": "#/x"}}])"), "there is nothing at");
  s.params.tools_json = R"([{"name": "a", "parameters": {"properties": {"n": {"multipleOf": 5}}}}])";
  EXPECT_TRUE(sdk::CreateToolGrammar(s.model.Get(), s.params, ToolChoice::Auto, nullptr, nullptr, true) != nullptr);

  s.params.tools_json = kTools;
  s.params.tool_format = ChatReplyFormat::Gemma4;
  ExpectContains(s.ErrorOf(), "is not supported yet");
  s.params.tool_format = ChatReplyFormat::Auto;  // the model has no template
  ExpectContains(s.ErrorOf(), "is not known");
  s.params.tool_format = static_cast<ChatReplyFormat>(99);
  ExpectContains(s.ErrorOf(), "does not exist");
  s.params.tool_format = ChatReplyFormat::DeepSeek;
  s.params.tools_json = R"([{"name": "a b"}])";
  ExpectContains(s.ErrorOf(), "cannot call a tool with the name a b");
  s.params.tool_format = ChatReplyFormat::Hermes;
  ExpectContains(s.ErrorOf(static_cast<ToolChoice>(2)), "tool_choice is not known");
  const int32_t wrong = 100000;
  s.params.prompt_tokens = Int32Slice(&wrong, 1);
  ExpectContains(s.ErrorOf(), "prompt_tokens");
  s.params.prompt_tokens = {};

  std::string error;
  SamplerParams both{};
  both.tool_calls = &s.params;
  both.json_schema = "{}";
  EXPECT_TRUE(sdk::CreateGrammar(s.model.Get(), both, nullptr, &error) == nullptr);
  ExpectContains(error, "cannot be used together with grammar or json_schema");
  both.json_schema = {};
  both.grammar_trigger_tokens = Int32Slice(&kEnd, 1);
  EXPECT_TRUE(sdk::CreateGrammar(s.model.Get(), both, nullptr, &error) == nullptr);
  ExpectContains(error, "together with triggers");
}

TEST_CASE(NamesAndSchemas) {
  // A name with quotes, references within each schema, and a schema that does not say that it is an object.
  Session s(ChatReplyFormat::Hermes, ChatReasoningFormat::None, {});
  s.params.tools_json = R"([{"name": "a \"b\"", "parameters": {"properties": {"x": {"$ref": "#/$defs/n"}}, "required": ["x"], "$defs": {"n": {"type": "integer"}}}},
                            {"name": "c", "parameters": {"properties": {"x": {"$ref": "#/$defs/n"}}, "required": ["x"], "$defs": {"n": {"type": "null"}}}},
                            {"name": "d", "parameters": {}}])";
  const auto call = [](const std::string& name, const std::string& arguments) {
    return "<tool_call>{\"name\": " + name + ", \"arguments\": " + arguments + "}</tool_call>";
  };
  const auto grammar = s.Make(ToolChoice::Required);
  const std::string quoted = R"("a \"b\"")";
  Check(s, grammar.Get(), {call(quoted, "{\"x\": 1}"), call("\"c\"", "{\"x\": null}"), call("\"d\"", "{\"any\": [1]}")},
        {call(quoted, "{\"x\": null}"), call("\"c\"", "{\"x\": 1}"), call("\"d\"", "1"), call(quoted, "[]")});

  // Many tools.
  std::string many = "[";
  for (int i = 0; i < 100; ++i) {
    many += (i > 0 ? "," : "") + std::string("{\"name\": \"tool_number_") + std::to_string(i) + "\", \"parameters\": " + kCitySchema + "}";
  }
  many += "]";
  s.params.tools_json = many;
  s.params.tool_format = ChatReplyFormat::Llama;
  const auto big = s.Make(ToolChoice::Auto);
  Check(s, big.Get(), {"{\"name\": \"tool_number_99\", \"parameters\": " + kParis + "}", "{\"name\": \"tool_number_\"}"},
        {"{\"name\": \"tool_number_99\"}"});
}

TEST_CASE(ShutdownIsClean) { EXPECT_EQ(ShutdownRuntime(), Result::Ok); }

int main() { return litenpu_test::RunAll("test_tool_grammar"); }
