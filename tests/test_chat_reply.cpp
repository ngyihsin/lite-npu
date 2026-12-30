#include "llm/chat_reply.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include "test_harness.hpp"

using namespace litenpu::llm;

namespace {

const std::vector<ReplyTool> kTools = [] {
  Json schema;
  std::string error;
  ParseJson(R"({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "array"},
      "opt": {"type": ["object", "null"]}, "flag": {"type": "boolean"}, "either": {"anyOf": [{"type": "string"}, {"type": "number"}]},
      "mode": {"enum": ["1", "2"]}, "fixed": {"const": "7"}}})",
            schema, error);
  return std::vector<ReplyTool>{{"get_weather", schema}, {"noop"}};
}();

struct Setup {
  ReplyFormat format = ReplyFormat::None;
  ReasoningFormat reasoning = ReasoningFormat::None;
  std::string prompt;                 // its end
  std::vector<std::string> control;  // markers that are control tokens
};

// A piece of a reply: ordinary text, or a control token.
struct Piece {
  std::string text;
  bool control;
};

std::vector<Piece> Split(const std::string& reply, const std::vector<std::string>& control) {
  std::vector<Piece> out;
  for (size_t i = 0; i < reply.size();) {
    const auto it = std::find_if(control.begin(), control.end(),
                                 [&](const std::string& c) { return reply.compare(i, c.size(), c) == 0; });
    if (it != control.end()) {
      out.push_back({*it, true});
      i += it->size();
      continue;
    }
    if (out.empty() || out.back().control) out.push_back({"", false});
    out.back().text += reply[i++];
  }
  return out;
}

// Puts deltas together as a client would.
struct Client {
  std::string reasoning;
  std::string content;
  std::vector<ReplyCall> calls;

  void Add(const ReplyDelta& d) {
    reasoning += d.reasoning;
    content += d.content;
    for (const auto& [index, call] : d.calls) {
      if (index == calls.size()) {
        EXPECT_FALSE(call.id.empty());
        EXPECT_FALSE(call.name.empty());
        calls.push_back(call);
        continue;
      }
      EXPECT_TRUE(index < calls.size() && call.id.empty() && call.name.empty());
      if (index < calls.size()) calls[index].arguments += call.arguments;
    }
  }
  std::string Show(bool ids = false) const {
    std::string out = "R(" + reasoning + ") C(" + content + ")";
    for (const ReplyCall& c : calls) out += " " + (ids ? c.id + ":" : std::string()) + c.name + c.arguments;
    return out;
  }
};

Client Run(const Setup& s, const std::string& reply, size_t step, size_t size = std::string::npos) {
  ChatReply r(s.format, s.reasoning, kTools,
              [&](const std::string& m) { return std::find(s.control.begin(), s.control.end(), m) != s.control.end(); }, 7);
  r.SetPrompt(s.prompt);
  Client client;
  size_t used = 0;
  for (const Piece& p : Split(reply, s.control)) {
    if (p.control) {
      if (used >= size) break;
      r.AddControlToken(p.text);
      client.Add(r.TakeDelta());
      used += p.text.size();
      continue;
    }
    for (size_t i = 0; i < p.text.size() && used < size; i += step, used += step) {
      r.AddText(p.text.substr(i, std::min(step, size - used)));
      client.Add(r.TakeDelta());
    }
  }
  r.Finish();
  client.Add(r.TakeDelta());
  // The deltas add up to the message.
  const Json message = r.Message();
  const auto text = [](const Json* j) { return j != nullptr ? j->string : std::string(); };
  EXPECT_EQ(text(message.Find("content")), client.content);
  EXPECT_EQ(text(message.Find("reasoning_content")), client.reasoning);
  const Json* calls = message.Find("tool_calls");
  EXPECT_EQ(calls != nullptr ? calls->array.size() : 0u, client.calls.size());
  for (size_t i = 0; calls != nullptr && i < std::min(calls->array.size(), client.calls.size()); ++i) {
    const Json* function = calls->array[i].Find("function");
    EXPECT_EQ(text(calls->array[i].Find("id")), client.calls[i].id);
    EXPECT_EQ(text(function->Find("name")), client.calls[i].name);
    EXPECT_EQ(text(function->Find("arguments")), client.calls[i].arguments);
  }
  return client;
}

// Parses a reply whole and in pieces, which must not matter, and cut off at every place, which must not take back
// anything that was already sent.
std::string Parse(const Setup& s, const std::string& reply, bool ids = false) {
  const std::string whole = Run(s, reply, reply.size() + 1u).Show(ids);
  for (size_t step : {1u, 2u, 5u}) {
    const std::string pieces = Run(s, reply, step).Show(ids);
    EXPECT_EQ(pieces, whole);
  }
  for (size_t size = 0; size < reply.size(); ++size) (void)Run(s, reply, 1, size);
  return whole;
}

const Setup kHermes{ReplyFormat::Hermes, ReasoningFormat::Think, "<|im_start|>assistant\n", {}};
const Setup kLlama{ReplyFormat::Llama, ReasoningFormat::None, "", {"<|python_tag|>"}};
const Setup kMistral{ReplyFormat::Mistral, ReasoningFormat::MistralThink, "",
                     {"[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]"}};
const Setup kGemma{ReplyFormat::Gemma4, ReasoningFormat::Gemma4, "<|turn>model\n",
                   {"<|tool_call>", "<tool_call|>", "<|\"|>", "<|channel>", "<channel|>"}};
const Setup kDeepSeek{ReplyFormat::DeepSeek, ReasoningFormat::Think, "<｜Assistant｜><think>", {}};

const Setup kXml{ReplyFormat::QwenXml, ReasoningFormat::Think, "", {}};
const Setup kHarmony{ReplyFormat::Harmony, ReasoningFormat::Harmony, "<|start|>assistant",
                     {"<|start|>", "<|channel|>", "<|message|>", "<|constrain|>", "<|end|>", "<|call|>", "<|return|>"}};

const std::string kParis = "{\"city\": \"Paris\"}";

}  // namespace

// The expected results of the next nine tests are those of llama.cpp b13800, except where a comment says otherwise.
TEST_CASE(PlainRepliesStayAsTheyAre) {
  EXPECT_EQ(Parse({}, "Hello\n\nthere \n"), "R() C(Hello\n\nthere \n)");
  EXPECT_EQ(Parse({}, " <think>x</think> <tool_call>"), "R() C( <think>x</think> <tool_call>)");
  EXPECT_EQ(Parse(kHermes, "a <b> <tool <tool_cal"), "R() C(a <b> <tool <tool_cal)");
  EXPECT_EQ(Parse(kHermes, ""), "R() C()");
  EXPECT_EQ(Parse({}, " \n"), "R() C( \n)");
}

TEST_CASE(ReasoningIsSplitOff) {
  EXPECT_EQ(Parse(kHermes, "<think>\nHm.\n\nSo\n\n</think>\n\nHi"), "R(Hm.\n\nSo) C(Hi)");
  EXPECT_EQ(Parse(kHermes, "<think>\nHm. so"), "R(Hm. so) C()");
  EXPECT_EQ(Parse(kHermes, "<think>\n\n</think>\n\nHi"), "R() C(Hi)");
  EXPECT_EQ(Parse(kHermes, "Hi <think>x</think> y"), "R() C(Hi <think>x</think> y)");
  EXPECT_EQ(Parse(kHermes, "<think>\n<tool_call>x</tool_call></think>Hi"), "R(<tool_call>x</tool_call>) C(Hi)");
  EXPECT_EQ(Parse(kMistral, "[THINK]Hm.\n[/THINK]Hi"), "R(Hm.) C(Hi)");
  EXPECT_EQ(Parse(kGemma, "<|channel>thought\nHm.\n<channel|>Hi"), "R(Hm.) C(Hi)");
  // The prompt already started it.
  EXPECT_EQ(Parse(kDeepSeek, "Hm.</think>Hi"), "R(Hm.) C(Hi)");
  // Not in llama.cpp: the model repeats the start.
  EXPECT_EQ(Parse(kDeepSeek, "<think>\nHm.\n</think>\n\nHi"), "R(Hm.) C(Hi)");
}

TEST_CASE(HermesCalls) {
  const std::string call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": " + kParis + "}\n</tool_call>";
  const std::string noop = "<tool_call>\n{\"name\": \"noop\", \"arguments\": {}}\n</tool_call>";
  EXPECT_EQ(Parse(kHermes, call), "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(kHermes, call + "\n" + noop), "R() C() get_weather" + kParis + " noop{}");
  EXPECT_EQ(Parse(kHermes, "<think>\nHm.\n</think>\n\nOK:" + call), "R(Hm.) C(OK:) get_weather" + kParis);
  // llama.cpp fails for these.
  EXPECT_EQ(Parse(kHermes, noop + "\nDone."), "R() C(Done.) noop{}");
  EXPECT_EQ(Parse(kHermes, "<tool_call>{\"arguments\":" + kParis + ",\"name\":\"get_weather\"}</tool_call>"),
            "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(kHermes, "<tool_call>{\"name\": \"noop\"}</tool_call>"), "R() C() noop{}");
  EXPECT_EQ(Parse(kHermes, "<tool_call>{\"name\": \"noop\", \"arguments\": \"{\\\"a\\\": 1}\"}</tool_call>"),
            "R() C() noop{\"a\": 1}");
  // Small Qwen2.5 models write this, with or without the last brace.
  for (const std::string end : {"}}", "}}}"}) {
    EXPECT_EQ(Parse(kHermes, "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"" + end + "\n</tool_call>"),
              "R() C() get_weather" + kParis);
  }
}

TEST_CASE(LlamaCalls) {
  const std::string call = "{\"name\": \"get_weather\", \"parameters\": " + kParis + "}";
  EXPECT_EQ(Parse(kLlama, call), "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(kLlama, "Sure: " + call), "R() C(Sure: ) get_weather" + kParis);
  EXPECT_EQ(Parse(kLlama, "{\"type\": \"function\", " + call.substr(1)), "R() C() get_weather" + kParis);
  // Not in llama.cpp.
  EXPECT_EQ(Parse(kLlama, "<|python_tag|>" + call), "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(kLlama, call + "; {\"name\": \"noop\", \"parameters\": {}}"), "R() C() get_weather" + kParis + " noop{}");
  EXPECT_EQ(Parse(kLlama, "[get_weather(city='It\\'s', units=[\"a\", None, -1.5], opt={'k': True}), noop()]"),
            "R() C() get_weather{\"city\": \"It's\", \"units\": [\"a\", null, -1.5], \"opt\": {\"k\": true}} noop{}");
}

TEST_CASE(MistralCalls) {
  const std::string call = "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": " + kParis + ", \"id\": \"123456789\"}";
  EXPECT_EQ(Parse(kMistral, call + "]", true), "R() C() 123456789:get_weather" + kParis);
  EXPECT_EQ(Parse(kMistral, call + ", {\"name\": \"noop\", \"arguments\": {}, \"id\": \"abcdefghi\"}]", true),
            "R() C() 123456789:get_weather" + kParis + " abcdefghi:noop{}");
  EXPECT_EQ(Parse(kMistral, "[THINK]Hm.[/THINK]ok[TOOL_CALLS]get_weather[ARGS]" + kParis + "[TOOL_CALLS]noop[ARGS]{}"),
            "R(Hm.) C(ok) get_weather" + kParis + " noop{}");
  // Not in llama.cpp.
  EXPECT_EQ(Parse(kMistral, "[TOOL_CALLS]noop[CALL_ID]123456789[ARGS]{}", true), "R() C() 123456789:noop{}");
}

TEST_CASE(GemmaCalls) {
  const std::string text = "<|channel>thought\nHm.<channel|>ok<|tool_call>call:get_weather{city:<|\"|>Pa\"r}\nis<|\"|>,days:2,"
                           "flag:true,opt:{a:null,b:[<|\"|>x<|\"|>,-1.5]},units:[]}<tool_call|><|tool_call>call:noop{}<tool_call|>";
  const std::string expected = "R(Hm.) C(ok) get_weather{\"city\": \"Pa\\\"r}\\nis\", \"days\": 2, \"flag\": true, "
                               "\"opt\": {\"a\": null, \"b\": [\"x\", -1.5]}, \"units\": []} noop{}";
  EXPECT_EQ(Parse(kGemma, text), expected);
  // Letters and brackets in a string mean nothing.
  const std::string odd = "<|tool_call>call:get_weather{city:<|\"|>q} \"q' ]<|\"|>,days:1}<tool_call|>";
  const std::string odd_expected = "R() C() get_weather{\"city\": \"q} \\\"q' ]\", \"days\": 1}";
  EXPECT_EQ(Parse(kGemma, odd), odd_expected);
}

TEST_CASE(DeepSeekCalls) {
  const std::string begin = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>";
  const std::string next = "<｜tool▁call▁end｜><｜tool▁call▁begin｜>";
  const std::string end = "<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
  EXPECT_EQ(Parse(kDeepSeek, "Hm.</think>Look" + begin + "get_weather<｜tool▁sep｜>" + kParis + next + "noop<｜tool▁sep｜>{}" + end),
            "R(Hm.) C(Look) get_weather" + kParis + " noop{}");
  EXPECT_EQ(Parse(kDeepSeek, "Hm.</think>\n\n" + begin + "function<｜tool▁sep｜>get_weather\n```json\n" + kParis + "\n```" + end),
            "R(Hm.) C() get_weather" + kParis);
}

TEST_CASE(XmlCalls) {
  const auto param = [](const std::string& name, const std::string& value) {
    return "<parameter=" + name + ">\n" + value + "\n</parameter>\n";
  };
  const auto call = [](const std::string& name, const std::string& params) {
    return "<function=" + name + ">\n" + params + "</function>\n</tool_call>";
  };
  const std::string paris = call("get_weather", param("city", "Paris"));
  EXPECT_EQ(Parse(kXml, "OK\n\n<tool_call>\n" + paris + "\n<tool_call>\n" + call("noop", "")),
            "R() C(OK\n\n) get_weather" + kParis + " noop{}");
  EXPECT_EQ(Parse(kXml, "Let me see.\n" + paris), "R() C(Let me see.\n) get_weather" + kParis);
  EXPECT_EQ(Parse(kXml, "<think>\nHm.\n</think>\n\n<tool_call>\n" + paris), "R(Hm.) C() get_weather" + kParis);
  EXPECT_EQ(Parse(kXml, "<think>\nHm.\n<tool_call>\n" + paris), "R(Hm.) C() get_weather" + kParis);
  EXPECT_EQ(Parse(kXml, "#include <functional>\n<function=x"), "R() C(#include <functional>\n<function=x)");
  // The types come from the schema.
  EXPECT_EQ(Parse(kXml, "<tool_call>\n" + call("get_weather", param("city", "12") + param("days", "-3") + param("units", "[\"a\", {}]") +
                                                                 param("opt", "{\"k\": 1.50}") + param("flag", "true") +
                                                                 param("either", "2.5") + param("mode", "1"))),
            "R() C() get_weather{\"city\": \"12\", \"days\": -3, \"units\": [\"a\", {}], \"opt\": {\"k\": 1.50}, \"flag\": true, "
            "\"either\": 2.5, \"mode\": \"1\"}");
  EXPECT_EQ(Parse(kXml, "<tool_call>\n" + call("get_weather", param("city", "a \"b\"\n </param>\n\n\\\n"))),
            "R() C() get_weather{\"city\": \"a \\\"b\\\"\\n </param>\\n\\n\\\\\\n\"}");
  for (const std::string value : {"<parameter=city>\n</parameter>\n", "<parameter=city>\n\n</parameter>\n", "<parameter=city></parameter>"}) {
    EXPECT_EQ(Parse(kXml, "<tool_call>\n" + call("get_weather", value)), "R() C() get_weather{\"city\": \"\"}");
  }
  // llama.cpp drops these.
  EXPECT_EQ(Parse(kXml, "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>"),
            "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(kXml, "<tool_call>\n" + call("get_weather", param("flag", "True") + param("opt", "None") + param("days", "two"))),
            "R() C() get_weather{\"flag\": true, \"opt\": null, \"days\": \"two\"}");
  EXPECT_EQ(Parse(kXml, "<tool_call>\n" + call("nope", "")), "R() C(<tool_call>\n" + call("nope", "") + ")");
  EXPECT_EQ(Parse(kXml, "<think><tool_call>\n" + call("nope", "") + "</think>x"), "R(<tool_call>\n" + call("nope", "") + ") C(x)");
  EXPECT_EQ(Parse(kXml, "<tool_call>\n" + call("get_weather", param("either", "[1]") + param("fixed", "7"))),
            "R() C() get_weather{\"either\": \"[1]\", \"fixed\": \"7\"}");
  // Cut off.
  EXPECT_EQ(Parse(kXml, "<function=get_weather>\n<parameter=city>\nPa\n</par"), "R() C() get_weather{\"city\": \"Pa\\n</par");
  EXPECT_EQ(Parse(kXml, "<function=get_weather>\n<parameter=city>\nPa"), "R() C() get_weather{\"city\": \"Pa");
  EXPECT_EQ(Parse(kXml, "<function=get_weather>\n<parameter=days>\n1"), "R() C() get_weather{\"days\": 1");
  EXPECT_EQ(Parse(kXml, "<function=noop>\noops"), "R() C(oops) noop{");
}

TEST_CASE(HarmonyMessages) {
  const std::string start = "<|start|>assistant";
  const std::string think = "<|channel|>analysis<|message|>Hm.\nSo<|end|>" + start;
  const std::string final = "<|channel|>final<|message|>Hi";
  const std::string to = " to=functions.get_weather";
  EXPECT_EQ(Parse(kHarmony, final), "R() C(Hi)");
  EXPECT_EQ(Parse(kHarmony, think + final + "<|return|>"), "R(Hm.\nSo) C(Hi)");
  EXPECT_EQ(Parse(kHarmony, "<|channel|>analysis<|message|>Hm. s"), "R(Hm. s) C()");
  EXPECT_EQ(Parse(kHarmony, "<|channel|>commentary to=assistant" + think + final), "R(Hm.\nSo) C(Hi)");
  EXPECT_EQ(Parse(kHarmony, "<|channel|>final <|constrain|>json<|message|>{\"a\": 1}"), "R() C({\"a\": 1})");
  EXPECT_EQ(Parse(kHarmony, to + "<|channel|>commentary <|constrain|>json<|message|>" + kParis), "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(kHarmony, "<|channel|>analysis" + to + "<|message|>" + kParis), "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(kHarmony, think + "<|channel|>commentary<|message|>Let me see.<|end|>" + start + "<|channel|>commentary" + to +
                                " <|constrain|>json<|message|>" + kParis + "<|call|>"),
            "R(Hm.\nSo) C(Let me see.) get_weather" + kParis);
  // llama.cpp puts nothing between messages, and fails for the rest.
  EXPECT_EQ(Parse(kHarmony, "<|channel|>commentary<|message|>One.<|end|>" + start + final), "R() C(One.\n\nHi)");
  EXPECT_EQ(Parse(kHarmony, "<|channel|>commentary to=python<|message|>print(1)"), "R() C(to=python\nprint(1))");
  EXPECT_EQ(Parse(kHarmony, "Hello"), "R() C(Hello)");
  EXPECT_EQ(Parse(kHarmony, "<|channel|>final"), "R() C(final)");
  EXPECT_EQ(Parse(kHarmony, "<|channel|>commentary to=functions.noop<|message|>oops<|call|>"), "R() C(oops) noop");
  EXPECT_EQ(Parse(kHarmony, "<|channel|>analysis<|message|>Hm." + final), "R(Hm.) C(Hi)");
  // Without tools, or without splitting off the reasoning.
  Setup s = kHarmony;
  s.format = ReplyFormat::None;
  EXPECT_EQ(Parse(s, think + "<|channel|>commentary" + to + "<|message|>{}"), "R(Hm.\nSo) C(to=functions.get_weather\n{})");
  s = kHarmony;
  s.reasoning = ReasoningFormat::None;
  EXPECT_EQ(Parse(s, think + final), "R() C(Hm.\nSo\n\nHi)");
  // The prompt already started a message.
  s = kHarmony;
  s.prompt = "<|start|>assistant<|channel|>analysis<|message|>";
  EXPECT_EQ(Parse(s, "Hm.<|end|>" + start + final), "R(Hm.) C(Hi)");
  s.reasoning = ReasoningFormat::None;
  EXPECT_EQ(Parse(s, "Hm.<|end|>" + start + final), "R() C(Hm.\n\nHi)");
  s.reasoning = ReasoningFormat::Harmony;
  s.prompt = "<|start|>assistant<|channel|>final<|message|>";
  EXPECT_EQ(Parse(s, "Hi"), "R() C(Hi)");
  // The same text instead of the tokens is no header.
  ChatReply r(kHarmony.format, kHarmony.reasoning, kTools, [](const std::string&) { return true; }, 7);
  r.AddText(" to=functions.noop<|message|>{}");
  r.Finish();
  EXPECT_EQ(r.Message().Find("tool_calls"), nullptr);
  // If the markers are no control tokens, a call has to name a known tool.
  s = kHarmony;
  s.control.clear();
  EXPECT_EQ(Parse(s, to + "<|message|>" + kParis), "R() C() get_weather" + kParis);
  EXPECT_EQ(Parse(s, " to=functions.nope<|message|>{}"), "R() C(to=functions.nope\n{})");
}

TEST_CASE(TextThatIsNoCallIsKept) {
  for (const std::string text : {"<tool_call>\nhello\n</tool_call>", "<tool_call>{\"name\": \"nope\", \"arguments\": {}}</tool_call>",
                                 "<tool_call>{\"name\": \"noop\"", "<tool_call>{\"name\": \"noop\", \"arguments\": 1}</tool_call>",
                                 "<tool_call>{\"name\": \"noop\", \"arguments\": \"x\"}</tool_call>"}) {
    EXPECT_EQ(Parse(kHermes, text), "R() C(" + text + ")");
  }
  for (const std::string text :
       {"{\"a\": 1}", "{\"name\": \"nope\", \"parameters\": {}}", "[1, 2]", "[nope(a=1)]", "[noop(1)]", "[noop(a=b)]",
        "[noop(a=1]", "int main() { return a[0]; }", "[noop(a=\"", "[", "{"}) {
    EXPECT_EQ(Parse(kLlama, text), "R() C(" + text + ")");
  }
  // Quotes of another kind hide the end of this call.
  Setup gemma = kGemma;
  gemma.control.clear();
  const std::string odd = "<|tool_call>call:noop{\"p\": {\"c\": \"a\\\"}\"}}\"|>P,opt:{a:1}}<tool_call|>";
  EXPECT_EQ(Parse(gemma, odd), "R() C(" + odd + ")");
  EXPECT_EQ(Parse(kDeepSeek, "</think><｜tool▁call▁begin｜>noop!"), "R() C(<｜tool▁call▁begin｜>noop!)");
}

TEST_CASE(OnlyControlTokensCountIfTheModelHasThem) {
  Setup s = kMistral;
  ChatReply r(s.format, s.reasoning, kTools, [](const std::string&) { return true; }, 7);
  r.AddText("[THINK]a[/THINK][TOOL_CALLS]noop[ARGS]{}");
  r.Finish();
  EXPECT_EQ(JsonToString(r.Message()),
            "{\"role\": \"assistant\", \"content\": \"[THINK]a[/THINK][TOOL_CALLS]noop[ARGS]{}\"}");
  // Without them, the same text does count, but only for a known tool.
  s.control.clear();
  EXPECT_EQ(Parse(s, "[TOOL_CALLS]noop[ARGS]{}"), "R() C() noop{}");
  EXPECT_EQ(Parse(s, "[TOOL_CALLS]nope[ARGS]{}"), "R() C([TOOL_CALLS]nope[ARGS]{})");
  // The token does count for others.
  EXPECT_EQ(Parse(kMistral, "[TOOL_CALLS]nope[ARGS]{}"), "R() C() nope{}");
}

TEST_CASE(CutOffAndBrokenCalls) {
  EXPECT_EQ(Parse(kHermes, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa"),
            "R() C() get_weather{\"city\": \"Pa");
  EXPECT_EQ(Parse(kHermes, "<tool_call>\n{\"name\": \"noop\", \"arguments\": {\"a\": oops}}"), "R() C(oops}}) noop{\"a\": ");
  // Models put line ends into strings, which is no valid JSON.
  EXPECT_EQ(Parse(kHermes, "<tool_call>{\"name\": \"noop\", \"arguments\": {\"a\": \"x\ny\"}}</tool_call>"),
            "R() C() noop{\"a\": \"x\\ny\"}");
}

TEST_CASE(BytesThatAreNoTextAreReplaced) {
  const std::string bad = "\xEF\xBF\xBD";
  EXPECT_EQ(Parse({}, "h\xC3\xA9 \xF0\x9F\x98\x80"), "R() C(h\xC3\xA9 \xF0\x9F\x98\x80)");
  EXPECT_EQ(Parse({}, "a\xFF\xC3z\xE0\x80\xED\xA0\x80"), "R() C(a" + bad + bad + "z" + bad + bad + bad + bad + bad + ")");
  EXPECT_EQ(Parse({}, "a\xF0\x9F"), "R() C(a" + bad + ")");
}

TEST_CASE(HostileRepliesEndSoon) {
  const auto repeat = [](const std::string& s, size_t n) {
    std::string out;
    while (out.size() < n) out += s;
    return out;
  };
  const size_t n = 50000;
  for (const Setup& s : {kHermes, kLlama, kMistral, kGemma, kDeepSeek, kXml, kHarmony}) {
    for (const std::string part : {"[", "{", "[noop(", "[noop(a='", "[noop(a=\"\\\"", "<tool_call>", "<tool_call>{\"name\": \"noop\", ",
                                   "[TOOL_CALLS][{", "<|tool_call>call:noop{", "<|tool_call>call:noop{<|\"|>", "<think>", " ",
                                   "<｜tool▁call▁begin｜>noop", "{\"name\": \"noop\", \"parameters\": {\"a\": [", "\xF0", "<function=noop>", "<function=noop><parameter=a>",
                                   "<parameter=", "\n</parameter", "<|start|>", "<|channel|>", "<|channel|>final<|message|>", " to=",
                                   "<|end|>"}) {
      const Client c = Run(s, repeat(part, n), n + 100u);
      EXPECT_TRUE(c.calls.size() <= n);
    }
  }
  std::string deep = "<tool_call>{\"name\": \"noop\", \"arguments\": {\"a\": " + std::string(100, '[');
  const Client c = Run(kHermes, deep, 1);
  EXPECT_EQ(c.Show(), "R() C(" + std::string(37, '[') + ") noop{\"a\": " + std::string(63, '['));
}

TEST_CASE(LongRepliesAreSplitToo) {
  std::string text;
  for (int i = 0; i < 3000; ++i) text += "Line <" + std::to_string(i) + ">.\n";
  const std::string call = "<tool_call>{\"name\": \"noop\", \"arguments\": {\"a\": \"" + std::string(20000, 'x') + "\"}}</tool_call>";
  const std::string expected = "R(" + text.substr(0, text.size() - 1u) + ") C(" + text + ") noop{\"a\": \"" + std::string(20000, 'x') + "\"}";
  for (size_t step : {1u, 7u, 1000000u}) {
    EXPECT_EQ(Run(kHermes, "<think>\n" + text + "</think>\n\n" + text + call, step).Show(), expected);
  }
}

TEST_CASE(FormatsAreFoundInTemplates) {
  const auto is = [](std::string_view t, ReplyFormat f, ReasoningFormat r) {
    return DetectReplyFormat(t) == std::make_pair(f, r);
  };
  EXPECT_TRUE(is("", ReplyFormat::None, ReasoningFormat::None));
  EXPECT_TRUE(is("<tool_call>\\n{\"name\": <f>, \"arguments\": <a>}\\n</tool_call> </think>", ReplyFormat::Hermes, ReasoningFormat::Think));
  EXPECT_TRUE(is("<tool_call> <function= \"name\" \"arguments\"", ReplyFormat::None, ReasoningFormat::None));
  EXPECT_TRUE(is("<tool_call> <function= <parameter= <think></think>", ReplyFormat::QwenXml, ReasoningFormat::Think));
  EXPECT_TRUE(is("<|start|> <|channel|> <|message|>", ReplyFormat::Harmony, ReasoningFormat::Harmony));
  EXPECT_TRUE(is("[TOOL_CALLS] [THINK]", ReplyFormat::Mistral, ReasoningFormat::MistralThink));
}

int main() { return litenpu_test::RunAll("test_chat_reply"); }
