#include "llm/tool_grammar.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string_view>
#include <utility>

#include "llm/json_schema.hpp"
#include "llm/pre_tokenizer.hpp"
#include "llm/schema_pattern.hpp"

namespace litenpu::llm {

namespace {

constexpr size_t kMaxTextRules = 50000;

struct Error {
  std::string text;
};

// A text to look for. A tab stands for any number of spaces and line ends.
using Phrase = std::vector<uint32_t>;
constexpr uint32_t kSpaces = '\t';

Phrase ToPhrase(std::string_view text) {
  Phrase out;
  for (size_t at = 0; at < text.size();) {
    uint32_t c = 0;
    size_t size = 1;
    DecodeUtf8(text, at, c, size);
    out.push_back(c);
    at += std::max<size_t>(size, 1u);
  }
  return out;
}

std::string InClass(uint32_t c) {
  constexpr char kHex[] = "0123456789ABCDEF";
  std::string out = "\\U";
  for (int shift = 28; shift >= 0; shift -= 4) out += kHex[(c >> shift) & 15u];
  return out;
}

class Writer {
 public:
  Writer(const std::vector<ReplyTool>& tools, const ToolGrammarOptions& options) : tools_(tools), o_(options) {}

  std::string Run() {
    if (tools_.empty()) throw Error{"there are no tools"};
    std::set<std::string> names;
    for (const ReplyTool& tool : tools_) {
      if (tool.name.empty()) throw Error{"a tool has no name"};
      if (!names.insert(tool.name).second) throw Error{"there are two tools with the name " + tool.name.substr(0, 100)};
    }
    WriteArguments();
    Rule("ws", R"([ \n]{0,4})");
    std::string root;
    switch (o_.format) {
      case ReplyFormat::Hermes: root = WithReasoning(Hermes(), {ToPhrase("<tool_call>")}); break;
      case ReplyFormat::Llama: root = WithReasoning(Llama(), LlamaPhrases()); break;
      case ReplyFormat::Mistral: root = WithReasoning(Mistral(), {ToPhrase("[TOOL_CALLS]")}); break;
      case ReplyFormat::DeepSeek:
        root = WithReasoning(DeepSeek(), {ToPhrase("<｜tool▁calls▁begin｜>"), ToPhrase("<｜tool▁call▁begin｜>")});
        break;
      case ReplyFormat::Harmony: root = Harmony(); break;
      case ReplyFormat::Gemma4: root = WithReasoning(Gemma(), {ToPhrase("<|tool_call>")}); break;
      case ReplyFormat::QwenXml: root = WithReasoning(Xml(), XmlPhrases()); break;
      case ReplyFormat::None: throw Error{"the format in which this model writes tool calls is not known"};
    }
    Rule("root", root);
    return std::move(out_);
  }

 private:
  void Rule(const std::string& name, const std::string& body) { out_ += name + " ::= " + body + "\n"; }

  // The rules args0, args1 and so on.
  void WriteArguments() {
    JsonStyle style = JsonStyle::Json;
    std::vector<std::pair<uint32_t, uint32_t>> forbidden;
    if (o_.format == ReplyFormat::Gemma4) {
      style = JsonStyle::Gemma4;
      const std::string quote = "<|\"|>";
      Rule("quote", Marker(quote));
      Rule("rawtext", TextWithout(std::vector<std::string>{quote}));
      if (!IsControl(quote)) forbidden.emplace_back('<', '<');
    } else if (o_.format == ReplyFormat::QwenXml) {
      style = JsonStyle::Xml;
      const std::string text = TextWithout({ToPhrase("\n</parameter>")});
      Rule("rawrest", text);
      // A line end comes before the text, and it is the only way from the first state to the second.
      Rule("rawtext", text.substr(0, text.size() - 1u) + "1");
      forbidden.emplace_back('<', '<');
    }
    if (style != JsonStyle::Json) Rule("rawchar", forbidden.empty() ? "[^\\x00]" : "[^\\x00<]");
    if (style != JsonStyle::Json) forbidden.emplace_back(0u, 0u);
    std::set<std::string_view> named;
    for (size_t i = 0; i < tools_.size(); ++i) {
      const std::string n = std::to_string(i);
      JsonSchemaOptions options;
      options.style = style;
      options.forbidden = forbidden;
      options.ignore_unsupported = o_.ignore_unsupported;
      options.only_objects = true;
      options.root = "args" + n;
      options.prefix = "t" + n;
      options.named_rules = &named;
      Json schema = tools_[i].parameters;
      if (schema.type == Json::Type::Null) {
        schema.Set("type", Json::String("object"));
        schema.Set("additionalProperties", Json::Bool(false));
      }
      std::string gbnf;
      const std::string error = JsonSchemaToGbnf(schema, options, gbnf);
      if (!error.empty()) throw Error{"parameters of " + tools_[i].name.substr(0, 100) + ": " + error};
      out_ += gbnf;
    }
  }

  std::string Marker(const std::string& text) const {
    const int32_t id = o_.control_token(text);
    return id >= 0 ? "<[" + std::to_string(id) + "]>" : LiteralToGbnf(text);
  }
  bool IsControl(const std::string& text) const { return o_.control_token(text) >= 0; }

  // One alternative per tool.
  template <typename F>
  std::string EachTool(F&& f) const {
    std::string out = "(";
    for (size_t i = 0; i < tools_.size(); ++i) {
      out += (i > 0u ? " | " : "") + f(tools_[i].name, "args" + std::to_string(i));
    }
    return out + ")";
  }

  // For formats that write the name without quotes.
  static std::string PlainName(const std::string& name) {
    if (!IsPlainToolName(name)) {
      throw Error{"this model cannot call a tool with the name " + name.substr(0, 100) +
                  ", because only letters, digits and _-.:/ are possible"};
    }
    return LiteralToGbnf(name);
  }

  // Text in which none of the phrases occurs. Control tokens are no text.
  std::string TextWithout(const std::vector<Phrase>& phrases) {
    const std::string prefix = "x" + std::to_string(++texts_) + "n";
    // How far each phrase has come. Each has its first place all the time, which is left out.
    using Places = std::set<std::pair<size_t, size_t>>;
    std::map<Places, size_t> known{{{}, 0u}};
    std::vector<Places> states{{}};
    // Adds a place, and those that are reached without a character.
    const auto add = [&](Places& places, size_t phrase, size_t at) {
      places.emplace(phrase, at);
      if (at < phrases[phrase].size() && phrases[phrase][at] == kSpaces) places.emplace(phrase, at + 1u);
    };
    for (size_t s = 0; s < states.size(); ++s) {
      if (states.size() > kMaxTextRules) throw Error{"there are too many tools"};
      Places here = states[s];
      for (size_t p = 0; p < phrases.size(); ++p) add(here, p, 0);
      std::map<uint32_t, Places> next;
      for (const auto& [p, at] : here) {
        const uint32_t c = phrases[p][at];
        if (c == kSpaces) {
          for (const uint32_t space : {' ', '\n', '\t', '\r'}) add(next[space], p, at);
        } else {
          add(next[c], p, at + 1u);
        }
      }
      std::string body;
      std::string others;
      for (const auto& [c, places] : next) {
        others += InClass(c);
        const bool found = std::any_of(places.begin(), places.end(),
                                       [&](const auto& place) { return place.second == phrases[place.first].size(); });
        if (found) continue;
        const auto [it, added] = known.emplace(places, states.size());
        if (added) states.push_back(places);
        body += " | [" + InClass(c) + "] " + prefix + std::to_string(it->second);
      }
      body += " | [^" + (others.empty() ? InClass(0) : others) + "] " + prefix + "0";
      Rule(prefix + std::to_string(s), body);
    }
    return prefix + "0";
  }

  std::string TextWithout(const std::vector<std::string>& markers) {
    std::vector<Phrase> phrases;
    for (const std::string& m : markers) {
      if (!IsControl(m)) phrases.push_back(ToPhrase(m));
    }
    return TextWithout(phrases);
  }

  // The whole reply in formats where the calls are at its end.
  std::string WithReasoning(const std::string& calls, const std::vector<Phrase>& starts) {
    std::vector<Phrase> phrases;
    for (const Phrase& p : starts) {
      std::string text;
      for (const uint32_t c : p) AppendUtf8(c, text);
      if (!IsControl(text)) phrases.push_back(p);
    }
    Rule("calls", calls);
    Rule("body", o_.required ? "ws calls ws" : TextWithout(phrases) + " (calls ws)?");
    std::string begin;
    std::string title;
    std::string end;
    if (o_.reasoning == ReasoningFormat::Think) {
      begin = "<think>";
      end = "</think>";
    } else if (o_.reasoning == ReasoningFormat::MistralThink) {
      begin = "[THINK]";
      end = "[/THINK]";
    } else if (o_.reasoning == ReasoningFormat::Gemma4) {
      begin = "<|channel>";
      title = " \"thought\\n\"";
      end = "<channel|>";
    } else if (o_.reasoning != ReasoningFormat::None) {
      throw Error{"this way to mark reasoning is not supported together with the format of the tool calls"};
    }
    if (begin.empty()) return "body";
    phrases.clear();
    if (!IsControl(end)) phrases.push_back(ToPhrase(end));
    std::string after = Marker(end) + " body";
    if (o_.format == ReplyFormat::QwenXml) {
      // A call can end the reasoning, and ChatReply takes it as one.
      after = "(" + after + " | marked ws)";
      const std::string marker = "<tool_call>";
      for (const ReplyTool& tool : tools_) {
        if (!IsControl(marker)) phrases.push_back(ToPhrase(marker + "\t<function=" + tool.name + ">"));
      }
    }
    // Reasoning may be cut off, but not if a call has to follow.
    Rule("thought", TextWithout(phrases) + " " + (o_.required ? after : "(" + after + ")?"));
    return o_.start == ChatReply::Start::Reasoning ? "thought" : "ws " + Marker(begin) + title + " thought | body";
  }

  // {"name": "f", "arguments": {...}} without the brace at the end.
  std::string Object(const std::string& arguments_key, const std::string& before_name = "") const {
    return R"("{" ws )" + before_name + R"("\"name\"" ws ":" ws )" + EachTool([&](const std::string& name, const std::string& arguments) {
             return LiteralToGbnf(JsonToString(Json::String(name))) + " ws \",\" ws " +
                    LiteralToGbnf("\"" + arguments_key + "\"") + " ws \":\" ws " + arguments;
           }) + " ws";
  }

  std::string Several(const std::string& call, const std::string& between) {
    Rule("call", call);
    return o_.parallel ? "call (" + between + " call)*" : "call";
  }

  std::string Hermes() {
    return Several(Marker("<tool_call>") + " ws " + Object("arguments") + " \"}\" ws " + Marker("</tool_call>"), "ws");
  }

  // <|tool_call>call:f{x:1}<tool_call|>
  std::string Gemma() {
    return Several(Marker("<|tool_call>") + " \"call:\" " +
                       EachTool([&](const std::string& name, const std::string& arguments) {
                         return PlainName(name) + " " + arguments;
                       }) + " ws " + Marker("<tool_call|>"),
                   "ws");
  }

  // Models often leave out the marker before the first call.
  std::string Xml() {
    Rule("function", EachTool([&](const std::string& name, const std::string& arguments) {
           return "\"<function=\" " + PlainName(name) + " \">\" ws " + arguments + " ws \"</function>\"";
         }));
    Rule("marked", Several(Marker("<tool_call>") + " ws function ws " + Marker("</tool_call>"), "ws"));
    return std::string("marked | function (ws ") + Marker("</tool_call>") + (o_.parallel ? " (ws marked)?" : "") + ")?";
  }

  std::vector<Phrase> XmlPhrases() const {
    std::vector<Phrase> out{ToPhrase("<tool_call>")};
    for (const ReplyTool& tool : tools_) out.push_back(ToPhrase("<function=" + tool.name + ">"));
    return out;
  }

  std::string Llama() {
    // Some models write the type first.
    const std::string type = R"(("\"type\"" ws ":" ws "\"function\"" ws "," ws)? )";
    return "(" + Marker("<|python_tag|>") + " ws)? " + Several(Object("parameters", type) + " \"}\"", "ws (\";\" ws)?");
  }

  std::vector<Phrase> LlamaPhrases() const {
    std::vector<Phrase> out;
    if (!IsControl("<|python_tag|>")) out.push_back(ToPhrase("<|python_tag|>"));
    for (const ReplyTool& tool : tools_) {
      const std::string name = JsonToString(Json::String(tool.name));
      out.push_back(ToPhrase("{\t\"name\"\t:\t" + name));
      out.push_back(ToPhrase("{\t\"type\"\t:\t\"function\"\t,\t\"name\"\t:\t" + name));
    }
    return out;
  }

  std::string Mistral() {
    // Newer models write [TOOL_CALLS]f[ARGS]{...} for each call, older ones a list of objects.
    const std::string id = "[a-zA-Z0-9]{9}";
    bool plain = IsControl("[ARGS]");
    // A name that does not fit is only a problem if there is no list.
    for (const ReplyTool& tool : tools_) plain = plain && IsPlainToolName(tool.name);
    Rule("item", Object("arguments") + R"( ("," ws "\"id\"" ws ":" ws "\"" )" + id + R"( "\"" ws)? "}")");
    const std::string list = Marker("[TOOL_CALLS]") + " ws \"[\" ws item" +
                             (o_.parallel ? " (ws \",\" ws item)*" : "") + " ws \"]\"";
    if (!plain) return list;
    const std::string with_id = IsControl("[CALL_ID]") ? " (" + Marker("[CALL_ID]") + " " + id + ")?" : "";
    const std::string one = Marker("[TOOL_CALLS]") + " " +
                            EachTool([&](const std::string& name, const std::string& arguments) {
                              return PlainName(name) + with_id + " " + Marker("[ARGS]") + " ws " + arguments;
                            });
    return list + " | " + Several(one, "ws");
  }

  std::string DeepSeek() {
    // R1 and V3 write "function", the name, and the arguments as a block of code. V3.1 leaves all that out.
    const std::string sep = Marker("<｜tool▁sep｜>");
    const std::string old_form = "\"function\" " + sep + " ws " +
                                 EachTool([&](const std::string& name, const std::string& arguments) {
                                   return PlainName(name) + " \"\\n```json\\n\" " + arguments + " \"\\n```\"";
                                 });
    const std::string new_form = EachTool([&](const std::string& name, const std::string& arguments) {
      return PlainName(name) + " " + sep + " ws " + arguments;
    });
    const std::string call = Marker("<｜tool▁call▁begin｜>") + " (" + old_form + " | " + new_form + ") ws " +
                             Marker("<｜tool▁call▁end｜>");
    return Marker("<｜tool▁calls▁begin｜>") + " ws " + Several(call, "ws") + " ws " + Marker("<｜tool▁calls▁end｜>");
  }

  // gpt-oss writes a sequence of messages. A call ends the reply, because its last token ends the text.
  std::string Harmony() {
    const std::string channel = Marker("<|channel|>");
    const std::string message = Marker("<|message|>");
    const std::string next = Marker("<|end|>") + " " + Marker("<|start|>") + " \"assistant\"";
    Rule("text", TextWithout(std::vector<std::string>{"<|start|>", "<|channel|>", "<|message|>", "<|constrain|>",
                                                      "<|end|>", "<|call|>", "<|return|>"}));
    Rule("header", channel + (o_.required ? R"( ("analysis" | "commentary") )" : R"( ("analysis" | "commentary" | "final") )") +
                       message);
    Rule("commentary", channel + " \"commentary\"");
    // Something has to be between the name and json.
    const std::string constrain = Marker("<|constrain|>") + " \" \"?";
    Rule("call", EachTool([&](const std::string& name, const std::string& arguments) {
           const std::string to = "\" to=functions.\" " + PlainName(name);
           return "(commentary " + to + " | " + to + " commentary) ((\" \" (" + constrain + ")? | " + constrain + ") \"json\")? " + message + " " + arguments;
         }));
    Rule("messages", "call | header text " + (o_.required ? next + " messages" : "(" + next + " messages)?"));
    if (o_.start != ChatReply::Start::Message) return "messages";
    return "text " + (o_.required ? next + " messages" : "(" + next + " messages)?");
  }

  const std::vector<ReplyTool>& tools_;
  const ToolGrammarOptions& o_;
  std::string out_;
  size_t texts_ = 0;
};

}  // namespace

std::string ToolCallsToGbnf(const std::vector<ReplyTool>& tools, const ToolGrammarOptions& options, std::string& out_gbnf) {
  try {
    out_gbnf = Writer(tools, options).Run();
    return {};
  } catch (const Error& e) {
    return e.text;
  }
}

}  // namespace litenpu::llm
