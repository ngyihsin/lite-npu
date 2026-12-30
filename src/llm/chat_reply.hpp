#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "llm/json.hpp"

namespace litenpu::llm {

// How a model writes tool calls.
enum class ReplyFormat {
  None,
  Hermes,    // <tool_call>{"name": "f", "arguments": {...}}</tool_call>
  Llama,     // {"name": "f", "parameters": {...}} or [f(x=1), g()]
  Mistral,   // [TOOL_CALLS][{"name": "f", "arguments": {...}, "id": "..."}] or [TOOL_CALLS]f[ARGS]{...}
  Gemma4,    // <|tool_call>call:f{x:1}<tool_call|>
  DeepSeek,  // <｜tool▁call▁begin｜>f<｜tool▁sep｜>{...}<｜tool▁call▁end｜>
  QwenXml,   // <tool_call><function=f><parameter=x>1</parameter></function></tool_call>
  Harmony,   // <|channel|>commentary to=functions.f<|message|>{...}<|call|>
};

// How a model marks its reasoning.
enum class ReasoningFormat { None, Think, MistralThink, Gemma4, Harmony };

// Finds out both from the markers in a chat template.
std::pair<ReplyFormat, ReasoningFormat> DetectReplyFormat(std::string_view template_source);

// Types of JSON values, as bits.
constexpr unsigned kNullValue = 1, kBoolValue = 2, kNumberValue = 4, kStringValue = 8, kArrayValue = 16,
                   kObjectValue = 32, kAnyValue = 63;

// How ChatReply reads a parameter in the QwenXml format, where values are plain text: which types it takes into account,
// from the schema of all parameters, and the JSON that it makes of a text. It never leaves out a type that the schema
// allows.
unsigned XmlValueTypes(const Json& parameters, const std::string& name);
std::string XmlValueToJson(std::string_view text, unsigned types);

// Whether a name can be written without quotes, as some formats do.
bool IsPlainToolName(std::string_view name);

struct ReplyTool {
  std::string name;
  Json parameters{};  // JSON schema; tells the types of values that a model writes as plain text
};

struct ReplyCall {
  std::string id;
  std::string name;
  std::string arguments;  // JSON
};

// What was added to a reply. A call that was already there has an empty ID and name.
struct ReplyDelta {
  std::string reasoning;
  std::string content;
  std::vector<std::pair<size_t, ReplyCall>> calls;  // with the index of the call

  bool Empty() const noexcept { return reasoning.empty() && content.empty() && calls.empty(); }
  Json ToJson() const;  // as "delta" in OpenAI's API
};

// Checks JSON that arrives in pieces, one character at a time and without recursion.
class JsonStream {
 public:
  // Appends c to out, escaped if it is a line end or another control character inside a string. Returns false if the
  // text cannot be JSON. Once Done, takes no more.
  bool Add(char c, std::string& out);
  bool Done() const noexcept { return done_; }  // never before the character after a number at the top level

 private:
  enum class State { Value, FirstItem, FirstKey, Key, Colon, AfterValue, String, Escape, Hex, Word };
  bool EndValue();
  State state_ = State::Value;
  std::string open_;  // '{' and '[' that are not closed yet
  std::string word_;  // a number or true, false, null
  bool is_key_ = false;
  bool done_ = false;
  int hex_ = 0;
};

// Splits a model's reply into reasoning, content and tool calls while it arrives. Text that may be the start of a call
// is held back until that is certain. If it is none, it becomes content.
class ChatReply {
 public:
  enum class Start { Reply, Reasoning, Message };  // Message = the text of a Harmony message

  // is_control tells whether a marker is a control token of the model. If it is, only the token counts, and not the same
  // text. A call without such a marker counts only if it names one of the tools.
  ChatReply(ReplyFormat format,
            ReasoningFormat reasoning,
            std::vector<ReplyTool> tools,
            const std::function<bool(const std::string&)>& is_control,
            uint64_t id_seed);

  ChatReply(ChatReply&&) = default;
  ChatReply& operator=(ChatReply&&) = default;

  // Starts inside the reasoning if the prompt ends with the marker for it.
  void SetPrompt(std::string_view end_of_prompt);
  // What the reply starts with. To be called right after SetPrompt.
  Start StartsWith() const noexcept {
    return state_ == State::Reasoning     ? Start::Reasoning
           : state_ == State::HarmonyBody ? Start::Message
                                          : Start::Reply;
  }

  void AddText(std::string_view bytes);              // may end inside a character
  void AddControlToken(const std::string& text);  // ignored if it is no marker of the format
  void Finish();

  ReplyDelta TakeDelta() { return std::exchange(delta_, {}); }
  Json Message() const;  // as "message" in OpenAI's API

 private:
  struct Marker {
    std::string text;
    bool control = false;
  };
  struct Span {
    size_t begin;
    size_t end;
  };
  enum class Match { No, Partial, Yes };
  enum class State { Start, Reasoning, Content, Header, Arguments, Tail, Whole, List, Xml, XmlValue, HarmonyHeader, HarmonyBody, HarmonyEnd };
  class Cursor;

  void Append(std::string_view bytes);
  Marker* AddMarker(std::string text);
  Match Test(size_t at, const Marker& marker) const;
  const Span* SpanAt(size_t at) const;    // starting there
  bool Known(const std::string& name) const;

  void Run();
  bool StepStart();
  bool StepReasoning();
  bool StepContent();
  bool StepHeader();
  bool StepArguments();
  bool StepTail();
  bool StepWhole();
  bool StepList();
  bool StepXml();
  bool StepXmlValue();
  bool StepHarmonyHeader();
  bool StepHarmonyBody();
  bool StepHarmonyEnd();
  bool XmlHeader(Cursor& c);
  bool ObjectHeader(Cursor& c);
  bool NextPythonCall(Cursor& c);
  bool FinishWhole(std::string_view text);
  bool NotACall();
  void BeginReasoning();

  void EmitContent(std::string_view text);
  void EmitReasoning(std::string_view text);
  void BeginCall(std::string name, std::string id);
  void EmitArguments(std::string_view text);
  void AfterCall();
  std::string NewId();

  ReplyFormat format_;
  std::vector<ReplyTool> tools_;
  uint64_t id_state_;

  std::vector<Marker> markers_;  // all of the format; the pointers below point into it
  Marker* reasoning_begin_ = nullptr;
  Marker* reasoning_end_ = nullptr;
  std::string reasoning_title_;     // follows the marker for the begin
  std::vector<Marker*> call_begin_;  // of a list of calls, or of a call
  Marker* call_end_ = nullptr;
  Marker* list_end_ = nullptr;
  Marker* arguments_begin_ = nullptr;
  Marker* id_begin_ = nullptr;
  Marker* quote_ = nullptr;
  Marker* function_begin_ = nullptr;
  bool harmony_ = false;
  bool reasons_ = false;            // split off the reasoning in Harmony messages
  Marker* start_ = nullptr;
  Marker* channel_ = nullptr;
  Marker* message_ = nullptr;
  std::vector<Marker*> message_end_;

  State state_ = State::Start;
  std::string buffer_;         // valid UTF-8
  std::vector<Span> spans_;    // the control tokens in it
  std::string half_;           // the start of a character
  size_t at_ = 0;              // everything before was processed
  size_t scan_ = 0;            // where to go on with a search
  bool final_ = false;
  size_t wasted_ = 0;

  // The call at at_, or the one that was just read.
  size_t begin_size_ = 0;       // of the marker or character that starts it
  bool begin_is_control_ = false;
  bool doubled_ = false;        // the object started with "{{"
  bool in_object_ = false;      // the arguments are inside an object with the name
  bool in_list_ = false;
  bool python_ = false;
  std::string name_;
  size_t body_ = 0;             // where the part starts that StepWhole reads
  JsonStream json_;
  std::string open_;            // brackets, for calls that are not JSON
  char quote_char_ = 0;
  bool in_marked_text_ = false;  // between two of quote_
  unsigned value_types_ = 0;    // of the parameter that StepXmlValue reads
  bool value_begins_ = false;
  bool value_on_own_line_ = false;
  bool in_analysis_ = false;    // the Harmony message is reasoning

  bool reasoning_starts_ = false;
  bool leading_ = true;         // no content since the start, the reasoning or a call
  bool drop_leading_ = false;   // the spaces in held_ separate it from something else
  std::string held_;

  std::string reasoning_;
  std::string reasoning_spaces_;
  std::string content_;
  std::vector<ReplyCall> calls_;
  ReplyDelta delta_;
};

}  // namespace litenpu::llm
