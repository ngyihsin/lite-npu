#include "llm/chat_reply.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace litenpu::llm {

namespace {

constexpr size_t kMaxHeader = 1024;  // of a call, up to its arguments; it is read again with every token
constexpr size_t kMaxNesting = 64;
constexpr size_t kMaxWasted = 1u << 20;  // read for calls that never end, before the rest is taken as content

bool IsSpace(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
bool IsDigit(char c) { return c >= '0' && c <= '9'; }
bool IsNameChar(char c) {
  return IsDigit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '-' || c == '.' || c == ':' ||
         c == '/';
}

size_t CountSpaces(std::string_view s) {
  return static_cast<size_t>(std::find_if_not(s.begin(), s.end(), IsSpace) - s.begin());
}

bool Contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

// The size of the character at the start of s, 0 if more bytes are needed to tell, or -1 if there is none.
int CharSize(std::string_view s) {
  const auto byte = [&](size_t i) { return static_cast<unsigned char>(s[i]); };
  if (byte(0) < 0x80u) return 1;
  const int size = byte(0) >= 0xF0u ? 4 : byte(0) >= 0xE0u ? 3 : 2;
  if (byte(0) < 0xC2u || byte(0) > 0xF4u) return -1;
  for (int i = 1; i < size; ++i) {
    if (static_cast<size_t>(i) >= s.size()) return 0;
    unsigned char low = 0x80u;
    unsigned char high = 0xBFu;
    if (i == 1) {
      if (byte(0) == 0xE0u) low = 0xA0u;   // overlong
      if (byte(0) == 0xEDu) high = 0x9Fu;  // surrogates
      if (byte(0) == 0xF0u) low = 0x90u;
      if (byte(0) == 0xF4u) high = 0x8Fu;  // beyond U+10FFFF
    }
    if (byte(static_cast<size_t>(i)) < low || byte(static_cast<size_t>(i)) > high) return -1;
  }
  return size;
}

unsigned TypeOf(const Json& value) {
  switch (value.type) {
    case Json::Type::Null: return kNullValue;
    case Json::Type::Bool: return kBoolValue;
    case Json::Type::Int:
    case Json::Type::Float: return kNumberValue;
    case Json::Type::String: return kStringValue;
    case Json::Type::Array: return kArrayValue;
    case Json::Type::Object: return kObjectValue;
  }
  return kAnyValue;
}

// What a reference such as #/$defs/name points to, or null. Names with ~ or % are left out.
const Json* FindReference(const Json& root, std::string_view ref) {
  if (ref.substr(0, 2) != "#/" || ref.find_first_of("~%") != std::string_view::npos) return nullptr;
  const Json* at = &root;
  for (ref.remove_prefix(1); at != nullptr && !ref.empty();) {
    const size_t end = std::min(ref.find('/', 1), ref.size());
    at = at->Find(std::string(ref.substr(1, end - 1u)));
    ref.remove_prefix(end);
  }
  return at;
}

// The types that a JSON schema allows. Any, if it does not say so in a simple way.
unsigned SchemaTypes(const Json& root, const Json* schema, int depth = 0) {
  if (schema == nullptr || depth > 8) return kAnyValue;
  const auto named = [](const std::string& name) {
    return name == "null"                          ? kNullValue
           : name == "boolean"                     ? kBoolValue
           : name == "integer" || name == "number" ? kNumberValue
           : name == "string"                      ? kStringValue
           : name == "array"                       ? kArrayValue
           : name == "object"                      ? kObjectValue
                                                   : kAnyValue;
  };
  if (const Json* ref = schema->Find("$ref"); ref != nullptr) {
    return SchemaTypes(root, FindReference(root, ref->string), depth + 1);
  }
  unsigned types = 0;
  if (const Json* type = schema->Find("type"); type != nullptr) {
    if (type->IsString()) return named(type->string);
    for (const Json& one : type->array) types |= named(one.string);
  } else if (const Json* values = schema->Find("enum"); values != nullptr) {
    for (const Json& value : values->array) types |= TypeOf(value);
  } else if (const Json* value = schema->Find("const"); value != nullptr) {
    types = TypeOf(*value);
  } else {
    for (const char* key : {"anyOf", "oneOf"}) {
      const Json* options = schema->Find(key);
      for (size_t i = 0; options != nullptr && i < options->array.size(); ++i) {
        types |= SchemaTypes(root, &options->array[i], depth + 1);
      }
    }
  }
  return types != 0 ? types : kAnyValue;
}

Json CallJson(const ReplyCall& call, bool whole) {
  Json function;
  if (whole) function.Set("name", Json::String(call.name));
  function.Set("arguments", Json::String(call.arguments));
  Json out;
  if (whole) {
    out.Set("id", Json::String(call.id));
    out.Set("type", Json::String("function"));
  }
  out.Set("function", std::move(function));
  return out;
}

}  // namespace

unsigned XmlValueTypes(const Json& parameters, const std::string& name) {
  const Json* properties = parameters.Find("properties");
  return SchemaTypes(parameters, properties != nullptr ? properties->Find(name) : nullptr);
}

// Turns the text of a value into JSON. What does not fit the types stays a string.
std::string XmlValueToJson(std::string_view text, unsigned types) {
  std::string_view word = text;
  word.remove_prefix(CountSpaces(word));
  while (!word.empty() && IsSpace(word.back())) word.remove_suffix(1);
  // Templates write these the way Python does.
  if ((types & kBoolValue) != 0 && word == "True") return "true";
  if ((types & kBoolValue) != 0 && word == "False") return "false";
  if ((types & kNullValue) != 0 && word == "None") return "null";
  Json value;
  std::string error;
  if (ParseJson(word, value, error) && ((types & kStringValue) == 0 || (!value.IsString() && (types & TypeOf(value)) != 0))) {
    return std::string(word);
  }
  return JsonToString(Json::String(text));
}

bool IsPlainToolName(std::string_view name) {
  return !name.empty() && std::all_of(name.begin(), name.end(), IsNameChar);
}

std::pair<ReplyFormat, ReasoningFormat> DetectReplyFormat(std::string_view t) {
  ReasoningFormat reasoning = ReasoningFormat::None;
  if (Contains(t, "<|channel|>") && Contains(t, "<|message|>") && Contains(t, "<|start|>")) {
    return {ReplyFormat::Harmony, ReasoningFormat::Harmony};
  }
  if (Contains(t, "<|channel>") && Contains(t, "<channel|>")) {
    reasoning = ReasoningFormat::Gemma4;
  } else if (Contains(t, "[THINK]")) {
    reasoning = ReasoningFormat::MistralThink;
  } else if (Contains(t, "</think>")) {
    reasoning = ReasoningFormat::Think;
  }
  ReplyFormat format = ReplyFormat::None;
  if (Contains(t, "<|tool_call>call:")) {
    format = ReplyFormat::Gemma4;
  } else if (Contains(t, "[TOOL_CALLS]")) {
    format = ReplyFormat::Mistral;
  } else if (Contains(t, "<｜tool▁call▁begin｜>")) {
    format = ReplyFormat::DeepSeek;
  } else if (Contains(t, "<tool_call>") && Contains(t, "\"name\"") && Contains(t, "\"arguments\"") &&
             !Contains(t, "<function=") && !Contains(t, "<arg_key>") && !Contains(t, "<tool_calls>[")) {
    format = ReplyFormat::Hermes;
  } else if (Contains(t, "<tool_call>") && Contains(t, "<function=") && Contains(t, "<parameter=")) {
    format = ReplyFormat::QwenXml;
  } else if ((Contains(t, "\"parameters\": ") && Contains(t, "<|start_header_id|>")) || Contains(t, "[func_name1(")) {
    format = ReplyFormat::Llama;
  }
  return {format, reasoning};
}

Json ReplyDelta::ToJson() const {
  Json out;
  out.type = Json::Type::Object;
  if (!reasoning.empty()) out.Set("reasoning_content", Json::String(reasoning));
  if (!content.empty()) out.Set("content", Json::String(content));
  if (!calls.empty()) {
    Json list;
    list.type = Json::Type::Array;
    for (const auto& [index, call] : calls) {
      Json item;
      Json number;
      number.type = Json::Type::Int;
      number.integer = static_cast<int64_t>(index);
      item.Set("index", std::move(number));
      for (auto& [key, value] : CallJson(call, !call.name.empty()).object) item.Set(key, std::move(value));
      list.array.push_back(std::move(item));
    }
    out.Set("tool_calls", std::move(list));
  }
  return out;
}

// ----- JsonStream -----

bool JsonStream::EndValue() {
  state_ = State::AfterValue;
  done_ = open_.empty();
  return true;
}

bool JsonStream::Add(char c, std::string& out) {
  if (done_) return false;
  if (state_ == State::Word) {
    if (IsDigit(c) || (c >= 'a' && c <= 'z') || c == 'E' || c == '+' || c == '-' || c == '.') {
      if (word_.size() >= 400u) return false;
      word_ += c;
      out += c;
      return true;
    }
    Json value;
    std::string error;
    if (!ParseJson(word_, value, error)) return false;
    EndValue();
    if (done_) return true;  // c is no part of it
  }
  switch (state_) {
    case State::String:
      if (c == '\\') {
        state_ = State::Escape;
      } else if (c == '"') {
        if (is_key_) {
          state_ = State::Colon;
        } else {
          EndValue();
        }
      } else if (static_cast<unsigned char>(c) < 0x20u) {
        const std::string escaped = JsonToString(Json::String(std::string_view(&c, 1)));
        out.append(escaped, 1, escaped.size() - 2u);
        return true;
      }
      break;
    case State::Escape:
      if (c == 0 || std::strchr("\"\\/bfnrtu", c) == nullptr) return false;
      state_ = c == 'u' ? State::Hex : State::String;
      hex_ = 0;
      break;
    case State::Hex:
      if (!IsDigit(c) && !(c >= 'a' && c <= 'f') && !(c >= 'A' && c <= 'F')) return false;
      if (++hex_ == 4) state_ = State::String;
      break;
    default:
      if (IsSpace(c)) break;
      switch (state_) {
        case State::FirstKey:
        case State::Key:
          if (c == '}' && state_ == State::FirstKey) {
            open_.pop_back();
            EndValue();
            break;
          }
          if (c != '"') return false;
          state_ = State::String;
          is_key_ = true;
          break;
        case State::Colon:
          if (c != ':') return false;
          state_ = State::Value;
          break;
        case State::AfterValue:
          if (c == ',') {
            state_ = open_.back() == '{' ? State::Key : State::Value;
          } else if (c == (open_.back() == '{' ? '}' : ']')) {
            open_.pop_back();
            EndValue();
          } else {
            return false;
          }
          break;
        default:  // a value
          if (c == ']' && state_ == State::FirstItem) {
            open_.pop_back();
            EndValue();
          } else if (c == '{' || c == '[') {
            if (open_.size() >= kMaxNesting) return false;
            open_ += c;
            state_ = c == '{' ? State::FirstKey : State::FirstItem;
          } else if (c == '"') {
            state_ = State::String;
            is_key_ = false;
          } else if (IsDigit(c) || c == '-' || c == 't' || c == 'f' || c == 'n') {
            state_ = State::Word;
            word_.assign(1, c);
          } else {
            return false;
          }
      }
  }
  out += c;
  return true;
}

// ----- Cursor -----

// Reads from the buffer. After a failure, more tells whether the text just ended too early.
class ChatReply::Cursor {
 public:
  Cursor(const ChatReply& reply, size_t start) : r(reply), at(start) {}
  Cursor(const ChatReply& reply, size_t start, size_t end) : r(reply), at(start), limit(end) {}

  bool End() {
    if (at >= limit) return true;
    if (at < r.buffer_.size()) return false;
    if (!r.final_) more = true;
    return true;
  }
  char Now() const { return r.buffer_[at]; }
  // A control token has no characters.
  bool Look(char c) { return !End() && Now() == c && r.SpanAt(at) == nullptr; }
  bool Take(char c) {
    if (!Look(c)) return false;
    ++at;
    return true;
  }
  bool Take(const Marker* m) {
    if (m == nullptr) return false;
    const Match match = r.Test(at, *m);
    if (match == Match::Partial) more = true;
    if (match != Match::Yes) return false;
    at += m->text.size();
    return true;
  }
  bool Take(std::string_view text) {
    for (const char c : text) {
      if (!Take(c)) return false;
    }
    return true;
  }
  bool Name(std::string& out) {
    out.clear();
    while (!End() && IsNameChar(Now()) && r.SpanAt(at) == nullptr) out += r.buffer_[at++];
    return !more && !out.empty();
  }
  // False if the text ends, because more of them may follow.
  bool Spaces() {
    while (!End() && IsSpace(Now())) ++at;
    return !more;
  }
  bool JsonText(std::string& out) {
    const size_t begin = at;
    if (!Look('"')) return false;
    JsonStream json;
    std::string text;
    while (!json.Done()) {
      if (End() || r.SpanAt(at) != nullptr || !json.Add(Now(), text)) return false;
      ++at;
    }
    Json value;
    std::string error;
    if (!ParseJson(text, value, error)) {
      at = begin;
      return false;
    }
    out = std::move(value.string);
    return true;
  }

  // A value in Python's syntax, or in that of Gemma 4, where keys have no quotes.
  bool Literal(Json& out, size_t depth = 0) {
    Spaces();
    if (End() || depth > kMaxNesting) return false;
    if (Take(r.quote_)) {
      out.type = Json::Type::String;
      while (!Take(r.quote_)) {
        if (End()) return false;
        out.string += r.buffer_[at++];
      }
      return true;
    }
    const char c = Now();
    if (c == '"' || c == '\'') return PythonText(out);
    if (c == '[' || c == '(' || c == '{') {
      const char close = c == '[' ? ']' : c == '(' ? ')' : '}';
      ++at;
      out.type = c == '{' ? Json::Type::Object : Json::Type::Array;
      for (;;) {
        Spaces();
        if (Take(close)) return true;
        Json value;
        if (c == '{') {
          Json key;
          if (Look('"') || Look('\'') || (r.quote_ != nullptr && r.Test(at, *r.quote_) == Match::Yes)) {
            if (!Literal(key, depth + 1u)) return false;
          } else {
            while (!End() && Now() != ':' && Now() != ',' && Now() != '}') key.string += r.buffer_[at++];
          }
          Spaces();
          if (!Take(':') || !Literal(value, depth + 1u)) return false;
          out.Set(key.string, std::move(value));
        } else {
          if (!Literal(value, depth + 1u)) return false;
          out.array.push_back(std::move(value));
        }
        Spaces();
        if (Take(',')) continue;
        return Take(close);
      }
    }
    std::string word;
    while (!End() && Now() != ',' && Now() != ']' && Now() != ')' && Now() != '}' && r.SpanAt(at) == nullptr) {
      word += r.buffer_[at++];
    }
    while (!word.empty() && IsSpace(word.back())) word.pop_back();
    if (word.empty()) return false;
    std::string error;
    if (word == "None" || word == "none") {
      out = Json();
    } else if (word == "True" || word == "False") {
      out = Json::Bool(word == "True");
    } else if (!ParseJson(word, out, error)) {
      if (r.format_ != ReplyFormat::Gemma4) return false;
      out = Json::String(word);
    }
    return true;
  }

  bool PythonText(Json& out) {
    const char quote = r.buffer_[at++];
    out = Json::String("");
    for (;;) {
      if (End()) return false;
      char c = r.buffer_[at++];
      if (c == quote) return true;
      if (c != '\\') {
        out.string += c;
        continue;
      }
      if (End()) return false;
      c = r.buffer_[at++];
      const char* const known = std::strchr("n\nt\tr\rb\bf\f0\0", c);
      if (c == 'x' || c == 'u' || c == 'U') {
        uint32_t code = Hex(c == 'x' ? 2 : c == 'u' ? 4 : 8);
        if (code >= 0xD800u && code < 0xDC00u && Take("\\u")) {
          const uint32_t low = Hex(4);
          code = low >= 0xDC00u && low < 0xE000u ? 0x10000u + ((code - 0xD800u) << 10) + (low - 0xDC00u) : 0xFFFDu;
        }
        AppendUtf8(code > 0x10FFFFu || (code >= 0xD800u && code < 0xE000u) ? 0xFFFDu : code, out.string);
      } else if (c >= 'a' && c <= 'z' && known != nullptr) {
        out.string += known[1];
      } else if (c == '\\' || c == '\'' || c == '"') {
        out.string += c;
      } else if (c != '\n') {
        out.string += '\\';
        out.string += c;
      }
    }
  }

  const ChatReply& r;
  size_t at;
  size_t limit = std::string::npos;
  bool more = false;

 private:
  uint32_t Hex(int digits) {
    uint32_t code = 0;
    for (int i = 0; i < digits && at < std::min(limit, r.buffer_.size()); ++i, ++at) {
      const char c = Now();
      const int digit = IsDigit(c) ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
      if (digit < 0) return 0xFFFDu;
      code = code * 16u + static_cast<uint32_t>(digit);
    }
    return code;
  }
};

// ----- ChatReply -----

ChatReply::ChatReply(ReplyFormat format,
                     ReasoningFormat reasoning,
                     std::vector<ReplyTool> tools,
                     const std::function<bool(const std::string&)>& is_control,
                     uint64_t id_seed)
    : format_(format), tools_(std::move(tools)), id_state_(id_seed) {
  markers_.reserve(16);  // the pointers into it stay valid
  switch (reasoning) {
    case ReasoningFormat::Think:
      reasoning_begin_ = AddMarker("<think>");
      reasoning_end_ = AddMarker("</think>");
      break;
    case ReasoningFormat::MistralThink:
      reasoning_begin_ = AddMarker("[THINK]");
      reasoning_end_ = AddMarker("[/THINK]");
      break;
    case ReasoningFormat::Gemma4:
      reasoning_begin_ = AddMarker("<|channel>");
      reasoning_end_ = AddMarker("<channel|>");
      reasoning_title_ = "thought";
      break;
    case ReasoningFormat::Harmony:
    case ReasoningFormat::None:
      break;
  }
  if (format == ReplyFormat::Harmony || reasoning == ReasoningFormat::Harmony) {
    harmony_ = true;
    reasons_ = reasoning == ReasoningFormat::Harmony;
    reasoning_begin_ = nullptr;
    start_ = AddMarker("<|start|>");
    channel_ = AddMarker("<|channel|>");
    message_ = AddMarker("<|message|>");
    AddMarker("<|constrain|>");
    message_end_ = {AddMarker("<|end|>"), AddMarker("<|call|>"), AddMarker("<|return|>"), start_, channel_};
    state_ = State::HarmonyHeader;
  }
  switch (format) {
    case ReplyFormat::Hermes:
      call_begin_ = {AddMarker("<tool_call>")};
      call_end_ = AddMarker("</tool_call>");
      break;
    case ReplyFormat::Llama:
      call_begin_ = {AddMarker("<|python_tag|>"), AddMarker("<|python_start|>")};
      call_end_ = AddMarker("<|python_end|>");
      break;
    case ReplyFormat::Mistral:
      call_begin_ = {AddMarker("[TOOL_CALLS]")};
      arguments_begin_ = AddMarker("[ARGS]");
      id_begin_ = AddMarker("[CALL_ID]");
      break;
    case ReplyFormat::Gemma4:
      call_begin_ = {AddMarker("<|tool_call>")};
      call_end_ = AddMarker("<tool_call|>");
      quote_ = AddMarker("<|\"|>");
      break;
    case ReplyFormat::DeepSeek:
      call_begin_ = {AddMarker("<｜tool▁call▁begin｜>"), AddMarker("<｜tool▁calls▁begin｜>")};
      call_end_ = AddMarker("<｜tool▁call▁end｜>");
      list_end_ = AddMarker("<｜tool▁calls▁end｜>");
      arguments_begin_ = AddMarker("<｜tool▁sep｜>");
      break;
    case ReplyFormat::QwenXml:
      function_begin_ = AddMarker("<function=");
      call_begin_ = {AddMarker("<tool_call>"), function_begin_};
      call_end_ = AddMarker("</tool_call>");
      break;
    case ReplyFormat::Harmony:
    case ReplyFormat::None:
      break;
  }
  for (Marker& m : markers_) m.control = is_control(m.text);
}

ChatReply::Marker* ChatReply::AddMarker(std::string text) {
  markers_.push_back({std::move(text), false});
  return &markers_.back();
}

void ChatReply::SetPrompt(std::string_view end) {
  if (harmony_) {
    if (end.size() < message_->text.size() || end.substr(end.size() - message_->text.size()) != message_->text) return;
    const size_t channel = end.rfind(channel_->text);
    in_analysis_ = reasons_ && channel != std::string_view::npos && end.substr(channel + channel_->text.size(), 8) == "analysis";
    state_ = State::HarmonyBody;
    return;
  }
  if (reasoning_begin_ == nullptr) return;
  while (!end.empty() && IsSpace(end.back())) end.remove_suffix(1);
  const std::string open = reasoning_begin_->text + reasoning_title_;
  if (end.size() >= open.size() && end.substr(end.size() - open.size()) == open) BeginReasoning();
}

void ChatReply::BeginReasoning() {
  if (!reasoning_.empty()) reasoning_spaces_ = "\n\n";
  reasoning_starts_ = true;
  scan_ = at_;
  state_ = State::Reasoning;
}

ChatReply::Match ChatReply::Test(size_t at, const Marker& m) const {
  if (at >= buffer_.size()) return final_ ? Match::No : Match::Partial;
  const Span* span = SpanAt(at);
  if (m.control || span != nullptr) {
    return span != nullptr && buffer_.compare(at, span->end - at, m.text) == 0 ? Match::Yes : Match::No;
  }
  const auto next = std::upper_bound(spans_.begin(), spans_.end(), at, [](size_t p, const Span& s) { return p < s.begin; });
  const size_t end = next != spans_.end() ? next->begin : buffer_.size();
  const size_t n = std::min(m.text.size(), end - at);
  if (buffer_.compare(at, n, m.text, 0, n) != 0) return Match::No;
  if (n == m.text.size()) return Match::Yes;
  return final_ || end < buffer_.size() ? Match::No : Match::Partial;
}

const ChatReply::Span* ChatReply::SpanAt(size_t at) const {
  const auto it = std::lower_bound(spans_.begin(), spans_.end(), at, [](const Span& s, size_t p) { return s.begin < p; });
  return it != spans_.end() && it->begin == at ? &*it : nullptr;
}

bool ChatReply::Known(const std::string& name) const {
  return std::any_of(tools_.begin(), tools_.end(), [&](const ReplyTool& t) { return t.name == name; });
}

void ChatReply::Append(std::string_view bytes) {
  half_ += bytes;
  size_t at = 0;
  while (at < half_.size()) {
    const int size = CharSize(std::string_view(half_).substr(at));
    if (size == 0) break;
    if (size < 0) {
      AppendUtf8(0xFFFDu, buffer_);
      ++at;
    } else {
      buffer_.append(half_, at, static_cast<size_t>(size));
      at += static_cast<size_t>(size);
    }
  }
  half_.erase(0, at);
}

void ChatReply::AddText(std::string_view bytes) {
  if (final_) return;
  Append(bytes);
  Run();
}

void ChatReply::AddControlToken(const std::string& text) {
  if (final_ || std::none_of(markers_.begin(), markers_.end(), [&](const Marker& m) { return m.text == text; })) return;
  if (!half_.empty()) {
    AppendUtf8(0xFFFDu, buffer_);
    half_.clear();
  }
  spans_.push_back({buffer_.size(), buffer_.size() + text.size()});
  buffer_ += text;
  Run();
}

void ChatReply::Finish() {
  if (final_) return;
  if (!half_.empty()) AppendUtf8(0xFFFDu, buffer_);
  half_.clear();
  final_ = true;
  Run();
  if (leading_ && !drop_leading_ && calls_.empty()) {
    content_ += held_;
    delta_.content += held_;
  }
}

void ChatReply::Run() {
  for (bool go = true; go;) {
    switch (state_) {
      case State::Start: go = StepStart(); break;
      case State::Reasoning: go = StepReasoning(); break;
      case State::Content: go = StepContent(); break;
      case State::Header: go = StepHeader(); break;
      case State::Arguments: go = StepArguments(); break;
      case State::Tail: go = StepTail(); break;
      case State::Whole: go = StepWhole(); break;
      case State::List: go = StepList(); break;
      case State::Xml: go = StepXml(); break;
      case State::XmlValue: go = StepXmlValue(); break;
      case State::HarmonyHeader: go = StepHarmonyHeader(); break;
      case State::HarmonyBody: go = StepHarmonyBody(); break;
      case State::HarmonyEnd: go = StepHarmonyEnd(); break;
    }
  }
  // Drops what was processed.
  if (at_ > 4096u && at_ > buffer_.size() / 2u) {
    buffer_.erase(0, at_);
    while (!spans_.empty() && spans_.front().begin < at_) spans_.erase(spans_.begin());
    for (Span& s : spans_) {
      s.begin -= at_;
      s.end -= at_;
    }
    scan_ -= std::min(scan_, at_);
    body_ -= std::min(body_, at_);
    at_ = 0;
  }
}

bool ChatReply::StepStart() {
  if (reasoning_begin_ != nullptr) {
    Cursor c(*this, std::max(at_, scan_));
    const bool done = c.Spaces();
    scan_ = c.at;
    if (!done) return false;
    if (c.Take(reasoning_begin_)) {
      at_ = c.at;
      BeginReasoning();
      return true;
    }
    if (c.more) return false;
  }
  state_ = State::Content;
  scan_ = at_;
  return true;
}

bool ChatReply::StepReasoning() {
  if (reasoning_starts_) {
    // Models may repeat the marker that ends the prompt.
    at_ += CountSpaces(std::string_view(buffer_).substr(at_));
    Cursor c(*this, at_);
    if (c.Take(reasoning_begin_)) {
      at_ = c.at;
      return true;
    }
    if (c.more) return false;
    at_ = c.at;
    if (!reasoning_title_.empty()) {
      if (c.Take(std::string_view(reasoning_title_)) && c.Look('\n')) at_ = c.at;
      if (c.more) return false;
    }
    at_ += CountSpaces(std::string_view(buffer_).substr(at_));
    if (at_ == buffer_.size()) return false;
    reasoning_starts_ = false;
  }
  scan_ = std::max(scan_, at_);
  const auto take = [&] {
    EmitReasoning(std::string_view(buffer_).substr(at_, scan_ - at_));
    at_ = scan_;
  };
  for (; scan_ < buffer_.size(); ++scan_) {
    const Match match = Test(scan_, *reasoning_end_);
    if (match == Match::Partial) break;
    // The control token for a call ends the reasoning too.
    bool call = match == Match::No && SpanAt(scan_) != nullptr &&
                std::any_of(call_begin_.begin(), call_begin_.end(),
                            [&](const Marker* m) { return Test(scan_, *m) == Match::Yes; });
    if (!call && match == Match::No && format_ == ReplyFormat::QwenXml) {
      // So does a whole start of a call. Models often leave out the end of their reasoning.
      Cursor c(*this, scan_);
      std::string name;
      call = c.Take(call_begin_[0]) && c.Spaces() && c.Take(function_begin_) && c.Name(name) && c.Look('>') && Known(name);
      if (c.more && buffer_.size() - scan_ < kMaxHeader) break;
    }
    if (match != Match::Yes && !call) {
      if (const Span* span = SpanAt(scan_)) {
        take();
        at_ = span->end;
        scan_ = at_ - 1u;
      }
      continue;
    }
    take();
    if (match == Match::Yes) at_ += reasoning_end_->text.size();
    scan_ = at_;
    reasoning_spaces_.clear();
    leading_ = true;
    drop_leading_ = true;
    state_ = State::Content;
    return true;
  }
  take();
  return false;
}

bool ChatReply::StepContent() {
  const auto take = [&] {
    EmitContent(std::string_view(buffer_).substr(at_, scan_ - at_));
    at_ = scan_;
  };
  for (scan_ = std::max(scan_, at_); scan_ < buffer_.size(); ++scan_) {
    const Span* span = SpanAt(scan_);
    if (span == nullptr && format_ == ReplyFormat::None) continue;
    bool partial = false;
    size_t size = 0;
    for (const Marker* m : call_begin_) {
      const Match match = wasted_ < kMaxWasted ? Test(scan_, *m) : Match::No;
      partial = partial || match == Match::Partial;
      if (match == Match::Yes) size = m->text.size();
    }
    if (size == 0 && format_ == ReplyFormat::Llama && (buffer_[scan_] == '{' || buffer_[scan_] == '[') && !tools_.empty() &&
        wasted_ < kMaxWasted) {
      size = 1;
    }
    if (size > 0) {
      take();
      begin_size_ = size;
      begin_is_control_ = span != nullptr;
      state_ = State::Header;
      return true;
    }
    if (list_end_ != nullptr && !calls_.empty()) {
      const Match match = Test(scan_, *list_end_);
      partial = partial || match == Match::Partial;
      if (match == Match::Yes) {
        take();
        at_ += list_end_->text.size();
        scan_ = at_ - 1u;
        continue;
      }
    }
    if (partial) break;
    if (span != nullptr) {
      take();
      const bool reasoning = reasoning_begin_ != nullptr && Test(at_, *reasoning_begin_) == Match::Yes;
      at_ = span->end;
      scan_ = at_ - 1u;
      if (reasoning) {
        BeginReasoning();
        return true;
      }
    }
  }
  take();
  return false;
}

// Goes on after the marker or character that seemed to start a call.
bool ChatReply::NotACall() {
  if (SpanAt(at_) == nullptr) EmitContent(std::string_view(buffer_).substr(at_, begin_size_));
  at_ += begin_size_;
  scan_ = at_;
  state_ = State::Content;
  return true;
}

// Reads {"name": "f", "arguments": up to the value.
bool ChatReply::ObjectHeader(Cursor& c) {
  const size_t begin = c.at;
  std::string name;
  const auto whole = [&] {
    body_ = begin;
    scan_ = begin;
    json_ = JsonStream();
    python_ = false;
    state_ = State::Whole;
    return true;
  };
  if (!c.Take('{')) return false;
  if (in_list_) return whole();  // the ID may follow the arguments
  for (;;) {
    std::string key;
    std::string value;
    c.Spaces();
    if (!c.JsonText(key)) return false;
    c.Spaces();
    if (!c.Take(':')) return false;
    c.Spaces();
    if (key == "arguments" || key == "parameters") {
      if (c.End()) return false;
      if (name.empty() || !c.Look('{')) return whole();
      if (!begin_is_control_ && !Known(name)) return false;
      at_ = c.at;
      in_object_ = true;
      BeginCall(std::move(name), {});
      return true;
    }
    if (key != "name" && key != "type" && key != "id") return false;
    if (!c.JsonText(value)) return false;
    if (key == "id") return whole();
    if (key == "name") name = std::move(value);
    c.Spaces();
    if (c.Take(',')) continue;
    if (c.more) return false;
    return c.Look('}') && !name.empty() && whole();
  }
}

// Reads f( in a list of calls.
bool ChatReply::NextPythonCall(Cursor& c) {
  c.Spaces();
  std::string name;
  if (!c.Name(name) || !Known(name) || !c.Look('(')) return false;
  name_ = std::move(name);
  body_ = c.at;
  scan_ = c.at;
  open_.clear();
  quote_char_ = 0;
  in_marked_text_ = false;
  python_ = true;
  state_ = State::Whole;
  return true;
}

bool ChatReply::StepHeader() {
  Cursor c(*this, at_ + (begin_size_ > 1u ? begin_size_ : 0u));
  in_object_ = false;
  in_list_ = false;
  doubled_ = false;
  name_.clear();
  c.Spaces();
  bool ok = false;
  switch (format_) {
    case ReplyFormat::Hermes:
      // Qwen2.5's template shows the format with doubled braces, and small models copy that.
      if (c.Take('{')) {
        doubled_ = c.Look('{');
        if (!doubled_) --c.at;
      }
      if (!c.more) ok = ObjectHeader(c);
      break;
    case ReplyFormat::Llama:
      if (c.Take('[')) {
        in_list_ = true;
        ok = NextPythonCall(c);
      } else {
        ok = ObjectHeader(c);
      }
      break;
    case ReplyFormat::Mistral: {
      if (c.Take('[')) {
        in_list_ = true;
        c.Spaces();
        ok = ObjectHeader(c);
        break;
      }
      std::string name;
      std::string id;
      if (!c.Name(name)) break;
      if (c.Take(id_begin_) && !c.Name(id)) break;
      if (c.more) break;
      c.Take(arguments_begin_);
      c.Spaces();
      if (!c.Look('{') || (!begin_is_control_ && !Known(name))) break;
      at_ = c.at;
      BeginCall(std::move(name), std::move(id));
      ok = true;
      break;
    }
    case ReplyFormat::Gemma4:
      if (!c.Take("call:") || !c.Name(name_) || !c.Look('{') || (!begin_is_control_ && !Known(name_))) break;
      body_ = c.at;
      scan_ = c.at;
      open_.clear();
      quote_char_ = 0;
      in_marked_text_ = false;
      python_ = true;
      state_ = State::Whole;
      ok = true;
      break;
    case ReplyFormat::DeepSeek: {
      const Marker* const one = call_begin_[0];
      if (buffer_.compare(at_, begin_size_, one->text) != 0) {
        if (!c.Take(one)) break;
        c.Spaces();
      }
      std::string name;
      if (!c.Name(name) || !c.Take(arguments_begin_)) break;
      c.Spaces();
      if (name == "function" && !c.Look('{')) {  // R1 and V3
        if (c.more || !c.Name(name)) break;
        c.Spaces();
        if (!c.Take("```json")) break;
        c.Spaces();
      }
      if (!c.Look('{') || (!begin_is_control_ && !Known(name))) break;
      at_ = c.at;
      BeginCall(std::move(name), {});
      ok = true;
      break;
    }
    case ReplyFormat::QwenXml:
      ok = XmlHeader(c);
      break;
    case ReplyFormat::Harmony:
    case ReplyFormat::None:
      break;
  }
  if (ok) return true;
  if (c.more && buffer_.size() - at_ < kMaxHeader) return false;
  return NotACall();
}

bool ChatReply::StepArguments() {
  std::string text;
  while (at_ < buffer_.size() && !json_.Done()) {
    if (SpanAt(at_) != nullptr || !json_.Add(buffer_[at_], text)) {
      // Broken. What follows is content.
      EmitArguments(text);
      AfterCall();
      return true;
    }
    ++at_;
  }
  EmitArguments(text);
  if (!json_.Done()) return false;
  state_ = State::Tail;
  if (in_object_) {
    json_ = JsonStream();
    text.clear();
    for (const char c : std::string_view("{\"\":\"\"")) json_.Add(c, text);
  }
  return true;
}

// Reads what closes a call.
bool ChatReply::StepTail() {
  if (in_object_) {
    std::string ignored;
    while (at_ < buffer_.size() && !json_.Done()) {
      if (SpanAt(at_) != nullptr || !json_.Add(buffer_[at_], ignored)) {
        AfterCall();
        return true;
      }
      ++at_;
    }
    if (!json_.Done()) return false;
    in_object_ = false;
  }
  at_ += CountSpaces(std::string_view(buffer_).substr(at_));
  Cursor c(*this, at_);
  if (doubled_ && c.Take('}')) {
    doubled_ = false;
    at_ = c.at;
    return true;
  }
  if (format_ == ReplyFormat::DeepSeek) {
    const size_t before = c.at;
    if (c.Take("```")) {
      c.Spaces();
    } else {
      if (c.more) return false;
      c.at = before;
    }
  }
  if (c.Take(call_end_)) at_ = c.at;
  if (c.more) return false;
  AfterCall();
  return true;
}

// Reads a call that is only passed on once it is complete.
bool ChatReply::StepWhole() {
  bool done = false;
  std::string text;
  for (; scan_ < buffer_.size() && !done; ++scan_) {
    const char c = buffer_[scan_];
    if (!python_) {
      if (SpanAt(scan_) != nullptr || !json_.Add(c, text)) return NotACall();
      done = json_.Done();
      continue;
    }
    const Match quote = quote_ != nullptr ? Test(scan_, *quote_) : Match::No;
    if (quote == Match::Partial) return false;
    if (quote == Match::Yes) {
      in_marked_text_ = !in_marked_text_;
      scan_ += quote_->text.size() - 1u;
      continue;
    }
    if (in_marked_text_) continue;
    if (quote_char_ != 0) {
      if (c == '\\') {
        if (scan_ + 1u >= buffer_.size()) break;
        ++scan_;
      } else if (c == quote_char_) {
        quote_char_ = 0;
      }
    } else if (quote_ == nullptr && (c == '"' || c == '\'')) {
      quote_char_ = c;
    } else if (c == '(' || c == '[' || c == '{') {
      if (open_.size() >= kMaxNesting) return NotACall();
      open_ += c;
    } else if (c == ')' || c == ']' || c == '}') {
      if (open_.back() != (c == ')' ? '(' : c == ']' ? '[' : '{')) return NotACall();
      open_.pop_back();
      done = open_.empty();
    } else if (SpanAt(scan_) != nullptr) {
      return NotACall();
    }
  }
  if (!done) {
    if (final_) wasted_ += scan_ - at_;
    return final_ && NotACall();
  }
  return FinishWhole(std::string_view(buffer_).substr(body_, scan_ - body_)) || NotACall();
}

bool ChatReply::FinishWhole(std::string_view text) {
  Json arguments;
  arguments.type = Json::Type::Object;
  std::string id;
  if (!python_) {
    JsonStream stream;
    std::string clean;
    for (const char c : text) stream.Add(c, clean);
    Json object;
    std::string error;
    if (!ParseJson(clean, object, error)) return false;
    const Json* name = object.Find("name");
    if (name == nullptr || !name->IsString() || name->string.empty()) return false;
    if (!begin_is_control_ && !Known(name->string)) return false;
    name_ = name->string;
    if (const Json* given = object.Find("id"); given != nullptr) id = given->string;
    const Json* given = object.Find("arguments");
    if (given == nullptr) given = object.Find("parameters");
    if (given != nullptr && given->IsString()) {
      if (!ParseJson(given->string, arguments, error)) return false;
    } else if (given != nullptr && given->type != Json::Type::Null) {
      arguments = *given;
    }
    if (!arguments.IsObject()) return false;
  } else {
    Cursor c(*this, body_, scan_);
    if (format_ == ReplyFormat::Gemma4) {
      if (!c.Literal(arguments)) return false;
    } else {
      c.Take('(');
      for (;;) {
        std::string key;
        Json value;
        c.Spaces();
        if (c.Take(')')) break;
        if (!c.Name(key)) return false;
        c.Spaces();
        if (!c.Take('=') || !c.Literal(value)) return false;
        arguments.Set(key, std::move(value));
        c.Spaces();
        if (!c.Take(',') && !c.Look(')')) return false;
      }
    }
  }
  at_ = scan_;
  BeginCall(name_, std::move(id));
  EmitArguments(JsonToString(arguments));
  state_ = in_list_ ? State::List : State::Tail;
  return true;
}

// Between the calls of a list.
bool ChatReply::StepList() {
  Cursor c(*this, at_);
  c.Spaces();
  if (c.Take(']')) {
    at_ = c.at;
    in_list_ = false;
    state_ = State::Tail;
    return true;
  }
  if (c.Take(',')) {
    begin_size_ = 0;
    c.Spaces();
    if (format_ == ReplyFormat::Llama ? NextPythonCall(c) : ObjectHeader(c)) {
      begin_size_ = body_ - at_;
      return true;
    }
  }
  if (c.more && buffer_.size() - at_ < kMaxHeader) return false;
  AfterCall();
  return true;
}

// Reads <function=f>. The marker before it is often left out.
bool ChatReply::XmlHeader(Cursor& c) {
  if (buffer_.compare(at_, begin_size_, function_begin_->text) != 0 && !c.Take(function_begin_)) return false;
  std::string name;
  if (!c.Name(name) || !c.Take('>') || (!begin_is_control_ && !Known(name))) return false;
  at_ = c.at;
  BeginCall(std::move(name), {});
  EmitArguments("{");
  state_ = State::Xml;
  return true;
}

// Between the parameters of a call.
bool ChatReply::StepXml() {
  at_ += CountSpaces(std::string_view(buffer_).substr(at_));
  if (at_ == buffer_.size()) return false;
  Cursor parameter(*this, at_);
  if (parameter.Take("<parameter=")) {
    std::string name;
    while (!parameter.End() && parameter.Now() != '>' && parameter.Now() != '\n' && name.size() < kMaxHeader) {
      name += buffer_[parameter.at++];
    }
    if (parameter.Take('>')) {
      at_ = parameter.at;
      const ReplyCall& call = calls_.back();
      const auto tool = std::find_if(tools_.begin(), tools_.end(), [&](const ReplyTool& t) { return t.name == call.name; });
      value_types_ = tool != tools_.end() ? XmlValueTypes(tool->parameters, name) : kAnyValue;
      value_begins_ = true;
      EmitArguments((call.arguments.size() > 1u ? ", " : "") + JsonToString(Json::String(name)) + ": ");
      state_ = State::XmlValue;
      return true;
    }
  }
  Cursor end(*this, at_);
  if (end.Take("</function>")) {
    at_ = end.at;
    EmitArguments("}");
    state_ = State::Tail;
    return true;
  }
  Cursor call_end(*this, at_);
  if (call_end.Take(call_end_)) {
    EmitArguments("}");
    state_ = State::Tail;
    return true;
  }
  if (parameter.more || end.more || call_end.more) return false;
  AfterCall();  // broken; what follows is content
  return true;
}

// Reads a value up to its closing tag. A string is passed on while it arrives.
bool ChatReply::StepXmlValue() {
  const bool is_string = value_types_ == kStringValue;
  if (value_begins_) {
    if (at_ == buffer_.size()) return false;
    value_begins_ = false;
    value_on_own_line_ = buffer_[at_] == '\n';
    scan_ = at_;
    if (value_on_own_line_) ++at_;
    if (is_string) EmitArguments("\"");
  }
  constexpr std::string_view kEnd = "\n</parameter>";
  const std::string_view close = value_on_own_line_ ? kEnd : kEnd.substr(1);
  const auto take = [&](size_t end) {
    if (end <= at_) return;
    const std::string_view text = std::string_view(buffer_).substr(at_, end - at_);
    if (is_string) {
      const std::string json = JsonToString(Json::String(text));
      EmitArguments(std::string_view(json).substr(1, json.size() - 2u));
      at_ = end;
    }
  };
  for (; scan_ < buffer_.size(); ++scan_) {
    scan_ = buffer_.find(close[0], scan_);
    if (scan_ == std::string::npos) {
      scan_ = buffer_.size();
      break;
    }
    const size_t n = std::min(close.size(), buffer_.size() - scan_);
    if (buffer_.compare(scan_, n, close.substr(0, n)) != 0) continue;
    if (n < close.size()) {
      if (final_) continue;
      break;
    }
    take(scan_);
    if (is_string) {
      EmitArguments("\"");
    } else {
      const size_t size = scan_ > at_ ? scan_ - at_ : 0u;
      EmitArguments(XmlValueToJson(std::string_view(buffer_).substr(at_, size), value_types_));
    }
    at_ = scan_ + close.size();
    state_ = State::Xml;
    return true;
  }
  take(scan_);
  if (final_ && at_ < buffer_.size()) {
    EmitArguments(std::string_view(buffer_).substr(at_));
    at_ = buffer_.size();
  }
  return false;
}

// Reads the start of a Harmony message, such as "assistant<|channel|>commentary to=functions.f <|constrain|>json<|message|>".
bool ChatReply::StepHarmonyHeader() {
  const size_t text_at = at_ + CountSpaces(std::string_view(buffer_).substr(at_));
  // Text that is no header, because a model leaves it out.
  bool header = text_at == buffer_.size() ? !final_ : Test(text_at, *channel_) != Match::No || Test(text_at, *message_) != Match::No;
  for (const std::string_view word : {"assistant", "to="}) {
    const size_t n = std::min(word.size(), buffer_.size() - text_at);
    header = header || (!final_ && buffer_.compare(text_at, n, word.substr(0, n)) == 0) ||
             (n == word.size() && buffer_.compare(text_at, n, word) == 0);
  }
  for (scan_ = std::max(scan_, at_); header && scan_ < buffer_.size() && scan_ - at_ < kMaxHeader; ++scan_) {
    const Match match = Test(scan_, *message_);
    if (match == Match::Partial) return false;
    if (match == Match::No) continue;
    const std::string_view text = std::string_view(buffer_).substr(at_, scan_ - at_);
    const auto word_after = [&](std::string_view key) {
      const size_t begin = text.rfind(key);
      if (begin == std::string_view::npos) return std::string();
      const std::string_view rest = text.substr(begin + key.size());
      return std::string(rest.substr(0, std::min(rest.find('<'), rest.find_first_of(" \t\r\n"))));
    };
    const std::string channel = word_after(channel_->text);
    std::string recipient = word_after("to=");
    if (recipient == "assistant") recipient.clear();
    constexpr std::string_view kFunctions = "functions.";
    const bool calls = format_ == ReplyFormat::Harmony && recipient.size() > kFunctions.size() &&
                       recipient.compare(0, kFunctions.size(), kFunctions) == 0 &&
                       (message_->control || Known(recipient.substr(kFunctions.size())));
    in_analysis_ = reasons_ && channel == "analysis" && recipient.empty();
    at_ = scan_ + message_->text.size();
    scan_ = at_;
    if (calls) {
      BeginCall(recipient.substr(kFunctions.size()), {});
      return true;
    }
    if (in_analysis_ && !reasoning_.empty()) reasoning_spaces_ = "\n\n";
    if (!in_analysis_) {
      if (!content_.empty()) EmitContent("\n\n");
      if (!recipient.empty()) EmitContent("to=" + recipient + "\n");  // a call that nobody can take
    }
    state_ = State::HarmonyBody;
    return true;
  }
  if (header && !final_ && scan_ - at_ < kMaxHeader) return false;
  // What follows is content. Goes past a marker, so that it does not start a header again.
  in_analysis_ = false;
  if (Test(text_at, *channel_) == Match::Yes) {
    if (SpanAt(text_at) == nullptr) EmitContent(channel_->text);
    at_ = text_at + channel_->text.size();
  }
  scan_ = at_;
  state_ = State::HarmonyBody;
  return true;
}

bool ChatReply::StepHarmonyBody() {
  const auto take = [&] {
    const std::string_view text = std::string_view(buffer_).substr(at_, scan_ - at_);
    if (in_analysis_) {
      EmitReasoning(text);
    } else {
      EmitContent(text);
    }
    at_ = scan_;
  };
  for (scan_ = std::max(scan_, at_); scan_ < buffer_.size(); ++scan_) {
    bool partial = false;
    for (const Marker* m : message_end_) {
      const Match match = Test(scan_, *m);
      partial = partial || match == Match::Partial;
      if (match != Match::Yes) continue;
      take();
      reasoning_spaces_.clear();
      if (m != start_ && m != channel_) at_ += m->text.size();
      scan_ = at_;
      state_ = State::HarmonyEnd;
      return true;
    }
    if (partial) break;
    if (const Span* span = SpanAt(scan_)) {
      take();
      at_ = span->end;
      scan_ = at_ - 1u;
    }
  }
  take();
  return false;
}

// Between Harmony messages.
bool ChatReply::StepHarmonyEnd() {
  at_ += CountSpaces(std::string_view(buffer_).substr(at_));
  scan_ = at_;
  if (at_ == buffer_.size()) return false;
  const Match start = Test(at_, *start_);
  const Match channel = Test(at_, *channel_);
  if (start == Match::Partial || channel == Match::Partial) return false;
  if (start == Match::Yes) at_ += start_->text.size();
  scan_ = at_;
  in_analysis_ = false;
  state_ = start == Match::Yes || channel == Match::Yes ? State::HarmonyHeader : State::HarmonyBody;
  return true;
}

void ChatReply::AfterCall() {
  leading_ = true;
  drop_leading_ = true;
  in_object_ = false;
  in_list_ = false;
  scan_ = at_;
  in_analysis_ = false;
  state_ = harmony_ ? State::HarmonyBody : State::Content;
}

void ChatReply::EmitContent(std::string_view text) {
  if (text.empty()) return;
  if (leading_) {
    size_t n = CountSpaces(text);
    // Llama separates calls with a semicolon.
    while (format_ == ReplyFormat::Llama && !calls_.empty() && n < text.size() && (text[n] == ';' || text[n] == ',')) {
      n += 1u + CountSpaces(text.substr(n + 1u));
    }
    held_ += text.substr(0, n);
    text.remove_prefix(n);
    if (text.empty()) return;
    leading_ = false;
    if (drop_leading_) held_.erase(0, CountSpaces(held_));
    held_ += text;
    text = held_;
  }
  content_ += text;
  delta_.content += text;
  held_.clear();
}

void ChatReply::EmitReasoning(std::string_view text) {
  // Spaces at the end only count if more follows.
  size_t end = text.size();
  while (end > 0 && IsSpace(text[end - 1u])) --end;
  if (end > 0) {
    reasoning_spaces_ += text.substr(0, end);
    reasoning_ += reasoning_spaces_;
    delta_.reasoning += reasoning_spaces_;
    reasoning_spaces_.clear();
  }
  reasoning_spaces_ += text.substr(end);
}

void ChatReply::BeginCall(std::string name, std::string id) {
  held_.clear();
  if (id.empty()) id = NewId();
  calls_.push_back({std::move(id), std::move(name), {}});
  delta_.calls.emplace_back(calls_.size() - 1u, calls_.back());
  json_ = JsonStream();
  state_ = State::Arguments;
}

void ChatReply::EmitArguments(std::string_view text) {
  if (text.empty()) return;
  calls_.back().arguments += text;
  if (delta_.calls.empty() || delta_.calls.back().first != calls_.size() - 1u) {
    delta_.calls.emplace_back(calls_.size() - 1u, ReplyCall{});
  }
  delta_.calls.back().second.arguments += text;
}

// 9 letters and digits, as Mistral's templates want.
std::string ChatReply::NewId() {
  constexpr std::string_view kChars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  id_state_ += 0x9E3779B97F4A7C15u;  // SplitMix64
  uint64_t x = id_state_;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9u;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBu;
  x ^= x >> 31;
  std::string id;
  for (int i = 0; i < 9; ++i, x /= kChars.size()) id += kChars[x % kChars.size()];
  return id;
}

Json ChatReply::Message() const {
  Json out;
  out.Set("role", Json::String("assistant"));
  if (!reasoning_.empty()) out.Set("reasoning_content", Json::String(reasoning_));
  out.Set("content", Json::String(content_));
  if (!calls_.empty()) {
    Json list;
    list.type = Json::Type::Array;
    for (const ReplyCall& call : calls_) list.array.push_back(CallJson(call, true));
    out.Set("tool_calls", std::move(list));
  }
  return out;
}

}  // namespace litenpu::llm
