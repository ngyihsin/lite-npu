#include "llm/chat_prompt.hpp"

#include <chrono>
#include <ctime>
#include <utility>
#include <vector>

namespace litenpu::llm {

namespace {

constexpr std::string_view kProbe = "LITENPU_PROBE";

Json Message(std::string_view role, Json content) {
  Json m;
  m.Set("role", Json::String(role));
  m.Set("content", std::move(content));
  return m;
}

Json Parts(std::string_view text, std::string_view type = "text") {
  Json part;
  part.Set("type", Json::String(type));
  part.Set(type, Json::String(text));
  Json parts;
  parts.type = Json::Type::Array;
  parts.array.push_back(std::move(part));
  return parts;
}

// Joins the text parts of a message with line ends.
bool JoinParts(const Json& parts, Json& out, std::string& error) {
  std::string text;
  for (const Json& part : parts.array) {
    const Json* type = part.Find("type");
    const Json* value = part.Find("text");
    if (type == nullptr || type->string != "text" || value == nullptr || !value->IsString()) {
      error = "only text is supported in the content of a message";
      return false;
    }
    if (!text.empty()) text += '\n';
    text += value->string;
  }
  out = Json::String(text);
  return true;
}

void Trim(Json& text) {
  constexpr std::string_view kSpaces = " \t\r\n\f\v";
  const size_t begin = text.string.find_first_not_of(kSpaces);
  text.string = begin == std::string::npos ? std::string()
                                           : text.string.substr(begin, text.string.find_last_not_of(kSpaces) - begin + 1u);
}

// Templates want the arguments of a tool call as an object, or as JSON text. OpenAI's API has them as text.
void PrepareArguments(Json& arguments) {
  if (arguments.IsString()) {
    Json parsed;
    std::string error;
    if (!ParseJson(arguments.string, parsed, error) || !parsed.IsObject()) return;
    parsed.string = std::move(arguments.string);
    arguments = std::move(parsed);
  } else if (arguments.IsObject()) {
    arguments.string = JsonToString(arguments);
  } else {
    return;
  }
  arguments.has_text = true;
}

}  // namespace

bool ChatPrompt::Init(std::string_view source, std::string_view bos, std::string_view eos, std::string& error) {
  bos_ = bos;
  eos_ = eos;
  if (!template_.Parse(source, error)) return false;
  takes_developer_ = source.find("<|channel|>") != std::string_view::npos;
  trims_content_ = source.find("You have access to the following functions in JSONSchema format") != std::string_view::npos;

  // Tries short conversations to see which kinds of content come out as text.
  const auto shows = [&](std::vector<Json> messages) {
    Json list;
    list.type = Json::Type::Array;
    list.array = std::move(messages);
    ChatPromptRequest request;
    jinja::Text out;
    std::string ignored;
    if (!RenderPrepared(std::move(list), request, out, ignored)) return false;
    const std::string& text = out.Bytes();
    // A list that is printed as it is does not count.
    const size_t at = text.find(kProbe);
    return at != std::string::npos && text.find("'text'") == std::string::npos &&
           text.find("\"text\"") == std::string::npos && (at < 2u || (text.compare(at - 2u, 2, " '") != 0 &&
                                                                       text.compare(at - 2u, 2, " \"") != 0));
  };
  takes_parts_ = shows({Message("user", Parts(kProbe))});
  takes_text_ = shows({Message("user", Json::String(kProbe))}) || !takes_parts_;
  const auto content = [&](std::string_view text) { return takes_text_ ? Json::String(text) : Parts(text); };
  takes_system_ = shows({Message("system", content(kProbe)), Message("user", content("Hi"))});

  // Tries where the reasoning goes in a reply. Many templates only show it in one with tool calls, or in the last one.
  Json call;
  ParseJson(R"({"id": "abcdefghi", "type": "function", "function": {"name": "f"}})", call, error);
  Json arguments;
  arguments.type = Json::Type::Object;
  arguments.string = "{}";
  arguments.has_text = true;
  call.object.back().second.Set("arguments", arguments);
  Json calls;
  calls.type = Json::Type::Array;
  calls.array.push_back(std::move(call));
  Json result = Message("tool", content(kProbe));
  result.Set("tool_call_id", Json::String("abcdefghi"));
  result.Set("name", Json::String("f"));
  const auto shows_reply = [&](std::string_view field, std::string_view value, std::string_view text, bool with_calls) {
    Json reply = Message("assistant", content(text));
    if (field == "part") {
      reply.Set("content", Parts(value, "thinking"));
    } else if (!field.empty()) {
      reply.Set(field, Json::String(value));
    }
    std::vector<Json> messages = {Message("user", content("Hi")), std::move(reply)};
    if (with_calls) {
      messages[1].Set("tool_calls", calls);
      messages.push_back(result);
      if (value == kProbe) messages[2].Set("content", content("ok"));
    }
    return shows(std::move(messages));
  };
  for (const std::string_view field : {"reasoning_content", "reasoning", "thinking", "part"}) {
    const std::string_view word = field == "part" ? std::string_view("thinking") : field;
    if (source.find(word) == std::string_view::npos) continue;
    const bool with_calls = shows_reply(field, kProbe, "", true);
    if (!with_calls && !shows_reply(field, kProbe, "a", false)) continue;
    if (field == "part") {
      reasoning_is_part_ = true;
      break;
    }
    if (field != "reasoning_content") reasoning_field_ = field;
    reasoning_or_content_ = with_calls && !shows_reply(field, kProbe, "a", true);
    needs_reasoning_ = shows_reply(field, "", "", true) && !shows_reply("", "", "", true);
    break;
  }
  error.clear();
  return true;
}

bool ChatPrompt::Prepare(Json& messages, std::string& error) const {
  if (!messages.IsArray() || messages.array.empty()) {
    error = "messages must be a list with at least one message";
    return false;
  }
  for (Json& m : messages.array) {
    const Json* role = m.Find("role");
    if (role == nullptr || !role->IsString()) {
      error = "a message has no role";
      return false;
    }
    if (role->string == "developer" && !takes_developer_) m.Set("role", Json::String("system"));

    const Json* given = m.Find("content");
    Json content = given != nullptr ? *given : Json{};
    if (content.type == Json::Type::Null) content = Json::String("");
    if (content.IsArray() && !takes_parts_) {
      Json joined;
      if (!JoinParts(content, joined, error)) return false;
      content = std::move(joined);
    } else if (content.IsString() && !takes_text_) {
      content = Parts(content.string);
    } else if (!content.IsString() && !content.IsArray()) {
      error = "the content of a message must be a string or a list";
      return false;
    }
    if (trims_content_) {
      Trim(content);
      for (Json& part : content.array) {
        for (auto& [name, value] : part.object) {
          if (name == "text") Trim(value);
        }
      }
    }
    if (role->string == "assistant") {
      const Json* calls = m.Find("tool_calls");
      const bool has_calls = calls != nullptr && !calls->array.empty();
      const std::string field = reasoning_field_.empty() ? "reasoning_content" : reasoning_field_;
      const Json* found = m.Find("reasoning_content");
      const std::string reasoning = found != nullptr ? found->string : std::string();
      const bool has_content = !content.string.empty() || !content.array.empty();
      if (reasoning_is_part_) {
        if (!reasoning.empty()) {
          if (content.IsString()) content = content.string.empty() ? Json{} : Parts(content.string);
          Json parts = Parts(reasoning, "thinking");
          for (Json& part : content.array) parts.array.push_back(std::move(part));
          content = std::move(parts);
        }
      } else if (has_calls && has_content && reasoning_or_content_) {
        for (auto& [name, value] : m.object) {
          if (name == field) value = Json::String("");
        }
      } else if (const Json* own = m.Find(field); own == nullptr ? needs_reasoning_ || !reasoning.empty()
                                                                 : own->type == Json::Type::Null && needs_reasoning_) {
        m.Set(field, Json::String(reasoning));
      }
    }
    m.Set("content", std::move(content));

    for (auto& [key, calls] : m.object) {
      if (key != "tool_calls") continue;
      for (Json& call : calls.array) {
        for (auto& [name, function] : call.object) {
          if (name != "function") continue;
          for (auto& [field, value] : function.object) {
            if (field == "arguments") PrepareArguments(value);
          }
        }
      }
    }
  }
  if (takes_system_) return true;

  // Puts system messages at the start of the message that follows.
  std::vector<Json> kept;
  std::string system;
  bool has_system = false;
  for (Json& m : messages.array) {
    Json content = *m.Find("content");
    if (content.IsArray()) {
      Json joined;
      if (!JoinParts(content, joined, error)) return false;
      content = std::move(joined);
    }
    if (m.Find("role")->string == "system") {
      if (has_system) system += '\n';
      system += content.string;
      has_system = true;
      continue;
    }
    if (has_system) {
      const std::string text = system + "\n" + content.string;
      if (m.Find("role")->string == "user") {
        m.Set("content", takes_text_ ? Json::String(text) : Parts(text));
      } else {
        kept.push_back(Message("user", takes_text_ ? Json::String(system) : Parts(system)));
      }
      system.clear();
      has_system = false;
    }
    kept.push_back(std::move(m));
  }
  if (has_system) kept.push_back(Message("user", takes_text_ ? Json::String(system) : Parts(system)));
  messages.array = std::move(kept);
  return true;
}

bool ChatPrompt::Render(const ChatPromptRequest& request, jinja::Text& out, std::string& error) const {
  if (request.tools.type != Json::Type::Null && !request.tools.IsArray()) {
    error = "tools must be a list";
    return false;
  }
  if (request.variables.type != Json::Type::Null && !request.variables.IsObject()) {
    error = "the variables must be an object";
    return false;
  }
  Json messages = request.messages;
  return Prepare(messages, error) && RenderPrepared(std::move(messages), request, out, error);
}

bool ChatPrompt::RenderPrepared(Json messages,
                                const ChatPromptRequest& request,
                                jinja::Text& out,
                                std::string& error) const {
  std::vector<jinja::Variable> variables;
  variables.push_back({"messages", std::move(messages), false});
  variables.push_back({"enable_thinking", Json::Bool(request.enable_thinking), false});
  // Left undefined otherwise, because some templates only ask whether these are defined.
  if (request.add_generation_prompt) variables.push_back({"add_generation_prompt", Json::Bool(true), false});
  if (!request.tools.array.empty()) variables.push_back({"tools", request.tools, false});
  // Some templates use these for the date, and an old one if they are missing.
  for (const auto& [name, format] : {std::pair{"date_string", "%d %b %Y"}, std::pair{"datetime", "%b %d %Y"}}) {
    variables.push_back({name, Json::String(jinja::FormatTime(request.local_time, format)), true});
  }
  for (const auto& [name, value] : request.variables.object) variables.push_back({name, value, false});
  variables.push_back({"bos_token", Json::String(bos_), true});
  variables.push_back({"eos_token", Json::String(eos_), true});
  return template_.Render(variables, request.local_time, out, error);
}

int64_t LocalTime() {
  const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm{};
#if defined(_WIN32)
  if (localtime_s(&tm, &now) != 0) return static_cast<int64_t>(now);
#else
  if (localtime_r(&now, &tm) == nullptr) return static_cast<int64_t>(now);
#endif
  const int64_t years = tm.tm_year - 1;  // whole years since 1900, up to the last one
  // 25567 days from 1900 to 1970. 1900 was no leap year.
  const int64_t days = int64_t{tm.tm_year} * 365 + years / 4 + tm.tm_yday - 25567;
  return ((days * 24 + tm.tm_hour) * 60 + tm.tm_min) * 60 + tm.tm_sec;
}

}  // namespace litenpu::llm
