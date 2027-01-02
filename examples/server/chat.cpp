// /v1/chat/completions and /apply-template.
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "server/api.hpp"
#include "server/content_grammar.hpp"
#include "server/json_fields.hpp"

namespace litenpu::server {

namespace {

class ChatWriter final : public ReplyWriter {
 public:
  ChatWriter(xpcom::ComPtr<IModel> model, const std::string& model_name, xpcom::ComPtr<IChatReplyParser> parser,
             const std::vector<std::string>& stops, bool logprobs, bool stream)
      : ReplyWriter(model_name, 1, "chatcmpl-", stream ? "chat.completion.chunk" : "chat.completion"),
        model_(std::move(model)),
        parser_(std::move(parser)),
        stops_(stops),
        logprobs_(logprobs),
        reasoning_(stops),
        content_(stops) {}

  std::string Chunk(const ReplyEvent& event) override {
    std::string out;
    if (!started_) {
      started_ = true;
      Json delta;
      delta.Set("role", Json::String("assistant"));
      delta.Set("content", Json::String(""));
      out += Send(std::move(delta), nullptr);
    }
    std::vector<int32_t> ids;
    for (const TokenInfo& token : event.tokens) {
      ids.push_back(token.id);
      if (logprobs_) new_logprobs_.array.push_back(Logprob(token));
    }
    xpcom::ComPtr<xpcom::IBuffer> delta;
    if (!ids.empty()) Check(parser_->AddTokens(Int32Slice(ids.data(), ids.size()), delta.Put()));
    out += SendDelta(delta.Get(), false);
    if (event.finish == FinishReason::None) return out;

    xpcom::ComPtr<xpcom::IBuffer> rest;
    xpcom::ComPtr<xpcom::IBuffer> message;
    Check(parser_->Finish(rest.Put(), message.Put()));
    out += SendDelta(rest.Get(), true);
    message_ = ReadJson(message.Get());
    if (!stops_.empty()) {
      // The parser works on whole tokens, so its texts can go on after a stop string.
      for (const auto& [name, text] : {std::pair{"reasoning_content", &all_reasoning_}, std::pair{"content", &all_content_}}) {
        const Json* had = message_.Find(name);
        if (had != nullptr && had->IsString()) message_.Set(name, Json::String(*text));
      }
    }
    const Json* calls = message_.Find("tool_calls");
    const bool has_calls = calls != nullptr && !calls->array.empty();
    finish_ = has_calls && event.finish == FinishReason::Stop ? "tool_calls" : FinishName(event.finish);
    Close(event);
    Json last;
    last.type = Json::Type::Object;
    return out + Send(std::move(last), finish_);
  }

  std::string Whole() const override {
    Json choice;
    choice.Set("index", Int(0));
    choice.Set("message", message_);
    choice.Set("logprobs", Logprobs(all_logprobs_));
    choice.Set("finish_reason", Json::String(finish_));
    Json list = Array();
    list.array.push_back(std::move(choice));
    return llm::JsonToString(Around(std::move(list), true));
  }

 private:
  static void Check(xpcom::Result hr) {
    if (xpcom::Failed(hr)) throw ApiError{500, std::string("cannot read the reply: ") + xpcom::ResultToString(hr)};
  }

  static Json ReadJson(xpcom::IBuffer* buffer) {
    Json j;
    std::string error;
    if (buffer != nullptr && !llm::ParseJson(buffer->ToString(), j, error)) throw ApiError{500, "cannot read the reply: " + error};
    return j;
  }

  // What can be sent of the parser's news. Text before a tool call is final when the call begins, and so is reasoning
  // when the answer does.
  std::string SendDelta(xpcom::IBuffer* buffer, bool last) {
    const Json in = ReadJson(buffer);
    const Json* reasoning = Field(in, "reasoning_content");
    const Json* content = Field(in, "content");
    const Json* calls = Field(in, "tool_calls");
    Json out;
    const auto add = [&](const char* name, const Json* text, TextStream& stream, bool flush, std::string& all) {
      std::string ready;
      if (text != nullptr && !stream.Stopped()) ready = stream.Append(text->string);
      if (flush) ready += stream.Finish();
      if (ready.empty()) return;
      all += ready;
      out.Set(name, Json::String(ready));
    };
    add("reasoning_content", reasoning, reasoning_, last || content != nullptr || calls != nullptr, all_reasoning_);
    add("content", content, content_, last || calls != nullptr, all_content_);
    if (calls != nullptr) out.Set("tool_calls", *calls);
    return out.IsObject() ? Send(std::move(out), nullptr) : std::string();
  }

  std::string Send(Json delta, const char* finish) {
    Json choice;
    choice.Set("index", Int(0));
    choice.Set("delta", std::move(delta));
    choice.Set("logprobs", Logprobs(new_logprobs_));
    for (Json& j : new_logprobs_.array) all_logprobs_.array.push_back(std::move(j));
    new_logprobs_.array.clear();
    choice.Set("finish_reason", finish == nullptr ? Json{} : Json::String(finish));
    Json list = Array();
    list.array.push_back(std::move(choice));
    return Event(Around(std::move(list), false));
  }

  Json Logprobs(const Json& tokens) const {
    Json out;
    if (!logprobs_) return out;
    out.Set("content", tokens);
    out.Set("refusal", Json{});
    return out;
  }

  Json TokenJson(int32_t id, float logprob) const {
    xpcom::ComPtr<xpcom::IBuffer> piece;
    const std::string text = xpcom::Succeeded(model_->TokenToPiece(id, piece.Put())) ? piece->ToString() : std::string();
    Json bytes = Array();
    for (const char c : text) bytes.array.push_back(Int(static_cast<unsigned char>(c)));
    Json out;
    out.Set("token", Json::String(ToValidUtf8(text)));
    out.Set("logprob", Number(std::isfinite(logprob) ? std::max(logprob, -9999.0f) : -9999.0f));  // JSON has no other
    out.Set("bytes", std::move(bytes));
    return out;
  }

  Json Logprob(const TokenInfo& token) const {
    Json top = Array();
    for (const auto& [id, logprob] : token.top) top.array.push_back(TokenJson(id, logprob));
    Json out = TokenJson(token.id, token.logprob);
    out.Set("top_logprobs", std::move(top));
    return out;
  }

  const xpcom::ComPtr<IModel> model_;
  const xpcom::ComPtr<IChatReplyParser> parser_;
  const std::vector<std::string> stops_;
  const bool logprobs_;
  TextStream reasoning_, content_;
  std::string all_reasoning_, all_content_;
  Json new_logprobs_ = Array(), all_logprobs_ = Array();
  Json message_;
  const char* finish_ = "";
  bool started_ = false;
};

bool IsStrict(const Json& tool) {
  bool strict = false;
  Read(*tool.Find("function"), "strict", strict);
  return strict;
}

std::string NameOf(const Json& tool) { return tool.Find("function")->Find("name")->string; }

}  // namespace

struct Api::Chat {
  std::string messages;
  std::string tools;       // for the prompt
  std::string variables;
  bool thinking = true;
  bool add_generation_prompt = true;
  Json callable = Array();  // the tools that the reply can call
  ToolChoice choice = ToolChoice::Auto;
  bool single_call = false;
};

Api::Chat Api::ReadChat(const Json& request) const {
  Chat out;
  const Json* messages = Field(request, "messages");
  if (messages == nullptr || !messages->IsArray() || messages->array.empty()) {
    Refuse("messages has to be a list with at least one message");
  }
  for (const Json& m : messages->array) {
    const Json* role = m.Find("role");
    if (role == nullptr || !role->IsString()) Refuse("each message has to be an object with a role");
    const Json* content = Field(m, "content");
    if (content == nullptr || !content->IsArray()) continue;
    // Some templates just leave out what they don't know.
    for (const Json& part : content->array) {
      const Json* type = part.Find("type");
      if (type == nullptr || type->string != "text") Refuse("a message can only have parts of the type text");
    }
  }
  out.messages = llm::JsonToString(*messages);

  Json variables;
  variables.type = Json::Type::Object;
  if (const Json* v = Field(request, "chat_template_kwargs")) {
    if (!v->IsObject()) Refuse("chat_template_kwargs has to be an object");
    variables = *v;
  }
  if (const Json* effort = Field(request, "reasoning_effort")) {
    if (!effort->IsString()) Refuse("reasoning_effort has to be a string");
    if (effort->string == "none") {
      out.thinking = false;
    } else if (variables.Find("reasoning_effort") == nullptr) {
      variables.Set("reasoning_effort", *effort);
    }
  }
  Read(variables, "enable_thinking", out.thinking);
  Read(request, "add_generation_prompt", out.add_generation_prompt);
  if (!variables.object.empty()) out.variables = llm::JsonToString(variables);

  const Json* tools = Field(request, "tools");
  if (tools != nullptr && !tools->IsArray()) Refuse("tools has to be a list");
  const bool has_tools = tools != nullptr && !tools->array.empty();
  if (has_tools) {
    for (const Json& tool : tools->array) {
      const Json* type = tool.Find("type");
      const Json* function = tool.Find("function");
      const Json* name = function != nullptr ? function->Find("name") : nullptr;
      if (type == nullptr || type->string != "function" || name == nullptr || !name->IsString()) {
        Refuse("each tool has to be an object such as {\"type\": \"function\", \"function\": {\"name\": \"f\"}}");
      }
    }
    out.tools = llm::JsonToString(*tools);
    out.callable = *tools;
  }
  if (const Json* choice = Field(request, "tool_choice")) {
    const Json* function = choice->Find("function");
    const Json* name = function != nullptr ? function->Find("name") : nullptr;
    if (name != nullptr && name->IsString()) {
      auto& list = out.callable.array;
      list.erase(std::remove_if(list.begin(), list.end(), [&](const Json& t) { return NameOf(t) != name->string; }), list.end());
      if (list.empty()) Refuse("tool_choice: there is no tool with the name " + name->string);
      out.choice = ToolChoice::Required;
    } else if (choice->string == "required") {
      if (!has_tools) Refuse("tool_choice is required, but there are no tools");
      out.choice = ToolChoice::Required;
    } else if (choice->string == "none") {
      // If they stay in the prompt, as in llama-server, models often write calls anyway, which would then be text.
      out.tools.clear();
      out.callable = Array();
    } else if (choice->string != "auto") {
      Refuse("tool_choice has to be auto, none, required or {\"type\": \"function\", \"function\": {\"name\": \"f\"}}");
    }
  }
  bool parallel = true;
  Read(request, "parallel_tool_calls", parallel);
  out.single_call = !parallel;
  return out;
}

std::vector<int32_t> Api::Format(const Chat& chat, std::string* text) const {
  ChatFormatParams params{};
  params.add_generation_prompt = chat.add_generation_prompt ? 1u : 0u;
  params.enable_thinking = chat.thinking ? 1u : 0u;
  params.messages_json = chat.messages;
  params.tools_json = chat.tools;
  params.variables_json = chat.variables;
  params.template_source = options_.chat_template;
  std::vector<int32_t> tokens;
  std::string error;
  const xpcom::Result hr = sdk::FormatChatExToVector(model_.Get(), params, tokens, &error, text);
  if (hr == xpcom::Result::ErrOutOfMemory) throw std::bad_alloc();
  if (hr == xpcom::Result::ErrNotFound) {
    Refuse("this model has no chat template. Use /v1/completions, or start the server with --chat-template-file");
  }
  if (xpcom::Failed(hr)) Refuse(error.empty() ? std::string("cannot use the messages: ") + xpcom::ResultToString(hr) : error);
  return tokens;
}

xpcom::ComPtr<ISampler> Api::MakeToolGrammar(const Chat& chat, const ChatReplyParams& reply) const {
  xpcom::Result hr = xpcom::Result::Ok;
  std::string error;
  const auto make = [&](const ChatReplyParams& tools, bool ignore) {
    SamplerParams p{};
    p.tool_calls = &tools;
    p.tool_choice = chat.choice;
    p.single_tool_call = chat.single_call ? 1u : 0u;
    p.ignore_unsupported_schema_keywords = ignore ? 1u : 0u;
    return sdk::CreateGrammar(model_.Get(), p, &hr, &error);
  };
  if (auto grammar = make(reply, false)) return grammar;

  // Something can't be enforced. That is an error for strict tools only, as many clients send such schemas without
  // knowing. One value counts for all tools, so look at each alone.
  std::vector<std::string> ignored;
  for (const Json& tool : chat.callable.array) {
    Json list = Array();
    list.array.push_back(tool);
    const std::string text = llm::JsonToString(list);
    ChatReplyParams one = reply;
    one.tools_json = text;
    if (make(one, false)) continue;
    if (IsStrict(tool)) RefuseGrammar(hr, error);
    ignored.push_back(error);
  }
  auto grammar = make(reply, true);
  if (!grammar) RefuseGrammar(hr, error);
  for (const std::string& what : ignored) Log("Ignored, as the tool is not strict: " + what);
  return grammar;
}

CompletionRequest Api::ParseChat(const std::string& body) const {
  const std::lock_guard<std::mutex> lock(parsing_);
  const Json request = Parse(body);
  RefuseFields(request, {"functions", "function_call", "audio", "web_search_options", "continue_final_message"});
  if (const Json* v = Field(request, "modalities")) {
    for (const std::string& kind : ReadStrings(*v, "modalities")) {
      if (kind != "text") Refuse("modalities can only be text");
    }
  }
  CompletionRequest out;
  Job job = ReadJob(request, out);
  job.with_tokens = true;
  bool logprobs = false;
  uint32_t top_logprobs = 0;
  Read(request, "logprobs", logprobs);
  Read(request, "top_logprobs", top_logprobs);
  if (top_logprobs > 20u) Refuse("top_logprobs can be at most 20");
  if (top_logprobs > 0u && !logprobs) Refuse("top_logprobs needs \"logprobs\": true");
  if (logprobs) job.top_logprobs = static_cast<int>(top_logprobs);

  ChatReplyParams reply{};
  if (const Json* v = Field(request, "reasoning_format")) {
    if (v->string == "none") {
      reply.reasoning_format = ChatReasoningFormat::None;
    } else if (v->string != "auto" && v->string != "deepseek") {
      Refuse("reasoning_format has to be auto, deepseek or none");
    }
  }

  const Chat chat = ReadChat(request);
  SetPrompt(job, Format(chat, nullptr), ReadSampling(request));
  reply.template_source = options_.chat_template;
  reply.prompt_tokens = Int32Slice(job.prompt.data(), job.prompt.size());
  const std::string callable = chat.callable.array.empty() ? std::string() : llm::JsonToString(chat.callable);
  reply.tools_json = callable;
  if (auto grammar = ReadTextGrammar(request)) {
    if (!callable.empty()) Refuse("a grammar or response_format can't be combined with tools, unless tool_choice is none");
    job.grammar = xpcom::MakeCom<ContentGrammar>(model_.Get(), vocabulary_, std::move(grammar), options_.chat_template,
                                                 reply.reasoning_format, job.prompt, ToTokens("x", 0), ToTokens("assistant", 0));
  } else if (!callable.empty()) {
    job.grammar = MakeToolGrammar(chat, reply);
  }
  xpcom::Result hr = xpcom::Result::Ok;
  auto parser = sdk::CreateReplyParser(model_.Get(), reply, &hr);
  if (!parser) throw ApiError{500, std::string("cannot read replies: ") + xpcom::ResultToString(hr)};
  out.writer = std::make_shared<ChatWriter>(model_, options_.model_name, std::move(parser), job.stops, logprobs, out.stream);
  out.jobs.push_back(std::move(job));
  return out;
}

std::string Api::ApplyTemplate(const std::string& body) const {
  const std::lock_guard<std::mutex> lock(parsing_);
  std::string text;
  const std::vector<int32_t> tokens = Format(ReadChat(Parse(body)), &text);
  // /v1/completions adds the start token, so the text must not have it too.
  if (info_.add_bos_token && !tokens.empty() && tokens[0] == info_.bos_token_id) {
    const std::string start = PieceOf(tokens[0]);
    if (text.compare(0, start.size(), start) == 0) text.erase(0, start.size());
  }
  Json out;
  out.Set("prompt", Json::String(ToValidUtf8(text)));
  return llm::JsonToString(out);
}

}  // namespace litenpu::server
