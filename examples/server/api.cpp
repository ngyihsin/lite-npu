#include "server/api.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <random>
#include <utility>

#include "server/json_fields.hpp"

namespace litenpu::server {

namespace {

class CompletionWriter final : public ReplyWriter {
 public:
  CompletionWriter(const std::string& model_name, size_t n_choices)
      : ReplyWriter(model_name, n_choices, "cmpl-", "text_completion"), choices_(n_choices) {}

  std::string Chunk(const ReplyEvent& event) override {
    Choice& c = choices_[event.choice];
    c.text += event.text;
    if (event.finish != FinishReason::None) {
      c.finish = event.finish;
      Close(event);
    }
    Json list = Array();
    list.array.push_back(ChoiceJson(event.choice, event.text, event.finish));
    return Event(Around(std::move(list), false));
  }

  std::string Whole() const override {
    Json list = Array();
    for (size_t i = 0; i < choices_.size(); ++i) {
      list.array.push_back(ChoiceJson(i, choices_[i].text, choices_[i].finish));
    }
    return llm::JsonToString(Around(std::move(list), true));
  }

 private:
  struct Choice {
    std::string text;
    FinishReason finish = FinishReason::None;
  };

  static Json ChoiceJson(size_t index, const std::string& text, FinishReason finish) {
    Json choice;
    choice.Set("text", Json::String(text));
    choice.Set("index", Int(static_cast<int64_t>(index)));
    choice.Set("logprobs", Json{});
    choice.Set("finish_reason", finish == FinishReason::None ? Json{} : Json::String(FinishName(finish)));
    return choice;
  }

  std::vector<Choice> choices_;
};

}  // namespace

std::string ErrorJson(int status, const std::string& message) {
  const char* type = status == 401   ? "authentication_error"
                     : status == 403 ? "permission_error"
                     : status == 404 ? "not_found_error"
                     : status == 503 ? "unavailable_error"
                     : status < 500  ? "invalid_request_error"
                                     : "server_error";
  Json error;
  error.Set("code", Int(status));
  error.Set("message", Json::String(ToValidUtf8(message)));
  error.Set("type", Json::String(type));
  Json out;
  out.Set("error", std::move(error));
  return llm::JsonToString(out);
}

std::unique_ptr<Api> Api::Create(IModel* model, ApiOptions options, uint32_t slot_tokens, size_t capacity,
                                 std::string& error) {
  std::unique_ptr<Api> api(new Api());
  api->model_ = xpcom::ComPtr<IModel>(model);
  api->options_ = std::move(options);
  api->slot_tokens_ = slot_tokens;
  api->capacity_ = capacity;
  api->created_ = Now();
  xpcom::Result hr = model->GetModelInfo(&api->info_);
  if (xpcom::Succeeded(hr)) api->vocabulary_ = xpcom::QueryInterface<IVocabularyExt>(model, &hr);
  // A wrong default would otherwise only show with the first request.
  if (xpcom::Succeeded(hr) && !tools::MakeSampler(model, api->options_.sampling, error)) hr = xpcom::Result::ErrInvalidArg;
  if (xpcom::Failed(hr)) {
    if (error.empty()) error = xpcom::ResultToString(hr);
    return nullptr;
  }
  uint32_t flags = 0;
  while (api->n_tokens_ < api->info_.vocab_size &&
         xpcom::Succeeded(api->vocabulary_->GetTokenFlags(static_cast<int32_t>(api->n_tokens_), &flags))) {
    if ((flags & kTokenEndsReply) != 0u) api->end_tokens_.push_back(static_cast<int32_t>(api->n_tokens_));
    ++api->n_tokens_;
  }
  return api;
}

std::vector<int32_t> Api::ToTokens(const std::string& text, uint32_t flags) const {
  TokenizeParams params{};
  params.flags = flags;
  xpcom::ComPtr<xpcom::IBuffer> buffer;
  const xpcom::Result hr = vocabulary_->TokenizeEx(text, &params, buffer.Put());
  if (xpcom::Failed(hr)) throw ApiError{500, std::string("cannot tokenize: ") + xpcom::ResultToString(hr)};
  std::vector<int32_t> tokens(buffer->Size() / sizeof(int32_t));
  if (!tokens.empty()) std::memcpy(tokens.data(), buffer->Data(), tokens.size() * sizeof(int32_t));
  return tokens;
}

int32_t Api::ReadToken(const Json& value, const char* name) const {
  const int64_t id = ReadInt(value, name);
  if (id < 0 || id >= int64_t{n_tokens_}) {
    Refuse(std::string(name) + ": the model has no token " + std::to_string(id) + ", only 0 to " +
           std::to_string(int64_t{n_tokens_} - 1));
  }
  return static_cast<int32_t>(id);
}

std::string Api::PieceOf(int32_t token) const {
  xpcom::ComPtr<xpcom::IBuffer> piece;
  if (xpcom::Failed(model_->TokenToPiece(token, piece.Put()))) return {};
  return piece->ToString();
}

tools::SamplingOptions Api::ReadSampling(const Json& request) const {
  tools::SamplingOptions s = options_.sampling;
  SamplerParams& p = s.params;
  Read(request, "temperature", p.temperature);
  Read(request, "dynatemp_range", p.dynatemp_range);
  Read(request, "dynatemp_exponent", p.dynatemp_exponent);
  Read(request, "top_k", p.top_k);
  Read(request, "top_p", p.top_p);
  Read(request, "min_p", p.min_p);
  Read(request, "typical_p", p.typical_p);
  Read(request, "top_n_sigma", p.top_n_sigma);
  Read(request, "min_keep", p.min_keep);
  Read(request, "xtc_probability", p.xtc_probability);
  Read(request, "xtc_threshold", p.xtc_threshold);
  Read(request, "repeat_penalty", p.repeat_penalty);
  Read(request, "repeat_last_n", p.repeat_last_n);
  Read(request, "frequency_penalty", p.frequency_penalty);
  Read(request, "presence_penalty", p.presence_penalty);
  Read(request, "dry_multiplier", p.dry_multiplier);
  Read(request, "dry_base", p.dry_base);
  Read(request, "dry_allowed_length", p.dry_allowed_length);
  Read(request, "dry_penalty_last_n", p.dry_last_n);
  if (const Json* v = Field(request, "dry_sequence_breakers")) s.dry_breakers = ReadStrings(*v, "dry_sequence_breakers");
  Read(request, "mirostat", s.mirostat);
  if (s.mirostat > 2u) Refuse("mirostat has to be 0, 1 or 2");
  Read(request, "mirostat_tau", p.mirostat_tau);
  Read(request, "mirostat_eta", p.mirostat_eta);

  int64_t seed = -1;
  if (const Json* v = Field(request, "seed")) seed = ReadInt(*v, "seed");
  p.seed = seed >= 0 ? static_cast<uint32_t>(seed) : std::random_device()();

  if (const Json* v = Field(request, "logit_bias")) {
    const char* form = "logit_bias has to be an object such as {\"42\": -100}, or a list such as [[42, -100]]";
    const auto add = [&](const Json& id, const Json& bias) {
      float value = 0.0f;
      if (bias.type == Json::Type::Bool && !bias.boolean) {
        value = -std::numeric_limits<float>::infinity();
      } else {
        Json one;
        one.Set("logit_bias", bias);
        if (Field(one, "logit_bias") == nullptr) Refuse(form);
        Read(one, "logit_bias", value);
      }
      s.logit_bias.push_back({ReadToken(id, "logit_bias"), value});
    };
    if (v->IsObject()) {
      for (const auto& [name, bias] : v->object) {
        Json id;
        std::string error;
        if (!llm::ParseJson(name, id, error) || id.type != Json::Type::Int) Refuse(form);
        add(id, bias);
      }
    } else if (v->IsArray()) {
      for (const Json& pair : v->array) {
        if (!pair.IsArray() || pair.array.size() != 2u) Refuse(form);
        add(pair.array[0], pair.array[1]);
      }
    } else {
      Refuse(form);
    }
  }
  bool ignore_end = false;
  Read(request, "ignore_eos", ignore_end);
  if (ignore_end) {
    for (const int32_t id : end_tokens_) s.logit_bias.push_back({id, -std::numeric_limits<float>::infinity()});
  }
  return s;
}

Job Api::ReadJob(const Json& request, CompletionRequest& out) const {
  // Saying nothing about fields that are not supported would be worse than an error. Values that change nothing are fine.
  for (const char* name : {"n", "best_of", "n_cmpl"}) {
    const Json* v = Field(request, name);
    if (v != nullptr && ReadInt(*v, name) != 1) Refuse(std::string(name) + " can only be 1");
  }
  RefuseFields(request, {"n_probs", "samplers", "images", "image_data", "echo", "suffix"});

  out.channel = std::make_shared<ReplyChannel>();
  Read(request, "stream", out.stream);
  if (const Json* options = Field(request, "stream_options")) {
    if (!options->IsObject()) Refuse("stream_options has to be an object");
    Read(*options, "include_usage", out.stream_usage);
  }

  Job job;
  job.channel = out.channel;
  job.max_tokens = options_.max_tokens;
  for (const char* name : {"n_predict", "max_tokens", "max_completion_tokens"}) {
    const Json* v = Field(request, name);
    if (v == nullptr) continue;
    const int64_t n = ReadInt(*v, name);
    if (n < -1) Refuse(std::string(name) + " is out of range");
    job.max_tokens = n < 0 ? 0xFFFFFFFFu : static_cast<uint32_t>(std::min<int64_t>(n, 0xFFFFFFFFll));
  }
  if (const Json* v = Field(request, "stop")) {
    job.stops = ReadStrings(*v, "stop");
    if (job.stops.size() > 64u) Refuse("there can be at most 64 stop strings");
    for (const std::string& stop : job.stops) {
      if (stop.empty()) Refuse("a stop string can't be empty");
    }
  }
  Read(request, "cache_prompt", job.reuse_cache);
  return job;
}

void Api::SetPrompt(Job& job, std::vector<int32_t> prompt, const tools::SamplingOptions& sampling) const {
  if (prompt.empty()) Refuse("prompt is empty");
  if (prompt.size() > slot_tokens_) {
    Refuse("the prompt has " + std::to_string(prompt.size()) + " tokens, but there is only room for " +
           std::to_string(slot_tokens_));
  }
  std::string error;
  job.sampler = tools::MakeSampler(model_.Get(), sampling, error);
  if (!job.sampler) Refuse(error);
  for (const int32_t id : prompt) {
    if (xpcom::Failed(job.sampler->Accept(id))) throw ApiError{500, "cannot prepare the sampler"};
  }
  job.prompt = std::move(prompt);
}

xpcom::ComPtr<ISampler> Api::ReadTextGrammar(const Json& request) const {
  const Json* grammar = Field(request, "grammar");
  if (grammar != nullptr && !grammar->IsString()) Refuse("grammar has to be a string");
  if (grammar != nullptr && grammar->string.empty()) grammar = nullptr;
  const Json* schema = Field(request, "json_schema");
  Json object;
  bool strict = true;
  if (const Json* format = Field(request, "response_format")) {
    const Json* type = format->Find("type");
    const std::string kind = type != nullptr ? type->string : std::string();
    const Json* given = nullptr;
    if (kind == "json_schema") {
      const Json* around = Field(*format, "json_schema");
      given = around != nullptr ? Field(*around, "schema") : nullptr;
      if (given == nullptr) Refuse("response_format.json_schema.schema is missing");
      Read(*around, "strict", strict);
    } else if (kind == "json_object") {
      given = Field(*format, "schema");
      if (given == nullptr) {
        object.Set("type", Json::String("object"));
        given = &object;
      }
    } else if (kind != "text") {
      Refuse("the type of response_format has to be text, json_object or json_schema");
    }
    if (given != nullptr && schema != nullptr) Refuse("json_schema and response_format can't be combined");
    if (given != nullptr) schema = given;
  }
  if (grammar == nullptr && schema == nullptr) return nullptr;
  if (grammar != nullptr && schema != nullptr) Refuse("a grammar and a JSON schema can't be combined");

  xpcom::Result hr = xpcom::Result::Ok;
  std::string error;
  if (grammar != nullptr) {
    auto sampler = sdk::CreateGrammar(model_.Get(), grammar->string, &hr, &error);
    if (!sampler) RefuseGrammar(hr, error);
    return sampler;
  }
  const std::string text = llm::JsonToString(*schema);
  auto sampler = sdk::CreateJsonGrammar(model_.Get(), text, &hr, &error);
  if (sampler) return sampler;
  auto lenient = sdk::CreateJsonGrammar(model_.Get(), text, nullptr, nullptr, true);
  if (!lenient) RefuseGrammar(hr, error);
  if (strict) {
    Refuse(error + ". To ignore such keywords, use response_format with a json_schema that has \"strict\": false. The reply "
                   "may then break them.");
  }
  Log("Ignored in response_format: " + error);
  return lenient;
}

CompletionRequest Api::ParseCompletion(const std::string& body) const {
  const std::lock_guard<std::mutex> lock(parsing_);
  const Json request = Parse(body);
  RefuseFields(request, {"logprobs"});
  CompletionRequest out;
  const Job common = ReadJob(request, out);
  const tools::SamplingOptions sampling = ReadSampling(request);

  const Json* prompt = Field(request, "prompt");
  if (prompt == nullptr) Refuse("prompt is missing");
  const auto is_tokens = [](const Json& v) {
    return v.IsArray() && !v.array.empty() && !v.array[0].IsString() && !v.array[0].IsArray();
  };
  std::vector<const Json*> prompts = {prompt};
  if (prompt->IsArray() && !is_tokens(*prompt)) {
    prompts.clear();
    for (const Json& p : prompt->array) prompts.push_back(&p);
  }
  if (prompts.empty()) Refuse("prompt is empty");
  if (prompts.size() > capacity_) {
    Refuse("there can be at most " + std::to_string(capacity_) + " prompts in a request");
  }
  for (const Json* p : prompts) {
    Job job = common;
    job.choice = out.jobs.size();
    std::vector<int32_t> tokens;
    if (p->IsString()) {
      tokens = ToTokens(p->string, kTokenizeAddStart | kTokenizeControlTokens);
    } else if (is_tokens(*p)) {
      for (const Json& id : p->array) tokens.push_back(ReadToken(id, "prompt"));
    } else {
      Refuse("prompt has to be a string, a list of tokens, or a list of these");
    }
    SetPrompt(job, std::move(tokens), sampling);
    job.grammar = ReadTextGrammar(request);  // one for each, as it keeps its place in the text
    out.jobs.push_back(std::move(job));
  }
  out.writer = std::make_shared<CompletionWriter>(options_.model_name, out.jobs.size());
  return out;
}

std::string Api::Tokenize(const std::string& body) const {
  const std::lock_guard<std::mutex> lock(parsing_);
  const Json request = Parse(body);
  const Json* content = Field(request, "content");
  if (content == nullptr || !content->IsString()) Refuse("content has to be a string");
  bool add_special = false, parse_special = true, with_pieces = false;
  Read(request, "add_special", add_special);
  Read(request, "parse_special", parse_special);
  Read(request, "with_pieces", with_pieces);
  Json list = Array();
  for (const int32_t id : ToTokens(content->string, (add_special ? kTokenizeAddStart | kTokenizeAddEnd : 0u) |
                                                        (parse_special ? kTokenizeControlTokens : 0u))) {
    if (!with_pieces) {
      list.array.push_back(Int(id));
      continue;
    }
    const std::string text = PieceOf(id);
    Json piece = Json::String(text);
    if (!IsValidUtf8(text)) {  // a part of a character, so show its bytes
      piece = Array();
      for (const char c : text) piece.array.push_back(Int(static_cast<unsigned char>(c)));
    }
    Json item;
    item.Set("id", Int(id));
    item.Set("piece", std::move(piece));
    list.array.push_back(std::move(item));
  }
  Json out;
  out.Set("tokens", std::move(list));
  return llm::JsonToString(out);
}

std::string Api::Detokenize(const std::string& body) const {
  const std::lock_guard<std::mutex> lock(parsing_);
  const Json request = Parse(body);
  const Json* list = Field(request, "tokens");
  if (list == nullptr || !list->IsArray()) Refuse("tokens has to be a list");
  std::vector<int32_t> tokens;
  for (const Json& id : list->array) tokens.push_back(ReadToken(id, "tokens"));
  xpcom::ComPtr<xpcom::IBuffer> text;
  if (!tokens.empty()) {
    const xpcom::Result hr = model_->Detokenize(Int32Slice(tokens.data(), tokens.size()), text.Put());
    if (xpcom::Failed(hr)) throw ApiError{500, std::string("cannot detokenize: ") + xpcom::ResultToString(hr)};
  }
  Json out;
  out.Set("content", Json::String(ToValidUtf8(text ? text->ToString() : std::string())));
  return llm::JsonToString(out);
}

std::string Api::Models() const {
  Json meta;
  meta.Set("n_vocab", Int(info_.vocab_size));
  meta.Set("n_embd", Int(info_.n_embd));
  meta.Set("n_ctx", Int(slot_tokens_));
  Json model;
  model.Set("id", Json::String(ToValidUtf8(options_.model_name)));
  model.Set("object", Json::String("model"));
  model.Set("created", Int(created_));
  model.Set("owned_by", Json::String("litenpu"));
  model.Set("meta", std::move(meta));
  Json list = Array();
  list.array.push_back(std::move(model));
  Json out;
  out.Set("object", Json::String("list"));
  out.Set("data", std::move(list));
  return llm::JsonToString(out);
}

ReplyWriter::ReplyWriter(const std::string& model_name, size_t n_choices, const char* id_prefix, const char* object)
    : stats_(n_choices), open_(n_choices) {
  head_.Set("id", Json::String(RandomId(id_prefix)));
  head_.Set("object", Json::String(object));
  head_.Set("created", Int(Now()));
  head_.Set("model", Json::String(ToValidUtf8(model_name)));
}

void ReplyWriter::Close(const ReplyEvent& last) {
  stats_[last.choice] = last.stats;
  --open_;
}

std::string ReplyWriter::End(bool usage) const {
  std::string text;
  if (usage) text = Event(Around(Array(), true));
  return text + "data: [DONE]\n\n";
}

std::string ReplyWriter::ErrorChunk(const std::string& message) { return "data: " + ErrorJson(500, message) + "\n\n"; }

Json ReplyWriter::Around(Json choices, bool usage) const {
  const bool has_choices = !choices.array.empty();
  Json out = head_;
  out.Set("choices", std::move(choices));
  if (usage) out.Set("usage", Usage());
  if (!IsDone() || !has_choices || stats_.size() != 1u) return out;

  // As in llama-server. Several prompts overlap in time, so there it would be misleading.
  const ReplyStats& s = stats_[0];
  const auto per_second = [](uint32_t n, double ms) { return Number(ms > 0.0 ? n * 1000.0 / ms : 0.0); };
  const uint32_t evaluated = s.prompt_tokens - s.cached_tokens;
  const uint32_t after_first = s.generated_tokens > 0u ? s.generated_tokens - 1u : 0u;
  Json t;
  t.Set("cache_n", Int(s.cached_tokens));
  t.Set("prompt_n", Int(evaluated));
  t.Set("prompt_ms", Number(s.prompt_ms));
  t.Set("prompt_per_second", per_second(evaluated, s.prompt_ms));
  t.Set("predicted_n", Int(s.generated_tokens));
  t.Set("predicted_ms", Number(s.generation_ms));
  t.Set("predicted_per_second", per_second(after_first, s.generation_ms));
  out.Set("timings", std::move(t));
  return out;
}

Json ReplyWriter::Usage() const {
  int64_t prompt = 0, cached = 0, generated = 0;
  for (const ReplyStats& s : stats_) {
    prompt += s.prompt_tokens;
    cached += s.cached_tokens;
    generated += s.generated_tokens;
  }
  Json details;
  details.Set("cached_tokens", Int(cached));
  Json out;
  out.Set("prompt_tokens", Int(prompt));
  out.Set("completion_tokens", Int(generated));
  out.Set("total_tokens", Int(prompt + generated));
  out.Set("prompt_tokens_details", std::move(details));
  return out;
}

}  // namespace litenpu::server
