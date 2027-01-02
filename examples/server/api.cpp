#include "server/api.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <utility>

namespace litenpu::server {

using llm::Json;

namespace {

Json Int(int64_t value) {
  Json j;
  j.type = Json::Type::Int;
  j.integer = value;
  return j;
}

Json Number(double value) {
  Json j;
  j.type = Json::Type::Float;
  j.number = value;
  return j;
}

Json Array() {
  Json j;
  j.type = Json::Type::Array;
  return j;
}

int64_t Now() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

[[noreturn]] void Refuse(const std::string& message) { throw ApiError{400, message}; }

Json Parse(const std::string& body) {
  Json j;
  std::string error;
  if (!IsValidUtf8(body)) Refuse("the body is not valid UTF-8");
  if (!llm::ParseJson(body, j, error)) Refuse(error);
  if (!j.IsObject()) Refuse("the body has to be a JSON object");
  return j;
}

// A field that is not null, or null.
const Json* Field(const Json& j, const char* name) {
  const Json* value = j.Find(name);
  return value == nullptr || value->type == Json::Type::Null ? nullptr : value;
}

void Read(const Json& j, const char* name, bool& out) {
  const Json* v = Field(j, name);
  if (v == nullptr) return;
  if (v->type != Json::Type::Bool) Refuse(std::string(name) + " has to be true or false");
  out = v->boolean;
}

void Read(const Json& j, const char* name, float& out) {
  const Json* v = Field(j, name);
  if (v == nullptr) return;
  const double number = v->type == Json::Type::Int ? static_cast<double>(v->integer) : v->number;
  if ((v->type != Json::Type::Int && v->type != Json::Type::Float) ||
      !(std::fabs(number) <= double{std::numeric_limits<float>::max()})) {
    Refuse(std::string(name) + " has to be a number");
  }
  out = static_cast<float>(number);
}

int64_t ReadInt(const Json& v, const char* name) {
  // Some clients write all numbers with a decimal point.
  if (v.type == Json::Type::Float && v.number == std::floor(v.number) && std::fabs(v.number) < 9e15) {
    return static_cast<int64_t>(v.number);
  }
  if (v.type != Json::Type::Int) Refuse(std::string(name) + " has to be a whole number");
  return v.integer;
}

void Read(const Json& j, const char* name, uint32_t& out) {
  const Json* v = Field(j, name);
  if (v == nullptr) return;
  const int64_t value = ReadInt(*v, name);
  if (value < 0 || value > std::numeric_limits<int32_t>::max()) Refuse(std::string(name) + " is out of range");
  out = static_cast<uint32_t>(value);
}

std::vector<std::string> ReadStrings(const Json& v, const char* name) {
  std::vector<std::string> out;
  if (v.IsString()) return {v.string};
  const std::string message = std::string(name) + " has to be a string or a list of strings";
  if (!v.IsArray()) Refuse(message);
  for (const Json& item : v.array) {
    if (!item.IsString()) Refuse(message);
    out.push_back(item.string);
  }
  return out;
}

std::string RandomId() {
  std::random_device random;
  std::string id = "cmpl-";
  for (int i = 0; i < 24; ++i) id += "0123456789abcdef"[random() % 16u];
  return id;
}

const char* FinishName(FinishReason reason) { return reason == FinishReason::Stop ? "stop" : "length"; }

std::string Event(const Json& j) { return "data: " + llm::JsonToString(j) + "\n\n"; }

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

CompletionRequest Api::ParseCompletion(const std::string& body) const {
  const std::lock_guard<std::mutex> lock(parsing_);
  const Json request = Parse(body);

  // Saying nothing about these would be worse than an error. Values that change nothing are fine.
  for (const char* name : {"n", "best_of"}) {
    const Json* v = Field(request, name);
    if (v != nullptr && ReadInt(*v, name) != 1) Refuse(std::string(name) + " can only be 1");
  }
  for (const char* name : {"suffix", "logprobs", "n_probs", "echo", "grammar", "json_schema", "response_format", "samplers",
                           "images", "image_data"}) {
    const Json* v = Field(request, name);
    if (v == nullptr || (v->type == Json::Type::Bool && !v->boolean) || (v->type == Json::Type::Int && v->integer == 0) ||
        (v->IsString() && v->string.empty()) || (v->IsArray() && v->array.empty())) {
      continue;
    }
    Refuse(std::string(name) + " is not supported here");
  }

  CompletionRequest out;
  out.channel = std::make_shared<ReplyChannel>();
  Read(request, "stream", out.stream);
  if (const Json* options = Field(request, "stream_options")) {
    if (!options->IsObject()) Refuse("stream_options has to be an object");
    Read(*options, "include_usage", out.stream_usage);
  }

  Job common;
  common.channel = out.channel;
  common.max_tokens = options_.max_tokens;
  for (const char* name : {"n_predict", "max_tokens", "max_completion_tokens"}) {
    const Json* v = Field(request, name);
    if (v == nullptr) continue;
    const int64_t n = ReadInt(*v, name);
    if (n < -1) Refuse(std::string(name) + " is out of range");
    common.max_tokens = n < 0 ? 0xFFFFFFFFu : static_cast<uint32_t>(std::min<int64_t>(n, 0xFFFFFFFFll));
  }
  if (const Json* v = Field(request, "stop")) {
    common.stops = ReadStrings(*v, "stop");
    if (common.stops.size() > 64u) Refuse("there can be at most 64 stop strings");
    for (const std::string& stop : common.stops) {
      if (stop.empty()) Refuse("a stop string can't be empty");
    }
  }
  Read(request, "cache_prompt", common.reuse_cache);
  const tools::SamplingOptions sampling = ReadSampling(request);

  const Json* prompt = Field(request, "prompt");
  if (prompt == nullptr) Refuse("prompt is missing");
  const char* form = "prompt has to be a string, a list of tokens, or a list of these";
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
    if (p->IsString()) {
      job.prompt = ToTokens(p->string, kTokenizeAddStart | kTokenizeControlTokens);
    } else if (is_tokens(*p)) {
      for (const Json& id : p->array) job.prompt.push_back(ReadToken(id, "prompt"));
    } else {
      Refuse(form);
    }
    if (job.prompt.empty()) Refuse("prompt is empty");
    if (job.prompt.size() > slot_tokens_) {
      Refuse("the prompt has " + std::to_string(job.prompt.size()) + " tokens, but there is only room for " +
             std::to_string(slot_tokens_));
    }
    std::string error;
    job.sampler = tools::MakeSampler(model_.Get(), sampling, error);
    if (!job.sampler) Refuse(error);
    for (const int32_t id : job.prompt) {
      if (xpcom::Failed(job.sampler->Accept(id))) throw ApiError{500, "cannot prepare the sampler"};
    }
    out.jobs.push_back(std::move(job));
  }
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

CompletionWriter::CompletionWriter(const std::string& model_name, size_t n_choices) : choices_(n_choices), open_(n_choices) {
  head_.Set("id", Json::String(RandomId()));
  head_.Set("object", Json::String("text_completion"));
  head_.Set("created", Int(Now()));
  head_.Set("model", Json::String(ToValidUtf8(model_name)));
}

namespace {

Json ChoiceJson(size_t index, const std::string& text, FinishReason finish) {
  Json choice;
  choice.Set("text", Json::String(text));
  choice.Set("index", Int(static_cast<int64_t>(index)));
  choice.Set("logprobs", Json{});
  choice.Set("finish_reason", finish == FinishReason::None ? Json{} : Json::String(FinishName(finish)));
  return choice;
}

}  // namespace

std::string CompletionWriter::Chunk(const ReplyEvent& event) {
  Choice& c = choices_[event.choice];
  c.text += event.text;
  if (event.finish != FinishReason::None) {
    c.finish = event.finish;
    c.stats = event.stats;
    --open_;
  }
  Json list = Array();
  list.array.push_back(ChoiceJson(event.choice, event.text, event.finish));
  Json out = head_;
  out.Set("choices", std::move(list));
  if (IsDone()) AddTimings(out);
  return Event(out);
}

std::string CompletionWriter::End(bool usage) const {
  std::string text;
  if (usage) {
    Json out = head_;
    out.Set("choices", Array());
    out.Set("usage", Usage());
    text = Event(out);
  }
  return text + "data: [DONE]\n\n";
}

std::string CompletionWriter::ErrorChunk(const std::string& message) {
  return "data: " + ErrorJson(500, message) + "\n\n";
}

std::string CompletionWriter::Whole() const {
  Json list = Array();
  for (size_t i = 0; i < choices_.size(); ++i) {
    list.array.push_back(ChoiceJson(i, choices_[i].text, choices_[i].finish));
  }
  Json out = head_;
  out.Set("choices", std::move(list));
  out.Set("usage", Usage());
  AddTimings(out);
  return llm::JsonToString(out);
}

Json CompletionWriter::Usage() const {
  int64_t prompt = 0, cached = 0, generated = 0;
  for (const Choice& c : choices_) {
    prompt += c.stats.prompt_tokens;
    cached += c.stats.cached_tokens;
    generated += c.stats.generated_tokens;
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

// As in llama-server. Several prompts overlap in time, so there it would be misleading.
void CompletionWriter::AddTimings(Json& out) const {
  if (choices_.size() != 1u) return;
  const ReplyStats& s = choices_[0].stats;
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
}

}  // namespace litenpu::server
