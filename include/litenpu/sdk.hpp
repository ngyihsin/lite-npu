#pragma once

#include <cstring>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "litenpu/runtime.hpp"
#include "xpcom/implements.hpp"
#include "xpcom/xpcom.hpp"

namespace litenpu::sdk {

namespace detail {

template <typename Callable>
class LambdaTokenCallback final
    : public xpcom::Implements<LambdaTokenCallback<Callable>, ITokenStreamCallback> {
 public:
  explicit LambdaTokenCallback(Callable&& fn) : fn_(std::forward<Callable>(fn)) {}

  XPCOM_METHOD_IMPL(bool) OnToken(int32_t token_id, xpcom::StringView piece) override {
    try {
      if constexpr (std::is_same_v<std::invoke_result_t<Callable&, int32_t, xpcom::StringView>,
                                   bool>) {
        return fn_(token_id, piece);
      } else {
        fn_(token_id, piece);
        return true;
      }
    } catch (...) {
      return false;
    }
  }

 private:
  Callable fn_;
};

}  // namespace detail

// Wraps any callable `(int32_t token_id, xpcom::StringView piece) -> bool|void`
// into an ABI-safe ITokenStreamCallback COM object.
template <typename Callable>
xpcom::ComPtr<ITokenStreamCallback> MakeTokenCallback(Callable&& fn) {
  using Decayed = std::decay_t<Callable>;
  return xpcom::MakeComAs<ITokenStreamCallback, detail::LambdaTokenCallback<Decayed>>(
      std::forward<Callable>(fn));
}

inline xpcom::ComPtr<IRuntime> AcquireRuntime(xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IRuntime> rt;
  const xpcom::Result hr = GetRuntime(rt.Put());
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return rt;
}

inline xpcom::ComPtr<INpuDevice> CreateBestDevice(IRuntime* rt,
                                                  const DeviceConfig& cfg = {},
                                                  xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<INpuDevice> dev;
  if (rt == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return dev;
  }
  const xpcom::Result hr = rt->CreateBestDevice(cfg, dev.Put());
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return dev;
}

inline xpcom::ComPtr<INpuDevice> CreateDevice(IRuntime* rt,
                                              BackendKind kind,
                                              const DeviceConfig& cfg = {},
                                              xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<INpuDevice> dev;
  if (rt == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return dev;
  }
  xpcom::ComPtr<INpuBackend> backend;
  xpcom::Result hr = rt->FindBackend(kind, backend.Put());
  if (xpcom::Succeeded(hr) && backend) {
    hr = backend->CreateDevice(cfg, dev.Put());
  }
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return dev;
}

inline xpcom::ComPtr<IHexagonDevice> AsHexagonDevice(INpuDevice* dev) noexcept {
  return xpcom::QueryInterface<IHexagonDevice>(dev);
}

inline xpcom::ComPtr<IQnnBackend> AsQnnBackend(INpuBackend* backend) noexcept {
  return xpcom::QueryInterface<IQnnBackend>(backend);
}

inline xpcom::ComPtr<IQnnBackend> AcquireQnnBackend(IRuntime* rt,
                                                    BackendKind kind,
                                                    xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IQnnBackend> qnn;
  if (rt == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return qnn;
  }
  xpcom::ComPtr<INpuBackend> backend;
  xpcom::Result hr = rt->FindBackend(kind, backend.Put());
  if (xpcom::Succeeded(hr) && backend) {
    qnn = xpcom::QueryInterface<IQnnBackend>(backend, &hr);
  }
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return qnn;
}

inline xpcom::Result AddNode(IQnnGraph* graph,
                             xpcom::StringView node_name,
                             xpcom::StringView package_name,
                             xpcom::StringView op_type,
                             std::initializer_list<QnnParam> params,
                             std::initializer_list<ITensor*> inputs,
                             std::initializer_list<ITensor*> outputs) noexcept {
  XPCOM_ENSURE_ARG_POINTER(graph);
  return graph->AddNode(node_name,
                        package_name,
                        op_type,
                        QnnParamSlice(params.begin(), params.size()),
                        TensorArraySlice(inputs.begin(), inputs.size()),
                        TensorArraySlice(outputs.begin(), outputs.size()));
}

inline xpcom::Result ExecuteGraph(IQnnGraph* graph,
                                  std::initializer_list<QnnTensorBinding> bindings = {},
                                  IQnnProfile* profile = nullptr) noexcept {
  XPCOM_ENSURE_ARG_POINTER(graph);
  return graph->Execute(QnnBindingSlice(bindings.begin(), bindings.size()), profile);
}

inline xpcom::ComPtr<IModel> LoadModelFromFile(IRuntime* rt,
                                               INpuDevice* dev,
                                               xpcom::StringView gguf_path,
                                               const ModelLoadParams& params = {},
                                               xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IModel> model;
  if (rt == nullptr || dev == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return model;
  }
  xpcom::ComPtr<IModelLoader> loader;
  xpcom::Result hr = rt->GetModelLoader(loader.Put());
  if (xpcom::Succeeded(hr) && loader) {
    hr = loader->LoadFromFile(dev, gguf_path, params, model.Put());
  }
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return model;
}

inline xpcom::ComPtr<IModel> LoadModelFromFileEx(IRuntime* rt,
                                                 INpuDevice* dev,
                                                 xpcom::StringView gguf_path,
                                                 const ModelLoadExParams& params = {},
                                                 xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IModel> model;
  xpcom::Result hr = xpcom::Result::ErrInvalidPointer;
  if (rt != nullptr && dev != nullptr) {
    xpcom::ComPtr<IModelLoader> loader;
    hr = rt->GetModelLoader(loader.Put());
    if (xpcom::Succeeded(hr) && loader) {
      auto ext = xpcom::QueryInterface<IModelLoaderExt>(loader.Get(), &hr);
      ModelLoadExParams p = params;
      if (ext) hr = ext->LoadFromFileEx(dev, gguf_path, &p, model.Put());
    }
  }
  if (out_result != nullptr) *out_result = hr;
  return model;
}

inline xpcom::ComPtr<IModel> LoadModelFromMemory(IRuntime* rt,
                                                 INpuDevice* dev,
                                                 xpcom::ByteSlice gguf_bytes,
                                                 const ModelLoadParams& params = {},
                                                 xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IModel> model;
  if (rt == nullptr || dev == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return model;
  }
  xpcom::ComPtr<IModelLoader> loader;
  xpcom::Result hr = rt->GetModelLoader(loader.Put());
  if (xpcom::Succeeded(hr) && loader) {
    hr = loader->LoadFromMemory(dev, gguf_bytes, params, model.Put());
  }
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return model;
}

// Header-only convenience helper for tokenizing into a std::vector<int32_t>
// strictly on the caller side of the ABI boundary.
inline xpcom::Result TokenizeToVector(IModel* model,
                                      xpcom::StringView text,
                                      bool add_bos,
                                      std::vector<int32_t>& out_tokens) {
  XPCOM_ENSURE_ARG_POINTER(model);
  size_t needed = 0;
  xpcom::Result hr = model->Tokenize(text, add_bos, MutableInt32Slice{}, &needed);
  if (xpcom::Failed(hr) && hr != xpcom::Result::ErrOutOfRange) {
    return hr;
  }
  out_tokens.resize(needed);
  if (needed == 0) {
    return xpcom::Result::Ok;
  }
  size_t written = 0;
  hr = model->Tokenize(
      text, add_bos, MutableInt32Slice(out_tokens.data(), out_tokens.size()), &written);
  if (xpcom::Succeeded(hr)) {
    out_tokens.resize(written);
  }
  return hr;
}

// Creates a context with the given KV cache types and other options, or returns null.
inline xpcom::ComPtr<IInferenceContext> CreateContextEx(IModel* model,
                                                        ContextExParams params,
                                                        xpcom::Result* out_result = nullptr) {
  xpcom::ComPtr<IInferenceContext> ctx;
  xpcom::Result hr = xpcom::Result::ErrInvalidPointer;
  if (model != nullptr) {
    auto ext = xpcom::QueryInterface<IModelContextExt>(model, &hr);
    if (ext) hr = ext->CreateContextEx(&params, ctx.Put());
  }
  if (out_result != nullptr) *out_result = hr;
  return ctx;
}

// Collects tokens of any sequences for IBatchEvalExt::EvalBatch.
class Batch {
 public:
  // A position < 0 means behind the last token of the sequence. Give positions for all tokens of a batch or for none.
  // Returns the index for GetBatchLogits.
  uint32_t Add(int32_t token, int32_t seq = 0, bool logits = false, int32_t position = -1) {
    tokens_.push_back(token);
    seqs_.push_back(seq);
    logits_.push_back(logits ? 1u : 0u);
    positions_.push_back(position);
    return static_cast<uint32_t>(tokens_.size() - 1u);
  }
  void Clear() {
    tokens_.clear();
    seqs_.clear();
    logits_.clear();
    positions_.clear();
  }
  size_t Size() const noexcept { return tokens_.size(); }

  // Valid until the batch changes.
  BatchDesc Get() const noexcept {
    BatchDesc d{};
    d.n_tokens = static_cast<uint32_t>(tokens_.size());
    d.token_ids = tokens_.data();
    d.seq_ids = seqs_.data();
    d.logit_mask = logits_.data();
    if (!positions_.empty() && positions_[0] >= 0) d.positions = positions_.data();
    return d;
  }

 private:
  std::vector<int32_t> tokens_, seqs_, positions_;
  std::vector<uint8_t> logits_;
};

// The tokens of a whole text, with the start and end tokens that the model expects.
inline xpcom::Result TokenizeText(IModel* model, xpcom::StringView text, std::vector<int32_t>& out_tokens) {
  XPCOM_ENSURE_ARG_POINTER(model);
  ModelInfo info{};
  XPCOM_TRY(model->GetModelInfo(&info));
  XPCOM_TRY(TokenizeToVector(model, text, info.add_bos_token, out_tokens));
  if (info.add_eos_token && info.eos_token_id >= 0) out_tokens.push_back(info.eos_token_id);
  return xpcom::Result::Ok;
}

// The result of IEmbeddingExt::Embed for each text, with as many texts at once as fit into the context. n_values is how
// many each has. Everything else is as for EmbedTexts.
inline xpcom::Result EmbedTokens(IInferenceContext* ctx,
                                 const std::vector<std::vector<int32_t>>& texts,
                                 uint32_t max_sequences,
                                 EmbeddingParams params,
                                 uint32_t n_values,
                                 std::vector<std::vector<float>>& out_values) {
  out_values.clear();
  auto embed = xpcom::QueryInterface<IEmbeddingExt>(ctx);
  auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx);
  if (!embed || !cache) return xpcom::Result::ErrNoInterface;
  if (max_sequences == 0u) return xpcom::Result::ErrInvalidArg;
  KvCacheStats stats{};
  XPCOM_TRY(cache->GetKvCacheStats(&stats));
  const size_t room = stats.max_seq_len - stats.used_cells;
  for (const std::vector<int32_t>& text : texts) {
    if (text.empty()) return xpcom::Result::ErrInvalidArg;
    if (text.size() > room) return xpcom::Result::ErrOutOfRange;
  }
  std::vector<std::vector<float>> result(texts.size());
  Batch batch;
  for (size_t next = 0; next < texts.size();) {
    const size_t first = next;
    batch.Clear();
    while (next < texts.size() && next - first < max_sequences && batch.Size() + texts[next].size() <= room) {
      for (int32_t token : texts[next]) batch.Add(token, static_cast<int32_t>(next - first));
      ++next;
    }
    BatchDesc desc = batch.Get();
    XPCOM_TRY(embed->Embed(&desc, &params));
    for (size_t i = first; i < next; ++i) {
      result[i].resize(n_values);
      XPCOM_TRY(embed->GetEmbedding(static_cast<int32_t>(i - first), MutableFloatSlice(result[i].data(), n_values)));
    }
  }
  out_values = std::move(result);
  return xpcom::Result::Ok;
}

// Makes one vector for each text, with as many texts at once as fit into the context. max_sequences is the one of its
// ContextExParams. Fails with ErrInvalidArg for an empty text, without pooling, or for PoolingType::Rank, and with
// ErrOutOfRange for a text that is too long for the free part of the context or for the model.
inline xpcom::Result EmbedTexts(IInferenceContext* ctx,
                                IModel* model,
                                const std::vector<std::string>& texts,
                                uint32_t max_sequences,
                                EmbeddingParams params,
                                std::vector<std::vector<float>>& out_embeddings) {
  out_embeddings.clear();
  XPCOM_ENSURE_ARG_POINTER(model);
  auto embed = xpcom::QueryInterface<IEmbeddingExt>(ctx);
  if (!embed) return xpcom::Result::ErrNoInterface;
  ModelInfo info{};
  PoolingType pooling = params.pooling;
  XPCOM_TRY(model->GetModelInfo(&info));
  if (pooling == PoolingType::Default) XPCOM_TRY(embed->GetDefaultPooling(&pooling));
  if (pooling == PoolingType::None || pooling == PoolingType::Rank) return xpcom::Result::ErrInvalidArg;
  std::vector<std::vector<int32_t>> tokens(texts.size());
  for (size_t i = 0; i < texts.size(); ++i) XPCOM_TRY(TokenizeText(model, texts[i], tokens[i]));
  return EmbedTokens(ctx, tokens, max_sequences, params, info.n_embd, out_embeddings);
}

// The tokens of a query and a document, as a reranker expects them.
inline xpcom::Result TokenizePair(IModel* model,
                                  xpcom::StringView query,
                                  xpcom::StringView document,
                                  std::vector<int32_t>& out_tokens) {
  out_tokens.clear();
  XPCOM_ENSURE_ARG_POINTER(model);
  auto rerank = xpcom::QueryInterface<IRerankExt>(model);
  if (!rerank) return xpcom::Result::ErrNoInterface;
  xpcom::ComPtr<xpcom::IBuffer> buffer;
  XPCOM_TRY(rerank->FormatPair(query, document, buffer.Put()));
  out_tokens.resize(buffer->Size() / sizeof(int32_t));
  if (!out_tokens.empty()) std::memcpy(out_tokens.data(), buffer->Data(), out_tokens.size() * sizeof(int32_t));
  return xpcom::Result::Ok;
}

// Scores how relevant each document is for the query. Higher is better, and the range depends on the model. Fails with
// ErrNotImplemented if the model is not a reranker, and otherwise like EmbedTexts.
inline xpcom::Result Rerank(IInferenceContext* ctx,
                            IModel* model,
                            const std::string& query,
                            const std::vector<std::string>& documents,
                            uint32_t max_sequences,
                            std::vector<float>& out_scores) {
  out_scores.clear();
  XPCOM_ENSURE_ARG_POINTER(model);
  ModelInfo info{};
  XPCOM_TRY(model->GetModelInfo(&info));
  std::vector<std::vector<int32_t>> tokens(documents.size());
  for (size_t i = 0; i < documents.size(); ++i) XPCOM_TRY(TokenizePair(model, query, documents[i], tokens[i]));
  EmbeddingParams params{};
  params.pooling = PoolingType::Rank;
  std::vector<std::vector<float>> values;
  XPCOM_TRY(EmbedTokens(ctx, tokens, max_sequences, params, info.n_embd, values));
  for (const std::vector<float>& v : values) out_scores.push_back(v[0]);
  return xpcom::Result::Ok;
}

// Lays out a conversation as token IDs in the model's own chat format, or in the named one.
inline xpcom::Result FormatChatToVector(IModel* model,
                                        const std::vector<ChatMessage>& messages,
                                        std::vector<int32_t>& out_tokens,
                                        xpcom::StringView format_name = {},
                                        bool add_generation_prompt = true) {
  XPCOM_ENSURE_ARG_POINTER(model);
  xpcom::Result hr = xpcom::Result::Ok;
  auto chat = xpcom::QueryInterface<IChatTemplateExt>(model, &hr);
  if (!chat) return hr;
  const ChatMessageSlice slice(messages.data(), messages.size());
  size_t count = 0;
  hr = chat->FormatChat(slice, format_name, add_generation_prompt, MutableInt32Slice{}, &count);
  if (hr != xpcom::Result::ErrOutOfRange) return hr;
  out_tokens.resize(count);
  return chat->FormatChat(
      slice, format_name, add_generation_prompt, MutableInt32Slice(out_tokens.data(), count), &count);
}

// Writes messages as the JSON that ChatFormatParams takes. For tool calls and the like, write the JSON yourself.
inline std::string ChatMessagesToJson(const std::vector<ChatMessage>& messages) {
  std::string json = "[";
  for (const ChatMessage& m : messages) {
    if (json.size() > 1u) json += ",";
    json += "{\"role\":\"";
    json += m.role == ChatRole::System ? "system" : m.role == ChatRole::User ? "user" : "assistant";
    json += "\",\"content\":\"";
    for (const char c : m.content.ToStd()) {
      if (static_cast<unsigned char>(c) < 0x20u) {
        constexpr char kHex[] = "0123456789abcdef";
        json += "\\u00";
        json += kHex[static_cast<unsigned char>(c) >> 4];
        json += kHex[static_cast<unsigned char>(c) & 15u];
        continue;
      }
      if (c == '"' || c == '\\') json += '\\';
      json += c;
    }
    json += "\"}";
  }
  return json + "]";
}

// Lays out a conversation with the model's own Jinja template, through IChatTemplateExExt.
inline xpcom::Result FormatChatExToVector(IModel* model,
                                          ChatFormatParams params,
                                          std::vector<int32_t>& out_tokens,
                                          std::string* out_error = nullptr,
                                          std::string* out_text = nullptr) {
  XPCOM_ENSURE_ARG_POINTER(model);
  xpcom::Result hr = xpcom::Result::Ok;
  auto chat = xpcom::QueryInterface<IChatTemplateExExt>(model, &hr);
  if (!chat) return hr;
  xpcom::ComPtr<xpcom::IBuffer> tokens;
  xpcom::ComPtr<xpcom::IBuffer> text;
  xpcom::ComPtr<xpcom::IBuffer> error;
  hr = chat->FormatChatEx(&params, tokens.Put(), out_text != nullptr ? text.Put() : nullptr,
                          out_error != nullptr ? error.Put() : nullptr);
  if (out_error != nullptr) *out_error = error ? error->ToString() : std::string();
  if (xpcom::Failed(hr)) return hr;
  if (out_text != nullptr) *out_text = text->ToString();
  out_tokens.resize(tokens->Size() / sizeof(int32_t));
  if (!out_tokens.empty()) std::memcpy(out_tokens.data(), tokens->Data(), tokens->Size());
  return hr;
}

// Creates a parser that splits a reply into reasoning, content and tool calls, through IChatReplyExt.
inline xpcom::ComPtr<IChatReplyParser> CreateReplyParser(IModel* model,
                                                         ChatReplyParams params,
                                                         xpcom::Result* out_result = nullptr) {
  xpcom::Result hr = xpcom::Result::ErrInvalidPointer;
  xpcom::ComPtr<IChatReplyParser> parser;
  if (model != nullptr) {
    if (auto ext = xpcom::QueryInterface<IChatReplyExt>(model, &hr)) hr = ext->CreateReplyParser(&params, parser.Put());
  }
  if (out_result != nullptr) *out_result = hr;
  return parser;
}

// Creates the sampler for GenerationExParams::grammar. params says what the text has to fit, see SamplerParams; its kind
// is set here.
inline xpcom::ComPtr<ISampler> CreateGrammar(IModel* model,
                                             SamplerParams params,
                                             xpcom::Result* out_result = nullptr,
                                             std::string* out_error = nullptr) {
  xpcom::Result hr = xpcom::Result::ErrInvalidPointer;
  xpcom::ComPtr<ISampler> sampler;
  xpcom::ComPtr<xpcom::IBuffer> error;
  xpcom::ComPtr<ISamplerFactoryExt> factory;
  if (model != nullptr) factory = xpcom::QueryInterface<ISamplerFactoryExt>(model, &hr);
  if (factory) {
    params.kind = SamplerKind::Grammar;
    hr = factory->CreateSampler(&params, sampler.Put(), error.Put());
  }
  if (out_error != nullptr) *out_error = error ? error->ToString() : std::string();
  if (out_result != nullptr) *out_result = hr;
  return sampler;
}

// The same from a grammar in GBNF. With triggers, it only starts at the first of them.
inline xpcom::ComPtr<ISampler> CreateGrammar(IModel* model,
                                             xpcom::StringView grammar,
                                             xpcom::Result* out_result = nullptr,
                                             std::string* out_error = nullptr,
                                             const std::vector<std::string>& trigger_words = {}) {
  const std::vector<xpcom::StringView> words(trigger_words.begin(), trigger_words.end());
  SamplerParams params{};
  params.grammar = grammar;
  params.grammar_trigger_words = StringViewSlice(words.data(), words.size());
  return CreateGrammar(model, params, out_result, out_error);
}

// The same from a JSON Schema: the text will be JSON that is valid for it. A keyword that cannot be enforced is an
// error, or ignored if ignore_unsupported is set.
inline xpcom::ComPtr<ISampler> CreateJsonGrammar(IModel* model,
                                                 xpcom::StringView json_schema,
                                                 xpcom::Result* out_result = nullptr,
                                                 std::string* out_error = nullptr,
                                                 bool ignore_unsupported = false) {
  SamplerParams params{};
  params.json_schema = json_schema;
  params.ignore_unsupported_schema_keywords = ignore_unsupported ? 1u : 0u;
  return CreateGrammar(model, params, out_result, out_error);
}

// Makes all tool calls in a reply valid. reply_params is the same as for CreateReplyParser, with the tools and the
// prompt. With Required, the reply is a tool call.
inline xpcom::ComPtr<ISampler> CreateToolGrammar(IModel* model,
                                                 const ChatReplyParams& reply_params,
                                                 ToolChoice tool_choice = ToolChoice::Auto,
                                                 xpcom::Result* out_result = nullptr,
                                                 std::string* out_error = nullptr,
                                                 bool ignore_unsupported = false) {
  SamplerParams params{};
  params.tool_calls = &reply_params;
  params.tool_choice = tool_choice;
  params.ignore_unsupported_schema_keywords = ignore_unsupported ? 1u : 0u;
  return CreateGrammar(model, params, out_result, out_error);
}

// Creates a chain with these samplers, through ISamplerFactoryExt. The last one should select a token.
inline xpcom::ComPtr<ISamplerChain> CreateSamplerChain(IModel* model,
                                                       const std::vector<SamplerParams>& samplers,
                                                       xpcom::Result* out_result = nullptr,
                                                       std::string* out_error = nullptr) {
  xpcom::Result hr = xpcom::Result::ErrInvalidPointer;
  xpcom::ComPtr<ISamplerChain> chain;
  xpcom::ComPtr<xpcom::IBuffer> error;
  xpcom::ComPtr<ISamplerFactoryExt> factory;
  if (model != nullptr) factory = xpcom::QueryInterface<ISamplerFactoryExt>(model, &hr);
  if (factory) hr = factory->CreateChain(chain.Put());
  for (SamplerParams params : samplers) {
    if (!chain || xpcom::Failed(hr)) break;
    xpcom::ComPtr<ISampler> sampler;
    hr = factory->CreateSampler(&params, sampler.Put(), error.Put());
    if (xpcom::Succeeded(hr)) hr = chain->Add(sampler.Get());
  }
  if (out_error != nullptr) *out_error = error ? error->ToString() : std::string();
  if (out_result != nullptr) *out_result = hr;
  if (xpcom::Failed(hr)) chain.Reset();
  return chain;
}

// Returns a string member of a JSON object such as "content" of a delta, or "" if there is none. It does not look
// inside other members. The JSON must be valid.
inline std::string GetJsonString(const std::string& json, const std::string& key) {
  size_t i = 0;
  const auto read = [&] {
    std::string text;
    const auto hex = [&] {
      uint32_t code = 0;
      for (int k = 0; k < 4 && i < json.size(); ++k, ++i) {
        const char c = json[i];
        code = code * 16u + static_cast<uint32_t>(c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10);
      }
      return code;
    };
    for (++i; i < json.size() && json[i] != '"';) {
      if (json[i] != '\\' || i + 1u >= json.size()) {
        text += json[i++];
        continue;
      }
      const char c = json[i + 1u];
      i += 2u;
      if (c != 'u') {
        text += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
        continue;
      }
      uint32_t code = hex();
      if (code >= 0xD800u && code < 0xDC00u && json.compare(i, 2, "\\u") == 0) {
        i += 2u;
        code = 0x10000u + ((code - 0xD800u) << 10) + ((hex() - 0xDC00u) & 0x3FFu);
      }
      const auto put = [&](uint32_t byte) { text += static_cast<char>(static_cast<unsigned char>(byte)); };
      if (code < 0x80u) {
        put(code);
      } else {
        if (code >= 0x10000u) {
          put(0xF0u | (code >> 18));
          put(0x80u | ((code >> 12) & 0x3Fu));
        } else if (code >= 0x800u) {
          put(0xE0u | (code >> 12));
        } else {
          put(0xC0u | (code >> 6));
        }
        if (code >= 0x800u) put(0x80u | ((code >> 6) & 0x3Fu));
        put(0x80u | (code & 0x3Fu));
      }
    }
    if (i < json.size()) ++i;
    return text;
  };
  int depth = 0;
  while (i < json.size()) {
    const char c = json[i];
    if (c == '"') {
      const std::string name = read();
      if (depth != 1) continue;
      while (i < json.size() && json[i] == ' ') ++i;
      if (i >= json.size() || json[i] != ':') continue;  // a value
      ++i;
      while (i < json.size() && json[i] == ' ') ++i;
      if (name == key) return i < json.size() && json[i] == '"' ? read() : std::string();
      continue;
    }
    if (c == '{' || c == '[') ++depth;
    if (c == '}' || c == ']') --depth;
    ++i;
  }
  return {};
}

// Like GenerateWithCallback, through IGenerationExt. The token ID is -1 in a last call that only delivers
// text held back for a stop string.
template <typename Callable>
xpcom::Result GenerateExWithCallback(IInferenceContext* ctx,
                                     const std::vector<int32_t>& prompt_tokens,
                                     GenerationExParams params,
                                     Callable&& on_token,
                                     std::string& out_text,
                                     GenerationStats* out_stats = nullptr) {
  XPCOM_ENSURE_ARG_POINTER(ctx);
  xpcom::Result hr = xpcom::Result::Ok;
  auto gen = xpcom::QueryInterface<IGenerationExt>(ctx, &hr);
  if (!gen) return hr;
  auto cb = MakeTokenCallback(std::forward<Callable>(on_token));
  xpcom::ComPtr<xpcom::IBuffer> text_buf;
  GenerationStats stats{};
  hr = gen->GenerateEx(Int32Slice(prompt_tokens.data(), prompt_tokens.size()), &params, cb.Get(), text_buf.Put(),
                       out_stats != nullptr ? out_stats : &stats);
  if (xpcom::Succeeded(hr) && text_buf) {
    out_text = text_buf->ToString();
  }
  return hr;
}

// Like GenerateExWithCallback, through ISpeculativeExt. The callback must not read or change the KV cache.
template <typename Callable>
xpcom::Result GenerateSpeculativeWithCallback(IInferenceContext* ctx,
                                              const std::vector<int32_t>& prompt_tokens,
                                              GenerationExParams params,
                                              SpeculativeParams speculative,
                                              Callable&& on_token,
                                              std::string& out_text,
                                              GenerationStats* out_stats = nullptr,
                                              SpeculativeStats* out_speculative_stats = nullptr) {
  XPCOM_ENSURE_ARG_POINTER(ctx);
  xpcom::Result hr = xpcom::Result::Ok;
  auto gen = xpcom::QueryInterface<ISpeculativeExt>(ctx, &hr);
  if (!gen) return hr;
  auto cb = MakeTokenCallback(std::forward<Callable>(on_token));
  xpcom::ComPtr<xpcom::IBuffer> text_buf;
  GenerationStats stats{};
  hr = gen->GenerateSpeculative(Int32Slice(prompt_tokens.data(), prompt_tokens.size()), &params, &speculative, cb.Get(),
                                text_buf.Put(), out_stats != nullptr ? out_stats : &stats, out_speculative_stats);
  if (xpcom::Succeeded(hr) && text_buf) {
    out_text = text_buf->ToString();
  }
  return hr;
}

// Header-only convenience helper for streaming text generation using a lambda.
template <typename Callable>
xpcom::Result GenerateWithCallback(IInferenceContext* ctx,
                                   const std::vector<int32_t>& prompt_tokens,
                                   const GenerationParams& params,
                                   Callable&& on_token,
                                   std::string& out_text,
                                   GenerationStats* out_stats = nullptr) {
  XPCOM_ENSURE_ARG_POINTER(ctx);
  auto cb = MakeTokenCallback(std::forward<Callable>(on_token));
  xpcom::ComPtr<xpcom::IBuffer> text_buf;
  GenerationStats stats{};
  const xpcom::Result hr = ctx->Generate(
      Int32Slice(prompt_tokens.data(), prompt_tokens.size()),
      params,
      cb.Get(),
      text_buf.Put(),
      out_stats != nullptr ? out_stats : &stats);
  if (xpcom::Succeeded(hr) && text_buf) {
    out_text = text_buf->ToString();
  }
  return hr;
}

}  // namespace litenpu::sdk
