#include "core/internal_factories.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "llm/architecture.hpp"
#include "llm/gguf.hpp"
#include "llm/chat_prompt.hpp"
#include "llm/chat_reply.hpp"
#include "llm/chat_template.hpp"
#include "llm/drafter.hpp"
#include "llm/kv_cells.hpp"
#include "llm/recurrent.hpp"
#include "llm/sampler.hpp"
#include "llm/sampler_chain.hpp"
#include "llm/tool_grammar.hpp"
#include "llm/tokenizer.hpp"
#include "xpcom/implements.hpp"
#include "xpcom/slice.hpp"

namespace litenpu::core {

namespace {

void CopyCString(char* dst, size_t dst_size, const std::string& src) noexcept {
  if (dst_size == 0) return;
  const size_t n = std::min(src.size(), dst_size - 1);
  if (n > 0) {
    std::memcpy(dst, src.data(), n);
  }
  dst[n] = '\0';
}

// YaRN: what the RoPE frequencies are divided by. High ones stay as they are, low ones are multiplied by scale, and there
// is a ramp between them. beta_fast and beta_slow say where it is: at the frequencies that turn that many times within
// the original context.
std::vector<float> YarnFactors(
    uint32_t n_dims, float base, float scale, uint32_t original_context, float beta_fast, float beta_slow, float ext) {
  const auto dim_of = [&](float turns) {
    constexpr float kTwoPi = 6.2831853f;
    return static_cast<float>(n_dims) * std::log(static_cast<float>(original_context) / (turns * kTwoPi)) /
           (2.0f * std::log(base));
  };
  const float low = std::max(0.0f, std::floor(dim_of(beta_fast)));
  const float high = std::min(static_cast<float>(n_dims) - 1.0f, std::ceil(dim_of(beta_slow)));
  std::vector<float> factors(n_dims / 2u);
  for (size_t i = 0; i < factors.size(); ++i) {
    const float ramp = std::clamp((static_cast<float>(i) - low) / std::max(0.001f, high - low), 0.0f, 1.0f);
    const float kept = (1.0f - ramp) * ext;
    factors[i] = 1.0f / (scale * (1.0f - kept) + kept);
  }
  return factors;
}

struct LayerWeights {
  // In encoders, the norms are after the attention and after the FFN.
  xpcom::ComPtr<ITensor> attn_norm;
  xpcom::ComPtr<ITensor> wq;
  xpcom::ComPtr<ITensor> wk;
  xpcom::ComPtr<ITensor> wv;
  xpcom::ComPtr<ITensor> wo;
  // Optional Qwen2/Qwen2.5 attention biases.
  xpcom::ComPtr<ITensor> bq;
  xpcom::ComPtr<ITensor> bk;
  xpcom::ComPtr<ITensor> bv;
  xpcom::ComPtr<ITensor> bo;
  // Optional Qwen3 per-head Q/K RMSNorm weights.
  xpcom::ComPtr<ITensor> q_norm;
  xpcom::ComPtr<ITensor> k_norm;
  // Only in some encoders: the biases of these norms, and one more norm of the text before the attention plus its result.
  xpcom::ComPtr<ITensor> q_norm_bias;
  xpcom::ComPtr<ITensor> k_norm_bias;
  xpcom::ComPtr<ITensor> attn_second_norm;
  xpcom::ComPtr<ITensor> attn_second_norm_bias;
  xpcom::ComPtr<ITensor> ffn_norm;
  xpcom::ComPtr<ITensor> w_gate;
  xpcom::ComPtr<ITensor> w_up;
  xpcom::ComPtr<ITensor> w_down;
  // Only in some models: the norms before wo and before w_down.
  xpcom::ComPtr<ITensor> attn_sub_norm;
  xpcom::ComPtr<ITensor> ffn_sub_norm;
  // Only in some models: the norms after the attention and after the FFN.
  xpcom::ComPtr<ITensor> attn_post_norm;
  xpcom::ComPtr<ITensor> ffn_post_norm;
  bool has_rope = true;
  bool windowed = false;  // sees only LoadedModelData::sliding_window positions
  // Only in models where the FFN shares attn_norm: a norm that only the attention has, instead of attn_norm.
  xpcom::ComPtr<ITensor> attn_own_norm;
  xpcom::ComPtr<ITensor> attn_own_norm_bias;
  // All optional. Models without a gate have no w_gate.
  xpcom::ComPtr<ITensor> attn_norm_bias;
  xpcom::ComPtr<ITensor> ffn_norm_bias;
  xpcom::ComPtr<ITensor> gate_bias;
  xpcom::ComPtr<ITensor> up_bias;
  xpcom::ComPtr<ITensor> down_bias;
  xpcom::ComPtr<ITensor> sinks;  // [n_heads]
  // Only in layers with experts, whose matrices are [n_in, n_out, n_experts]. The FFN above is then the shared expert,
  // if there is one.
  xpcom::ComPtr<ITensor> router;
  xpcom::ComPtr<ITensor> router_bias;
  xpcom::ComPtr<ITensor> experts_gate;
  xpcom::ComPtr<ITensor> experts_up;
  xpcom::ComPtr<ITensor> experts_down;
  xpcom::ComPtr<ITensor> experts_gate_bias;  // [n_out, n_experts], also the other two
  xpcom::ComPtr<ITensor> experts_up_bias;
  xpcom::ComPtr<ITensor> experts_down_bias;
  xpcom::ComPtr<ITensor> shared_gate;  // [n_embd, 1]
  xpcom::ComPtr<ITensor> experts_bias;  // [n_experts], optional; only for their selection
  // Only with latent attention, which has no wk and wv. All matrices named "up" have the latent vector as their input.
  xpcom::ComPtr<ITensor> q_down;  // optional; wq then works on its result, after the norm
  xpcom::ComPtr<ITensor> q_down_norm;
  xpcom::ComPtr<ITensor> latent_down;  // gives the latent vector and the part of the keys with the position
  xpcom::ComPtr<ITensor> latent_norm;
  xpcom::ComPtr<ITensor> k_up;   // [k_dim - rope_n_dims, rank, n_heads], so for the queries it is turned around
  xpcom::ComPtr<ITensor> v_up;   // [rank, v_dim, n_heads]
  xpcom::ComPtr<ITensor> kv_up;  // both as one matrix for all heads, in older files
};

// The sizes of latent attention.
struct LatentSizes {
  uint32_t rank = 0;   // of the latent vectors; 0 = the model has none
  uint32_t k_dim = 0;  // of each head
  uint32_t v_dim = 0;
  // Whether the cache has the latent vectors, instead of keys and values for each head. It then has a single head and
  // no values: each row is the part of the key with the position, followed by the latent vector.
  bool cached = false;
};

struct RopeFrequencies {
  float base = 10000.0f;
  float scale = 1.0f;
};

struct LoadedModelData {
  const llm::Architecture* arch = nullptr;
  xpcom::ComPtr<INpuDevice> device;
  ModelInfo info{};
  uint32_t head_dim = 0;   // of queries and keys, as in the cache
  uint32_t value_dim = 0;  // of the cached values; 0 = there are none
  uint32_t cache_heads = 0;
  LatentSizes latent;
  llm::RecurrentModel recurrent;  // only if the architecture is one
  uint32_t rope_n_dims = 0;
  RopeFrequencies rope;
  RopeFrequencies window_rope;  // of the layers with a window
  uint32_t sliding_window = 0;  // positions each token attends to in these layers
  float attention_scale = 0.0f;     // 0 = 1/sqrt(head_dim)
  float attention_soft_cap = 0.0f;  // 0 = none, also below
  float logit_soft_cap = 0.0f;
  float logit_scale = 1.0f;
  llm::Activation activation = llm::Activation::SiLU;
  uint32_t n_experts = 0;       // 0 = one FFN in each layer
  uint32_t n_experts_used = 0;  // for each token
  uint32_t n_dense_layers = 0;  // the first ones, which have no experts
  ExpertGating expert_gating = ExpertGating::Softmax;
  bool normalized_experts = false;
  float expert_scale = 1.0f;
  bool parallel = false;  // the FFN does not see the output of the attention
  bool causal = true;
  bool encoder = false;
  PoolingType pooling = PoolingType::None;
  bool tied_embeddings = false;
  llm::GgufTokenizer tokenizer;
  // Made for the first grammar.
  mutable std::mutex grammar_vocab_mutex;
  mutable std::shared_ptr<const llm::GrammarVocab> grammar_vocab;
  llm::ChatTemplate chat_template;
  // The Jinja templates in the file: for all conversations, and for those with tools if there is another one. They
  // are read when they are first used, so that one with an error does not keep the model from loading.
  struct JinjaTemplate {
    std::string source;
    std::once_flag once;
    bool ok = false;
    std::string error;
    llm::ChatPrompt prompt;
  };
  mutable JinjaTemplate jinja;
  mutable JinjaTemplate jinja_with_tools;
  xpcom::ComPtr<ITensor> token_embd;
  xpcom::ComPtr<ITensor> rope_freqs;
  // Of models with two lists of factors: those for contexts longer than original_context. rope_freqs has the others.
  xpcom::ComPtr<ITensor> long_rope_freqs;
  uint32_t original_context = 0;
  xpcom::ComPtr<ITensor> rope_magnitude;  // [head_dim], what queries and keys are multiplied by; optional
  // Only in encoders: what is added to the token embeddings (both optional), and the norm after that.
  xpcom::ComPtr<ITensor> position_embd;
  xpcom::ComPtr<ITensor> token_types;
  xpcom::ComPtr<ITensor> embd_norm;
  xpcom::ComPtr<ITensor> embd_norm_bias;
  std::vector<LayerWeights> layers;
  // The classification head of a reranker: an optional layer with tanh, and one that gives the scores.
  xpcom::ComPtr<ITensor> cls;
  xpcom::ComPtr<ITensor> cls_bias;
  xpcom::ComPtr<ITensor> cls_out;
  xpcom::ComPtr<ITensor> cls_out_bias;
  uint32_t n_classes = 0;  // 0 = no head that is supported
  bool cls_softmax = false;
  std::string pair_template;  // with {query} and {document}
  xpcom::ComPtr<ITensor> output_norm;
  xpcom::ComPtr<ITensor> output_norm_bias;
  xpcom::ComPtr<ITensor> output_weight;
};

// Where the weights go, and the mapped files they come from.
struct WeightTarget {
  INpuDevice* device = nullptr;
  ModelLoadExParams params{};
  // Both are only set if the device can use weights in the mapped files.
  xpcom::ComPtr<IHostMemoryExt> host_memory;
  std::vector<xpcom::ComPtr<llm::MappedFileBuffer>> files;
};

xpcom::Result UploadTensor(const WeightTarget& target,
                           const llm::GgufTensorInfo& info,
                           xpcom::ComPtr<ITensor>& out_tensor) {
  INpuDevice* device = target.device;
  const ModelLoadExParams& params = target.params;
  uint32_t bflags = kBufferWeights;
  if (params.prefer_zero_copy_weights) {
    bflags |= kBufferZeroCopyRpcMem;
  }
  xpcom::ComPtr<IDeviceBuffer> buf;
  // GGUF files align tensors to 32 bytes by default. Copy those of a file that does not.
  if (target.host_memory && reinterpret_cast<uintptr_t>(info.data_ptr) % 32u == 0u) {
    llm::MappedFileBuffer* file = target.files[info.shard].Get();
    WrapMemoryParams wrap{};
    wrap.byte_offset = static_cast<uint64_t>(info.data_ptr - file->Data());
    wrap.byte_size = info.byte_size;
    XPCOM_TRY(target.host_memory->WrapMemory(file, &wrap, buf.Put()));
  } else {
    XPCOM_TRY(device->AllocateBuffer(static_cast<size_t>(info.byte_size), bflags, buf.Put()));
    XPCOM_TRY(buf->Write(0, xpcom::ByteSlice(info.data_ptr, static_cast<size_t>(info.byte_size))));
  }

  uint32_t tflags = HTP_TENSOR_WEIGHT;
  if (params.enable_weight_tiling) {
    tflags |= HTP_TENSOR_TILED;
  }
  TensorDesc desc = TensorDesc::Make(info.dtype,
                                     info.n_dims,
                                     info.ne[0],
                                     info.ne[1],
                                     info.ne[2],
                                     info.ne[3],
                                     tflags);
  return device->CreateTensor(desc, buf.Get(), out_tensor.Put());
}

xpcom::Result MakeReshapedView(INpuDevice* device,
                               ITensor* src,
                               const TensorDesc& new_desc,
                               xpcom::ComPtr<ITensor>& out_view) {
  xpcom::ComPtr<IDeviceBuffer> buf;
  XPCOM_TRY(src->GetBuffer(buf.Put()));
  return device->CreateTensor(new_desc, buf.Get(), out_view.Put());
}

class LlamaContextImpl final : public xpcom::Implements<LlamaContextImpl, IInferenceContext, IGenerationExt, IKvCacheExt, IBatchEvalExt, IEmbeddingExt,
                                                           ISpeculativeExt, llm::IDraftTraitsInternal> {
 public:
  LlamaContextImpl(std::shared_ptr<LoadedModelData> model, const ContextExParams& params)
      : model_(std::move(model)), params_(params), cells_(params.max_seq_len, size_t{2} * params.max_sequences),
        window_cells_(WindowCacheSize(*model_, params), cells_.SequenceCount()) {}

  xpcom::Result InitKvCache() {
    if (model_->encoder) return xpcom::Result::Ok;  // needs neither a cache nor logits
    if (IsRecurrent()) {
      // Each sequence has a row, and those in a batch need a new one until it is done. So do the texts of Embed.
      logits_.assign(model_->info.vocab_size, 0.0f);
      return states_.Allocate(model_->device.Get(), model_->recurrent, cells_.SequenceCount(),
                              size_t{2} * params_.max_sequences);
    }
    const uint32_t head_dim = model_->head_dim;
    const uint32_t n_kv = model_->cache_heads;
    const uint32_t window_rows = WindowCacheSize(*model_, params_);
    small_window_ = window_rows > 0u;

    kv_cache_.resize(model_->info.n_layers);
    for (uint32_t l = 0; l < model_->info.n_layers; ++l) {
      const uint32_t max_seq = UsesWindowCells(model_->layers[l]) ? window_rows : std::max(params_.max_seq_len, 1u);
      const TensorDesc kd = TensorDesc::Make3D(params_.k_cache_type, head_dim, n_kv, max_seq);
      xpcom::ComPtr<IDeviceBuffer> kb, vb;
      XPCOM_TRY(model_->device->AllocateBuffer(
          static_cast<size_t>(kd.ByteSize()), kBufferZeroCopyRpcMem, kb.Put()));
      XPCOM_TRY(model_->device->CreateTensor(kd, kb.Get(), kv_cache_[l].k.Put()));
      if (model_->value_dim == 0u) continue;
      const TensorDesc vd = TensorDesc::Make3D(params_.v_cache_type, model_->value_dim, n_kv, max_seq);
      XPCOM_TRY(model_->device->AllocateBuffer(
          static_cast<size_t>(vd.ByteSize()), kBufferZeroCopyRpcMem, vb.Put()));
      XPCOM_TRY(model_->device->CreateTensor(vd, vb.Get(), kv_cache_[l].v.Put()));
    }
    if (RotatesCache(params_.k_cache_type) || RotatesCache(params_.v_cache_type)) {
      XPCOM_TRY(CreateCacheRotation());
    }
    logits_.assign(model_->info.vocab_size, 0.0f);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) ResetKvCache() override {
    for (auto& kv : kv_cache_) {
      for (ITensor* t : {kv.k.Get(), kv.v.Get()}) {
        if (t == nullptr) continue;
        TensorDesc d{};
        XPCOM_TRY(t->GetDesc(&d));
        const std::vector<uint8_t> zeros(static_cast<size_t>(d.ByteSize()), 0);
        XPCOM_TRY(t->WriteData(xpcom::ByteSlice(zeros.data(), zeros.size())));
      }
    }
    std::fill(states_.GetRows().begin(), states_.GetRows().end(), -1);
    cells_.Clear();
    window_cells_.Clear();
    batch_rows_.clear();
    std::fill(logits_.begin(), logits_.end(), 0.0f);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetCurrentPosition(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = Position();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) EvalTokens(Int32Slice tokens) override {
    if (model_->encoder) return xpcom::Result::ErrNotImplemented;
    if (tokens.Empty() || tokens.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (tokens.length > RoomFor(0) ||
        int64_t{cells_.Get(0).End()} + static_cast<int64_t>(tokens.length) > std::numeric_limits<int32_t>::max()) {
      return xpcom::Result::ErrOutOfRange;
    }
    for (size_t i = 0; i < tokens.length; ++i) {
      if (!IsToken(tokens.data[i])) return xpcom::Result::ErrOutOfRange;
    }
    return Guard([&] {
      std::vector<BatchToken> batch(tokens.length);
      for (size_t i = 0; i < batch.size(); ++i) {
        batch[i].id = tokens.data[i];
        batch[i].position = cells_.Get(0).End() + static_cast<int32_t>(i);
      }
      batch.back().output = 0;
      return EvalAll(batch, OutputKind::Logits, LogitsTo(logits_.data()));
    });
  }

  XPCOM_METHOD_IMPL(xpcom::Result) EvalBatch(BatchDesc* desc) override {
    XPCOM_ENSURE_ARG_POINTER(desc);
    if (model_->encoder) return xpcom::Result::ErrNotImplemented;
    return Guard([&] {
      BatchDesc d{};
      std::vector<BatchToken> batch;
      std::vector<TextRange> texts;
      XPCOM_TRY(ReadBatch(*desc, 0, d, batch, texts));

      std::vector<int32_t> rows(d.n_tokens, -1);
      int32_t n_outputs = 0;
      for (uint32_t i = 0; i < d.n_tokens; ++i) {
        const bool wanted = d.logit_mask != nullptr ? d.logit_mask[i] != 0u
                                                    : texts[batch[i].seq].last == static_cast<int32_t>(i);
        if (wanted) batch[i].output = rows[i] = n_outputs++;
      }
      std::vector<float> logits(static_cast<size_t>(n_outputs) * logits_.size());
      XPCOM_TRY(EvalAll(batch, OutputKind::Logits, LogitsTo(logits.data())));
      batch_rows_ = std::move(rows);
      batch_logits_ = std::move(logits);
      const int32_t last = texts[0].last;
      if (last >= 0 && batch_rows_[static_cast<size_t>(last)] >= 0) {
        std::copy_n(BatchLogits(batch_rows_[static_cast<size_t>(last)]), logits_.size(), logits_.begin());
      }
      return xpcom::Result::Ok;
    });
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetBatchLogits(uint32_t batch_index, MutableFloatSlice out_logits) const override {
    if (batch_index >= batch_rows_.size()) return xpcom::Result::ErrOutOfRange;
    if (batch_rows_[batch_index] < 0) return xpcom::Result::ErrNotFound;
    if (out_logits.data == nullptr || out_logits.length < logits_.size()) return xpcom::Result::ErrInvalidArg;
    std::copy_n(BatchLogits(batch_rows_[batch_index]), logits_.size(), out_logits.data);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Embed(BatchDesc* desc, EmbeddingParams* params) override {
    XPCOM_ENSURE_ARG_POINTER(desc);
    EmbeddingParams p{};
    if (params != nullptr) {
      if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
      std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    }
    PoolingType pooling = p.pooling == PoolingType::Default ? model_->pooling : p.pooling;
    if (pooling > PoolingType::Rank) return xpcom::Result::ErrInvalidArg;
    if (!model_->causal && !model_->encoder) return xpcom::Result::ErrNotImplemented;
    const bool rank = pooling == PoolingType::Rank;
    if (rank) {
      if (model_->n_classes == 0u) return xpcom::Result::ErrNotImplemented;
      // The head gets the vector of a token that has seen the whole text.
      pooling = model_->encoder ? PoolingType::Cls : PoolingType::Last;
      p.normalize = 0;
    }
    return Guard([&] {
      BatchDesc d{};
      std::vector<BatchToken> batch;
      std::vector<TextRange> texts;
      const size_t first_seq = params_.max_sequences;  // these are only for this
      XPCOM_TRY(ReadBatch(*desc, first_seq, d, batch, texts));

      std::vector<int32_t> text_rows(texts.size(), -1);
      std::vector<int32_t> token_rows(batch.size(), -1);
      int32_t n_rows = 0;
      if (pooling != PoolingType::None) {
        for (size_t i = 0; i < texts.size(); ++i) {
          if (texts[i].last >= 0) text_rows[i] = n_rows++;
        }
      }
      for (size_t i = 0; i < batch.size(); ++i) {
        const size_t text = batch[i].seq - first_seq;
        if (pooling == PoolingType::None) {
          if (d.logit_mask == nullptr || d.logit_mask[i] != 0u) batch[i].output = token_rows[i] = n_rows++;
        } else if (pooling == PoolingType::Mean ||
                   static_cast<int32_t>(i) == (pooling == PoolingType::Cls ? texts[text].first : texts[text].last)) {
          batch[i].output = text_rows[text];
        }
      }

      // Every token adds its vector to its row. The scale does not matter for a vector of length 1.
      const size_t n_embd = model_->info.n_embd;
      std::vector<double> sums(static_cast<size_t>(n_rows) * n_embd);
      std::vector<float> values;
      const auto add = [&](ITensor* rows, const BatchToken* tokens, const std::vector<int32_t>& outputs) {
        values.resize(outputs.size() * n_embd);
        XPCOM_TRY(ReadFloats(rows, values.data(), values.size()));
        for (size_t i = 0; i < outputs.size(); ++i) {
          double* sum = sums.data() + static_cast<size_t>(tokens[outputs[i]].output) * n_embd;
          for (size_t k = 0; k < n_embd; ++k) sum[k] += double{values[i * n_embd + k]};
        }
        return xpcom::Result::Ok;
      };
      if (model_->encoder) {
        XPCOM_TRY(EvalTexts(batch, texts, add));
      } else {
        Rollback free_cells(*this);  // also after success
        XPCOM_TRY(EvalAll(batch, OutputKind::Hidden, add));
      }

      std::vector<double> scales(static_cast<size_t>(n_rows), 1.0);
      if (pooling == PoolingType::Mean) {
        for (size_t i = 0; i < texts.size(); ++i) {
          if (text_rows[i] >= 0) scales[static_cast<size_t>(text_rows[i])] = 1.0 / texts[i].count;
        }
      }
      std::vector<float> embeddings(sums.size());
      for (size_t row = 0; row < scales.size(); ++row) {
        const double* sum = sums.data() + row * n_embd;
        double scale = scales[row];
        if (p.normalize != 0u) {
          const double square = std::inner_product(sum, sum + n_embd, sum, 0.0);
          scale = square > 0.0 ? 1.0 / std::sqrt(square) : 0.0;
        }
        for (size_t k = 0; k < n_embd; ++k) embeddings[row * n_embd + k] = static_cast<float>(sum[k] * scale);
      }
      if (rank) XPCOM_TRY(Classify(embeddings));
      embedding_size_ = rank ? model_->n_classes : model_->info.n_embd;
      embeddings_ = std::move(embeddings);
      text_rows_ = std::move(text_rows);
      token_rows_ = std::move(token_rows);
      return xpcom::Result::Ok;
    });
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetEmbedding(int32_t seq, MutableFloatSlice out_values) const override {
    if (!IsSequence(seq)) return xpcom::Result::ErrInvalidArg;
    return CopyEmbedding(text_rows_.empty() ? -1 : text_rows_[static_cast<size_t>(seq)], out_values);
  }

  XPCOM_METHOD_IMPL(xpcom::Result)
  GetTokenEmbedding(uint32_t batch_index, MutableFloatSlice out_values) const override {
    if (batch_index >= token_rows_.size()) return xpcom::Result::ErrOutOfRange;
    return CopyEmbedding(token_rows_[batch_index], out_values);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetDefaultPooling(PoolingType* out_pooling) const override {
    XPCOM_ENSURE_ARG_POINTER(out_pooling);
    *out_pooling = model_->pooling;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SeqRemove(int32_t seq, int32_t p0, int32_t p1) override {
    if (!IsSequence(seq)) return xpcom::Result::ErrInvalidArg;
    return RemoveTokens(static_cast<size_t>(seq), p0, RangeEnd(p1));
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SeqCopy(int32_t src, int32_t dst, int32_t p0, int32_t p1) override {
    if (!IsSequence(src) || !IsSequence(dst)) return xpcom::Result::ErrInvalidArg;
    return Guard([&] {
      const size_t from = static_cast<size_t>(src), to = static_cast<size_t>(dst);
      if (IsRecurrent()) {
        const int64_t end = std::max(cells_.Get(from).End(), cells_.Get(to).End());
        if (p0 > 0 || RangeEnd(p1) < end) return xpcom::Result::ErrNotImplemented;
      }
      if (small_window_) {
        if (!WindowIsComplete({{to, 0, p0}, {from, p0, RangeEnd(p1)}, {to, RangeEnd(p1), kEnd}})) {
          return xpcom::Result::ErrNotImplemented;
        }
        llm::KvCells window_cells = window_cells_;  // in case the other copy fails
        window_cells.Copy(from, to, p0, RangeEnd(p1));
        cells_.Copy(from, to, p0, RangeEnd(p1));
        window_cells_ = std::move(window_cells);
        return xpcom::Result::Ok;
      }
      cells_.Copy(from, to, p0, RangeEnd(p1));
      if (IsRecurrent()) states_.GetRows()[to] = states_.GetRows()[from];
      return xpcom::Result::Ok;
    });
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SeqKeep(int32_t seq) override {
    if (!IsSequence(seq)) return xpcom::Result::ErrInvalidArg;
    cells_.Keep(static_cast<size_t>(seq));
    if (small_window_) window_cells_.Keep(static_cast<size_t>(seq));
    std::vector<int32_t>& rows = states_.GetRows();
    for (size_t i = 0; i < rows.size(); ++i) {
      if (i != static_cast<size_t>(seq)) rows[i] = -1;
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SeqShift(int32_t seq, int32_t p0, int32_t p1, int32_t delta) override {
    if (!IsSequence(seq)) return xpcom::Result::ErrInvalidArg;
    if (IsRecurrent()) return xpcom::Result::ErrNotImplemented;
    return Guard([&] { return Shift(static_cast<size_t>(seq), p0, RangeEnd(p1), delta); });
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetSeqLength(int32_t seq, uint32_t* out_length) const override {
    XPCOM_ENSURE_ARG_POINTER(out_length);
    if (!IsSequence(seq)) return xpcom::Result::ErrInvalidArg;
    *out_length = static_cast<uint32_t>(cells_.Get(static_cast<size_t>(seq)).End());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetLogits(MutableFloatSlice out_logits) const override {
    if (logits_.empty()) return xpcom::Result::ErrNotInitialized;
    if (out_logits.data == nullptr || out_logits.length < logits_.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    std::memcpy(out_logits.data, logits_.data(), logits_.size() * sizeof(float));
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SampleNextToken(SamplingParams params,
                                                   int32_t* out_token_id) override {
    XPCOM_ENSURE_ARG_POINTER(out_token_id);
    if (logits_.empty()) {
      return xpcom::Result::ErrNotInitialized;
    }

    if (params.temperature > 0.0f && params.top_k != 1u && (!rng_seeded_ || last_seed_ != params.seed)) {
      rng_.seed(params.seed);
      last_seed_ = params.seed;
      rng_seeded_ = true;
    }
    llm::SamplerConfig cfg{};
    cfg.temperature = params.temperature;
    cfg.top_k = params.top_k;
    cfg.top_p = params.top_p;
    cfg.temperature_last = false;
    *out_token_id = llm::SampleToken(logits_, cells_.Get(0).tokens, cfg, rng_);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Generate(Int32Slice prompt_tokens,
                                            GenerationParams params,
                                            ITokenStreamCallback* callback,
                                            xpcom::IBuffer** out_text,
                                            GenerationStats* out_stats) override {
    XPCOM_ENSURE_ARG_POINTER(out_text);
    XPCOM_ENSURE_ARG_POINTER(out_stats);
    *out_text = nullptr;
    *out_stats = GenerationStats{};

    if (prompt_tokens.Empty() || prompt_tokens.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }

    XPCOM_TRY(ResetKvCache());
    return RunGeneration(
        prompt_tokens, params.max_new_tokens, params.stop_token_id, false,
        [&](const std::vector<int32_t>&, int32_t* id) { return SampleNextToken(params.sampling, id); }, {}, std::nullopt,
        nullptr, callback, out_text, out_stats);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GenerateEx(Int32Slice prompt_tokens,
                                              GenerationExParams* params,
                                              ITokenStreamCallback* callback,
                                              xpcom::IBuffer** out_text,
                                              GenerationStats* out_stats) override {
    return GenerateWith(prompt_tokens, params, nullptr, callback, out_text, out_stats);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GenerateSpeculative(Int32Slice prompt_tokens,
                                                       GenerationExParams* params,
                                                       SpeculativeParams* speculative,
                                                       ITokenStreamCallback* callback,
                                                       xpcom::IBuffer** out_text,
                                                       GenerationStats* out_stats,
                                                       SpeculativeStats* out_speculative_stats) override {
    XPCOM_ENSURE_ARG_POINTER(speculative);
    XPCOM_ENSURE_ARG_POINTER(out_text);
    XPCOM_ENSURE_ARG_POINTER(out_stats);
    *out_text = nullptr;
    *out_stats = GenerationStats{};
    const uint32_t stats_size = out_speculative_stats != nullptr ? out_speculative_stats->struct_size : sizeof(uint32_t);
    if (speculative->struct_size < sizeof(uint32_t) || stats_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    SpeculativeParams p{};
    std::memcpy(&p, speculative, std::min<size_t>(speculative->struct_size, sizeof(p)));
    const auto write_stats = [&](SpeculativeStats stats) {
      if (out_speculative_stats == nullptr) return;
      stats.struct_size = stats_size;
      std::memcpy(out_speculative_stats, &stats, std::min<size_t>(stats_size, sizeof(stats)));
    };
    write_stats({});
    if (p.drafter == nullptr || p.draft_max == 0u || p.draft_min > p.draft_max) return xpcom::Result::ErrInvalidArg;
    if (model_->encoder || IsRecurrent()) return xpcom::Result::ErrNotImplemented;
    if (auto with_model = xpcom::QueryInterface<llm::IModelDrafterInternal>(p.drafter);
        with_model && with_model->UsesContext(static_cast<IInferenceContext*>(this))) {
      return xpcom::Result::ErrInvalidArg;
    }
    Speculation speculation(p);
    const xpcom::Result hr = GenerateWith(prompt_tokens, params, &speculation, callback, out_text, out_stats);
    write_stats(speculation.stats);
    return hr;
  }

  XPCOM_METHOD_IMPL(void) GetDraftTraits(llm::DraftTraits* out_traits) const override {
    *out_traits = MakeDraftTraits(*model_);
    out_traits->max_seq_len = SequenceLimit();
    out_traits->max_sequences = params_.max_sequences;
  }

  static llm::DraftTraits MakeDraftTraits(const LoadedModelData& model) noexcept {
    llm::DraftTraits traits{};
    traits.tokenizer = &model.tokenizer;
    traits.vocab_size = model.info.vocab_size;
    traits.eos_token_id = model.info.eos_token_id;
    traits.can_go_back = !model.encoder && model.recurrent.kind == llm::Recurrence::None;
    return traits;
  }

 private:
  // Of one GenerateSpeculative call.
  struct Speculation {
    explicit Speculation(const SpeculativeParams& p) : params(p), length(p.draft_min, p.draft_max, p.adaptive != 0u) {}

    SpeculativeParams params;
    llm::DraftLength length;
    SpeculativeStats stats{};
    std::vector<int32_t> text;     // the accepted tokens, with the last one that was picked
    std::vector<int32_t> draft;    // what the drafter suggested; not in the cache
    std::vector<int32_t> drafted;  // of the last evaluation, and behind text in the cache
    size_t used = 0;               // how many of them were accepted
    std::vector<float> logits;     // after the token before the draft, and after each one of it
  };

  xpcom::Result GenerateWith(Int32Slice prompt_tokens,
                             GenerationExParams* params,
                             Speculation* speculation,
                             ITokenStreamCallback* callback,
                             xpcom::IBuffer** out_text,
                             GenerationStats* out_stats) {
    XPCOM_ENSURE_ARG_POINTER(params);
    XPCOM_ENSURE_ARG_POINTER(out_text);
    XPCOM_ENSURE_ARG_POINTER(out_stats);
    *out_text = nullptr;
    *out_stats = GenerationStats{};
    reused_tokens_ = 0;

    if (prompt_tokens.Empty() || prompt_tokens.data == nullptr || params->struct_size < sizeof(uint32_t)) {
      return xpcom::Result::ErrInvalidArg;
    }
    GenerationExParams p{};
    std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    // Written so that NaN fails too.
    if (!(p.repeat_penalty > 0.0f) || !std::isfinite(p.repeat_penalty) || !std::isfinite(p.temperature) ||
        !std::isfinite(p.top_p) || !std::isfinite(p.min_p) || !std::isfinite(p.frequency_penalty) ||
        !std::isfinite(p.presence_penalty) || (p.stop_strings.data == nullptr && p.stop_strings.length != 0)) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (prompt_tokens.length > SequenceLimit()) {
      return xpcom::Result::ErrOutOfRange;
    }

    try {
      std::vector<std::string> stops;
      for (size_t i = 0; i < p.stop_strings.length; ++i) {
        stops.push_back(p.stop_strings.data[i].ToString());
        if (stops.back().empty()) return xpcom::Result::ErrInvalidArg;
      }

      // Keep the matching start of the KV cache. Evaluate at least one token, to have logits to sample.
      size_t common = 0;
      if (p.reuse_kv_prefix != 0u) {
        const llm::KvCells::Sequence& s = cells_.Get(0);
        const size_t limit = std::min(s.Size(), prompt_tokens.length - 1u);
        while (common < limit && s.tokens[common] == prompt_tokens.data[common] &&
               s.positions[common] == static_cast<int32_t>(common)) {
          ++common;
        }
        if (!CanRemove(0, common == 0u ? 0 : int64_t{s.positions[common - 1u]} + 1, kEnd)) common = 0;
      }
      XPCOM_TRY(RemoveTokens(0, common == 0u ? 0 : cells_.Get(0).positions[common - 1u] + int64_t{1}, RangeEnd(-1)));
      reused_tokens_ = static_cast<uint32_t>(common);
      total_reused_tokens_ += common;

      llm::SamplerConfig cfg{};
      cfg.temperature = p.temperature;
      cfg.top_k = p.top_k;
      cfg.top_p = p.top_p;
      cfg.min_p = p.min_p;
      cfg.repeat_penalty = p.repeat_penalty;
      cfg.frequency_penalty = p.frequency_penalty;
      cfg.presence_penalty = p.presence_penalty;
      cfg.repeat_last_n = p.repeat_last_n;
      std::mt19937_64 rng(p.seed);
      if (p.sampler != nullptr) {
        XPCOM_TRY(p.sampler->Reset());
        for (size_t i = 0; i < prompt_tokens.length; ++i) XPCOM_TRY(p.sampler->Accept(prompt_tokens.data[i]));
      }
      if (p.grammar != nullptr) XPCOM_TRY(p.grammar->Reset());
      std::vector<TokenCandidate> candidates;
      std::vector<float> allowed_logits;
      const auto pick = [&](const std::vector<float>& logits, const std::vector<int32_t>& text, int32_t* id) {
        if (p.sampler != nullptr) return SampleWith(p.sampler, logits, candidates, id);
        *id = llm::SampleToken(logits, text, cfg, rng);
        return xpcom::Result::Ok;
      };
      const auto sample = [&](const std::vector<int32_t>& text, int32_t* id) {
        XPCOM_TRY(pick(logits_, text, id));
        if (p.grammar != nullptr) {
          TokenCandidate picked{*id, 0.0f, 0.0f};
          TokenCandidates one{};
          one.data = &picked;
          one.size = 1;
          XPCOM_TRY(p.grammar->Apply(&one));
          if (one.size == 0u || !(picked.logit > -std::numeric_limits<float>::infinity())) {
            XPCOM_TRY(FindAllowedLogits(p.grammar, candidates, allowed_logits));
            XPCOM_TRY(pick(allowed_logits, text, id));
            // Rounding could pick a token without any probability.
            if (!(allowed_logits[static_cast<size_t>(*id)] > -std::numeric_limits<float>::infinity())) {
              *id = static_cast<int32_t>(std::max_element(allowed_logits.begin(), allowed_logits.end()) -
                                         allowed_logits.begin());
            }
          }
          XPCOM_TRY(p.grammar->Accept(*id));
        }
        return p.sampler != nullptr ? p.sampler->Accept(*id) : xpcom::Result::Ok;
      };
      XPCOM_TRY(RunGeneration(Int32Slice(prompt_tokens.data + common, prompt_tokens.length - common),
                              p.max_new_tokens, p.stop_token_id, p.grammar != nullptr, sample, std::move(stops),
                              p.context_shift != 0u ? std::optional(p.context_keep) : std::nullopt, speculation,
                              callback, out_text, out_stats));
      out_stats->prompt_tokens = static_cast<uint32_t>(prompt_tokens.length);
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

 public:
  XPCOM_METHOD_IMPL(xpcom::Result) GetReusedTokenCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = reused_tokens_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) TruncateKvCache(uint32_t new_pos) override {
    if (new_pos > Position()) return xpcom::Result::ErrOutOfRange;
    return RemoveTokens(0, new_pos, RangeEnd(-1));
  }

  XPCOM_METHOD_IMPL(xpcom::Result) ShiftKvCache(uint32_t keep_n, uint32_t discard_n) override {
    if (keep_n > Position() || discard_n > Position() - keep_n) return xpcom::Result::ErrOutOfRange;
    if (discard_n == 0u) return xpcom::Result::Ok;
    if (IsRecurrent()) return xpcom::Result::ErrNotImplemented;
    return Guard([&] {
      // Before anything is dropped: is there room for copies of what other sequences use too?
      const llm::KvCells::Sequence& s = cells_.Get(0);
      const size_t first = s.CountBefore(keep_n);
      const size_t moved = s.CountBefore(int64_t{keep_n} + discard_n);
      const size_t n_moved = s.Size() - moved;
      if (!WindowIsComplete({{0, 0, keep_n}, {0, int64_t{keep_n} + discard_n, kEnd, -int64_t{discard_n}}})) {
        return xpcom::Result::ErrNotImplemented;
      }
      if (n_moved - cells_.CountOwn(0, moved, n_moved) > cells_.FreeCount() + cells_.CountOwn(0, first, moved - first)) {
        return xpcom::Result::ErrOutOfRange;
      }
      RemoveCells(0, keep_n, int64_t{keep_n} + discard_n);
      const xpcom::Result hr = Guard([&] { return Shift(0, keep_n, RangeEnd(-1), -int64_t{discard_n}); });
      if (xpcom::Failed(hr)) Drop(0, keep_n, kEnd);
      return hr;
    });
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetKvCacheStats(KvCacheStats* stats) const override {
    XPCOM_ENSURE_ARG_POINTER(stats);
    if (stats->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    KvCacheStats s{};
    s.struct_size = stats->struct_size;
    s.k_cache_type = params_.k_cache_type;
    s.v_cache_type = params_.v_cache_type;
    s.max_seq_len = params_.max_seq_len;
    s.current_pos = Position();
    s.used_cells = static_cast<uint32_t>(params_.max_seq_len - cells_.FreeCount());
    s.last_reused_tokens = reused_tokens_;
    s.total_reused_tokens = total_reused_tokens_;
    s.allocated_bytes = states_.ByteSize();
    for (const LayerKv& kv : kv_cache_) {
      for (ITensor* t : {kv.k.Get(), kv.v.Get()}) {
        if (t == nullptr) continue;
        TensorDesc d{};
        XPCOM_TRY(t->GetDesc(&d));
        s.allocated_bytes += d.ByteSize();
      }
    }
    std::memcpy(stats, &s, std::min<size_t>(s.struct_size, sizeof(s)));
    return xpcom::Result::Ok;
  }

  // The state is a StateHeader, the token IDs, the logits, and for each layer the used rows of the key cache
  // and of the value cache. Recurrent models have the states of the layers instead of these rows. With a small window
  // cache, a uint32_t after the header says how many tokens the rows of the layers with a window are for.
  XPCOM_METHOD_IMPL(xpcom::Result) SaveState(xpcom::IBuffer** out_state) const override {
    XPCOM_ENSURE_ARG_POINTER(out_state);
    *out_state = nullptr;
    if (model_->encoder) return xpcom::Result::ErrNotImplemented;
    try {
      StateHeader header{};
      const llm::KvCells::Sequence& s = cells_.Get(0);
      if (static_cast<size_t>(s.End()) != s.Size()) return xpcom::Result::ErrNotImplemented;  // there is a gap
      XPCOM_TRY(MakeStateHeader(static_cast<uint32_t>(s.Size()), header));
      uint32_t n_window = 0;
      if (small_window_) {
        // As many as fit into any context with this window, but only those without a gap before them.
        const llm::KvCells::Sequence& w = window_cells_.Get(0);
        const auto limit = std::min<size_t>(w.Size(), size_t{2} * (model_->sliding_window - 1u));
        while (n_window < limit && w.positions[w.Size() - 1u - n_window] == s.End() - 1 - static_cast<int32_t>(n_window)) {
          ++n_window;
        }
      }
      std::vector<uint8_t> state(StateSize(header, n_window));
      uint8_t* at = state.data();
      const auto put = [&](const void* data, size_t size) {
        if (size > 0u) std::memcpy(at, data, size);
        at += size;
      };
      put(&header, sizeof(header));
      if (small_window_) put(&n_window, sizeof(n_window));
      put(s.tokens.data(), s.Size() * sizeof(int32_t));
      put(logits_.data(), logits_.size() * sizeof(float));
      XPCOM_TRY(ForEachUsedCache(n_window, [&](ITensor* rows, size_t size) {
        XPCOM_TRY(rows->ReadData(xpcom::MutableByteSlice(at, size)));
        at += size;
        return xpcom::Result::Ok;
      }));
      return xpcom::CreateBuffer(xpcom::ByteSlice(state.data(), state.size()), out_state);
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LoadState(xpcom::ByteSlice state) override {
    if (model_->encoder) return xpcom::Result::ErrNotImplemented;
    // The data may come from a file anyone could have written, so check all of it before changing anything.
    if (state.data == nullptr || state.length < sizeof(StateHeader)) return xpcom::Result::ErrInvalidArg;
    try {
      StateHeader header{};
      std::memcpy(&header, state.data, sizeof(header));
      StateHeader expected{};
      XPCOM_TRY(MakeStateHeader(header.n_tokens, expected));
      if (std::memcmp(&header, &expected, sizeof(header)) != 0) return xpcom::Result::ErrInvalidArg;
      const llm::KvCells::Sequence& old = cells_.Get(0);
      if (header.n_tokens > SequenceLimit()) return xpcom::Result::ErrOutOfRange;
      if (header.n_tokens > cells_.FreeCount() + cells_.CountOwn(0, 0, old.Size())) return xpcom::Result::ErrOutOfRange;
      const uint8_t* at = state.data + sizeof(header);
      uint32_t n_window = 0;
      if (small_window_) {
        if (state.length < sizeof(header) + sizeof(n_window)) return xpcom::Result::ErrInvalidArg;
        std::memcpy(&n_window, at, sizeof(n_window));
        at += sizeof(n_window);
        const uint32_t needed = std::min(header.n_tokens, model_->sliding_window - 1u);
        const uint64_t most = std::min<uint64_t>(header.n_tokens, uint64_t{2} * (model_->sliding_window - 1u));
        if (n_window < needed || n_window > most) return xpcom::Result::ErrInvalidArg;
      }
      if (state.length != StateSize(header, n_window)) return xpcom::Result::ErrInvalidArg;

      std::vector<int32_t> tokens(header.n_tokens);
      if (!tokens.empty()) std::memcpy(tokens.data(), at, tokens.size() * sizeof(int32_t));
      at += tokens.size() * sizeof(int32_t);
      for (int32_t id : tokens) {
        if (id < 0 || static_cast<uint32_t>(id) >= model_->info.vocab_size) return xpcom::Result::ErrInvalidArg;
      }
      std::vector<float> logits(logits_.size());
      std::memcpy(logits.data(), at, logits.size() * sizeof(float));
      at += logits.size() * sizeof(float);
      for (float l : logits) {
        if (!std::isfinite(l)) return xpcom::Result::ErrInvalidArg;
      }

      std::vector<llm::KvCells::Range> keep(window_cells_.SequenceCount());
      RemoveCells(0, 0, kEnd);
      if (IsRecurrent()) states_.GetRows()[0] = -1;
      Rollback rollback(*this);  // in case writing fails half way
      if (IsRecurrent() && !tokens.empty()) {
        const int32_t row = states_.FindFree({});
        if (row < 0) return xpcom::Result::ErrFailure;
        states_.GetRows()[0] = row;
      }
      for (size_t i = 0; i < tokens.size(); ++i) cells_.Append(0, tokens[i], static_cast<int32_t>(i));
      if (small_window_) {
        if (!window_cells_.MakeRoom(n_window, NeededRows(), keep)) return xpcom::Result::ErrFailure;
        for (size_t i = tokens.size() - n_window; i < tokens.size(); ++i) {
          window_cells_.Append(0, tokens[i], static_cast<int32_t>(i));
        }
      }
      XPCOM_TRY(ForEachUsedCache(n_window, [&](ITensor* rows, size_t size) {
        XPCOM_TRY(rows->WriteData(xpcom::ByteSlice(at, size)));
        at += size;
        return xpcom::Result::Ok;
      }));
      rollback.Cancel();
      logits_ = std::move(logits);
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

 private:
  struct BatchToken {
    int32_t id = 0;
    int32_t position = 0;
    uint32_t seq = 0;
    int32_t output = -1;  // which row of the results it gets
  };

  // The tokens of a sequence in a batch, or -1.
  struct TextRange {
    int32_t first = -1;
    int32_t last = -1;
    uint32_t count = 0;
  };

  enum class OutputKind { Logits, Hidden };
  // Gets the results of a chunk: one row for each of the outputs, which are places in the chunk.
  using OutputFn = std::function<xpcom::Result(ITensor* rows, const BatchToken* chunk, const std::vector<int32_t>& outputs)>;

  // Takes back what is added to the sequences after it was made.
  class Rollback {
   public:
    explicit Rollback(LlamaContextImpl& context)
        : context_(context), rows_(context.states_.GetRows()), needed_(context.cells_.SequenceCount()) {
      for (size_t seq = 0; seq < needed_.size(); ++seq) {
        const int64_t end = context.cells_.Get(seq).End();
        needed_[seq] = {end - context.NeededRows(), end};
      }
    }
    ~Rollback() {
      if (cancelled_) return;
      for (size_t seq = 0; seq < needed_.size(); ++seq) context_.RemoveCells(seq, needed_[seq].end, kEnd);
      context_.states_.GetRows().swap(rows_);
    }
    Rollback(const Rollback&) = delete;
    Rollback& operator=(const Rollback&) = delete;
    void Cancel() noexcept { cancelled_ = true; }
    // Where the states of the sequences were. They stay as they are until this is gone.
    const llm::SequenceStates::Rows& OldRows() const noexcept { return rows_; }
    // What the next token of each sequence would have needed from the small window cache.
    const std::vector<llm::KvCells::Range>& NeededRanges() const noexcept { return needed_; }

   private:
    LlamaContextImpl& context_;
    llm::SequenceStates::Rows rows_;
    std::vector<llm::KvCells::Range> needed_;
    bool cancelled_ = false;
  };

  template <typename Fn>
  static xpcom::Result Guard(Fn&& fn) noexcept {
    try {
      return fn();
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  bool IsRecurrent() const noexcept { return model_->recurrent.kind != llm::Recurrence::None; }

  // The size of the cache of the layers with a window, or 0 if they need no smaller one. Each sequence needs the rows of
  // one window for its next token, and those of another one until a batch is done, in case it fails.
  static uint32_t WindowCacheSize(const LoadedModelData& model, const ContextExParams& p) noexcept {
    if (p.small_window_cache == 0u || model.encoder || model.sliding_window == 0u || p.max_ubatch_tokens == 0u) return 0;
    if (std::none_of(model.layers.begin(), model.layers.end(), [](const LayerWeights& lw) { return lw.windowed; })) {
      return 0;
    }
    const uint64_t rows = uint64_t{2} * model.sliding_window * p.max_sequences + p.max_ubatch_tokens;
    return rows < p.max_seq_len ? static_cast<uint32_t>(rows) : 0u;
  }
  bool UsesWindowCells(const LayerWeights& layer) const noexcept { return small_window_ && layer.windowed; }
  // How many positions before a token its window has.
  int64_t NeededRows() const noexcept { return small_window_ ? int64_t{model_->sliding_window} - 1 : 0; }

  // Tokens that a sequence is made of, and how far they move.
  struct Piece {
    size_t seq;
    int64_t begin;
    int64_t end;
    int64_t distance = 0;
  };
  // Whether the small window cache has all rows that the next token of a sequence made of these pieces needs.
  bool WindowIsComplete(std::initializer_list<Piece> pieces) const noexcept {
    if (!small_window_) return true;
    int64_t end = 0;
    for (const Piece& p : pieces) {
      const llm::KvCells::Sequence& s = cells_.Get(p.seq);
      const size_t last = s.CountBefore(p.end);
      if (last > s.CountBefore(p.begin)) end = std::max(end, s.positions[last - 1u] + p.distance + 1);
    }
    for (const Piece& p : pieces) {
      const int64_t begin = std::max(p.begin, end - NeededRows() - p.distance);
      if (begin >= p.end) continue;
      const auto count = [&](const llm::KvCells& cells) {
        return cells.Get(p.seq).CountBefore(p.end) - cells.Get(p.seq).CountBefore(begin);
      };
      if (count(cells_) != count(window_cells_)) return false;
    }
    return true;
  }

  // Whether a sequence can lose a range of positions. The states of recurrent models can only lose all tokens, or none.
  bool CanRemove(size_t seq, int64_t begin, int64_t end) const noexcept {
    if (!IsRecurrent()) return WindowIsComplete({{seq, 0, begin}, {seq, end, kEnd}});
    const llm::KvCells::Sequence& s = cells_.Get(seq);
    const size_t first = s.CountBefore(begin), last = s.CountBefore(end);
    return first >= last || last - first == s.Size();
  }

  void RemoveCells(size_t seq, int64_t begin, int64_t end) noexcept {
    cells_.Remove(seq, begin, end);
    if (small_window_) window_cells_.Remove(seq, begin, end);
  }

  // Removes a range whose rows are lost, or the whole sequence if it can't do without them.
  void Drop(size_t seq, int64_t begin, int64_t end) noexcept {
    if (!CanRemove(seq, begin, end)) {
      begin = 0;
      end = kEnd;
    }
    RemoveCells(seq, begin, end);
  }

  xpcom::Result RemoveTokens(size_t seq, int64_t begin, int64_t end) noexcept {
    if (!CanRemove(seq, begin, end)) return xpcom::Result::ErrNotImplemented;
    RemoveCells(seq, begin, end);
    if (IsRecurrent() && cells_.Get(seq).Size() == 0u) states_.GetRows()[seq] = -1;
    return xpcom::Result::Ok;
  }

  uint32_t Position() const noexcept { return static_cast<uint32_t>(cells_.Get(0).End()); }
  bool IsToken(int32_t id) const noexcept { return id >= 0 && static_cast<uint32_t>(id) < model_->info.vocab_size; }
  bool IsSequence(int32_t seq) const noexcept {
    return seq >= 0 && static_cast<uint32_t>(seq) < params_.max_sequences;
  }
  uint32_t SequenceLimit() const noexcept {
    return params_.max_sequence_tokens != 0u ? params_.max_sequence_tokens : params_.max_seq_len;
  }
  bool IsTooLong(int64_t end) const noexcept {
    return params_.max_sequence_tokens != 0u && end > int64_t{params_.max_sequence_tokens};
  }
  // How many tokens can follow in a sequence.
  size_t RoomFor(size_t seq) const noexcept {
    if (params_.max_sequence_tokens == 0u) return cells_.FreeCount();
    const int64_t left = int64_t{params_.max_sequence_tokens} - cells_.Get(seq).End();
    return std::min(cells_.FreeCount(), static_cast<size_t>(std::max<int64_t>(left, 0)));
  }
  static constexpr int64_t kEnd = std::numeric_limits<int32_t>::max();  // behind all positions
  static int64_t RangeEnd(int32_t p1) noexcept { return p1 < 0 ? kEnd : p1; }
  const float* BatchLogits(int32_t row) const noexcept {
    return batch_logits_.data() + static_cast<size_t>(row) * logits_.size();
  }

  static xpcom::Result ReadFloats(ITensor* tensor, float* out, size_t n) {
    return tensor->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(out), n * sizeof(float)));
  }

  // For outputs that are numbered in the order of the tokens.
  OutputFn LogitsTo(float* logits) const {
    return [this, logits](ITensor* rows, const BatchToken* chunk, const std::vector<int32_t>& outputs) {
      const size_t first = static_cast<size_t>(chunk[outputs.front()].output);
      return ReadFloats(rows, logits + first * logits_.size(), outputs.size() * logits_.size());
    };
  }

  xpcom::Result CopyEmbedding(int32_t row, MutableFloatSlice out) const {
    const size_t n = embedding_size_;
    if (row < 0) return xpcom::Result::ErrNotFound;
    if (out.data == nullptr || out.length < n) return xpcom::Result::ErrInvalidArg;
    std::copy_n(embeddings_.data() + static_cast<size_t>(row) * n, n, out.data);
    return xpcom::Result::Ok;
  }

  // Checks a batch, and that there are enough free cells. Its sequence 0 becomes first_seq.
  xpcom::Result ReadBatch(const BatchDesc& desc,
                          size_t first_seq,
                          BatchDesc& d,
                          std::vector<BatchToken>& batch,
                          std::vector<TextRange>& texts) const {
    if (desc.struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    std::memcpy(&d, &desc, std::min<size_t>(desc.struct_size, sizeof(d)));
    if (d.n_tokens == 0u || d.token_ids == nullptr) return xpcom::Result::ErrInvalidArg;
    batch.resize(d.n_tokens);
    texts.resize(params_.max_sequences);
    std::vector<int64_t> next(texts.size(), -1);  // position, or -1 if it can be any
    bool fits = d.n_tokens <= cells_.FreeCount();
    for (size_t i = 0; i < next.size(); ++i) {
      const llm::KvCells::Sequence& s = cells_.Get(first_seq + i);
      if (s.Size() > 0u) next[i] = s.End();
    }
    for (uint32_t i = 0; i < d.n_tokens; ++i) {
      BatchToken& t = batch[i];
      t.id = d.token_ids[i];
      const int32_t seq = d.seq_ids != nullptr ? d.seq_ids[i] : 0;
      if (!IsToken(t.id) || !IsSequence(seq)) return xpcom::Result::ErrInvalidArg;
      t.seq = static_cast<uint32_t>(first_seq) + static_cast<uint32_t>(seq);
      int64_t& expected = next[static_cast<size_t>(seq)];
      const int64_t position = d.positions != nullptr ? d.positions[i] : std::max<int64_t>(expected, 0);
      if (position < 0 || position >= std::numeric_limits<int32_t>::max() ||
          (expected >= 0 && position != expected)) {
        return xpcom::Result::ErrInvalidArg;
      }
      t.position = static_cast<int32_t>(position);
      expected = position + 1;
      fits = fits && !IsTooLong(expected);
      TextRange& text = texts[static_cast<size_t>(seq)];
      if (text.first < 0) text.first = static_cast<int32_t>(i);
      text.last = static_cast<int32_t>(i);
      ++text.count;
    }
    return fits ? xpcom::Result::Ok : xpcom::Result::ErrOutOfRange;
  }

  // Evaluates checked tokens, for which there are enough free cells. No sequence changes if this fails.
  xpcom::Result EvalAll(std::vector<BatchToken>& batch, OutputKind kind, const OutputFn& take) {
    last_graphs_ = 0;
    last_fused_ops_ = 0;
    last_dsp_cycles_ = 0;
    Rollback rollback(*this);
    for (const BatchToken& t : batch) cells_.Append(t.seq, t.id, t.position);
    const size_t limit = params_.max_ubatch_tokens > 0u ? params_.max_ubatch_tokens : batch.size();
    for (size_t at = 0; at < batch.size(); at += limit) {
      const BatchToken* chunk = batch.data() + at;
      const auto n = static_cast<uint32_t>(std::min(limit, batch.size() - at));
      if (small_window_) {
        if (!window_cells_.MakeRoom(n, NeededRows(), rollback.NeededRanges())) return xpcom::Result::ErrFailure;
        for (uint32_t i = 0; i < n; ++i) window_cells_.Append(chunk[i].seq, chunk[i].id, chunk[i].position);
      }
      if (!IsRecurrent()) {
        XPCOM_TRY(EvalChunk(chunk, n, kind, take, {}));
        continue;
      }
      // The tokens of each sequence must follow each other.
      std::vector<BatchToken> sorted(chunk, chunk + n);
      std::stable_sort(sorted.begin(), sorted.end(),
                       [](const BatchToken& a, const BatchToken& b) { return a.seq < b.seq; });
      std::vector<int32_t> state_runs;
      XPCOM_TRY(ListStateRuns(sorted, rollback.OldRows(), state_runs));
      XPCOM_TRY(EvalChunk(sorted.data(), n, kind, take, state_runs));
    }
    rollback.Cancel();
    return xpcom::Result::Ok;
  }

  // Moves the sequences of a chunk to new states. The first chunk of a batch reads the old ones, which stay as they are
  // in case the batch fails. The others change the new ones in place. out_runs is as in SequenceStateParams.
  xpcom::Result ListStateRuns(const std::vector<BatchToken>& tokens,
                              const llm::SequenceStates::Rows& old_rows,
                              std::vector<int32_t>& out_runs) {
    std::vector<int32_t>& rows = states_.GetRows();
    for (size_t first = 0; first < tokens.size();) {
      const size_t seq = tokens[first].seq;
      size_t last = first;
      while (last < tokens.size() && tokens[last].seq == seq) ++last;
      const int32_t read = rows[seq];
      if (read < 0 || read == old_rows[seq]) {
        const int32_t free = states_.FindFree(old_rows);
        if (free < 0) return xpcom::Result::ErrFailure;
        rows[seq] = free;
      }
      out_runs.insert(out_runs.end(), {static_cast<int32_t>(last - first), read, rows[seq]});
      first = last;
    }
    return xpcom::Result::Ok;
  }

  // Whether the tokens are one piece of a sequence that has its token at position i in cell i, up to them.
  static bool IsSimple(const llm::KvCells& cells, const BatchToken* batch, uint32_t n_tok) noexcept {
    const llm::KvCells::Sequence& s = cells.Get(batch[0].seq);
    for (uint32_t i = 0; i < n_tok; ++i) {
      if (batch[i].seq != batch[0].seq) return false;
    }
    const size_t n_seen = s.CountBefore(int64_t{batch[n_tok - 1u].position} + 1);
    for (size_t i = 0; i < n_seen; ++i) {
      if (s.cells[i] != i || s.positions[i] != static_cast<int32_t>(i)) return false;
    }
    return true;
  }

  // The rows that each token sees, for IBatchGraphExt::FlashAttentionRuns.
  static void ListRows(const llm::KvCells& cells,
                       const BatchToken* batch,
                       uint32_t n_tok,
                       uint32_t window,  // 0 = none
                       std::vector<int32_t>& out_runs,
                       std::vector<int32_t>& out_rows) {
    std::vector<size_t> sizes(cells.SequenceCount());  // how many tokens of a sequence are seen
    std::vector<size_t> seen(n_tok);                   // the same by each token
    for (uint32_t i = 0; i < n_tok; ++i) {
      seen[i] = sizes[batch[i].seq] = cells.Get(batch[i].seq).CountBefore(int64_t{batch[i].position} + 1);
    }
    std::vector<int32_t> first_run(sizes.size());
    std::vector<llm::KvCells::Run> runs;
    for (size_t seq = 0; seq < sizes.size(); ++seq) {
      first_run[seq] = static_cast<int32_t>(runs.size());
      cells.AppendRuns(seq, sizes[seq], runs);
    }
    for (const llm::KvCells::Run& run : runs) {
      out_runs.insert(out_runs.end(), {static_cast<int32_t>(run.first), static_cast<int32_t>(run.count)});
    }
    for (uint32_t i = 0; i < n_tok; ++i) {
      const BatchToken& t = batch[i];
      const size_t skip = window > 0u ? cells.Get(t.seq).CountBefore(int64_t{t.position} - window + 1) : 0u;
      out_rows.insert(out_rows.end(), {first_run[t.seq], static_cast<int32_t>(skip),
                                       static_cast<int32_t>(seen[i] - skip)});
    }
  }

  // Writes one row for each token of a chunk into a cache tensor.
  xpcom::Result StoreRows(IComputeGraph* graph,
                          ITensor* cache,
                          ITensor* rows,
                          const std::vector<llm::KvCells::Run>& to) const {
    if (to.size() == 1u) return graph->SetRows(cache, rows, static_cast<int32_t>(to[0].first));
    uint32_t done = 0;
    for (const llm::KvCells::Run& run : to) {
      xpcom::ComPtr<ITensor> part;
      XPCOM_TRY(CacheRows(rows, done, run.count, part));
      XPCOM_TRY(graph->SetRows(cache, part.Get(), static_cast<int32_t>(run.first)));
      done += run.count;
    }
    return xpcom::Result::Ok;
  }

  // Computes some tokens that already have their cells. state_runs is only for recurrent models.
  xpcom::Result EvalChunk(const BatchToken* batch,
                          uint32_t n_tok,
                          OutputKind kind,
                          const OutputFn& take,
                          const std::vector<int32_t>& state_runs) {
    const ModelInfo& mi = model_->info;
    const uint32_t head_dim = model_->head_dim;
    const LatentSizes& latent = model_->latent;
    INpuDevice* dev = model_->device.Get();

    xpcom::ComPtr<IComputeGraph> graph;
    XPCOM_TRY(dev->CreateGraph(graph.Put()));
    const auto upload = [&](const std::vector<int32_t>& values, TensorDesc desc, xpcom::ComPtr<ITensor>& out) {
      XPCOM_TRY(graph->CreateNodeTensor(desc, out.Put()));
      return out->WriteData(
          xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(int32_t)));
    };

    std::vector<int32_t> ids(n_tok);
    std::vector<int32_t> outputs;  // tokens of which the results are needed
    for (uint32_t i = 0; i < n_tok; ++i) {
      ids[i] = batch[i].id;
      if (batch[i].output >= 0) outputs.push_back(static_cast<int32_t>(i));
    }
    if (IsRecurrent()) {  // the tokens are sorted by sequence, but the results must be in the order of the batch
      std::stable_sort(outputs.begin(), outputs.end(),
                       [&](int32_t a, int32_t b) { return batch[a].output < batch[b].output; });
    }
    xpcom::ComPtr<ITensor> tok_tensor;
    XPCOM_TRY(upload(ids, TensorDesc::Make1D(DataType::I32, n_tok), tok_tensor));

    // A single text whose cells are in order needs no lists.
    const int32_t start_pos = batch[0].position;
    auto lists = xpcom::QueryInterface<IBatchGraphExt>(graph.Get());
    xpcom::ComPtr<ITensor> positions;
    if (!IsRecurrent() && !IsSimple(cells_, batch, n_tok)) {
      if (!lists) return xpcom::Result::ErrNotImplemented;
      std::vector<int32_t> position_list(n_tok);
      for (uint32_t i = 0; i < n_tok; ++i) position_list[i] = batch[i].position;
      XPCOM_TRY(upload(position_list, TensorDesc::Make1D(DataType::I32, n_tok), positions));
    }
    // How the layers use their cache.
    struct CacheUse {
      bool known = false;
      bool simple = false;
      std::vector<llm::KvCells::Run> new_cells;  // where the keys and values go
      xpcom::ComPtr<ITensor> runs, rows;         // unless it is simple
    };
    CacheUse uses[2];  // without and with the window
    for (const LayerWeights& lw : model_->layers) {
      CacheUse& use = uses[lw.windowed ? 1 : 0];
      if (use.known) continue;
      use.known = true;
      const llm::KvCells& cells = UsesWindowCells(lw) ? window_cells_ : cells_;
      // All tokens that follow each other in the batch and in the cache are one run.
      for (uint32_t i = 0; i < n_tok; ++i) {
        const llm::KvCells::Sequence& s = cells.Get(batch[i].seq);
        const uint32_t cell = s.cells[s.CountBefore(batch[i].position)];
        if (!use.new_cells.empty() && use.new_cells.back().first + use.new_cells.back().count == cell) {
          ++use.new_cells.back().count;
        } else {
          use.new_cells.push_back({cell, 1u});
        }
      }
      use.simple = IsSimple(cells, batch, n_tok);
      if (use.simple) continue;
      if (!lists) return xpcom::Result::ErrNotImplemented;
      std::vector<int32_t> run_list, row_list;
      ListRows(cells, batch, n_tok, lw.windowed ? model_->sliding_window : 0u, run_list, row_list);
      XPCOM_TRY(upload(run_list, TensorDesc::Make2D(DataType::I32, 2, run_list.size() / 2u), use.runs));
      XPCOM_TRY(upload(row_list, TensorDesc::Make2D(DataType::I32, 3, n_tok), use.rows));
    }
    // Only for models that need it.
    auto decoder = xpcom::QueryInterface<IDecoderGraphExt>(graph.Get());
    if (!decoder && (model_->attention_soft_cap > 0.0f || model_->logit_soft_cap > 0.0f)) {
      return xpcom::Result::ErrNotImplemented;
    }
    auto encoder = xpcom::QueryInterface<IEncoderGraphExt>(graph.Get());
    auto unary = xpcom::QueryInterface<IUnaryGraphExt>(graph.Get());
    const bool layer_norm = model_->arch->layer_norm;
    if (!encoder && (layer_norm || model_->activation == llm::Activation::Gelu)) return xpcom::Result::ErrNotImplemented;
    if (!unary && (model_->activation == llm::Activation::GeluErf || model_->activation == llm::Activation::ReluSquared)) {
      return xpcom::Result::ErrNotImplemented;
    }
    const auto add_bias = [&](xpcom::ComPtr<ITensor>& x, const xpcom::ComPtr<ITensor>& bias) {
      if (!bias) return xpcom::Result::Ok;
      xpcom::ComPtr<ITensor> sum;
      XPCOM_TRY(graph->Add(x.Get(), bias.Get(), sum.Put()));
      x = std::move(sum);
      return xpcom::Result::Ok;
    };
    const auto multiply = [&](const xpcom::ComPtr<ITensor>& weight, const xpcom::ComPtr<ITensor>& x,
                              const xpcom::ComPtr<ITensor>& bias, xpcom::ComPtr<ITensor>& out) {
      XPCOM_TRY(graph->MulMat(weight.Get(), x.Get(), out.Put()));
      return add_bias(out, bias);
    };
    const auto normalize = [&](const xpcom::ComPtr<ITensor>& x, const xpcom::ComPtr<ITensor>& weight,
                               const xpcom::ComPtr<ITensor>& bias, xpcom::ComPtr<ITensor>& out) {
      xpcom::ComPtr<ITensor> norm, scaled;
      XPCOM_TRY(layer_norm ? encoder->LayerNorm(x.Get(), mi.rms_norm_eps, norm.Put())
                           : graph->RmsNorm(x.Get(), mi.rms_norm_eps, norm.Put()));
      XPCOM_TRY(graph->Mul(norm.Get(), weight.Get(), scaled.Put()));
      out = std::move(scaled);
      return add_bias(out, bias);
    };
    const auto activate = [&](const xpcom::ComPtr<ITensor>& x, xpcom::ComPtr<ITensor>& out) {
      switch (model_->activation) {
        case llm::Activation::Gelu: return encoder->GELU(x.Get(), out.Put());
        case llm::Activation::GeluErf: return unary->Unary(UnaryOp::GeluErf, x.Get(), out.Put());
        case llm::Activation::ReluSquared: {
          xpcom::ComPtr<ITensor> relu;
          XPCOM_TRY(unary->Unary(UnaryOp::Relu, x.Get(), relu.Put()));
          return graph->Mul(relu.Get(), relu.Get(), out.Put());
        }
        case llm::Activation::SiLU: break;
      }
      return graph->SiLU(x.Get(), out.Put());
    };
    const xpcom::ComPtr<ITensor> no_bias;
    auto mixture = xpcom::QueryInterface<IExpertGraphExt>(graph.Get());
    if (!mixture && (model_->n_experts > 0u || model_->arch->attention_sinks)) return xpcom::Result::ErrNotImplemented;
    auto row_parts = xpcom::QueryInterface<IRowGraphExt>(graph.Get());
    if (!row_parts && latent.rank > 0u) return xpcom::Result::ErrNotImplemented;
    // With latent attention: the number of each head for each token, or the number of each token for each of its heads.
    xpcom::ComPtr<ITensor> head_ids;
    if (latent.rank > 0u) {
      std::vector<int32_t> numbers(size_t{n_tok} * mi.n_heads);
      for (size_t i = 0; i < numbers.size(); ++i) {
        numbers[i] = static_cast<int32_t>(latent.cached ? i % mi.n_heads : i / mi.n_heads);
      }
      XPCOM_TRY(upload(numbers, latent.cached ? TensorDesc::Make2D(DataType::I32, mi.n_heads, n_tok)
                                              : TensorDesc::Make1D(DataType::I32, numbers.size()), head_ids));
    }
    // The queries, keys and values of latent attention. There are no values if the cache has the latent vectors.
    // The part with the position comes first in each query and key, so that RoPE is as with other models.
    const auto project_latent = [&](const LayerWeights& lw, const xpcom::ComPtr<ITensor>& in, xpcom::ComPtr<ITensor>& q,
                                    xpcom::ComPtr<ITensor>& k, xpcom::ComPtr<ITensor>& v) {
      const uint32_t rot = model_->rope_n_dims, plain = latent.k_dim - rot;
      const auto as_3d = [&](const xpcom::ComPtr<ITensor>& x, uint32_t dim, uint32_t heads, xpcom::ComPtr<ITensor>& out) {
        return MakeReshapedView(dev, x.Get(), TensorDesc::Make3D(DataType::F32, dim, heads, n_tok), out);
      };
      xpcom::ComPtr<ITensor> q_in = in, q_flat, q_heads, q_plain, q_rot;
      if (lw.q_down) {
        xpcom::ComPtr<ITensor> small;
        XPCOM_TRY(graph->MulMat(lw.q_down.Get(), in.Get(), small.Put()));
        XPCOM_TRY(normalize(small, lw.q_down_norm, no_bias, q_in));
      }
      XPCOM_TRY(graph->MulMat(lw.wq.Get(), q_in.Get(), q_flat.Put()));
      XPCOM_TRY(as_3d(q_flat, latent.k_dim, mi.n_heads, q_heads));
      XPCOM_TRY(row_parts->SliceRows(q_heads.Get(), 0, plain, q_plain.Put()));
      XPCOM_TRY(row_parts->SliceRows(q_heads.Get(), plain, rot, q_rot.Put()));

      xpcom::ComPtr<ITensor> both, vectors, k_rot;
      XPCOM_TRY(graph->MulMat(lw.latent_down.Get(), in.Get(), both.Put()));
      XPCOM_TRY(row_parts->SliceRows(both.Get(), 0, latent.rank, vectors.Put()));
      XPCOM_TRY(row_parts->SliceRows(both.Get(), latent.rank, rot, k_rot.Put()));
      XPCOM_TRY(normalize(vectors, lw.latent_norm, no_bias, vectors));
      if (latent.cached) {
        // q * (up * x) = (q * up) * x, so that the keys of the heads are never needed.
        xpcom::ComPtr<ITensor> q_latent, k_flat;
        XPCOM_TRY(mixture->MulMatId(lw.k_up.Get(), q_plain.Get(), head_ids.Get(), q_latent.Put()));
        XPCOM_TRY(row_parts->JoinRows(q_rot.Get(), q_latent.Get(), q.Put()));
        XPCOM_TRY(row_parts->JoinRows(k_rot.Get(), vectors.Get(), k_flat.Put()));
        return as_3d(k_flat, rot + latent.rank, 1u, k);
      }
      xpcom::ComPtr<ITensor> kv_flat, kv, k_plain, k_rot_flat, k_rot_heads;
      XPCOM_TRY(graph->MulMat(lw.kv_up.Get(), vectors.Get(), kv_flat.Put()));
      XPCOM_TRY(as_3d(kv_flat, plain + latent.v_dim, mi.n_heads, kv));
      XPCOM_TRY(row_parts->SliceRows(kv.Get(), 0, plain, k_plain.Put()));
      XPCOM_TRY(row_parts->SliceRows(kv.Get(), plain, latent.v_dim, v.Put()));
      XPCOM_TRY(graph->GetRows(k_rot.Get(), head_ids.Get(), k_rot_flat.Put()));  // the same for all heads
      XPCOM_TRY(as_3d(k_rot_flat, rot, mi.n_heads, k_rot_heads));
      XPCOM_TRY(row_parts->JoinRows(q_rot.Get(), q_plain.Get(), q.Put()));
      return row_parts->JoinRows(k_rot_heads.Get(), k_plain.Get(), k.Put());
    };
    // The gate and the other half of an FFN, multiplied.
    const auto combine = [&](const xpcom::ComPtr<ITensor>& gate, const xpcom::ComPtr<ITensor>& up,
                             xpcom::ComPtr<ITensor>& out) {
      xpcom::ComPtr<ITensor> active;
      if (!model_->arch->clamped_glu) {
        XPCOM_TRY(activate(gate, active));
        return graph->Mul(active.Get(), up.Get(), out.Put());
      }
      if (!unary) return xpcom::Result::ErrNotImplemented;
      constexpr float kLimit = 7.0f;
      xpcom::ComPtr<ITensor> low_gate, clamped_up, product;
      XPCOM_TRY(mixture->Clamp(gate.Get(), -std::numeric_limits<float>::infinity(), kLimit, low_gate.Put()));
      XPCOM_TRY(unary->Unary(UnaryOp::QuickGelu, low_gate.Get(), active.Put()));
      XPCOM_TRY(mixture->Clamp(up.Get(), -kLimit, kLimit, clamped_up.Put()));
      XPCOM_TRY(graph->Mul(active.Get(), clamped_up.Get(), product.Put()));
      return graph->Add(product.Get(), active.Get(), out.Put());
    };
    const auto run_experts = [&](const LayerWeights& lw, const xpcom::ComPtr<ITensor>& in, xpcom::ComPtr<ITensor>& out) {
      const uint32_t n_used = model_->n_experts_used;
      xpcom::ComPtr<ITensor> scores, chosen, weights, flat_ids;
      XPCOM_TRY(multiply(lw.router, in, lw.router_bias, scores));
      SelectExpertsParams select{};
      select.n_selected = n_used;
      select.gating = model_->expert_gating;
      select.normalize = model_->normalized_experts ? 1u : 0u;
      select.scale = model_->expert_scale;
      select.bias = lw.experts_bias.Get();
      if (select.bias != nullptr && !row_parts) return xpcom::Result::ErrNotImplemented;
      XPCOM_TRY(mixture->SelectExperts(scores.Get(), &select, chosen.Put(), weights.Put()));
      XPCOM_TRY(MakeReshapedView(dev, chosen.Get(), TensorDesc::Make1D(DataType::I32, uint64_t{n_used} * n_tok), flat_ids));
      // The result is a matrix with a row for each expert of each token.
      const auto multiply_by_id = [&](const xpcom::ComPtr<ITensor>& weight, const xpcom::ComPtr<ITensor>& bias,
                                      const xpcom::ComPtr<ITensor>& x, uint32_t rows_per_token,
                                      xpcom::ComPtr<ITensor>& result) {
        TensorDesc xd{}, rd{};
        XPCOM_TRY(x->GetDesc(&xd));
        xpcom::ComPtr<ITensor> x_3d, product;
        XPCOM_TRY(MakeReshapedView(dev, x.Get(), TensorDesc::Make3D(DataType::F32, xd.ne[0], rows_per_token, n_tok), x_3d));
        XPCOM_TRY(mixture->MulMatId(weight.Get(), x_3d.Get(), chosen.Get(), product.Put()));
        XPCOM_TRY(product->GetDesc(&rd));
        XPCOM_TRY(MakeReshapedView(dev, product.Get(),
                                   TensorDesc::Make2D(DataType::F32, rd.ne[0], uint64_t{n_used} * n_tok), result));
        if (!bias) return xpcom::Result::Ok;
        xpcom::ComPtr<ITensor> chosen_bias;
        XPCOM_TRY(graph->GetRows(bias.Get(), flat_ids.Get(), chosen_bias.Put()));
        return add_bias(result, chosen_bias);
      };
      xpcom::ComPtr<ITensor> gate, up, active, down, down_3d;
      XPCOM_TRY(multiply_by_id(lw.experts_gate, lw.experts_gate_bias, in, 1u, gate));
      XPCOM_TRY(multiply_by_id(lw.experts_up, lw.experts_up_bias, in, 1u, up));
      XPCOM_TRY(combine(gate, up, active));
      XPCOM_TRY(multiply_by_id(lw.experts_down, lw.experts_down_bias, active, n_used, down));
      XPCOM_TRY(MakeReshapedView(dev, down.Get(), TensorDesc::Make3D(DataType::F32, mi.n_embd, n_used, n_tok), down_3d));
      return mixture->SumExperts(down_3d.Get(), weights.Get(), out.Put());
    };

    // Embedding lookup -> [n_embd, n_tok].
    xpcom::ComPtr<ITensor> h;
    XPCOM_TRY(graph->GetRows(model_->token_embd.Get(), tok_tensor.Get(), h.Put()));
    if (model_->arch->scaled_embeddings) {
      xpcom::ComPtr<ITensor> scaled;
      XPCOM_TRY(graph->Scale(h.Get(), std::sqrt(static_cast<float>(mi.n_embd)), scaled.Put()));
      h = std::move(scaled);
    }

    if (IsRecurrent()) {
      xpcom::ComPtr<ITensor> state_list;
      XPCOM_TRY(upload(state_runs, TensorDesc::Make2D(DataType::I32, 3, state_runs.size() / 3u), state_list));
      XPCOM_TRY(llm::BuildRecurrentLayers(graph.Get(), dev, model_->recurrent, states_, state_list.Get(), n_tok, h));
    }
    for (uint32_t l = 0; l < model_->layers.size(); ++l) {  // recurrent models have none here
      const LayerWeights& lw = model_->layers[l];
      const CacheUse& use = uses[lw.windowed ? 1 : 0];

      // Attention RMSNorm + scale (automatically fused into HTP_OP_RMS_NORM_MUL on Hexagon).
      xpcom::ComPtr<ITensor> shared_in, attn_in;
      XPCOM_TRY(normalize(h, lw.attn_norm, lw.attn_norm_bias, shared_in));
      if (lw.attn_own_norm) {
        XPCOM_TRY(normalize(h, lw.attn_own_norm, lw.attn_own_norm_bias, attn_in));
      } else {
        attn_in = shared_in;
      }

      xpcom::ComPtr<ITensor> q_3d, k_3d, v_3d;
      if (latent.rank > 0u) {
        XPCOM_TRY(project_latent(lw, attn_in, q_3d, k_3d, v_3d));
      } else {
        // Q, K, V projections (+ optional biases).
        xpcom::ComPtr<ITensor> q_flat, k_flat, v_flat;
        XPCOM_TRY(graph->MulMat(lw.wq.Get(), attn_in.Get(), q_flat.Put()));
        XPCOM_TRY(graph->MulMat(lw.wk.Get(), attn_in.Get(), k_flat.Put()));
        XPCOM_TRY(graph->MulMat(lw.wv.Get(), attn_in.Get(), v_flat.Put()));

        if (lw.bq) {
          xpcom::ComPtr<ITensor> qb;
          XPCOM_TRY(graph->Add(q_flat.Get(), lw.bq.Get(), qb.Put()));
          q_flat = std::move(qb);
        }
        if (lw.bk) {
          xpcom::ComPtr<ITensor> kb;
          XPCOM_TRY(graph->Add(k_flat.Get(), lw.bk.Get(), kb.Put()));
          k_flat = std::move(kb);
        }
        if (lw.bv) {
          xpcom::ComPtr<ITensor> vb;
          XPCOM_TRY(graph->Add(v_flat.Get(), lw.bv.Get(), vb.Put()));
          v_flat = std::move(vb);
        }

        const bool whole_qk_norm = model_->arch->whole_qk_norm;
        if (whole_qk_norm) {
          XPCOM_TRY(normalize(q_flat, lw.q_norm, no_bias, q_flat));
          XPCOM_TRY(normalize(k_flat, lw.k_norm, no_bias, k_flat));
        }

        // Zero-copy 3D views [head_dim, n_heads/n_kv_heads, n_tok].
        XPCOM_TRY(MakeReshapedView(
            dev, q_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_heads, n_tok), q_3d));
        XPCOM_TRY(MakeReshapedView(
            dev, k_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_kv_heads, n_tok), k_3d));
        XPCOM_TRY(MakeReshapedView(
            dev, v_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_kv_heads, n_tok), v_3d));

        // Optional Qwen3 and Gemma 3 per-head Q/K RMSNorm before RoPE.
        if (lw.q_norm && !whole_qk_norm) XPCOM_TRY(normalize(q_3d, lw.q_norm, no_bias, q_3d));
        if (lw.k_norm && !whole_qk_norm) XPCOM_TRY(normalize(k_3d, lw.k_norm, no_bias, k_3d));
      }

      // Apply RoPE (interleaved for Llama, NeoX half-split for Qwen2/Qwen3).
      xpcom::ComPtr<ITensor> q_rope, k_rope;
      if (lw.has_rope) {
        const RopeFrequencies& rope = RopeOf(lw);
        XPCOM_TRY(ApplyRoPE(graph.Get(), q_3d.Get(), rope, start_pos, positions.Get(), q_rope));
        XPCOM_TRY(ApplyRoPE(graph.Get(), k_3d.Get(), rope, start_pos, positions.Get(), k_rope));
      } else {
        q_rope = q_3d;
        k_rope = k_3d;
      }
      if (lw.has_rope && model_->rope_magnitude) {
        for (xpcom::ComPtr<ITensor>* x : {&q_rope, &k_rope}) {
          xpcom::ComPtr<ITensor> scaled;
          XPCOM_TRY(graph->Mul(x->Get(), model_->rope_magnitude.Get(), scaled.Put()));
          *x = std::move(scaled);
        }
      }

      if (RotatesCache(params_.k_cache_type)) {
        XPCOM_TRY(Rotate(graph.Get(), q_rope));
        XPCOM_TRY(Rotate(graph.Get(), k_rope));
      }
      if (v_3d && RotatesCache(params_.v_cache_type)) XPCOM_TRY(Rotate(graph.Get(), v_3d));

      // Write K and V into the persistent KV cache buffers before attention reads them.
      XPCOM_TRY(StoreRows(graph.Get(), kv_cache_[l].k.Get(), k_rope.Get(), use.new_cells));
      if (v_3d) XPCOM_TRY(StoreRows(graph.Get(), kv_cache_[l].v.Get(), v_3d.Get(), use.new_cells));
      ITensor* k_cache = kv_cache_[l].k.Get();
      ITensor* v_cache = v_3d ? kv_cache_[l].v.Get() : k_cache;

      // Causal FlashAttention with GQA support.
      FlashAttnParams fa{};
      fa.start_pos = start_pos;
      fa.kv_len = start_pos + static_cast<int32_t>(n_tok);
      fa.scale = model_->attention_scale;
      fa.causal = 1u;
      const float soft_cap = model_->attention_soft_cap;

      xpcom::ComPtr<ITensor> attn_3d, attn_2d, attn_proj, h_after_attn;
      if (!use.simple && (soft_cap > 0.0f || lw.sinks)) {
        if (!decoder) return xpcom::Result::ErrNotImplemented;
        FlashAttnRunsParams fr{};
        fr.scale = fa.scale;
        fr.soft_cap = soft_cap;
        fr.sinks = lw.sinks.Get();
        XPCOM_TRY(decoder->FlashAttentionRunsEx(q_rope.Get(), k_cache, v_cache, use.runs.Get(),
                                                use.rows.Get(), &fr, attn_3d.Put()));
      } else if (!use.simple) {
        XPCOM_TRY(lists->FlashAttentionRuns(q_rope.Get(), k_cache, v_cache, use.runs.Get(),
                                            use.rows.Get(), fa.scale, attn_3d.Put()));
      } else if (!lw.windowed && soft_cap <= 0.0f && !lw.sinks) {
        XPCOM_TRY(graph->FlashAttention(
            q_rope.Get(), k_cache, v_cache, fa, attn_3d.Put()));
      } else {
        auto ext = xpcom::QueryInterface<IAttentionExt>(graph.Get());
        if (!ext) return xpcom::Result::ErrNotImplemented;
        FlashAttnExParams fx{};
        fx.start_pos = fa.start_pos;
        fx.kv_len = fa.kv_len;
        fx.scale = fa.scale;
        fx.window = lw.windowed ? model_->sliding_window : 0u;
        fx.soft_cap = soft_cap;
        fx.sinks = lw.sinks.Get();
        XPCOM_TRY(ext->FlashAttentionEx(
            q_rope.Get(), k_cache, v_cache, &fx, attn_3d.Put()));
      }
      if (RotatesCache(params_.v_cache_type)) XPCOM_TRY(Rotate(graph.Get(), attn_3d));
      if (latent.cached) {
        xpcom::ComPtr<ITensor> vectors, values;
        XPCOM_TRY(row_parts->SliceRows(attn_3d.Get(), model_->rope_n_dims, latent.rank, vectors.Put()));
        XPCOM_TRY(mixture->MulMatId(lw.v_up.Get(), vectors.Get(), head_ids.Get(), values.Put()));
        attn_3d = std::move(values);
      }
      TensorDesc ad{};
      XPCOM_TRY(attn_3d->GetDesc(&ad));
      XPCOM_TRY(MakeReshapedView(
          dev, attn_3d.Get(), TensorDesc::Make2D(DataType::F32, ad.ne[0] * mi.n_heads, n_tok), attn_2d));
      if (lw.attn_sub_norm) XPCOM_TRY(normalize(attn_2d, lw.attn_sub_norm, no_bias, attn_2d));
      XPCOM_TRY(graph->MulMat(lw.wo.Get(), attn_2d.Get(), attn_proj.Put()));
      if (lw.bo) {
        xpcom::ComPtr<ITensor> ob;
        XPCOM_TRY(graph->Add(attn_proj.Get(), lw.bo.Get(), ob.Put()));
        attn_proj = std::move(ob);
      }
      if (lw.attn_post_norm) XPCOM_TRY(normalize(attn_proj, lw.attn_post_norm, no_bias, attn_proj));
      XPCOM_TRY(graph->Add(h.Get(), attn_proj.Get(), h_after_attn.Put()));

      // FFN RMSNorm + scale (fuses into HTP_OP_RMS_NORM_MUL on Hexagon).
      xpcom::ComPtr<ITensor> ffn_in;
      if (model_->arch->shared_norm) {
        ffn_in = shared_in;
      } else {
        XPCOM_TRY(normalize(model_->parallel ? h : h_after_attn, lw.ffn_norm, lw.ffn_norm_bias, ffn_in));
      }

      // SwiGLU FFN: SiLU(W_gate * x) * (W_up * x) (fuses into HTP_OP_GLU_SWIGLU on Hexagon). Some models have GELU
      // instead, or no gate.
      xpcom::ComPtr<ITensor> gate, up, ffn_act, ffn_down, h_next;
      if (lw.w_up) {
        if (lw.w_gate) XPCOM_TRY(multiply(lw.w_gate, ffn_in, lw.gate_bias, gate));
        XPCOM_TRY(multiply(lw.w_up, ffn_in, lw.up_bias, up));
        XPCOM_TRY(lw.w_gate ? combine(gate, up, ffn_act) : activate(up, ffn_act));
        if (lw.ffn_sub_norm) XPCOM_TRY(normalize(ffn_act, lw.ffn_sub_norm, no_bias, ffn_act));
        XPCOM_TRY(multiply(lw.w_down, ffn_act, lw.down_bias, ffn_down));
      }
      if (lw.router) {
        xpcom::ComPtr<ITensor> mixed;
        XPCOM_TRY(run_experts(lw, ffn_in, mixed));
        if (lw.shared_gate) {
          if (!unary) return xpcom::Result::ErrNotImplemented;
          xpcom::ComPtr<ITensor> score, weight, shared, sum;
          XPCOM_TRY(graph->MulMat(lw.shared_gate.Get(), ffn_in.Get(), score.Put()));
          XPCOM_TRY(unary->Unary(UnaryOp::Sigmoid, score.Get(), weight.Put()));
          XPCOM_TRY(graph->Mul(ffn_down.Get(), weight.Get(), shared.Put()));
          XPCOM_TRY(graph->Add(mixed.Get(), shared.Get(), sum.Put()));
          mixed = std::move(sum);
        } else if (lw.w_up) {
          xpcom::ComPtr<ITensor> sum;
          XPCOM_TRY(graph->Add(mixed.Get(), ffn_down.Get(), sum.Put()));
          mixed = std::move(sum);
        }
        ffn_down = std::move(mixed);
      }
      if (lw.ffn_post_norm) XPCOM_TRY(normalize(ffn_down, lw.ffn_post_norm, no_bias, ffn_down));
      XPCOM_TRY(graph->Add(h_after_attn.Get(), ffn_down.Get(), h_next.Put()));

      h = std::move(h_next);
    }

    xpcom::ComPtr<ITensor> results;
    if (!outputs.empty()) {
      // Final norm + scale (fuses into HTP_OP_RMS_NORM_MUL on Hexagon).
      xpcom::ComPtr<ITensor> out_scaled, chosen;
      XPCOM_TRY(normalize(h, model_->output_norm, model_->output_norm_bias, out_scaled));

      const uint32_t first = static_cast<uint32_t>(outputs.front());
      const uint32_t n_out = static_cast<uint32_t>(outputs.size());
      bool in_order = true;
      for (uint32_t i = 0; i < n_out; ++i) in_order = in_order && static_cast<uint32_t>(outputs[i]) == first + i;
      if (in_order) {
        // Zero-copy slice of the hidden states [n_embd, n_out].
        TensorDesc slice = TensorDesc::Make2D(DataType::F32, mi.n_embd, n_out);
        slice.byte_offset = static_cast<uint64_t>(first) * mi.n_embd * sizeof(float);
        XPCOM_TRY(MakeReshapedView(dev, out_scaled.Get(), slice, chosen));
      } else {
        xpcom::ComPtr<ITensor> indices;
        XPCOM_TRY(upload(outputs, TensorDesc::Make1D(DataType::I32, n_out), indices));
        XPCOM_TRY(graph->GetRows(out_scaled.Get(), indices.Get(), chosen.Put()));
      }
      if (kind == OutputKind::Logits) {
        XPCOM_TRY(graph->MulMat(model_->output_weight.Get(), chosen.Get(), results.Put()));
        if (model_->logit_scale != 1.0f) {
          xpcom::ComPtr<ITensor> scaled;
          XPCOM_TRY(graph->Scale(results.Get(), model_->logit_scale, scaled.Put()));
          results = std::move(scaled);
        }
        if (const float cap = model_->logit_soft_cap; cap > 0.0f) {
          xpcom::ComPtr<ITensor> small, bent, capped;
          XPCOM_TRY(graph->Scale(results.Get(), 1.0f / cap, small.Put()));
          XPCOM_TRY(decoder->Tanh(small.Get(), bent.Put()));
          XPCOM_TRY(graph->Scale(bent.Get(), cap, capped.Put()));
          results = std::move(capped);
        }
      } else {
        results = std::move(chosen);
      }
    }

    XPCOM_TRY(graph->Compile());
    XPCOM_TRY(graph->Compute());

    if (results) XPCOM_TRY(take(results.Get(), batch, outputs));

    AddGraphStats(graph.Get());
    return xpcom::Result::Ok;
  }

  // Evaluates checked texts with an encoder, as many at a time as fit in a chunk.
  xpcom::Result EvalTexts(std::vector<BatchToken>& batch, const std::vector<TextRange>& texts, const OutputFn& take) {
    last_graphs_ = 0;
    last_fused_ops_ = 0;
    last_dsp_cycles_ = 0;
    std::stable_sort(batch.begin(), batch.end(), [](const BatchToken& a, const BatchToken& b) { return a.seq < b.seq; });
    const size_t limit = params_.max_ubatch_tokens > 0u ? params_.max_ubatch_tokens : batch.size();
    std::vector<uint32_t> lengths;
    for (const TextRange& text : texts) {
      if (text.count > limit) return xpcom::Result::ErrOutOfRange;
      if (text.count > 0u) lengths.push_back(text.count);
    }
    if (model_->position_embd) {
      TensorDesc d{};
      XPCOM_TRY(model_->position_embd->GetDesc(&d));
      for (const BatchToken& t : batch) {
        if (static_cast<uint32_t>(t.position) >= d.ne[1]) return xpcom::Result::ErrOutOfRange;
      }
    }
    const BatchToken* at = batch.data();
    for (size_t next = 0; next < lengths.size();) {
      const size_t first = next;
      uint32_t n_tok = 0;
      while (next < lengths.size() && n_tok + lengths[next] <= limit) n_tok += lengths[next++];
      XPCOM_TRY(EvalTextChunk(at, n_tok, lengths.data() + first, next - first, take));
      at += n_tok;
    }
    return xpcom::Result::Ok;
  }

  // x * weight, plus the bias if there is one.
  static xpcom::Result Project(
      IComputeGraph* graph, ITensor* weight, ITensor* bias, ITensor* x, xpcom::ComPtr<ITensor>& out) {
    if (bias == nullptr) return graph->MulMat(weight, x, out.Put());
    xpcom::ComPtr<ITensor> product;
    XPCOM_TRY(graph->MulMat(weight, x, product.Put()));
    return graph->Add(product.Get(), bias, out.Put());
  }

  // The norm of a + b, or only of a.
  xpcom::Result AddAndNorm(IComputeGraph* graph,
                           IEncoderGraphExt* encoder,
                           ITensor* a,
                           ITensor* b,
                           ITensor* weight,
                           ITensor* bias,
                           xpcom::ComPtr<ITensor>& out) const {
    xpcom::ComPtr<ITensor> sum, norm, scaled;
    if (b != nullptr) XPCOM_TRY(graph->Add(a, b, sum.Put()));
    XPCOM_TRY(encoder->LayerNorm(b != nullptr ? sum.Get() : a, model_->info.rms_norm_eps, norm.Put()));
    if (bias == nullptr) return graph->Mul(norm.Get(), weight, out.Put());
    XPCOM_TRY(graph->Mul(norm.Get(), weight, scaled.Put()));
    return graph->Add(scaled.Get(), bias, out.Put());
  }

  // Computes some whole texts, which follow each other.
  xpcom::Result EvalTextChunk(
      const BatchToken* batch, uint32_t n_tok, const uint32_t* lengths, size_t n_texts, const OutputFn& take) {
    const ModelInfo& mi = model_->info;
    const uint32_t head_dim = model_->head_dim;
    INpuDevice* dev = model_->device.Get();
    xpcom::ComPtr<IComputeGraph> graph;
    XPCOM_TRY(dev->CreateGraph(graph.Put()));
    auto lists = xpcom::QueryInterface<IBatchGraphExt>(graph.Get());
    auto encoder = xpcom::QueryInterface<IEncoderGraphExt>(graph.Get());
    if (!lists || !encoder) return xpcom::Result::ErrNotImplemented;
    const auto upload = [&](const std::vector<int32_t>& values, TensorDesc desc, xpcom::ComPtr<ITensor>& out) {
      XPCOM_TRY(graph->CreateNodeTensor(desc, out.Put()));
      return out->WriteData(
          xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(int32_t)));
    };

    const int32_t half = static_cast<int32_t>(std::min(model_->sliding_window / 2u, n_tok));
    std::vector<int32_t> ids, position_list, outputs, run_list, row_list, window_list, alibi_list;
    for (uint32_t i = 0; i < n_tok; ++i) {
      ids.push_back(batch[i].id);
      position_list.push_back(batch[i].position);
      if (batch[i].output >= 0) outputs.push_back(static_cast<int32_t>(i));
    }
    // The keys and values of a text are one run, and all its tokens see all of it, or what is near in layers with a window.
    int32_t start = 0;
    for (size_t text = 0; text < n_texts; ++text) {
      const int32_t count = static_cast<int32_t>(lengths[text]);
      run_list.insert(run_list.end(), {start, count});
      for (int32_t i = 0; i < count; ++i) {
        row_list.insert(row_list.end(), {static_cast<int32_t>(text), 0, count});
        alibi_list.insert(alibi_list.end(), {static_cast<int32_t>(text), 0, count, batch[static_cast<size_t>(start) + static_cast<size_t>(i)].position});
        const int32_t first = std::max(0, i - half);
        window_list.insert(window_list.end(), {static_cast<int32_t>(text), first, std::min(count, i + half + 1) - first});
      }
      start += count;
    }
    xpcom::ComPtr<ITensor> tokens, positions, runs, rows, window_rows, alibi_rows;
    XPCOM_TRY(upload(ids, TensorDesc::Make1D(DataType::I32, n_tok), tokens));
    XPCOM_TRY(upload(position_list, TensorDesc::Make1D(DataType::I32, n_tok), positions));
    XPCOM_TRY(upload(run_list, TensorDesc::Make2D(DataType::I32, 2, static_cast<uint32_t>(n_texts)), runs));
    XPCOM_TRY(upload(row_list, TensorDesc::Make2D(DataType::I32, 3, n_tok), rows));
    if (model_->sliding_window > 0u) {
      XPCOM_TRY(upload(window_list, TensorDesc::Make2D(DataType::I32, 3, n_tok), window_rows));
    }
    const float max_alibi_bias = model_->arch->max_alibi_bias;
    auto biased = xpcom::QueryInterface<IBiasedAttentionExt>(graph.Get());
    if (max_alibi_bias > 0.0f) {
      if (!biased) return xpcom::Result::ErrNotImplemented;
      XPCOM_TRY(upload(alibi_list, TensorDesc::Make2D(DataType::I32, 4, n_tok), alibi_rows));
    }
    const bool pre_norms = model_->arch->pre_norms;
    auto unary = xpcom::QueryInterface<IUnaryGraphExt>(graph.Get());
    if (!unary && model_->activation == llm::Activation::GeluErf) return xpcom::Result::ErrNotImplemented;

    xpcom::ComPtr<ITensor> h;
    XPCOM_TRY(graph->GetRows(model_->token_embd.Get(), tokens.Get(), h.Put()));
    if (model_->token_types) {
      // All tokens are of type 0, the first of two sentences.
      xpcom::ComPtr<ITensor> zero, type, sum;
      XPCOM_TRY(upload({0}, TensorDesc::Make1D(DataType::I32, 1), zero));
      XPCOM_TRY(graph->GetRows(model_->token_types.Get(), zero.Get(), type.Put()));
      XPCOM_TRY(graph->Add(h.Get(), type.Get(), sum.Put()));
      h = std::move(sum);
    }
    xpcom::ComPtr<ITensor> place, embedded;
    if (model_->position_embd) XPCOM_TRY(graph->GetRows(model_->position_embd.Get(), positions.Get(), place.Put()));
    XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), h.Get(), place.Get(), model_->embd_norm.Get(),
                         model_->embd_norm_bias.Get(), embedded));
    h = std::move(embedded);

    for (const LayerWeights& lw : model_->layers) {
      xpcom::ComPtr<ITensor> in = h, q_flat, k_flat, v_flat, q, k, v;
      if (pre_norms && lw.attn_norm) {
        XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), h.Get(), nullptr, lw.attn_norm.Get(), nullptr, in));
      }
      XPCOM_TRY(Project(graph.Get(), lw.wq.Get(), lw.bq.Get(), in.Get(), q_flat));
      XPCOM_TRY(Project(graph.Get(), lw.wk.Get(), lw.bk.Get(), in.Get(), k_flat));
      XPCOM_TRY(Project(graph.Get(), lw.wv.Get(), lw.bv.Get(), in.Get(), v_flat));
      // Of all heads together.
      if (lw.q_norm) {
        xpcom::ComPtr<ITensor> norm;
        XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), q_flat.Get(), nullptr, lw.q_norm.Get(), lw.q_norm_bias.Get(), norm));
        q_flat = std::move(norm);
      }
      if (lw.k_norm) {
        xpcom::ComPtr<ITensor> norm;
        XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), k_flat.Get(), nullptr, lw.k_norm.Get(), lw.k_norm_bias.Get(), norm));
        k_flat = std::move(norm);
      }
      const TensorDesc kv_shape = TensorDesc::Make3D(DataType::F32, head_dim, mi.n_kv_heads, n_tok);
      XPCOM_TRY(MakeReshapedView(dev, q_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_heads, n_tok), q));
      XPCOM_TRY(MakeReshapedView(dev, k_flat.Get(), kv_shape, k));
      XPCOM_TRY(MakeReshapedView(dev, v_flat.Get(), kv_shape, v));
      if (!model_->position_embd && max_alibi_bias <= 0.0f) {
        xpcom::ComPtr<ITensor> q_rope, k_rope;
        const auto& rope = lw.windowed ? model_->window_rope : model_->rope;
        XPCOM_TRY(ApplyRoPE(graph.Get(), q.Get(), rope, 0, positions.Get(), q_rope));
        XPCOM_TRY(ApplyRoPE(graph.Get(), k.Get(), rope, 0, positions.Get(), k_rope));
        q = std::move(q_rope);
        k = std::move(k_rope);
      }

      xpcom::ComPtr<ITensor> attn, attn_flat, attn_out, attended;
      if (max_alibi_bias > 0.0f) {
        AlibiParams ap{};
        ap.max_bias = max_alibi_bias;
        XPCOM_TRY(biased->FlashAttentionAlibi(q.Get(), k.Get(), v.Get(), runs.Get(), alibi_rows.Get(), positions.Get(),
                                              &ap, attn.Put()));
      } else {
        XPCOM_TRY(lists->FlashAttentionRuns(q.Get(), k.Get(), v.Get(), runs.Get(),
                                            lw.windowed ? window_rows.Get() : rows.Get(), 0.0f, attn.Put()));
      }
      XPCOM_TRY(MakeReshapedView(
          dev, attn.Get(), TensorDesc::Make2D(DataType::F32, head_dim * mi.n_heads, n_tok), attn_flat));
      XPCOM_TRY(Project(graph.Get(), lw.wo.Get(), lw.bo.Get(), attn_flat.Get(), attn_out));
      if (pre_norms) {
        xpcom::ComPtr<ITensor> sum;
        XPCOM_TRY(graph->Add(h.Get(), attn_out.Get(), sum.Put()));
        h = std::move(sum);
        XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), h.Get(), nullptr, lw.ffn_norm.Get(), nullptr, attended));
      } else {
        XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), h.Get(), attn_out.Get(), lw.attn_norm.Get(),
                             lw.attn_norm_bias.Get(), attended));
      }
      if (lw.attn_second_norm) {
        xpcom::ComPtr<ITensor> again;
        XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), attended.Get(), h.Get(), lw.attn_second_norm.Get(),
                             lw.attn_second_norm_bias.Get(), again));
        attended = std::move(again);
      }

      xpcom::ComPtr<ITensor> up, active, down, next;
      XPCOM_TRY(Project(graph.Get(), lw.w_up.Get(), lw.up_bias.Get(), attended.Get(), up));
      if (lw.w_gate) {
        xpcom::ComPtr<ITensor> gate, silu;
        XPCOM_TRY(graph->MulMat(lw.w_gate.Get(), attended.Get(), gate.Put()));
        switch (model_->activation) {
          case llm::Activation::SiLU:
            XPCOM_TRY(graph->SiLU(gate.Get(), silu.Put()));
            break;
          case llm::Activation::Gelu:
            XPCOM_TRY(encoder->GELU(gate.Get(), silu.Put()));
            break;
          case llm::Activation::GeluErf:
            XPCOM_TRY(unary->Unary(UnaryOp::GeluErf, gate.Get(), silu.Put()));
            break;
          case llm::Activation::ReluSquared:  // refused when the model is loaded
            return xpcom::Result::ErrNotImplemented;
        }
        XPCOM_TRY(graph->Mul(silu.Get(), up.Get(), active.Put()));
      } else {
        XPCOM_TRY(encoder->GELU(up.Get(), active.Put()));
      }
      XPCOM_TRY(Project(graph.Get(), lw.w_down.Get(), lw.down_bias.Get(), active.Get(), down));
      if (pre_norms) {
        XPCOM_TRY(graph->Add(h.Get(), down.Get(), next.Put()));
      } else {
        XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), attended.Get(), down.Get(), lw.ffn_norm.Get(),
                             lw.ffn_norm_bias.Get(), next));
      }
      h = std::move(next);
    }
    if (model_->output_norm) {
      xpcom::ComPtr<ITensor> last;
      XPCOM_TRY(AddAndNorm(graph.Get(), encoder.Get(), h.Get(), nullptr, model_->output_norm.Get(), nullptr, last));
      h = std::move(last);
    }

    xpcom::ComPtr<ITensor> results;
    if (!outputs.empty()) {
      xpcom::ComPtr<ITensor> indices;
      XPCOM_TRY(upload(outputs, TensorDesc::Make1D(DataType::I32, static_cast<uint32_t>(outputs.size())), indices));
      XPCOM_TRY(graph->GetRows(h.Get(), indices.Get(), results.Put()));
    }
    XPCOM_TRY(graph->Compile());
    XPCOM_TRY(graph->Compute());
    if (results) XPCOM_TRY(take(results.Get(), batch, outputs));
    AddGraphStats(graph.Get());
    return xpcom::Result::Ok;
  }

  // Applies a layer to vectors on the device.
  xpcom::Result RunLayer(ITensor* weight, ITensor* bias, bool softmax, std::vector<float>& values) {
    TensorDesc w{};
    XPCOM_TRY(weight->GetDesc(&w));
    const uint32_t n = static_cast<uint32_t>(values.size() / w.ne[0]);
    xpcom::ComPtr<IComputeGraph> graph;
    xpcom::ComPtr<ITensor> in, out;
    XPCOM_TRY(model_->device->CreateGraph(graph.Put()));
    XPCOM_TRY(graph->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, w.ne[0], n), in.Put()));
    XPCOM_TRY(in->WriteData(
        xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float))));
    XPCOM_TRY(Project(graph.Get(), weight, bias, in.Get(), out));
    if (softmax) {
      xpcom::ComPtr<ITensor> shares;
      XPCOM_TRY(graph->Softmax(out.Get(), shares.Put()));
      out = std::move(shares);
    }
    XPCOM_TRY(graph->Compile());
    XPCOM_TRY(graph->Compute());
    values.resize(static_cast<size_t>(n) * w.ne[1]);
    XPCOM_TRY(ReadFloats(out.Get(), values.data(), values.size()));
    AddGraphStats(graph.Get());
    return xpcom::Result::Ok;
  }

  // Turns the vectors of texts into their scores.
  xpcom::Result Classify(std::vector<float>& values) {
    if (model_->cls) {
      XPCOM_TRY(RunLayer(model_->cls.Get(), model_->cls_bias.Get(), false, values));
      for (float& v : values) v = std::tanh(v);
    }
    return RunLayer(model_->cls_out.Get(), model_->cls_out_bias.Get(), model_->cls_softmax, values);
  }

  void AddGraphStats(IComputeGraph* graph) {
    GraphProfileStats stats{};
    if (xpcom::Succeeded(graph->GetProfileStats(&stats))) {
      last_fused_ops_ += stats.fused_node_count;
      last_dsp_cycles_ += stats.last_dsp_cycles;
    }
    ++last_graphs_;
  }

  struct StateHeader {
    char magic[4];
    uint32_t version;
    uint64_t model_id;
    DataType k_type;
    DataType v_type;
    uint32_t n_layers;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t n_tokens;
    uint32_t flags;  // 1 = the keys were turned with the factors for long contexts, 2 = small window cache
  };
  static_assert(sizeof(StateHeader) == 48u, "no padding, since headers are compared as bytes");

  xpcom::Result MakeStateHeader(uint32_t n_tokens, StateHeader& out) const {
    out = StateHeader{{'L', 'N', 'K', 'V'}, 1u, 0u, params_.k_cache_type, params_.v_cache_type,
                      model_->info.n_layers, model_->cache_heads, model_->head_dim, model_->info.vocab_size,
                      n_tokens, (UsesLongRope() ? 1u : 0u) | (small_window_ ? 2u : 0u)};
    // Tells apart models of the same shape, such as two fine-tunes, by hashing some of their weights (FNV-1a).
    out.model_id = 14695981039346656037ull;
    std::vector<ITensor*> sample = {model_->output_norm.Get()};
    if (IsRecurrent()) {
      out.n_kv_heads = static_cast<uint32_t>(model_->recurrent.kind);
      out.head_dim = static_cast<uint32_t>(states_.RowByteSize() / sizeof(float));
      const llm::RecurrentLayer& last = model_->recurrent.layers.back();
      sample.insert(sample.end(), {last.norm.Get(), last.in ? last.in.Get() : last.key.Get()});
    }
    if (!model_->layers.empty()) {
      const LayerWeights& last = model_->layers.back();
      sample.insert(sample.end(), {last.attn_norm.Get(), last.ffn_norm.Get(), last.wq.Get()});
    }
    for (ITensor* t : sample) {
      TensorDesc d{};
      XPCOM_TRY(t->GetDesc(&d));
      std::vector<uint8_t> bytes(static_cast<size_t>(d.ByteSize()));
      XPCOM_TRY(t->ReadData(xpcom::MutableByteSlice(bytes.data(), bytes.size())));
      for (uint8_t b : bytes) out.model_id = (out.model_id ^ b) * 1099511628211ull;
    }
    return xpcom::Result::Ok;
  }

  size_t StateSize(const StateHeader& h, uint32_t n_window) const noexcept {
    if (IsRecurrent()) {
      return static_cast<size_t>(sizeof(h) + h.n_tokens * sizeof(int32_t) + logits_.size() * sizeof(float) +
                                 (h.n_tokens > 0u ? states_.RowByteSize() : 0u));
    }
    uint64_t rows = 0;
    for (const LayerWeights& lw : model_->layers) rows += UsesWindowCells(lw) ? n_window : h.n_tokens;
    rows *= h.n_kv_heads;
    return static_cast<size_t>(sizeof(h) + (small_window_ ? sizeof(n_window) : 0u) +
                               h.n_tokens * sizeof(int32_t) + logits_.size() * sizeof(float) +
                               rows * (ComputeRowBytes(h.k_type, h.head_dim) + ComputeRowBytes(h.v_type, model_->value_dim)));
  }

  // A view of n rows of a cache tensor, starting at position first.
  xpcom::Result CacheRows(ITensor* cache, uint32_t first, uint32_t n, xpcom::ComPtr<ITensor>& out) const {
    TensorDesc d{};
    XPCOM_TRY(cache->GetDesc(&d));
    TensorDesc rows = TensorDesc::Make3D(d.dtype, d.ne[0], d.ne[1], n);
    rows.byte_offset = d.byte_offset + first * d.nb[2];
    return MakeReshapedView(model_->device.Get(), cache, rows, out);
  }

  // Calls fn(rows, byte size) for the rows of sequence 0 in every cache tensor, in the order of the text. n_window is how
  // many of the last tokens to take from the small window cache.
  template <typename Fn>
  xpcom::Result ForEachUsedCache(uint32_t n_window, Fn&& fn) const {
    if (IsRecurrent()) {
      const int32_t row = states_.GetRows()[0];
      return row < 0 ? xpcom::Result::Ok : states_.ForEach(model_->device.Get(), row, fn);
    }
    std::vector<llm::KvCells::Run> all_runs, window_runs;
    cells_.AppendRuns(0, cells_.Get(0).Size(), all_runs);
    if (small_window_) window_cells_.AppendRuns(0, n_window, window_runs, window_cells_.Get(0).Size() - n_window);
    for (size_t l = 0; l < kv_cache_.size(); ++l) {
      const LayerKv& kv = kv_cache_[l];
      const std::vector<llm::KvCells::Run>& runs = UsesWindowCells(model_->layers[l]) ? window_runs : all_runs;
      for (ITensor* cache : {kv.k.Get(), kv.v.Get()}) {
        if (cache == nullptr) continue;
        for (const llm::KvCells::Run& run : runs) {
          xpcom::ComPtr<ITensor> rows;
          XPCOM_TRY(CacheRows(cache, run.first, run.count, rows));
          TensorDesc d{};
          XPCOM_TRY(rows->GetDesc(&d));
          XPCOM_TRY(fn(rows.Get(), static_cast<size_t>(d.ByteSize())));
        }
      }
    }
    return xpcom::Result::Ok;
  }

  // Moves tokens to other positions. Keys contain their position, so they are turned by the distance.
  xpcom::Result Shift(size_t seq, int64_t begin, int64_t end, int64_t distance) {
    llm::KvCells cells = cells_;  // copies, since nothing may change if this is refused
    std::vector<llm::KvCells::Move> moves, window_moves;
    switch (cells.Shift(seq, begin, end, distance, moves)) {
      case llm::KvCells::ShiftResult::Ok: break;
      case llm::KvCells::ShiftResult::BadPosition: return xpcom::Result::ErrInvalidArg;
      case llm::KvCells::ShiftResult::NoFreeCell: return xpcom::Result::ErrOutOfRange;
    }
    if (moves.empty()) return xpcom::Result::Ok;
    if (!WindowIsComplete({{seq, 0, begin}, {seq, begin, end, distance}, {seq, end, kEnd}})) {
      return xpcom::Result::ErrNotImplemented;
    }
    const llm::KvCells::Sequence& s = cells_.Get(seq);
    const int64_t moved_begin = s.positions[s.CountBefore(begin)] + distance;
    const int64_t moved_end = s.positions[s.CountBefore(end) - 1u] + distance + 1;
    if (distance > 0 && IsTooLong(moved_end)) return xpcom::Result::ErrOutOfRange;
    if (small_window_) {
      llm::KvCells window_cells = window_cells_;
      const llm::KvCells::Sequence& w = window_cells.Get(seq);
      const auto count_copies = [&] {
        const size_t first = w.CountBefore(begin);
        const size_t n = std::max(first, w.CountBefore(end)) - first;
        return n - window_cells.CountOwn(seq, first, n);
      };
      if (count_copies() > window_cells.FreeCount()) {
        // Without the older tokens there is room for all copies.
        const int64_t needed = cells.Get(seq).End() - NeededRows();
        window_cells.Remove(seq, 0, std::min(begin, needed));
        window_cells.Remove(seq, begin, std::min(end, needed - distance));
        std::vector<llm::KvCells::Range> keep(window_cells.SequenceCount());
        keep[seq] = {0, kEnd};
        if (!window_cells.MakeRoom(count_copies(), NeededRows(), keep)) return xpcom::Result::ErrOutOfRange;
      }
      if (window_cells.Shift(seq, begin, end, distance, window_moves) != llm::KvCells::ShiftResult::Ok) {
        return xpcom::Result::ErrFailure;
      }
      window_cells_ = std::move(window_cells);
    }
    cells_ = std::move(cells);
    const xpcom::Result hr = Guard([&] { return MoveCacheRows(moves, window_moves, static_cast<int32_t>(distance)); });
    if (xpcom::Failed(hr)) Drop(seq, moved_begin, moved_end);
    return hr;
  }

  xpcom::Result MoveCacheRows(const std::vector<llm::KvCells::Move>& all_moves,
                              const std::vector<llm::KvCells::Move>& window_moves,
                              int32_t distance) {
    INpuDevice* dev = model_->device.Get();
    const uint32_t head_dim = model_->head_dim;
    const uint32_t heads = model_->cache_heads;
    xpcom::ComPtr<IComputeGraph> graph;
    XPCOM_TRY(dev->CreateGraph(graph.Put()));
    for (size_t l = 0; l < kv_cache_.size(); ++l) {
      const LayerKv& kv = kv_cache_[l];
      for (const llm::KvCells::Move& move : UsesWindowCells(model_->layers[l]) ? window_moves : all_moves) {
        const uint32_t n = move.count;
        if (move.from != move.to && kv.v) {
          xpcom::ComPtr<ITensor> v_rows;
          XPCOM_TRY(CacheRows(kv.v.Get(), move.from, n, v_rows));
          XPCOM_TRY(graph->SetRows(kv.v.Get(), v_rows.Get(), static_cast<int32_t>(move.to)));
        }
        xpcom::ComPtr<ITensor> k_rows, k;
        XPCOM_TRY(CacheRows(kv.k.Get(), move.from, n, k_rows));
        if (!model_->layers[l].has_rope) {
          if (move.from != move.to) XPCOM_TRY(graph->SetRows(kv.k.Get(), k_rows.Get(), static_cast<int32_t>(move.to)));
          continue;
        }
        XPCOM_TRY(graph->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, head_dim, heads, n), k.Put()));
        XPCOM_TRY(graph->SetRows(k.Get(), k_rows.Get(), 0));
        if (RotatesCache(params_.k_cache_type)) XPCOM_TRY(Rotate(graph.Get(), k));
        // As a single position with n * heads heads, so that every key turns by the same angle.
        xpcom::ComPtr<ITensor> one_pos, turned;
        XPCOM_TRY(MakeReshapedView(dev, k.Get(), TensorDesc::Make3D(DataType::F32, head_dim, uint64_t{n} * heads, 1),
                                   one_pos));
        XPCOM_TRY(ApplyRoPE(graph.Get(), one_pos.Get(), RopeOf(model_->layers[l]), distance, nullptr, turned));
        k = nullptr;
        XPCOM_TRY(MakeReshapedView(dev, turned.Get(), TensorDesc::Make3D(DataType::F32, head_dim, heads, n), k));
        if (RotatesCache(params_.k_cache_type)) XPCOM_TRY(Rotate(graph.Get(), k));
        XPCOM_TRY(graph->SetRows(kv.k.Get(), k.Get(), static_cast<int32_t>(move.to)));
      }
    }
    XPCOM_TRY(graph->Compile());
    return graph->Compute();
  }

  const RopeFrequencies& RopeOf(const LayerWeights& layer) const noexcept {
    return layer.windowed ? model_->window_rope : model_->rope;
  }

  // positions is a tensor with one for each token, or null if they follow start_pos.
  ITensor* RopeFactors() const noexcept {
    return (UsesLongRope() ? model_->long_rope_freqs : model_->rope_freqs).Get();
  }
  bool UsesLongRope() const noexcept {
    return model_->long_rope_freqs && SequenceLimit() > model_->original_context;
  }

  xpcom::Result ApplyRoPE(IComputeGraph* graph,
                          ITensor* x,
                          const RopeFrequencies& frequencies,
                          int32_t start_pos,
                          ITensor* positions,
                          xpcom::ComPtr<ITensor>& out) const {
    RoPEParams rope{};
    rope.start_pos = start_pos;
    rope.freq_base = frequencies.base;
    rope.freq_scale = frequencies.scale;
    rope.n_dims = model_->rope_n_dims;
    rope.SetNeox(model_->arch->neox_rope);
    ITensor* factors = RopeFactors();
    if (positions != nullptr) {
      auto batch = xpcom::QueryInterface<IBatchGraphExt>(graph);
      if (!batch) return xpcom::Result::ErrNotImplemented;
      return batch->RoPEWithPositions(x, positions, factors, rope, out.Put());
    }
    if (factors == nullptr) return graph->RoPE(x, rope, out.Put());
    xpcom::Result hr = xpcom::Result::Ok;
    auto ext = xpcom::QueryInterface<IRoPEFreqExt>(graph, &hr);
    if (!ext) return xpcom::Result::ErrNotImplemented;
    return ext->RoPEWithFreqs(x, factors, rope, out.Put());
  }

  // One outlier in a block makes all its other values round coarsely, and keys do have outliers. So before a
  // cache is quantized, its rows are multiplied by a Hadamard matrix, which spreads every value over the whole
  // row. The matrix is orthogonal, so rotating the queries as well leaves every attention score unchanged, and
  // it is its own inverse, so rotating the attention output undoes the rotation of the values.
  static bool RotatesCache(DataType type) noexcept { return DataTypeBlockSize(type) > 1u; }

  xpcom::Result CreateCacheRotation() {
    const uint32_t dims = model_->head_dim | model_->value_dim;
    const uint32_t n = dims & (~dims + 1u);  // largest power of two that divides both
    std::vector<float> h(static_cast<size_t>(n) * n);
    const float unit = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t r = 0; r < n; ++r) {
      for (uint32_t c = 0; c < n; ++c) {
        uint32_t parity = r & c;
        for (uint32_t shift = 16; shift > 0; shift /= 2u) parity ^= parity >> shift;
        h[static_cast<size_t>(r) * n + c] = (parity & 1u) != 0u ? -unit : unit;
      }
    }
    const TensorDesc d = TensorDesc::Make2D(DataType::F32, n, n);
    xpcom::ComPtr<IDeviceBuffer> buffer;
    XPCOM_TRY(model_->device->AllocateBuffer(static_cast<size_t>(d.ByteSize()), kBufferZeroCopyRpcMem, buffer.Put()));
    XPCOM_TRY(model_->device->CreateTensor(d, buffer.Get(), cache_rotation_.Put()));
    return cache_rotation_->WriteData(
        xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(h.data()), h.size() * sizeof(float)));
  }

  // Replaces a [head_dim, heads, tokens] tensor by its rotated version.
  xpcom::Result Rotate(IComputeGraph* graph, xpcom::ComPtr<ITensor>& tensor) {
    INpuDevice* dev = model_->device.Get();
    TensorDesc full{}, rot{};
    XPCOM_TRY(tensor->GetDesc(&full));
    XPCOM_TRY(cache_rotation_->GetDesc(&rot));
    xpcom::ComPtr<ITensor> rows, rotated, result;
    XPCOM_TRY(MakeReshapedView(
        dev, tensor.Get(), TensorDesc::Make2D(DataType::F32, rot.ne[0], full.ElementCount() / rot.ne[0]), rows));
    XPCOM_TRY(graph->MulMat(cache_rotation_.Get(), rows.Get(), rotated.Put()));
    XPCOM_TRY(MakeReshapedView(
        dev, rotated.Get(), TensorDesc::Make3D(DataType::F32, full.ne[0], full.ne[1], full.ne[2]), result));
    tensor = std::move(result);
    return xpcom::Result::Ok;
  }

  // Gets the logits with minus infinity for the tokens that the grammar does not allow.
  xpcom::Result FindAllowedLogits(ISampler* grammar,
                                  std::vector<TokenCandidate>& buffer,
                                  std::vector<float>& out) const {
    buffer.resize(logits_.size());
    for (size_t i = 0; i < logits_.size(); ++i) buffer[i] = {static_cast<int32_t>(i), logits_[i], 0.0f};
    TokenCandidates candidates{};
    candidates.data = buffer.data();
    candidates.size = buffer.size();
    XPCOM_TRY(grammar->Apply(&candidates));
    out.assign(logits_.size(), -std::numeric_limits<float>::infinity());
    bool any = false;
    // An application's own sampler may reorder or drop them.
    for (size_t i = 0; i < std::min<size_t>(candidates.size, buffer.size()); ++i) {
      const TokenCandidate& t = candidates.data[i];
      if (t.id < 0 || static_cast<size_t>(t.id) >= out.size() || std::isnan(t.logit)) continue;
      out[static_cast<size_t>(t.id)] = t.logit;
      any = any || t.logit > -std::numeric_limits<float>::infinity();
    }
    return any ? xpcom::Result::Ok : xpcom::Result::ErrNotFound;
  }

  xpcom::Result SampleWith(ISampler* sampler,
                           const std::vector<float>& logits,
                           std::vector<TokenCandidate>& buffer,
                           int32_t* out_id) const {
    buffer.resize(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) buffer[i] = {static_cast<int32_t>(i), logits[i], 0.0f};
    TokenCandidates candidates{};
    candidates.data = buffer.data();
    candidates.size = buffer.size();
    XPCOM_TRY(sampler->Apply(&candidates));
    // An application's own sampler may get this wrong.
    if (candidates.data == nullptr || candidates.selected < 0 ||
        static_cast<size_t>(candidates.selected) >= candidates.size) {
      return xpcom::Result::ErrNotFound;
    }
    const int32_t id = candidates.data[candidates.selected].id;
    if (id < 0 || static_cast<size_t>(id) >= logits.size()) return xpcom::Result::ErrOutOfRange;
    *out_id = id;
    return xpcom::Result::Ok;
  }

  // How many tokens can be drafted so that the small window cache can take them back.
  size_t MaxDraft() const noexcept {
    if (!small_window_) return std::numeric_limits<size_t>::max();
    if (params_.max_sequences > 1u) return 0;
    return std::min<size_t>(params_.max_ubatch_tokens - 1u, model_->sliding_window);
  }

  // Asks for a draft after s.text, for at most limit tokens.
  xpcom::Result AskDrafter(Speculation& s, size_t limit) {
    s.draft.clear();
    // The last token of the text needs one itself. A shift may not have freed any, if other sequences share its cells.
    if (RoomFor(0) == 0u) return xpcom::Result::ErrOutOfRange;
    limit = std::min({limit, size_t{s.length.Get()}, MaxDraft(), RoomFor(0) - 1u});
    if (limit == 0u || limit < s.params.draft_min) return xpcom::Result::Ok;
    s.draft.resize(limit);
    DraftRequest request{};
    request.tokens = Int32Slice(s.text.data(), s.text.size());
    request.out_tokens = MutableInt32Slice(s.draft.data(), limit);
    uint32_t count = 0;
    const xpcom::Result hr = s.params.drafter->Draft(&request, &count);
    const bool valid = count <= limit && std::all_of(s.draft.begin(), s.draft.begin() + std::min<std::ptrdiff_t>(
        count, static_cast<std::ptrdiff_t>(limit)), [&](int32_t id) { return IsToken(id); });
    s.draft.resize(xpcom::Succeeded(hr) && valid && count >= s.params.draft_min ? count : 0u);
    XPCOM_TRY(hr);
    return valid ? xpcom::Result::Ok : xpcom::Result::ErrInvalidArg;
  }

  // Evaluates the last token of s.text and the draft after it. logits_ then has those after that token. If this fails or
  // throws, the draft is not in the cache.
  xpcom::Result EvalDraft(Speculation& s) {
    std::vector<BatchToken> batch(s.draft.size() + 1u);
    for (size_t i = 0; i < batch.size(); ++i) {
      batch[i].id = i == 0u ? s.text.back() : s.draft[i - 1u];
      batch[i].position = cells_.Get(0).End() + static_cast<int32_t>(i);
      batch[i].output = static_cast<int32_t>(i);
    }
    s.logits.resize(batch.size() * logits_.size());
    XPCOM_TRY(EvalAll(batch, OutputKind::Logits, LogitsTo(s.logits.data())));
    std::copy_n(s.logits.begin(), logits_.size(), logits_.begin());
    s.drafted.swap(s.draft);
    ++s.stats.drafts;
    s.stats.drafted_tokens += static_cast<uint32_t>(s.drafted.size());
    return xpcom::Result::Ok;
  }

  // Takes the rest of a draft out of the cache.
  xpcom::Result DropDraft(Speculation& s) {
    const size_t rest = s.drafted.size() - s.used;
    s.length.Update(static_cast<uint32_t>(s.drafted.size()), static_cast<uint32_t>(s.used));
    s.drafted.clear();
    s.used = 0;
    return rest == 0u ? xpcom::Result::Ok : RemoveTokens(0, int64_t{cells_.Get(0).End()} - static_cast<int64_t>(rest), kEnd);
  }

  // Evaluates new_tokens after the current position, then generates.
  template <typename Sample>
  xpcom::Result RunGeneration(Int32Slice new_tokens,
                              uint32_t max_new_tokens,
                              int32_t stop_token_id,
                              bool always_stop_at_end,  // also if stop_token_id is another token
                              Sample&& sample,
                              std::vector<std::string> stop_strings,
                              std::optional<uint32_t> shift_keep,
                              Speculation* speculation,
                              ITokenStreamCallback* callback,
                              xpcom::IBuffer** out_text,
                              GenerationStats* out_stats) {
    GenerationStats stats{};
    const auto count = [&](xpcom::Result hr) {
      XPCOM_TRY(hr);
      stats.npu_opbatches += last_graphs_;
      stats.npu_fused_ops += last_fused_ops_;
      stats.npu_dsp_cycles += last_dsp_cycles_;
      return xpcom::Result::Ok;
    };
    const auto eval = [&](Int32Slice tokens) { return count(EvalTokens(tokens)); };

    const auto pre_t0 = std::chrono::steady_clock::now();
    XPCOM_TRY(eval(new_tokens));
    const auto dec_t0 = std::chrono::steady_clock::now();

    std::string generated_text;
    llm::StopMatcher matcher(std::move(stop_strings));
    bool cancelled = false;
    if (speculation != nullptr) speculation->text = cells_.Get(0).tokens;
    // However the loop ends, a draft must not stay in the cache.
    struct DraftGuard {
      LlamaContextImpl* self;
      Speculation* s;
      ~DraftGuard() {
        if (s != nullptr) (void)self->DropDraft(*s);
      }
    } draft_guard{this, speculation};
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
      int32_t next_id = 0;
      XPCOM_TRY(sample(speculation != nullptr ? speculation->text : cells_.Get(0).tokens, &next_id));
      if ((stop_token_id >= 0 && next_id == stop_token_id) ||
          ((stop_token_id < 0 || always_stop_at_end) &&
           (next_id == model_->info.eos_token_id || model_->tokenizer.IsEndOfGeneration(next_id)))) {
        break;
      }

      const std::string text = matcher.Append(model_->tokenizer.TokenToPiece(next_id, false));
      generated_text += text;
      ++stats.generated_tokens;
      if (matcher.Stopped() && text.empty()) break;
      if (callback != nullptr && !callback->OnToken(next_id, xpcom::StringView(text))) {
        cancelled = true;
        break;
      }
      if (matcher.Stopped()) break;

      if (step + 1 < max_new_tokens) {
        if (speculation != nullptr) {
          Speculation& s = *speculation;
          if (s.used < s.drafted.size() && s.drafted[s.used] == next_id) {
            s.text.push_back(next_id);  // first, as it can throw
            ++s.used;
            ++s.stats.accepted_tokens;
            std::copy_n(s.logits.begin() + static_cast<std::ptrdiff_t>(s.used * logits_.size()), logits_.size(),
                        logits_.begin());
            continue;
          }
          XPCOM_TRY(DropDraft(s));
        }
        if (RoomFor(0) == 0u) {
          const uint32_t pos = Position();
          const uint32_t discard = shift_keep && *shift_keep < pos ? (pos - *shift_keep + 1u) / 2u : 0u;
          if (discard == 0u || IsRecurrent()) break;
          const xpcom::Result hr = ShiftKvCache(*shift_keep, discard);
          if (hr == xpcom::Result::ErrNotImplemented) break;  // the small window cache lacks rows for that
          XPCOM_TRY(hr);
          if (speculation != nullptr) speculation->text = cells_.Get(0).tokens;
        }
        if (speculation != nullptr) {
          speculation->text.push_back(next_id);
          // The last token that is picked needs no logits after it.
          XPCOM_TRY(AskDrafter(*speculation, max_new_tokens - step - 2u));
          ++speculation->stats.evaluations;
          if (!speculation->draft.empty()) {
            XPCOM_TRY(count(EvalDraft(*speculation)));
            continue;
          }
        }
        XPCOM_TRY(eval(Int32Slice(&next_id, 1)));
      }
    }

    const std::string rest = matcher.Finish();
    if (!rest.empty()) {
      generated_text += rest;
      if (callback != nullptr && !cancelled) (void)callback->OnToken(-1, xpcom::StringView(rest));
    }

    const auto dec_t1 = std::chrono::steady_clock::now();
    stats.prompt_tokens = static_cast<uint32_t>(new_tokens.length);
    stats.prefill_ms = std::chrono::duration<double, std::milli>(dec_t0 - pre_t0).count();
    stats.decode_ms = std::chrono::duration<double, std::milli>(dec_t1 - dec_t0).count();
    *out_stats = stats;
    return xpcom::CreateStringBuffer(generated_text, out_text);
  }

  struct LayerKv {
    xpcom::ComPtr<ITensor> k;
    xpcom::ComPtr<ITensor> v;
  };

  std::shared_ptr<LoadedModelData> model_;
  ContextExParams params_;
  std::vector<LayerKv> kv_cache_;
  llm::SequenceStates states_;  // only of recurrent models, which have no kv_cache_
  std::vector<float> logits_;
  xpcom::ComPtr<ITensor> cache_rotation_;
  llm::KvCells cells_;
  // Of the layers with a window, if their cache is smaller: the last tokens of each sequence in cells_.
  llm::KvCells window_cells_;
  bool small_window_ = false;
  // Of the last EvalBatch: the row in batch_logits_ for each token, or -1.
  std::vector<int32_t> batch_rows_;
  std::vector<float> batch_logits_;
  // Of the last Embed: the rows in embeddings_ for each sequence and each token, or -1.
  std::vector<int32_t> text_rows_;
  std::vector<int32_t> token_rows_;
  std::vector<float> embeddings_;
  size_t embedding_size_ = 0;
  uint32_t reused_tokens_ = 0;
  uint64_t total_reused_tokens_ = 0;
  // By the last evaluation, all chunks together.
  uint64_t last_graphs_ = 0;
  uint64_t last_fused_ops_ = 0;
  uint64_t last_dsp_cycles_ = 0;

  std::mt19937_64 rng_;
  uint64_t last_seed_ = 0;
  bool rng_seeded_ = false;
};

class ChatReplyParserImpl final : public xpcom::Implements<ChatReplyParserImpl, IChatReplyParser> {
 public:
  ChatReplyParserImpl(std::shared_ptr<LoadedModelData> data, llm::ChatReply reply)
      : data_(std::move(data)), reply_(std::move(reply)) {}

  XPCOM_METHOD_IMPL(xpcom::Result) AddTokens(Int32Slice tokens, xpcom::IBuffer** out_delta) override {
    if (out_delta != nullptr) *out_delta = nullptr;
    if (tokens.data == nullptr && tokens.length != 0) return xpcom::Result::ErrInvalidArg;
    if (finished_) return xpcom::Result::ErrFailure;
    const llm::GgufTokenizer& tokenizer = data_->tokenizer;
    for (size_t i = 0; i < tokens.length; ++i) {
      if (tokens.data[i] < 0 || static_cast<size_t>(tokens.data[i]) >= tokenizer.VocabSize()) {
        return xpcom::Result::ErrInvalidArg;
      }
    }
    return Guard([&] {
      for (size_t i = 0; i < tokens.length; ++i) {
        const int32_t id = tokens.data[i];
        const std::string piece = tokenizer.TokenToPiece(id, true);
        if (tokenizer.IsControlToken(id)) {
          reply_.AddControlToken(piece);
        } else {
          reply_.AddText(piece);
        }
      }
      return WriteDelta(out_delta);
    });
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Finish(xpcom::IBuffer** out_delta, xpcom::IBuffer** out_message) override {
    if (out_delta != nullptr) *out_delta = nullptr;
    if (out_message != nullptr) *out_message = nullptr;
    finished_ = true;
    return Guard([&] {
      reply_.Finish();
      if (out_message != nullptr) {
        XPCOM_TRY(xpcom::CreateStringBuffer(llm::JsonToString(reply_.Message()), out_message));
      }
      const xpcom::Result hr = WriteDelta(out_delta);
      if (xpcom::Failed(hr) && out_message != nullptr) {
        (*out_message)->Release();
        *out_message = nullptr;
      }
      return hr;
    });
  }

 private:
  template <typename Callable>
  static xpcom::Result Guard(Callable&& run) {
    try {
      return run();
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  // Without out_delta, the text comes with the next one.
  xpcom::Result WriteDelta(xpcom::IBuffer** out_delta) {
    if (out_delta == nullptr) return xpcom::Result::Ok;
    const llm::ReplyDelta delta = reply_.TakeDelta();
    if (delta.Empty()) return xpcom::Result::Ok;
    return xpcom::CreateStringBuffer(llm::JsonToString(delta.ToJson()), out_delta);
  }

  std::shared_ptr<LoadedModelData> data_;
  llm::ChatReply reply_;
  bool finished_ = false;
};

class LlamaModelImpl final : public xpcom::Implements<LlamaModelImpl, IModel, IChatTemplateExt, IChatTemplateExExt,
                                                         IChatReplyExt, IModelContextExt, ISamplerFactoryExt,
                                                         IRerankExt, IDrafterFactoryExt, IVocabularyExt> {
 public:
  explicit LlamaModelImpl(std::shared_ptr<LoadedModelData> data) : data_(std::move(data)) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetModelInfo(ModelInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    const uint32_t caller_size = out_info->struct_size;
    if (caller_size == 0 || caller_size >= sizeof(ModelInfo)) {
      *out_info = data_->info;
    } else {
      if (caller_size < sizeof(uint32_t)) {
        return xpcom::Result::ErrInvalidArg;
      }
      std::memcpy(out_info, &data_->info, caller_size);
      out_info->struct_size = caller_size;
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Tokenize(xpcom::StringView text,
                                            bool add_bos,
                                            MutableInt32Slice out_tokens,
                                            size_t* out_count) const override {
    XPCOM_ENSURE_ARG_POINTER(out_count);
    const std::vector<int32_t> tokens = data_->tokenizer.Encode(text.ToStd(), add_bos);

    *out_count = tokens.size();
    if (out_tokens.data == nullptr || out_tokens.length < tokens.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    if (!tokens.empty()) {
      std::memcpy(out_tokens.data, tokens.data(), tokens.size() * sizeof(int32_t));
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Detokenize(Int32Slice tokens,
                                              xpcom::IBuffer** out_text) const override {
    XPCOM_ENSURE_ARG_POINTER(out_text);
    const std::string text = data_->tokenizer.Decode(tokens.data, tokens.length, false);
    return xpcom::CreateStringBuffer(text, out_text);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) TokenToPiece(int32_t token_id,
                                                xpcom::IBuffer** out_piece) const override {
    XPCOM_ENSURE_ARG_POINTER(out_piece);
    if (token_id < 0 || static_cast<size_t>(token_id) >= data_->tokenizer.VocabSize()) {
      return xpcom::Result::ErrOutOfRange;
    }
    const std::string piece = data_->tokenizer.TokenToPiece(token_id, true);
    return xpcom::CreateStringBuffer(piece, out_piece);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateContext(ContextParams params,
                                                 IInferenceContext** out_context) override {
    ContextExParams ex{};
    ex.max_seq_len = params.max_seq_len;
    ex.max_batch_tokens = params.max_batch_tokens;
    ex.enable_profiling = params.enable_profiling ? 1u : 0u;
    return CreateContextEx(&ex, out_context);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateContextEx(ContextExParams* params,
                                                   IInferenceContext** out_context) override {
    XPCOM_ENSURE_ARG_POINTER(params);
    XPCOM_ENSURE_ARG_POINTER(out_context);
    *out_context = nullptr;
    if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    ContextExParams p{};
    std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    for (DataType type : {p.k_cache_type, p.v_cache_type}) {
      const bool supported = type == DataType::F32 || type == DataType::F16 || type == DataType::Q8_0 ||
                             type == DataType::Q4_0;
      if (!supported) return xpcom::Result::ErrInvalidArg;
    }
    if (data_->recurrent.kind != llm::Recurrence::None) p.k_cache_type = p.v_cache_type = DataType::F32;
    if (data_->latent.cached) p.v_cache_type = p.k_cache_type;  // the values come from the same rows
    if (data_->head_dim % DataTypeBlockSize(p.k_cache_type) != 0u ||
        data_->value_dim % DataTypeBlockSize(p.v_cache_type) != 0u) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (p.max_sequences == 0u || p.max_sequences > 1024u) return xpcom::Result::ErrInvalidArg;
    if (p.max_sequence_tokens > p.max_seq_len) return xpcom::Result::ErrInvalidArg;
    auto ctx = xpcom::MakeCom<LlamaContextImpl>(data_, p);
    XPCOM_TRY(ctx->InitKvCache());
    return ctx->QueryInterface(xpcom::InterfaceId<IInferenceContext>(),
                               reinterpret_cast<void**>(out_context));
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FormatPair(xpcom::StringView query,
                                              xpcom::StringView document,
                                              xpcom::IBuffer** out_tokens) const override {
    XPCOM_ENSURE_ARG_POINTER(out_tokens);
    *out_tokens = nullptr;
    try {
      const llm::GgufTokenizer& tokenizer = data_->tokenizer;
      std::vector<int32_t> tokens;
      if (!data_->pair_template.empty()) {
        // Only what comes from the template can become a control token.
        std::string text;
        std::vector<std::pair<size_t, bool>> parts;
        std::string_view rest = data_->pair_template;
        const auto add = [&](std::string_view part, bool from_template) {
          if (part.empty()) return;
          text += part;
          parts.emplace_back(text.size(), from_template);
        };
        while (!rest.empty()) {
          const size_t q = rest.find("{query}"), d = rest.find("{document}");
          const size_t next = std::min(q, d);
          add(rest.substr(0, next), true);
          if (next == std::string_view::npos) break;
          add(q < d ? query.ToStd() : document.ToStd(), false);
          rest.remove_prefix(next + (q < d ? 7u : 10u));
        }
        tokenizer.EncodeMarkedText(text, parts, tokens);
      } else {
        const int32_t separator = tokenizer.PairSeparatorId();
        const bool ends = tokenizer.AddEosByDefault() && tokenizer.EosId() >= 0;
        if (!ends && separator < 0) return xpcom::Result::ErrNotFound;
        const auto add = [&](xpcom::StringView text) {
          std::vector<int32_t> part;  // each is tokenized on its own
          tokenizer.EncodePlainText(text.ToStd(), part);
          tokens.insert(tokens.end(), part.begin(), part.end());
          if (ends) tokens.push_back(tokenizer.EosId());
        };
        if (tokenizer.AddBosByDefault() && tokenizer.BosId() >= 0) tokens.push_back(tokenizer.BosId());
        add(query);
        if (separator >= 0) tokens.push_back(separator);
        add(document);
      }
      return xpcom::CreateStringBuffer(
          xpcom::StringView(reinterpret_cast<const char*>(tokens.data()), tokens.size() * sizeof(int32_t)), out_tokens);
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetTemplateSource(xpcom::IBuffer** out_source) const override {
    XPCOM_ENSURE_ARG_POINTER(out_source);
    *out_source = nullptr;
    if (data_->jinja.source.empty()) return xpcom::Result::ErrNotFound;
    return xpcom::CreateStringBuffer(data_->jinja.source, out_source);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FormatChatEx(ChatFormatParams* params,
                                                xpcom::IBuffer** out_tokens,
                                                xpcom::IBuffer** out_text,
                                                xpcom::IBuffer** out_error) const override {
    for (xpcom::IBuffer** out : {out_tokens, out_text, out_error}) {
      if (out != nullptr) *out = nullptr;
    }
    XPCOM_ENSURE_ARG_POINTER(params);
    if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    ChatFormatParams p{};
    std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    try {
      std::vector<int32_t> tokens;
      std::string text;
      std::string error;
      const xpcom::Result hr = RenderChat(p, tokens, text, error);
      if (xpcom::Failed(hr)) {
        if (out_error != nullptr) (void)xpcom::CreateStringBuffer(error, out_error);
        return hr;
      }
      if (out_text != nullptr) XPCOM_TRY(xpcom::CreateStringBuffer(text, out_text));
      if (out_tokens != nullptr) {
        const auto* bytes = reinterpret_cast<const char*>(tokens.data());
        const xpcom::Result made =
            xpcom::CreateStringBuffer(xpcom::StringView(bytes, tokens.size() * sizeof(int32_t)), out_tokens);
        if (xpcom::Failed(made)) {
          if (out_text != nullptr) (*out_text)->Release();
          if (out_text != nullptr) *out_text = nullptr;
          return made;
        }
      }
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetTokenFlags(int32_t token_id, uint32_t* out_flags) const override {
    XPCOM_ENSURE_ARG_POINTER(out_flags);
    *out_flags = 0;
    const llm::GgufTokenizer& tokenizer = data_->tokenizer;
    if (token_id < 0 || static_cast<size_t>(token_id) >= tokenizer.VocabSize()) return xpcom::Result::ErrOutOfRange;
    *out_flags = (tokenizer.IsEndOfGeneration(token_id) ? kTokenEndsReply : 0u) |
                 (tokenizer.IsHidden(token_id) ? kTokenHidden : 0u);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetSpecialToken(SpecialTokenKind kind, int32_t* out_token_id) const override {
    XPCOM_ENSURE_ARG_POINTER(out_token_id);
    *out_token_id = -1;
    if (static_cast<uint32_t>(kind) > static_cast<uint32_t>(SpecialTokenKind::InfillFile)) {
      return xpcom::Result::ErrInvalidArg;
    }
    *out_token_id = data_->tokenizer.SpecialId(kind);
    return *out_token_id >= 0 ? xpcom::Result::Ok : xpcom::Result::ErrNotFound;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) TokenizeEx(xpcom::StringView text,
                                              TokenizeParams* params,
                                              xpcom::IBuffer** out_tokens) const override {
    XPCOM_ENSURE_ARG_POINTER(out_tokens);
    *out_tokens = nullptr;
    TokenizeParams p{};
    if (params != nullptr) {
      if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
      std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    }
    if ((p.flags & ~(kTokenizeAddStart | kTokenizeControlTokens | kTokenizeAddEnd)) != 0u) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (text.data == nullptr && text.length > 0) return xpcom::Result::ErrInvalidArg;
    const llm::GgufTokenizer& tokenizer = data_->tokenizer;
    try {
      std::vector<int32_t> tokens;
      const int32_t bos = tokenizer.SpecialId(SpecialTokenKind::Bos), eos = tokenizer.SpecialId(SpecialTokenKind::Eos);
      if ((p.flags & kTokenizeAddStart) != 0u && data_->info.add_bos_token && bos >= 0) tokens.push_back(bos);
      const bool may_be_control = (p.flags & kTokenizeControlTokens) != 0u;
      tokenizer.EncodeMarkedText({text.data, text.length}, {{text.length, may_be_control}}, tokens);
      if ((p.flags & kTokenizeAddEnd) != 0u && data_->info.add_eos_token && eos >= 0) tokens.push_back(eos);
      return xpcom::CreateStringBuffer(
          xpcom::StringView(reinterpret_cast<const char*>(tokens.data()), tokens.size() * sizeof(int32_t)), out_tokens);
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateModelDrafter(IInferenceContext* draft_context,
                                                      ModelDrafterParams* params,
                                                      IDrafter** out_drafter) const override {
    return llm::CreateModelDrafter(LlamaContextImpl::MakeDraftTraits(*data_), draft_context, params, out_drafter);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateLookupDrafter(LookupDrafterParams* params,
                                                       IDrafter** out_drafter) const override {
    return llm::CreateLookupDrafter(params, out_drafter);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateChain(ISamplerChain** out_chain) const override {
    return llm::CreateSamplerChain(out_chain);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateSampler(SamplerParams* params,
                                                 ISampler** out_sampler,
                                                 xpcom::IBuffer** out_error) const override {
    const auto grammar_vocab = [this] {
      const std::lock_guard<std::mutex> lock(data_->grammar_vocab_mutex);
      if (!data_->grammar_vocab) {
        data_->grammar_vocab = std::make_shared<llm::GrammarVocab>(data_->tokenizer, data_->info.vocab_size);
      }
      return data_->grammar_vocab;
    };
    const auto tool_grammar = [this](const SamplerParams& p, std::string& out_gbnf) {
      std::vector<llm::ReplyTool> tools;
      std::string error;
      const auto reply = MakeReply(*p.tool_calls, tools, error);
      if (!reply) return error;
      llm::ToolGrammarOptions options;
      options.format = reply->format;
      options.reasoning = reply->reasoning;
      options.start = reply->parser.StartsWith();
      options.required = p.tool_choice == ToolChoice::Required;
      options.parallel = p.single_tool_call == 0u;
      options.ignore_unsupported = p.ignore_unsupported_schema_keywords != 0u;
      options.control_token = [this](const std::string& text) { return ControlToken(text); };
      return llm::ToolCallsToGbnf(tools, options, out_gbnf);
    };
    return llm::CreateSampler(data_->tokenizer, data_->info.vocab_size, grammar_vocab, tool_grammar, params, out_sampler,
                              out_error);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateReplyParser(ChatReplyParams* params,
                                                     IChatReplyParser** out_parser) const override {
    XPCOM_ENSURE_ARG_POINTER(out_parser);
    *out_parser = nullptr;
    XPCOM_ENSURE_ARG_POINTER(params);
    try {
      std::vector<llm::ReplyTool> tools;
      std::string error;
      auto reply = MakeReply(*params, tools, error);
      if (!reply) return xpcom::Result::ErrInvalidArg;
      auto parser = xpcom::MakeCom<ChatReplyParserImpl>(data_, std::move(reply->parser));
      return parser->QueryInterface(xpcom::InterfaceId<IChatReplyParser>(), reinterpret_cast<void**>(out_parser));
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetChatFormat(xpcom::IBuffer** out_name) const override {
    XPCOM_ENSURE_ARG_POINTER(out_name);
    *out_name = nullptr;
    if (data_->chat_template.format == llm::ChatFormat::None) {
      return xpcom::Result::ErrNotFound;
    }
    return xpcom::CreateStringBuffer(llm::ChatFormatName(data_->chat_template.format), out_name);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FormatChat(ChatMessageSlice messages,
                                              xpcom::StringView format_name,
                                              bool add_generation_prompt,
                                              MutableInt32Slice out_tokens,
                                              size_t* out_count) const override {
    XPCOM_ENSURE_ARG_POINTER(out_count);
    *out_count = 0;
    if (messages.Empty() || messages.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    try {
      llm::ChatTemplate tmpl = data_->chat_template;
      if (!format_name.Empty()) {
        const llm::ChatFormat format = llm::ChatFormatFromName(format_name.ToStd());
        if (format == llm::ChatFormat::None) return xpcom::Result::ErrInvalidArg;
        if (format != tmpl.format) {
          tmpl = llm::ChatTemplate{};
          tmpl.format = format;
        }
      }
      if (tmpl.format == llm::ChatFormat::None) return xpcom::Result::ErrNotFound;

      std::vector<int32_t> tokens;
      XPCOM_TRY(llm::EncodeChat(data_->tokenizer, tmpl,
                                std::vector<ChatMessage>(messages.data, messages.data + messages.length),
                                add_generation_prompt, llm::TodayForLlama3(), tokens));
      *out_count = tokens.size();
      if (out_tokens.data == nullptr || out_tokens.length < tokens.size()) {
        return xpcom::Result::ErrOutOfRange;
      }
      std::copy(tokens.begin(), tokens.end(), out_tokens.data);
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

 private:
  // The ID, or -1 if the model has no control token with this name.
  int32_t ControlToken(const std::string& text) const {
    const int32_t id = data_->tokenizer.FindToken(text);
    return id >= 0 && data_->tokenizer.IsControlToken(id) ? id : -1;
  }

  struct Reply {
    llm::ReplyFormat format;
    llm::ReasoningFormat reasoning;
    llm::ChatReply parser;
  };

  // Gives nothing and sets out_error if the parameters are wrong.
  std::optional<Reply> MakeReply(const ChatReplyParams& params,
                                 std::vector<llm::ReplyTool>& out_tools,
                                 std::string& out_error) const {
    ChatReplyParams p{};
    if (params.struct_size < sizeof(uint32_t)) {
      out_error = "struct_size is not set";
      return std::nullopt;
    }
    std::memcpy(&p, &params, std::min<size_t>(params.struct_size, sizeof(p)));
    if (p.tool_format > ChatReplyFormat::Harmony || p.reasoning_format > ChatReasoningFormat::Harmony) {
      out_error = "this format does not exist";
      return std::nullopt;
    }
    const llm::GgufTokenizer& tokenizer = data_->tokenizer;
    bool tokens_are_right = p.prompt_tokens.data != nullptr || p.prompt_tokens.length == 0;
    for (size_t i = 0; tokens_are_right && i < p.prompt_tokens.length; ++i) {
      const int32_t id = p.prompt_tokens.data[i];
      tokens_are_right = id >= 0 && static_cast<size_t>(id) < tokenizer.VocabSize();
    }
    if (!tokens_are_right) {
      out_error = "prompt_tokens has no data or a token that is not in the vocabulary";
      return std::nullopt;
    }
    if (!p.tools_json.Empty()) {
      llm::Json tools;
      if (!llm::ParseJson(p.tools_json.ToStd(), tools, out_error) || !tools.IsArray()) {
        out_error = "tools_json is not a list in JSON" + (out_error.empty() ? "" : ": " + out_error);
        return std::nullopt;
      }
      for (const llm::Json& tool : tools.array) {
        const llm::Json* function = tool.Find("function");
        const llm::Json& source = function != nullptr ? *function : tool;
        const llm::Json* name = source.Find("name");
        const llm::Json* parameters = source.Find("parameters");
        if (name != nullptr && name->IsString()) {
          out_tools.push_back({name->string, parameters != nullptr ? *parameters : llm::Json{}});
        }
      }
    }
    const bool with_tools = !out_tools.empty() && !data_->jinja_with_tools.source.empty();
    const std::string_view own = with_tools ? data_->jinja_with_tools.source : data_->jinja.source;
    const std::string_view source = p.template_source.Empty() ? own : p.template_source.ToStd();
    auto [format, reasoning] = llm::DetectReplyFormat(source);
    if (p.tool_format != ChatReplyFormat::Auto) {
      format = static_cast<llm::ReplyFormat>(static_cast<uint32_t>(p.tool_format) - 1u);
    } else if (out_tools.empty()) {
      format = llm::ReplyFormat::None;
    }
    if (p.reasoning_format != ChatReasoningFormat::Auto) {
      reasoning = static_cast<llm::ReasoningFormat>(static_cast<uint32_t>(p.reasoning_format) - 1u);
    }
    // Makes the IDs of tool calls differ between replies.
    static std::atomic<uint64_t> count{std::random_device{}()};
    const uint64_t seed = (count.fetch_add(1) << 32) ^
                          static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    llm::ChatReply parser(format, reasoning, out_tools,
                          [this](const std::string& text) { return ControlToken(text) >= 0; }, seed);
    constexpr size_t kEnd = 32;  // enough for any marker, even if each token is a single byte
    const size_t skip = p.prompt_tokens.length > kEnd ? p.prompt_tokens.length - kEnd : 0;
    std::string end;
    for (size_t i = skip; i < p.prompt_tokens.length; ++i) end += tokenizer.TokenToPiece(p.prompt_tokens.data[i], true);
    parser.SetPrompt(end);
    return Reply{format, reasoning, std::move(parser)};
  }

  xpcom::Result RenderChat(const ChatFormatParams& p,
                           std::vector<int32_t>& tokens,
                           std::string& text,
                           std::string& error) const {
    llm::ChatPromptRequest request;
    request.add_generation_prompt = p.add_generation_prompt != 0;
    request.enable_thinking = p.enable_thinking != 0;
    request.local_time = p.local_time != 0 ? p.local_time : llm::LocalTime();
    const auto parse = [&](const char* what, xpcom::StringView json, llm::Json& out) {
      if (json.Empty() || llm::ParseJson(json.ToStd(), out, error)) return true;
      error = std::string(what) + ": " + error;
      return false;
    };
    if (!parse("messages", p.messages_json, request.messages) || !parse("tools", p.tools_json, request.tools) ||
        !parse("variables", p.variables_json, request.variables)) {
      return xpcom::Result::ErrInvalidArg;
    }

    const llm::GgufTokenizer& tokenizer = data_->tokenizer;
    const auto token_text = [&](int32_t id) {
      return id >= 0 && static_cast<size_t>(id) < tokenizer.VocabSize() ? tokenizer.TokenToPiece(id, true) : std::string();
    };
    const std::string bos = token_text(tokenizer.BosId());
    const auto init = [&](llm::ChatPrompt& prompt, std::string_view source) {
      return prompt.Init(source, bos, token_text(tokenizer.EosId()), error);
    };
    llm::ChatPrompt own;
    const llm::ChatPrompt* prompt = &own;
    if (!p.template_source.Empty()) {
      if (!init(own, p.template_source.ToStd())) return xpcom::Result::ErrFailure;
    } else {
      const bool with_tools = !request.tools.array.empty() && !data_->jinja_with_tools.source.empty();
      LoadedModelData::JinjaTemplate& jinja = with_tools ? data_->jinja_with_tools : data_->jinja;
      if (jinja.source.empty()) {
        error = "the model has no chat template";
        return xpcom::Result::ErrNotFound;
      }
      std::call_once(jinja.once, [&] {
        jinja.ok = init(jinja.prompt, jinja.source);
        jinja.error = std::exchange(error, {});
      });
      if (!jinja.ok) {
        error = jinja.error;
        return xpcom::Result::ErrFailure;
      }
      prompt = &jinja.prompt;
    }

    llm::jinja::Text out;
    if (!prompt->Render(request, out, error)) return xpcom::Result::ErrFailure;
    text = out.Bytes();
    // The start token comes from the template or from the tokenizer's settings, but only once.
    std::string_view rest = text;
    std::vector<std::pair<size_t, bool>> parts;
    for (const auto& run : out.Runs()) parts.emplace_back(run.end, run.from_template);
    if (tokenizer.AddBosByDefault() && tokenizer.BosId() >= 0) {
      tokens.push_back(tokenizer.BosId());
      if (!bos.empty() && !parts.empty() && parts[0].second && parts[0].first >= bos.size() &&
          rest.substr(0, bos.size()) == bos) {
        rest.remove_prefix(bos.size());
        for (auto& part : parts) part.first -= bos.size();
      }
    }
    tokenizer.EncodeMarkedText(rest, parts, tokens);
    return xpcom::Result::Ok;
  }

  std::shared_ptr<LoadedModelData> data_;
};

class ModelLoaderImpl final : public xpcom::Implements<ModelLoaderImpl, IModelLoader, IModelLoaderExt> {
 public:
  XPCOM_METHOD_IMPL(xpcom::Result) LoadFromFile(INpuDevice* device,
                                                xpcom::StringView gguf_path,
                                                ModelLoadParams params,
                                                IModel** out_model) override {
    ModelLoadExParams ex = ToExParams(params);
    return LoadFromFileEx(device, gguf_path, &ex, out_model);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LoadFromFileEx(INpuDevice* device,
                                                  xpcom::StringView gguf_path,
                                                  ModelLoadExParams* params,
                                                  IModel** out_model) override {
    XPCOM_ENSURE_ARG_POINTER(out_model);
    *out_model = nullptr;
    XPCOM_ENSURE_ARG_POINTER(device);
    XPCOM_ENSURE_ARG_POINTER(params);
    if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;

    try {
      WeightTarget target;
      target.device = device;
      std::memcpy(&target.params, params, std::min<size_t>(params->struct_size, sizeof(target.params)));
      const bool lock = target.params.lock_memory != 0u;
      if (lock && target.params.prefer_zero_copy_weights == 0u) return xpcom::Result::ErrInvalidArg;
      if (target.params.prefer_zero_copy_weights != 0u) {
        target.host_memory = xpcom::QueryInterface<IHostMemoryExt>(device);
      }
      if (lock && !target.host_memory) return xpcom::Result::ErrNotImplemented;

      llm::GgufFile gguf;
      XPCOM_TRY(llm::OpenGgufFiles(gguf_path.ToString(), gguf, target.files));
      if (target.host_memory) {
        for (const auto& file : target.files) {
          if (lock && !file->File().Lock()) return xpcom::Result::ErrOutOfMemory;
          file->File().Prefetch();
        }
      }
      return LoadParsed(gguf, target, out_model);
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (const std::length_error&) {
      return xpcom::Result::ErrInvalidArg;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LoadFromMemory(INpuDevice* device,
                                                  xpcom::ByteSlice gguf_bytes,
                                                  ModelLoadParams params,
                                                  IModel** out_model) override {
    XPCOM_ENSURE_ARG_POINTER(device);
    XPCOM_ENSURE_ARG_POINTER(out_model);
    *out_model = nullptr;

    try {
      llm::GgufFile gguf;
      std::string err;
      if (!llm::ParseGguf(gguf_bytes, gguf, &err)) {
        return gguf.has_unknown_type ? xpcom::Result::ErrNotImplemented : xpcom::Result::ErrInvalidArg;
      }
      // The other files cannot be found from memory.
      if (llm::IsGgufShard(gguf)) return xpcom::Result::ErrInvalidArg;
      WeightTarget target;
      target.device = device;
      target.params = ToExParams(params);
      return LoadParsed(gguf, target, out_model);
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (const std::length_error&) {
      return xpcom::Result::ErrInvalidArg;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

 private:
  static ModelLoadExParams ToExParams(const ModelLoadParams& params) noexcept {
    ModelLoadExParams ex{};
    ex.prefer_zero_copy_weights = params.prefer_zero_copy_weights ? 1u : 0u;
    ex.enable_weight_tiling = params.enable_weight_tiling ? 1u : 0u;
    return ex;
  }

  // Which layers have the sliding window: a list in the file, or of each n layers all but the last one.
  static xpcom::Result ChooseWindowedLayers(const llm::GgufFile& gguf,
                                            const std::string& arch,
                                            LoadedModelData& data) {
    uint32_t pattern = data.arch->window_pattern;
    if (const auto* v = gguf.FindMeta(arch + ".attention.sliding_window_pattern"); v != nullptr && pattern != 0u) {
      if (const auto* list = v->AsI32Array()) {
        if (list->size() < data.layers.size()) return xpcom::Result::ErrInvalidArg;
        for (size_t l = 0; l < data.layers.size(); ++l) data.layers[l].windowed = (*list)[l] != 0;
        return xpcom::Result::Ok;
      }
      pattern = v->AsU32(pattern);
    }
    for (size_t l = 0; l < data.layers.size(); ++l) {
      const size_t place = pattern == 0u ? 0u : l % pattern;
      data.layers[l].windowed = pattern == 0u || (data.arch->window_after_full ? place != 0u : place + 1u < pattern);
    }
    return xpcom::Result::Ok;
  }

  static xpcom::Result LoadParsed(const llm::GgufFile& gguf, const WeightTarget& target, IModel** out_model) {
    INpuDevice* device = target.device;
    const auto* arch_mv = gguf.FindMeta("general.architecture");
    const std::string arch = (arch_mv && arch_mv->AsString()) ? *arch_mv->AsString() : "llama";
    const llm::Architecture* traits = llm::FindArchitecture(arch);
    if (traits == nullptr) {
      return xpcom::Result::ErrNotImplemented;
    }

    auto data = std::make_shared<LoadedModelData>();
    data->device = device;
    data->arch = traits;
    data->encoder = traits->encoder;

    const auto* name_mv = gguf.FindMeta("general.name");
    const std::string name = (name_mv && name_mv->AsString()) ? *name_mv->AsString() : "unnamed";
    CopyCString(data->info.architecture, sizeof(data->info.architecture), arch);
    CopyCString(data->info.model_name, sizeof(data->info.model_name), name);

    auto find_arch_meta = [&](const char* suffix) -> const llm::GgufMetadataValue* {
      if (const auto* v = gguf.FindMeta(arch + "." + suffix)) return v;
      if (arch != "llama") {
        return gguf.FindMeta(std::string("llama.") + suffix);
      }
      return nullptr;
    };

    if (const auto* v = find_arch_meta("embedding_length")) data->info.n_embd = v->AsU32();
    if (const auto* v = find_arch_meta("block_count")) data->info.n_layers = v->AsU32();
    if (const auto* v = find_arch_meta("feed_forward_length")) data->info.n_ff = v->AsU32();
    if (const auto* v = find_arch_meta("attention.head_count")) data->info.n_heads = v->AsU32();
    if (const auto* v = find_arch_meta("attention.head_count_kv")) {
      data->info.n_kv_heads = v->AsU32();
    } else {
      data->info.n_kv_heads = data->info.n_heads;
    }
    if (const auto* v = find_arch_meta("attention.layer_norm_rms_epsilon")) {
      data->info.rms_norm_eps = v->AsF32(1e-5f);
    }
    if (data->encoder || traits->layer_norm) {
      const auto* v = gguf.FindMeta(arch + ".attention.layer_norm_epsilon");
      if (v == nullptr) return xpcom::Result::ErrInvalidArg;
      data->info.rms_norm_eps = v->AsF32();
    }
    if (const auto* v = find_arch_meta("rope.freq_base")) {
      data->info.rope_freq_base = v->AsF32(10000.0f);
    }
    bool yarn = false;
    if (const auto* v = find_arch_meta("rope.scaling.type")) {
      if (const auto* st = v->AsString()) {
        yarn = *st == "yarn";
        if (!st->empty() && *st != "none" && *st != "linear" && !yarn &&
            !(*st == "longrope" && gguf.FindTensor("rope_factors_long.weight") != nullptr)) {
          return xpcom::Result::ErrNotImplemented;
        }
      } else {
        return xpcom::Result::ErrInvalidArg;
      }
    }
    if (const auto* v = find_arch_meta("rope.scaling.factor")) {
      const float factor = v->AsF32(1.0f);
      if (factor > 0.0f) {
        data->rope.scale = 1.0f / factor;
      }
    }
    data->rope.base = data->info.rope_freq_base;
    data->window_rope = data->rope;
    if (traits->window_rope_base > 0.0f) data->window_rope = {traits->window_rope_base, 1.0f};
    if (const auto* v = gguf.FindMeta(arch + ".rope.freq_base_swa"); v != nullptr && traits->window_rope_in_file) {
      data->window_rope.base = v->AsF32();
    }
    if (traits->has_window) {
      const auto* v = gguf.FindMeta(arch + ".attention.sliding_window");
      data->sliding_window = v != nullptr ? v->AsU32() : traits->default_window;
    }
    const auto number_of = [&](const char* key, float otherwise) {
      const auto* v = gguf.FindMeta(arch + key);
      return v != nullptr ? v->AsF32() : otherwise;
    };
    if (traits->attention_soft_cap > 0.0f) {
      data->attention_soft_cap = number_of(".attn_logit_softcapping", traits->attention_soft_cap);
    }
    if (traits->scaled_embeddings) data->logit_soft_cap = number_of(".final_logit_softcapping", traits->logit_soft_cap);
    if (traits->logit_scale) data->logit_scale = number_of(".logit_scale", 1.0f);
    if (data->logit_scale == 0.0f) data->logit_scale = 1.0f;
    data->activation = data->info.n_layers == traits->n_layers_of_gelu ? llm::Activation::Gelu : traits->activation;
    if (const auto* v = gguf.FindMeta(arch + ".hidden_activation"); v != nullptr && traits->activation_in_file) {
      const std::string kind = v->AsString() != nullptr ? *v->AsString() : "";
      if (kind == "gelu" || kind == "gelu_python") {
        data->activation = llm::Activation::GeluErf;
      } else if (kind == "gelu_new" || kind == "gelu_fast" || kind == "gelu_accurate" || kind == "gelu_pytorch_tanh" ||
                 kind == "gelu_python_tanh") {
        data->activation = llm::Activation::Gelu;
      } else if (kind == "silu" || kind == "swish") {
        data->activation = llm::Activation::SiLU;
      } else if (kind == "relu2") {
        if (traits->encoder) return xpcom::Result::ErrNotImplemented;
        data->activation = llm::Activation::ReluSquared;
      } else {
        return xpcom::Result::ErrNotImplemented;
      }
    }
    using Experts = llm::Architecture::Experts;
    if (const auto* v = gguf.FindMeta(arch + ".expert_count")) data->n_experts = v->AsU32();
    if (const auto* v = gguf.FindMeta(arch + ".expert_used_count")) data->n_experts_used = v->AsU32();
    if (data->n_experts > 0u && traits->experts == Experts::None) return xpcom::Result::ErrNotImplemented;
    if (data->n_experts == 0u && traits->experts == Experts::Required) return xpcom::Result::ErrInvalidArg;
    if (data->n_experts > 0u && (data->n_experts_used == 0u || data->n_experts_used > data->n_experts)) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (traits->softmax_after_selection) data->expert_gating = ExpertGating::SelectedSoftmax;
    data->normalized_experts = traits->normalized_experts;
    if (traits->scaled_experts) {
      if (const float scale = number_of(".expert_weights_scale", 1.0f); scale != 0.0f) data->expert_scale = scale;
      if (const auto* v = gguf.FindMeta(arch + ".leading_dense_block_count")) data->n_dense_layers = v->AsU32();
    }
    if (traits->latent_attention) {
      if (const auto* v = gguf.FindMeta(arch + ".expert_weights_norm")) data->normalized_experts = v->AsBool(false);
      const auto* v = gguf.FindMeta(arch + ".expert_gating_func");
      const uint32_t gating = v != nullptr ? v->AsU32() : 0u;
      if (gating > 2u) return xpcom::Result::ErrNotImplemented;
      if (gating == 2u) data->expert_gating = ExpertGating::Sigmoid;
      // Large models from Mistral with this architecture change the attention scores with the position.
      if (number_of(".attention.temperature_scale", 0.0f) != 0.0f) return xpcom::Result::ErrNotImplemented;
      // The last layers may only be there to predict more than one token.
      if (const auto* extra = gguf.FindMeta(arch + ".nextn_predict_layers")) {
        if (extra->AsU32() >= data->info.n_layers) return xpcom::Result::ErrInvalidArg;
        data->info.n_layers -= extra->AsU32();
      }
    }
    data->parallel = traits->parallel;
    if (const auto* v = gguf.FindMeta(arch + ".use_parallel_residual"); v != nullptr && traits->parallel) {
      data->parallel = v->AsBool(true);
    }
    if (const auto* v = find_arch_meta("attention.causal")) data->causal = v->AsBool(true);
    if (const auto* v = find_arch_meta("pooling_type")) {
      constexpr PoolingType kTypes[] = {
          PoolingType::None, PoolingType::Mean, PoolingType::Cls, PoolingType::Last, PoolingType::Rank};
      const uint32_t type = v->AsU32();
      if (type < std::size(kTypes)) data->pooling = kTypes[type];
    }

    if (!data->tokenizer.InitFromGguf(gguf)) {
      return xpcom::Result::ErrNotImplemented;
    }
    data->chat_template = llm::DetectChatTemplate(gguf);
    for (auto [key, jinja] : {std::pair{"tokenizer.chat_template", &data->jinja},
                              std::pair{"tokenizer.chat_template.tool_use", &data->jinja_with_tools}}) {
      const auto* meta = gguf.FindMeta(key);
      const std::string* source = meta != nullptr ? meta->AsString() : nullptr;
      if (source != nullptr) jinja->source = *source;
    }
    if (const auto* v = gguf.FindMeta("tokenizer.chat_template.rerank")) {
      if (const auto* source = v->AsString()) data->pair_template = *source;
    }
    data->info.bos_token_id = data->tokenizer.BosId();
    data->info.eos_token_id = data->tokenizer.EosId();
    data->info.vocab_size = static_cast<uint32_t>(data->tokenizer.VocabSize());
    // GLM-4.7-Flash uses this architecture. Its first files did not say how it weighs its experts.
    if (traits->latent_attention && gguf.FindMeta(arch + ".expert_gating_func") == nullptr &&
        (data->info.n_layers == 47u || data->info.n_layers == 48u) && data->info.vocab_size == 154880u) {
      data->expert_gating = ExpertGating::Sigmoid;
    }
    data->info.add_bos_token = data->tokenizer.AddBosByDefault();
    data->info.add_eos_token = data->tokenizer.AddEosByDefault();

    auto require_tensor = [&](const std::string& tname, xpcom::ComPtr<ITensor>& dst) -> xpcom::Result {
      const llm::GgufTensorInfo* ti = gguf.FindTensor(tname);
      if (ti == nullptr) {
        return xpcom::Result::ErrNotFound;
      }
      return UploadTensor(target, *ti, dst);
    };

    auto optional_tensor = [&](const std::string& tname, xpcom::ComPtr<ITensor>& dst) -> xpcom::Result {
      const llm::GgufTensorInfo* ti = gguf.FindTensor(tname);
      if (ti == nullptr) {
        return xpcom::Result::Ok;
      }
      return UploadTensor(target, *ti, dst);
    };

    const llm::GgufTensorInfo* embd_ti = gguf.FindTensor("token_embd.weight");
    if (embd_ti == nullptr) {
      return xpcom::Result::ErrNotFound;
    }
    data->info.dominant_weight_type = embd_ti->dtype;
    if (data->info.vocab_size == 0) {
      data->info.vocab_size = static_cast<uint32_t>(embd_ti->ne[1]);
    }
    if (data->info.n_embd == 0) {
      data->info.n_embd = static_cast<uint32_t>(embd_ti->ne[0]);
    }
    if (traits->recurrence != llm::Recurrence::None) {
      ModelInfo& info = data->info;
      // Each layer has at least 9 tensors.
      if (info.vocab_size == 0u || info.n_layers == 0u || info.n_layers > gguf.tensors.size() / 9u ||
          embd_ti->ne[0] != info.n_embd || embd_ti->ne[1] != info.vocab_size) {
        return xpcom::Result::ErrInvalidArg;
      }
      llm::RecurrentModel& m = data->recurrent;
      m.kind = traits->recurrence;
      m.n_embd = info.n_embd;
      m.norm_eps = info.rms_norm_eps;
      m.layers.resize(info.n_layers);
      const llm::UploadFn upload = [&](const llm::GgufTensorInfo& t, xpcom::ComPtr<ITensor>& dst) {
        return UploadTensor(target, t, dst);
      };
      XPCOM_TRY(llm::LoadRecurrentLayers(gguf, arch, device, upload, m));
      XPCOM_TRY(UploadTensor(target, *embd_ti, data->token_embd));
      XPCOM_TRY(require_tensor("output_norm.weight", data->output_norm));
      if (traits->norm_biases) XPCOM_TRY(require_tensor("output_norm.bias", data->output_norm_bias));
      data->tied_embeddings = gguf.FindTensor("output.weight") == nullptr;
      if (data->tied_embeddings) {
        data->output_weight = data->token_embd;
      } else {
        XPCOM_TRY(require_tensor("output.weight", data->output_weight));
      }
      for (const char* name : {"blk.0.ssm_in.weight", "blk.0.time_mix_key.weight"}) {
        if (const llm::GgufTensorInfo* t = gguf.FindTensor(name)) info.dominant_weight_type = t->dtype;
      }
      auto model = xpcom::MakeComAs<IModel, LlamaModelImpl>(std::move(data));
      *out_model = model.Detach();
      return xpcom::Result::Ok;
    }
    if (data->info.vocab_size == 0 || data->info.n_embd == 0 || data->info.n_heads == 0) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (data->info.n_kv_heads == 0 || (data->info.n_heads % data->info.n_kv_heads) != 0) {
      return xpcom::Result::ErrInvalidArg;
    }
    // Every transformer block requires at least 6 weight tensors; reject absurd block_count
    // before allocating layers to avoid OOM from corrupt GGUF metadata.
    if (data->info.n_layers > gguf.tensors.size() / 6u) {
      return xpcom::Result::ErrInvalidArg;
    }

    // Determine head_dim: explicit key_length (Qwen3), else attn_q shape, else n_embd/n_heads.
    if (const auto* v = find_arch_meta("attention.key_length")) {
      data->head_dim = v->AsU32();
    }
    if (data->head_dim == 0) {
      if (const llm::GgufTensorInfo* q0 = gguf.FindTensor("blk.0.attn_q.weight")) {
        if (q0->ne[1] > 0 && (q0->ne[1] % data->info.n_heads) == 0) {
          data->head_dim = static_cast<uint32_t>(q0->ne[1] / data->info.n_heads);
        }
      }
    }
    if (data->head_dim == 0) {
      if ((data->info.n_embd % data->info.n_heads) != 0) {
        return xpcom::Result::ErrInvalidArg;
      }
      data->head_dim = data->info.n_embd / data->info.n_heads;
    }
    if (data->head_dim == 0) {
      return xpcom::Result::ErrInvalidArg;
    }

    if (data->info.n_layers == traits->n_layers_of_wide_scale) {
      data->attention_scale = 1.0f / std::sqrt(static_cast<float>(data->info.n_embd / data->info.n_heads));
    }

    data->value_dim = data->head_dim;
    data->cache_heads = data->info.n_kv_heads;
    if (traits->latent_attention) {
      const auto size_of = [&](const char* key) {
        const auto* v = gguf.FindMeta(arch + key);
        return v != nullptr ? v->AsU32() : 0u;
      };
      LatentSizes& s = data->latent;
      s.rank = size_of(".attention.kv_lora_rank");
      s.k_dim = size_of(".attention.key_length_mla");
      s.v_dim = size_of(".attention.value_length_mla");
      s.cached = s.k_dim != 0u && s.v_dim != 0u;
      if (!s.cached) {
        s.k_dim = data->head_dim;
        s.v_dim = size_of(".attention.value_length");
        if (s.v_dim == 0u) s.v_dim = data->info.n_embd / data->info.n_heads;
      }
      constexpr uint32_t kMax = 1u << 20u;  // so that no sum or product below overflows
      const uint32_t rot = size_of(".rope.dimension_count");
      if (s.rank == 0u || s.v_dim == 0u || rot == 0u || rot >= s.k_dim || s.rank > kMax || s.k_dim > kMax ||
          s.v_dim > kMax) {
        return xpcom::Result::ErrInvalidArg;
      }
      data->head_dim = s.cached ? rot + s.rank : s.k_dim;
      data->value_dim = s.cached ? 0u : s.v_dim;
      data->cache_heads = s.cached ? 1u : data->info.n_heads;
    }

    data->rope_n_dims = data->head_dim;
    if (const auto* v = find_arch_meta("rope.dimension_count")) {
      const uint32_t rd = v->AsU32(0);
      if (rd > 0 && rd <= data->head_dim) {
        data->rope_n_dims = rd;
      }
    }

    // Optional per-dimension RoPE frequency factors (1D tensors, len >= rope_n_dims/2): one list in Llama 3.1/3.2, and
    // in Phi-3 and Phi-4 one for short and one for long contexts.
    const auto load_factors = [&](const char* tname, xpcom::ComPtr<ITensor>& dst) {
      const llm::GgufTensorInfo* ti = gguf.FindTensor(tname);
      if (ti == nullptr) return xpcom::Result::Ok;
      // Newer files store every tensor with rank 4, so the rank does not tell whether it is a vector.
      const bool is_vector = ti->ne[1] == 1u && ti->ne[2] == 1u && ti->ne[3] == 1u;
      if (!is_vector || ti->ne[0] < data->rope_n_dims / 2u ||
          (ti->dtype != DataType::F32 && ti->dtype != DataType::F16 && ti->dtype != DataType::BF16)) {
        return xpcom::Result::ErrInvalidArg;
      }
      return UploadTensor(target, *ti, dst);
    };
    XPCOM_TRY(load_factors("rope_freqs.weight", data->rope_freqs));
    if (!data->rope_freqs) {
      XPCOM_TRY(load_factors("rope_factors_short.weight", data->rope_freqs));
      XPCOM_TRY(load_factors("rope_factors_long.weight", data->long_rope_freqs));
      if ((data->rope_freqs == nullptr) != (data->long_rope_freqs == nullptr)) return xpcom::Result::ErrInvalidArg;
      const auto* v = find_arch_meta("rope.scaling.original_context_length");
      if (v == nullptr) v = find_arch_meta("context_length");
      if (v != nullptr) data->original_context = v->AsU32();
    }
    const auto upload_values = [&](const std::vector<float>& values, xpcom::ComPtr<ITensor>& dst) {
      const TensorDesc desc = TensorDesc::Make1D(DataType::F32, values.size());
      xpcom::ComPtr<IDeviceBuffer> buffer;
      XPCOM_TRY(device->AllocateBuffer(values.size() * sizeof(float), kBufferWeights, buffer.Put()));
      XPCOM_TRY(device->CreateTensor(desc, buffer.Get(), dst.Put()));
      return dst->WriteData(
          xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float)));
    };
    float magnitude = number_of(".rope.scaling.attn_factor", 1.0f);
    // Also has the factor for attention scores, which YaRN then changes instead of the size of queries and keys.
    const float log_factor = -std::log(data->rope.scale);
    const float log_multiplier = traits->latent_attention ? number_of(".rope.scaling.yarn_log_multiplier", 0.0f) : 0.0f;
    if (traits->latent_attention && !yarn && log_factor != 0.0f) return xpcom::Result::ErrNotImplemented;
    if (yarn) {
      // The factors depend on the base, so layers with another one would need a list of their own.
      const float base = data->rope.base;
      const float ext = number_of(".rope.scaling.yarn_ext_factor", -1.0f);
      if (data->rope_freqs || data->window_rope.base != base || ext == 0.0f) return xpcom::Result::ErrNotImplemented;
      if (!(base > 1.0f) || data->original_context == 0u) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(upload_values(YarnFactors(data->rope_n_dims, base, data->rope.scale, data->original_context,
                                          number_of(".rope.scaling.yarn_beta_fast", 32.0f),
                                          number_of(".rope.scaling.yarn_beta_slow", 1.0f), ext > 0.0f ? ext : 1.0f),
                              data->rope_freqs));
      if (data->rope.scale < 1.0f && log_multiplier == 0.0f) magnitude *= 1.0f + 0.1f * log_factor;
      data->rope.scale = 1.0f;
      data->window_rope.scale = 1.0f;
    }
    if (traits->latent_attention) {
      const float size = magnitude * (1.0f + log_multiplier * log_factor);
      data->attention_scale = size * size / std::sqrt(static_cast<float>(data->latent.k_dim));
    }
    if (magnitude != 1.0f) {
      std::vector<float> factors(data->head_dim, 1.0f);
      std::fill_n(factors.begin(), data->rope_n_dims, magnitude);
      XPCOM_TRY(upload_values(factors, data->rope_magnitude));
    }

    // Report dominant weight type from the first attention projection if available (many real
    // Q4_K_M GGUFs keep token_embd in Q6_K/F16 while linear layers are Q4_K).
    const llm::GgufTensorInfo* q0 = gguf.FindTensor("blk.0.attn_q.weight");
    if (q0 == nullptr) q0 = gguf.FindTensor("blk.0.attn_qkv.weight");
    if (q0 == nullptr) q0 = gguf.FindTensor("blk.0.attn_q_b.weight");
    if (q0 != nullptr) {
      data->info.dominant_weight_type = q0->dtype;
    }

    XPCOM_TRY(UploadTensor(target, *embd_ti, data->token_embd));
    // The classification head of a reranker. Without one, or with one that works in another way, there are no scores.
    if (const llm::GgufTensorInfo* scores = gguf.FindTensor("cls.output.weight")) {
      const auto text_is = [&](const char* key, std::string_view expected) {
        const auto* v = gguf.FindMeta(arch + key);
        return v == nullptr || (v->AsString() != nullptr && *v->AsString() == expected);
      };
      const auto* pooled = gguf.FindMeta(arch + ".classifier.pooling_type");
      const bool first_token = pooled == nullptr || pooled->AsU32() == 2u;
      const llm::GgufTensorInfo* dense = gguf.FindTensor("cls.weight");
      const uint64_t n_embd = data->info.n_embd;
      if (scores->ne[0] != n_embd || (dense != nullptr && (dense->ne[0] != n_embd || dense->ne[1] != n_embd))) {
        return xpcom::Result::ErrInvalidArg;
      }
      if (gguf.FindMeta(arch + ".pooling_type") == nullptr) data->pooling = PoolingType::Rank;
      if (first_token && text_is(".classifier.activation", "tanh") && gguf.FindTensor("cls.norm.weight") == nullptr) {
        XPCOM_TRY(optional_tensor("cls.weight", data->cls));
        XPCOM_TRY(optional_tensor("cls.bias", data->cls_bias));
        XPCOM_TRY(require_tensor("cls.output.weight", data->cls_out));
        XPCOM_TRY(optional_tensor("cls.output.bias", data->cls_out_bias));
        data->n_classes = static_cast<uint32_t>(scores->ne[1]);
        data->cls_softmax = arch == "qwen3";
      }
    }

    data->layers.resize(data->info.n_layers);
    if (data->sliding_window > 0u) XPCOM_TRY(ChooseWindowedLayers(gguf, arch, *data));
    if (traits->rope_in_window_only) {
      if (data->sliding_window == 0u) return xpcom::Result::ErrInvalidArg;
      for (LayerWeights& lw : data->layers) lw.has_rope = lw.windowed;
    }
    // Some rows of a matrix, or some values of a bias.
    const auto upload_part = [&](const llm::GgufTensorInfo& joint, uint64_t first, uint64_t rows,
                                 xpcom::ComPtr<ITensor>& dst) {
      const size_t dim = joint.ne[1] == 1u ? 0u : 1u;
      const uint64_t row_bytes = joint.byte_size / joint.ne[dim];
      llm::GgufTensorInfo part = joint;
      part.ne[dim] = rows;
      part.byte_size = rows * row_bytes;
      part.data_ptr += first * row_bytes;
      return UploadTensor(target, part, dst);
    };
    // Some files have the three matrices of the attention as one, below each other.
    const auto load_qkv = [&](const std::string& p, bool require_biases, LayerWeights& lw) {
      const uint64_t q_rows = uint64_t{data->head_dim} * data->info.n_heads;
      const uint64_t kv_rows = uint64_t{data->head_dim} * data->info.n_kv_heads;
      const uint64_t all = q_rows + 2u * kv_rows;
      for (const char* kind : {"weight", "bias"}) {
        const bool bias = kind[0] == 'b';
        const llm::GgufTensorInfo* joint = gguf.FindTensor(p + "attn_qkv." + kind);
        if (joint != nullptr) {
          const bool fits = bias ? joint->ne[0] == all && joint->ne[1] == 1u && joint->dtype == DataType::F32
                                 : joint->ne[1] == all;
          if (!fits || joint->ne[2] != 1u || joint->ne[3] != 1u) return xpcom::Result::ErrInvalidArg;
        }
        uint64_t first = 0;
        for (auto [name, rows, dst] : {std::tuple{"attn_q.", q_rows, bias ? &lw.bq : &lw.wq},
                                       std::tuple{"attn_k.", kv_rows, bias ? &lw.bk : &lw.wk},
                                       std::tuple{"attn_v.", kv_rows, bias ? &lw.bv : &lw.wv}}) {
          if (joint != nullptr) {
            XPCOM_TRY(upload_part(*joint, first, rows, *dst));
          } else {
            XPCOM_TRY(bias && !require_biases ? optional_tensor(p + name + kind, *dst)
                                              : require_tensor(p + name + kind, *dst));
          }
          first += rows;
        }
      }
      return xpcom::Result::Ok;
    };
    // Splits a matrix that has the rows of the gate and then those of up. Does nothing if there is no such matrix.
    const auto load_joint_gate = [&](const std::string& p, LayerWeights& lw) {
      const llm::GgufTensorInfo* up = gguf.FindTensor(p + "ffn_up.weight");
      if (up == nullptr) return xpcom::Result::Ok;
      const uint64_t half = up->ne[1] / 2u;
      if (half == 0u || up->ne[1] % 2u != 0u || up->ne[2] != 1u || up->ne[3] != 1u) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(upload_part(*up, 0, half, lw.w_gate));
      return upload_part(*up, half, half, lw.w_up);
    };
    if (data->encoder) {
      if (gguf.FindMeta(arch + ".decision.block_count") != nullptr) return xpcom::Result::ErrNotImplemented;
      if (gguf.FindTensor("dense_2.weight") != nullptr) return xpcom::Result::ErrNotImplemented;
      if (arch == "bert") XPCOM_TRY(require_tensor("position_embd.weight", data->position_embd));
      XPCOM_TRY(optional_tensor("token_types.weight", data->token_types));
      XPCOM_TRY(require_tensor("token_embd_norm.weight", data->embd_norm));
      XPCOM_TRY(optional_tensor("token_embd_norm.bias", data->embd_norm_bias));
      if (traits->pre_norms) XPCOM_TRY(require_tensor("output_norm.weight", data->output_norm));
      for (uint32_t l = 0; l < data->info.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = data->layers[l];
        XPCOM_TRY(load_qkv(p, false, lw));
        XPCOM_TRY(require_tensor(p + "attn_output.weight", lw.wo));
        XPCOM_TRY(optional_tensor(p + "attn_output.bias", lw.bo));
        if (traits->pre_norms) {
          // The first layer has no norm before the attention, because the embeddings have one.
          XPCOM_TRY(l == 0u ? optional_tensor(p + "attn_norm.weight", lw.attn_norm)
                            : require_tensor(p + "attn_norm.weight", lw.attn_norm));
          XPCOM_TRY(require_tensor(p + "ffn_norm.weight", lw.ffn_norm));
          XPCOM_TRY(load_joint_gate(p, lw));
          if (!lw.w_gate) return xpcom::Result::ErrNotFound;
          XPCOM_TRY(require_tensor(p + "ffn_down.weight", lw.w_down));
          continue;
        }
        XPCOM_TRY(require_tensor(p + "attn_output_norm.weight", lw.attn_norm));
        XPCOM_TRY(optional_tensor(p + "attn_output_norm.bias", lw.attn_norm_bias));
        if (traits->max_alibi_bias > 0.0f) {
          XPCOM_TRY(optional_tensor(p + "attn_q_norm.weight", lw.q_norm));
          XPCOM_TRY(optional_tensor(p + "attn_q_norm.bias", lw.q_norm_bias));
          XPCOM_TRY(optional_tensor(p + "attn_k_norm.weight", lw.k_norm));
          XPCOM_TRY(optional_tensor(p + "attn_k_norm.bias", lw.k_norm_bias));
          XPCOM_TRY(optional_tensor(p + "attn_norm_2.weight", lw.attn_second_norm));
          XPCOM_TRY(optional_tensor(p + "attn_norm_2.bias", lw.attn_second_norm_bias));
          // Newer files have one matrix for the gate and up, and some models have no gate at all.
          const llm::GgufTensorInfo* up = gguf.FindTensor(p + "ffn_up.weight");
          if (gguf.FindTensor(p + "ffn_gate.weight") != nullptr) {
            XPCOM_TRY(require_tensor(p + "ffn_gate.weight", lw.w_gate));
          } else if (up != nullptr && up->ne[1] == uint64_t{2} * data->info.n_ff) {
            if (gguf.FindTensor(p + "ffn_up.bias") != nullptr) return xpcom::Result::ErrNotImplemented;
            XPCOM_TRY(load_joint_gate(p, lw));
          }
        } else if (arch != "bert") {
          XPCOM_TRY(require_tensor(p + "ffn_gate.weight", lw.w_gate));
        }
        if (!lw.w_up) XPCOM_TRY(require_tensor(p + "ffn_up.weight", lw.w_up));
        XPCOM_TRY(optional_tensor(p + "ffn_up.bias", lw.up_bias));
        XPCOM_TRY(require_tensor(p + "ffn_down.weight", lw.w_down));
        XPCOM_TRY(optional_tensor(p + "ffn_down.bias", lw.down_bias));
        XPCOM_TRY(require_tensor(p + "layer_output_norm.weight", lw.ffn_norm));
        XPCOM_TRY(optional_tensor(p + "layer_output_norm.bias", lw.ffn_norm_bias));
      }
      auto model = xpcom::MakeComAs<IModel, LlamaModelImpl>(std::move(data));
      *out_model = model.Detach();
      return xpcom::Result::Ok;
    }
    // Embedding models made from Gemma 3 have more layers after the last one.
    if (gguf.FindTensor("dense_2.weight") != nullptr) return xpcom::Result::ErrNotImplemented;
    const auto load_norm = [&](const std::string& tname, xpcom::ComPtr<ITensor>& weight, xpcom::ComPtr<ITensor>& bias) {
      XPCOM_TRY(require_tensor(tname + ".weight", weight));
      return traits->norm_biases ? require_tensor(tname + ".bias", bias) : optional_tensor(tname + ".bias", bias);
    };
    const auto load_bias = [&](const std::string& tname, xpcom::ComPtr<ITensor>& bias) {
      return traits->biases ? require_tensor(tname, bias) : optional_tensor(tname, bias);
    };
    // Also checks the shape, for tensors with sizes that come from the metadata.
    const auto load_sized = [&](const std::string& tname, uint64_t in, uint64_t out, uint64_t count,
                                xpcom::ComPtr<ITensor>& dst) {
      const llm::GgufTensorInfo* t = gguf.FindTensor(tname);
      if (t == nullptr) return xpcom::Result::ErrNotFound;
      const bool fits = t->ne[0] == in && t->ne[1] == out && t->ne[2] == count && t->ne[3] == 1u;
      return fits ? UploadTensor(target, *t, dst) : xpcom::Result::ErrInvalidArg;
    };
    const auto load_latent = [&](const std::string& p, LayerWeights& lw) {
      const LatentSizes& s = data->latent;
      const uint64_t n_embd = data->info.n_embd, heads = data->info.n_heads, rot = data->rope_n_dims;
      const uint64_t plain = s.k_dim - rot;
      const auto load = [&](const char* name, uint64_t in, uint64_t out, uint64_t count, xpcom::ComPtr<ITensor>& dst) {
        return load_sized(p + name, in, out, count, dst);
      };
      if (const llm::GgufTensorInfo* down = gguf.FindTensor(p + "attn_q_a.weight")) {
        const uint64_t q_rank = down->ne[1];
        XPCOM_TRY(load("attn_q_a.weight", n_embd, q_rank, 1, lw.q_down));
        XPCOM_TRY(load("attn_q_a_norm.weight", q_rank, 1, 1, lw.q_down_norm));
        XPCOM_TRY(load("attn_q_b.weight", q_rank, s.k_dim * heads, 1, lw.wq));
      } else {
        XPCOM_TRY(load("attn_q.weight", n_embd, s.k_dim * heads, 1, lw.wq));
      }
      XPCOM_TRY(load("attn_kv_a_mqa.weight", n_embd, s.rank + rot, 1, lw.latent_down));
      XPCOM_TRY(load("attn_kv_a_norm.weight", s.rank, 1, 1, lw.latent_norm));
      XPCOM_TRY(load("attn_output.weight", s.v_dim * heads, n_embd, 1, lw.wo));
      if (!s.cached) return load("attn_kv_b.weight", s.rank, (plain + s.v_dim) * heads, 1, lw.kv_up);
      XPCOM_TRY(load("attn_k_b.weight", plain, s.rank, heads, lw.k_up));
      return load("attn_v_b.weight", s.rank, s.v_dim, heads, lw.v_up);
    };
    const auto load_experts = [&](const std::string& p, LayerWeights& lw) {
      const uint64_t n_experts = data->n_experts;
      const uint64_t n_embd = data->info.n_embd;
      const auto load = [&](const char* name, uint64_t in, uint64_t out, uint64_t count, xpcom::ComPtr<ITensor>& dst) {
        return load_sized(p + name, in, out, count, dst);
      };
      const llm::GgufTensorInfo* up = gguf.FindTensor(p + "ffn_up_exps.weight");
      if (up == nullptr) return xpcom::Result::ErrNotFound;
      const uint64_t n_ff = up->ne[1];
      XPCOM_TRY(load("ffn_gate_inp.weight", n_embd, n_experts, 1, lw.router));
      XPCOM_TRY(load("ffn_gate_exps.weight", n_embd, n_ff, n_experts, lw.experts_gate));
      XPCOM_TRY(load("ffn_up_exps.weight", n_embd, n_ff, n_experts, lw.experts_up));
      XPCOM_TRY(load("ffn_down_exps.weight", n_ff, n_embd, n_experts, lw.experts_down));
      if (traits->biases) {
        XPCOM_TRY(load("ffn_gate_inp.bias", n_experts, 1, 1, lw.router_bias));
        XPCOM_TRY(load("ffn_gate_exps.bias", n_ff, n_experts, 1, lw.experts_gate_bias));
        XPCOM_TRY(load("ffn_up_exps.bias", n_ff, n_experts, 1, lw.experts_up_bias));
        XPCOM_TRY(load("ffn_down_exps.bias", n_embd, n_experts, 1, lw.experts_down_bias));
      }
      if (traits->latent_attention && gguf.FindTensor(p + "exp_probs_b.bias") != nullptr) {
        XPCOM_TRY(load("exp_probs_b.bias", n_experts, 1, 1, lw.experts_bias));
      }
      using SharedExpert = llm::Architecture::SharedExpert;
      if (traits->shared_expert == SharedExpert::None) {
        const bool unknown = gguf.FindTensor(p + "ffn_up_shexp.weight") != nullptr;
        return unknown ? xpcom::Result::ErrNotImplemented : xpcom::Result::Ok;
      }
      if (traits->shared_expert == SharedExpert::Gated) {
        XPCOM_TRY(load("ffn_gate_inp_shexp.weight", n_embd, 1, 1, lw.shared_gate));
      }
      XPCOM_TRY(require_tensor(p + "ffn_gate_shexp.weight", lw.w_gate));
      XPCOM_TRY(require_tensor(p + "ffn_up_shexp.weight", lw.w_up));
      return require_tensor(p + "ffn_down_shexp.weight", lw.w_down);
    };
    for (uint32_t l = 0; l < data->info.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      LayerWeights& lw = data->layers[l];
      XPCOM_TRY(load_norm(p + "attn_norm", lw.attn_norm, lw.attn_norm_bias));
      if (traits->shared_norm && gguf.FindTensor(p + "attn_norm_2.weight") != nullptr) {
        XPCOM_TRY(load_norm(p + "attn_norm_2", lw.attn_own_norm, lw.attn_own_norm_bias));
      }
      if (!traits->shared_norm) XPCOM_TRY(load_norm(p + traits->ffn_norm, lw.ffn_norm, lw.ffn_norm_bias));
      if (traits->post_norms) {
        XPCOM_TRY(require_tensor(p + "post_attention_norm.weight", lw.attn_post_norm));
        XPCOM_TRY(require_tensor(p + "post_ffw_norm.weight", lw.ffn_post_norm));
      }
      if (traits->sub_norms) {
        XPCOM_TRY(require_tensor(p + "attn_sub_norm.weight", lw.attn_sub_norm));
        XPCOM_TRY(require_tensor(p + "ffn_sub_norm.weight", lw.ffn_sub_norm));
      }
      if (traits->latent_attention) {
        XPCOM_TRY(load_latent(p, lw));
      } else {
        XPCOM_TRY(load_qkv(p, traits->biases, lw));
        XPCOM_TRY(require_tensor(p + "attn_output.weight", lw.wo));
      }
      XPCOM_TRY(load_bias(p + "attn_output.bias", lw.bo));
      XPCOM_TRY(optional_tensor(p + "attn_q_norm.weight", lw.q_norm));
      XPCOM_TRY(optional_tensor(p + "attn_k_norm.weight", lw.k_norm));
      if (traits->whole_qk_norm && (!lw.q_norm || !lw.k_norm)) return xpcom::Result::ErrNotFound;
      if (traits->attention_sinks) XPCOM_TRY(require_tensor(p + "attn_sinks.weight", lw.sinks));
      if (data->n_experts > 0u && l >= data->n_dense_layers) {
        XPCOM_TRY(load_experts(p, lw));
        continue;
      }
      if (traits->joint_gate) XPCOM_TRY(load_joint_gate(p, lw));
      if (!lw.w_up) {
        if (traits->gated_ffn) {
          XPCOM_TRY(require_tensor(p + "ffn_gate.weight", lw.w_gate));
          XPCOM_TRY(optional_tensor(p + "ffn_gate.bias", lw.gate_bias));
        }
        XPCOM_TRY(require_tensor(p + "ffn_up.weight", lw.w_up));
        XPCOM_TRY(load_bias(p + "ffn_up.bias", lw.up_bias));
      }
      XPCOM_TRY(require_tensor(p + "ffn_down.weight", lw.w_down));
      XPCOM_TRY(load_bias(p + "ffn_down.bias", lw.down_bias));
    }
    XPCOM_TRY(load_norm("output_norm", data->output_norm, data->output_norm_bias));

    // Support tied embeddings (e.g. Llama-3.2-1B, Qwen2.5-0.5B/1.5B, SmolLM2) when output.weight
    // is omitted in the GGUF.
    if (gguf.FindTensor("output.weight") != nullptr) {
      XPCOM_TRY(require_tensor("output.weight", data->output_weight));
    } else {
      data->output_weight = data->token_embd;
      data->tied_embeddings = true;
    }

    auto model = xpcom::MakeComAs<IModel, LlamaModelImpl>(std::move(data));
    *out_model = model.Detach();
    return xpcom::Result::Ok;
  }
};

}  // namespace

xpcom::Result CreateModelLoader(IModelLoader** out) noexcept {
  XPCOM_ENSURE_ARG_POINTER(out);
  *out = nullptr;
  try {
    auto loader = xpcom::MakeComAs<IModelLoader, ModelLoaderImpl>();
    *out = loader.Detach();
    return xpcom::Result::Ok;
  } catch (const std::bad_alloc&) {
    return xpcom::Result::ErrOutOfMemory;
  }
}

}  // namespace litenpu::core
