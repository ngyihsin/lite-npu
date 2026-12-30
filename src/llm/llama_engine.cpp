#include "core/internal_factories.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/gguf.hpp"
#include "llm/chat_prompt.hpp"
#include "llm/chat_reply.hpp"
#include "llm/chat_template.hpp"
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

bool ArchitectureUsesNeoxRope(const std::string& arch) noexcept {
  return arch == "qwen2" || arch == "qwen3";
}

struct LayerWeights {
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
  xpcom::ComPtr<ITensor> ffn_norm;
  xpcom::ComPtr<ITensor> w_gate;
  xpcom::ComPtr<ITensor> w_up;
  xpcom::ComPtr<ITensor> w_down;
};

struct LoadedModelData {
  xpcom::ComPtr<INpuDevice> device;
  ModelInfo info{};
  uint32_t head_dim = 0;
  uint32_t rope_n_dims = 0;
  float rope_freq_scale = 1.0f;
  uint32_t sliding_window = 0;  // positions each token attends to; 0 = all
  bool rope_neox = false;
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
  std::vector<LayerWeights> layers;
  xpcom::ComPtr<ITensor> output_norm;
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

class LlamaContextImpl final : public xpcom::Implements<LlamaContextImpl, IInferenceContext, IGenerationExt, IKvCacheExt> {
 public:
  LlamaContextImpl(std::shared_ptr<LoadedModelData> model, const ContextExParams& params)
      : model_(std::move(model)), params_(params) {}

  xpcom::Result InitKvCache() {
    const uint32_t head_dim = model_->head_dim;
    const uint32_t n_kv = model_->info.n_kv_heads;
    const uint32_t max_seq = std::max(params_.max_seq_len, 1u);

    kv_cache_.resize(model_->info.n_layers);
    for (uint32_t l = 0; l < model_->info.n_layers; ++l) {
      const TensorDesc kd = TensorDesc::Make3D(params_.k_cache_type, head_dim, n_kv, max_seq);
      const TensorDesc vd = TensorDesc::Make3D(params_.v_cache_type, head_dim, n_kv, max_seq);
      xpcom::ComPtr<IDeviceBuffer> kb, vb;
      XPCOM_TRY(model_->device->AllocateBuffer(
          static_cast<size_t>(kd.ByteSize()), kBufferZeroCopyRpcMem, kb.Put()));
      XPCOM_TRY(model_->device->AllocateBuffer(
          static_cast<size_t>(vd.ByteSize()), kBufferZeroCopyRpcMem, vb.Put()));
      XPCOM_TRY(model_->device->CreateTensor(kd, kb.Get(), kv_cache_[l].k.Put()));
      XPCOM_TRY(model_->device->CreateTensor(vd, vb.Get(), kv_cache_[l].v.Put()));
    }
    if (RotatesCache(params_.k_cache_type) || RotatesCache(params_.v_cache_type)) {
      XPCOM_TRY(CreateCacheRotation());
    }
    logits_.assign(model_->info.vocab_size, 0.0f);
    cur_pos_ = 0;
    kv_tokens_.clear();
    kv_tokens_.reserve(params_.max_seq_len);  // so that EvalTokens cannot fail after computing
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) ResetKvCache() override {
    for (auto& kv : kv_cache_) {
      for (ITensor* t : {kv.k.Get(), kv.v.Get()}) {
        TensorDesc d{};
        XPCOM_TRY(t->GetDesc(&d));
        const std::vector<uint8_t> zeros(static_cast<size_t>(d.ByteSize()), 0);
        XPCOM_TRY(t->WriteData(xpcom::ByteSlice(zeros.data(), zeros.size())));
      }
    }
    cur_pos_ = 0;
    kv_tokens_.clear();
    std::fill(logits_.begin(), logits_.end(), 0.0f);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetCurrentPosition(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = cur_pos_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) EvalTokens(Int32Slice tokens) override {
    if (tokens.Empty() || tokens.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    const uint32_t n_tok = static_cast<uint32_t>(tokens.length);
    if (cur_pos_ + n_tok > params_.max_seq_len) {
      return xpcom::Result::ErrOutOfRange;
    }
    for (uint32_t i = 0; i < n_tok; ++i) {
      if (tokens.data[i] < 0 ||
          static_cast<uint32_t>(tokens.data[i]) >= model_->info.vocab_size) {
        return xpcom::Result::ErrOutOfRange;
      }
    }

    const ModelInfo& mi = model_->info;
    const uint32_t head_dim = model_->head_dim;
    const uint32_t q_dim = head_dim * mi.n_heads;
    const int32_t start_pos = static_cast<int32_t>(cur_pos_);
    INpuDevice* dev = model_->device.Get();

    xpcom::ComPtr<IComputeGraph> graph;
    XPCOM_TRY(dev->CreateGraph(graph.Put()));

    // Upload token IDs as I32 tensor [n_tok].
    TensorDesc tok_desc = TensorDesc::Make1D(DataType::I32, n_tok);
    xpcom::ComPtr<ITensor> tok_tensor;
    XPCOM_TRY(graph->CreateNodeTensor(tok_desc, tok_tensor.Put()));
    XPCOM_TRY(tok_tensor->WriteData(
        xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(tokens.data),
                         static_cast<size_t>(tok_desc.ByteSize()))));

    // Embedding lookup -> [n_embd, n_tok].
    xpcom::ComPtr<ITensor> h;
    XPCOM_TRY(graph->GetRows(model_->token_embd.Get(), tok_tensor.Get(), h.Put()));

    for (uint32_t l = 0; l < mi.n_layers; ++l) {
      const LayerWeights& lw = model_->layers[l];

      // Attention RMSNorm + scale (automatically fused into HTP_OP_RMS_NORM_MUL on Hexagon).
      xpcom::ComPtr<ITensor> norm, attn_in;
      XPCOM_TRY(graph->RmsNorm(h.Get(), mi.rms_norm_eps, norm.Put()));
      XPCOM_TRY(graph->Mul(norm.Get(), lw.attn_norm.Get(), attn_in.Put()));

      // Q, K, V projections (+ optional Qwen2 biases).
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

      // Zero-copy 3D views [head_dim, n_heads/n_kv_heads, n_tok].
      xpcom::ComPtr<ITensor> q_3d, k_3d, v_3d;
      XPCOM_TRY(MakeReshapedView(
          dev, q_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_heads, n_tok), q_3d));
      XPCOM_TRY(MakeReshapedView(
          dev, k_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_kv_heads, n_tok), k_3d));
      XPCOM_TRY(MakeReshapedView(
          dev, v_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_kv_heads, n_tok), v_3d));

      // Optional Qwen3 per-head Q/K RMSNorm before RoPE.
      if (lw.q_norm) {
        xpcom::ComPtr<ITensor> qn, qs;
        XPCOM_TRY(graph->RmsNorm(q_3d.Get(), mi.rms_norm_eps, qn.Put()));
        XPCOM_TRY(graph->Mul(qn.Get(), lw.q_norm.Get(), qs.Put()));
        q_3d = std::move(qs);
      }
      if (lw.k_norm) {
        xpcom::ComPtr<ITensor> kn, ks;
        XPCOM_TRY(graph->RmsNorm(k_3d.Get(), mi.rms_norm_eps, kn.Put()));
        XPCOM_TRY(graph->Mul(kn.Get(), lw.k_norm.Get(), ks.Put()));
        k_3d = std::move(ks);
      }

      // Apply RoPE (interleaved for Llama, NeoX half-split for Qwen2/Qwen3).
      xpcom::ComPtr<ITensor> q_rope, k_rope;
      XPCOM_TRY(ApplyRoPE(graph.Get(), q_3d.Get(), start_pos, q_rope));
      XPCOM_TRY(ApplyRoPE(graph.Get(), k_3d.Get(), start_pos, k_rope));

      if (RotatesCache(params_.k_cache_type)) {
        XPCOM_TRY(Rotate(graph.Get(), q_rope));
        XPCOM_TRY(Rotate(graph.Get(), k_rope));
      }
      if (RotatesCache(params_.v_cache_type)) XPCOM_TRY(Rotate(graph.Get(), v_3d));

      // Append K and V into persistent KV cache buffers before attention reads them.
      XPCOM_TRY(graph->SetRows(kv_cache_[l].k.Get(), k_rope.Get(), start_pos));
      XPCOM_TRY(graph->SetRows(kv_cache_[l].v.Get(), v_3d.Get(), start_pos));

      // Causal FlashAttention with GQA support.
      FlashAttnParams fa{};
      fa.start_pos = start_pos;
      fa.kv_len = start_pos + static_cast<int32_t>(n_tok);
      fa.scale = 0.0f;
      fa.causal = 1u;

      xpcom::ComPtr<ITensor> attn_3d, attn_2d, attn_proj, h_after_attn;
      if (model_->sliding_window == 0u) {
        XPCOM_TRY(graph->FlashAttention(
            q_rope.Get(), kv_cache_[l].k.Get(), kv_cache_[l].v.Get(), fa, attn_3d.Put()));
      } else {
        auto ext = xpcom::QueryInterface<IAttentionExt>(graph.Get());
        if (!ext) return xpcom::Result::ErrNotImplemented;
        FlashAttnExParams fx{};
        fx.start_pos = fa.start_pos;
        fx.kv_len = fa.kv_len;
        fx.window = model_->sliding_window;
        XPCOM_TRY(ext->FlashAttentionEx(
            q_rope.Get(), kv_cache_[l].k.Get(), kv_cache_[l].v.Get(), &fx, attn_3d.Put()));
      }
      if (RotatesCache(params_.v_cache_type)) XPCOM_TRY(Rotate(graph.Get(), attn_3d));
      XPCOM_TRY(MakeReshapedView(
          dev, attn_3d.Get(), TensorDesc::Make2D(DataType::F32, q_dim, n_tok), attn_2d));
      XPCOM_TRY(graph->MulMat(lw.wo.Get(), attn_2d.Get(), attn_proj.Put()));
      if (lw.bo) {
        xpcom::ComPtr<ITensor> ob;
        XPCOM_TRY(graph->Add(attn_proj.Get(), lw.bo.Get(), ob.Put()));
        attn_proj = std::move(ob);
      }
      XPCOM_TRY(graph->Add(h.Get(), attn_proj.Get(), h_after_attn.Put()));

      // FFN RMSNorm + scale (fuses into HTP_OP_RMS_NORM_MUL on Hexagon).
      xpcom::ComPtr<ITensor> ffn_norm, ffn_in;
      XPCOM_TRY(graph->RmsNorm(h_after_attn.Get(), mi.rms_norm_eps, ffn_norm.Put()));
      XPCOM_TRY(graph->Mul(ffn_norm.Get(), lw.ffn_norm.Get(), ffn_in.Put()));

      // SwiGLU FFN: SiLU(W_gate * x) * (W_up * x) (fuses into HTP_OP_GLU_SWIGLU on Hexagon).
      xpcom::ComPtr<ITensor> gate, up, silu_g, ffn_act, ffn_down, h_next;
      XPCOM_TRY(graph->MulMat(lw.w_gate.Get(), ffn_in.Get(), gate.Put()));
      XPCOM_TRY(graph->MulMat(lw.w_up.Get(), ffn_in.Get(), up.Put()));
      XPCOM_TRY(graph->SiLU(gate.Get(), silu_g.Put()));
      XPCOM_TRY(graph->Mul(silu_g.Get(), up.Get(), ffn_act.Put()));
      XPCOM_TRY(graph->MulMat(lw.w_down.Get(), ffn_act.Get(), ffn_down.Put()));
      XPCOM_TRY(graph->Add(h_after_attn.Get(), ffn_down.Get(), h_next.Put()));

      h = std::move(h_next);
    }

    // Final norm + scale (fuses into HTP_OP_RMS_NORM_MUL on Hexagon).
    xpcom::ComPtr<ITensor> out_n, out_scaled;
    XPCOM_TRY(graph->RmsNorm(h.Get(), mi.rms_norm_eps, out_n.Put()));
    XPCOM_TRY(graph->Mul(out_n.Get(), model_->output_norm.Get(), out_scaled.Put()));

    // Zero-copy slice of the last token hidden state [n_embd, 1].
    TensorDesc last_desc = TensorDesc::Make2D(DataType::F32, mi.n_embd, 1);
    last_desc.byte_offset =
        static_cast<uint64_t>(n_tok - 1u) * static_cast<uint64_t>(mi.n_embd) * sizeof(float);
    xpcom::ComPtr<ITensor> last_h;
    XPCOM_TRY(MakeReshapedView(dev, out_scaled.Get(), last_desc, last_h));

    xpcom::ComPtr<ITensor> logits_tensor;
    XPCOM_TRY(graph->MulMat(model_->output_weight.Get(), last_h.Get(), logits_tensor.Put()));

    XPCOM_TRY(graph->Compile());
    XPCOM_TRY(graph->Compute());

    XPCOM_TRY(logits_tensor->ReadData(xpcom::MutableByteSlice(
        reinterpret_cast<uint8_t*>(logits_.data()), logits_.size() * sizeof(float))));

    GraphProfileStats gstats{};
    if (xpcom::Succeeded(graph->GetProfileStats(&gstats))) {
      last_fused_ops_ = gstats.fused_node_count;
      last_dsp_cycles_ = gstats.last_dsp_cycles;
    }

    kv_tokens_.insert(kv_tokens_.end(), tokens.data, tokens.data + n_tok);
    cur_pos_ += n_tok;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetLogits(MutableFloatSlice out_logits) const override {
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
    *out_token_id = llm::SampleToken(logits_, kv_tokens_, cfg, rng_);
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
        [&](int32_t* id) { return SampleNextToken(params.sampling, id); }, {}, std::nullopt, callback, out_text,
        out_stats);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GenerateEx(Int32Slice prompt_tokens,
                                              GenerationExParams* params,
                                              ITokenStreamCallback* callback,
                                              xpcom::IBuffer** out_text,
                                              GenerationStats* out_stats) override {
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
    if (prompt_tokens.length > params_.max_seq_len) {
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
        const size_t limit = std::min(kv_tokens_.size(), prompt_tokens.length - 1u);
        while (common < limit && kv_tokens_[common] == prompt_tokens.data[common]) ++common;
      }
      kv_tokens_.resize(common);
      cur_pos_ = static_cast<uint32_t>(common);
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
      const auto pick = [&](const std::vector<float>& logits, int32_t* id) {
        if (p.sampler != nullptr) return SampleWith(p.sampler, logits, candidates, id);
        *id = llm::SampleToken(logits, kv_tokens_, cfg, rng);
        return xpcom::Result::Ok;
      };
      const auto sample = [&](int32_t* id) {
        XPCOM_TRY(pick(logits_, id));
        if (p.grammar != nullptr) {
          TokenCandidate picked{*id, 0.0f, 0.0f};
          TokenCandidates one{};
          one.data = &picked;
          one.size = 1;
          XPCOM_TRY(p.grammar->Apply(&one));
          if (one.size == 0u || !(picked.logit > -std::numeric_limits<float>::infinity())) {
            XPCOM_TRY(FindAllowedLogits(p.grammar, candidates, allowed_logits));
            XPCOM_TRY(pick(allowed_logits, id));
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
                              p.context_shift != 0u ? std::optional(p.context_keep) : std::nullopt, callback,
                              out_text, out_stats));
      out_stats->prompt_tokens = static_cast<uint32_t>(prompt_tokens.length);
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetReusedTokenCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = reused_tokens_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) TruncateKvCache(uint32_t new_pos) override {
    if (new_pos > cur_pos_) return xpcom::Result::ErrOutOfRange;
    kv_tokens_.resize(new_pos);
    cur_pos_ = new_pos;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) ShiftKvCache(uint32_t keep_n, uint32_t discard_n) override {
    if (keep_n > cur_pos_ || discard_n > cur_pos_ - keep_n) return xpcom::Result::ErrOutOfRange;
    if (discard_n == 0u) return xpcom::Result::Ok;
    const uint32_t move_n = cur_pos_ - keep_n - discard_n;
    if (move_n > 0u) {
      const xpcom::Result hr = MoveCacheRows(keep_n + discard_n, keep_n, move_n);
      if (xpcom::Failed(hr)) {
        (void)TruncateKvCache(keep_n);  // rows after keep_n may be half moved
        return hr;
      }
    }
    kv_tokens_.erase(kv_tokens_.begin() + keep_n, kv_tokens_.begin() + keep_n + discard_n);
    cur_pos_ -= discard_n;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetKvCacheStats(KvCacheStats* stats) const override {
    XPCOM_ENSURE_ARG_POINTER(stats);
    if (stats->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    KvCacheStats s{};
    s.struct_size = stats->struct_size;
    s.k_cache_type = params_.k_cache_type;
    s.v_cache_type = params_.v_cache_type;
    s.max_seq_len = params_.max_seq_len;
    s.current_pos = cur_pos_;
    s.last_reused_tokens = reused_tokens_;
    s.total_reused_tokens = total_reused_tokens_;
    for (const LayerKv& kv : kv_cache_) {
      for (ITensor* t : {kv.k.Get(), kv.v.Get()}) {
        TensorDesc d{};
        XPCOM_TRY(t->GetDesc(&d));
        s.allocated_bytes += d.ByteSize();
      }
    }
    std::memcpy(stats, &s, std::min<size_t>(s.struct_size, sizeof(s)));
    return xpcom::Result::Ok;
  }

  // The state is a StateHeader, the token IDs, the logits, and for each layer the used rows of the key cache
  // and of the value cache.
  XPCOM_METHOD_IMPL(xpcom::Result) SaveState(xpcom::IBuffer** out_state) const override {
    XPCOM_ENSURE_ARG_POINTER(out_state);
    *out_state = nullptr;
    try {
      StateHeader header{};
      XPCOM_TRY(MakeStateHeader(cur_pos_, header));
      std::vector<uint8_t> state(StateSize(header));
      uint8_t* at = state.data();
      const auto put = [&](const void* data, size_t size) {
        if (size > 0u) std::memcpy(at, data, size);
        at += size;
      };
      put(&header, sizeof(header));
      put(kv_tokens_.data(), kv_tokens_.size() * sizeof(int32_t));
      put(logits_.data(), logits_.size() * sizeof(float));
      XPCOM_TRY(ForEachUsedCache(cur_pos_, [&](ITensor* rows, size_t size) {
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
    // The data may come from a file anyone could have written, so check all of it before changing anything.
    if (state.data == nullptr || state.length < sizeof(StateHeader)) return xpcom::Result::ErrInvalidArg;
    try {
      StateHeader header{};
      std::memcpy(&header, state.data, sizeof(header));
      StateHeader expected{};
      XPCOM_TRY(MakeStateHeader(header.n_tokens, expected));
      if (std::memcmp(&header, &expected, sizeof(header)) != 0) return xpcom::Result::ErrInvalidArg;
      if (header.n_tokens > params_.max_seq_len) return xpcom::Result::ErrOutOfRange;
      if (state.length != StateSize(header)) return xpcom::Result::ErrInvalidArg;

      const uint8_t* at = state.data + sizeof(header);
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

      XPCOM_TRY(TruncateKvCache(0));  // in case writing fails half way
      XPCOM_TRY(ForEachUsedCache(header.n_tokens, [&](ITensor* rows, size_t size) {
        XPCOM_TRY(rows->WriteData(xpcom::ByteSlice(at, size)));
        at += size;
        return xpcom::Result::Ok;
      }));
      kv_tokens_.assign(tokens.begin(), tokens.end());
      logits_ = std::move(logits);
      cur_pos_ = header.n_tokens;
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    } catch (...) {
      return xpcom::Result::ErrFailure;
    }
  }

 private:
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
    uint32_t reserved;
  };
  static_assert(sizeof(StateHeader) == 48u, "no padding, since headers are compared as bytes");

  xpcom::Result MakeStateHeader(uint32_t n_tokens, StateHeader& out) const {
    out = StateHeader{{'L', 'N', 'K', 'V'}, 1u, 0u, params_.k_cache_type, params_.v_cache_type,
                      model_->info.n_layers, model_->info.n_kv_heads, model_->head_dim, model_->info.vocab_size,
                      n_tokens, 0u};
    // Tells apart models of the same shape, such as two fine-tunes, by hashing some of their weights (FNV-1a).
    out.model_id = 14695981039346656037ull;
    std::vector<ITensor*> sample = {model_->output_norm.Get()};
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

  size_t StateSize(const StateHeader& h) const noexcept {
    const uint64_t rows = uint64_t{h.n_layers} * h.n_kv_heads * h.n_tokens;
    return static_cast<size_t>(sizeof(h) + h.n_tokens * sizeof(int32_t) + logits_.size() * sizeof(float) +
                               rows * (ComputeRowBytes(h.k_type, h.head_dim) + ComputeRowBytes(h.v_type, h.head_dim)));
  }

  // A view of n rows of a cache tensor, starting at position first.
  xpcom::Result CacheRows(ITensor* cache, uint32_t first, uint32_t n, xpcom::ComPtr<ITensor>& out) const {
    TensorDesc d{};
    XPCOM_TRY(cache->GetDesc(&d));
    TensorDesc rows = TensorDesc::Make3D(d.dtype, d.ne[0], d.ne[1], n);
    rows.byte_offset = d.byte_offset + first * d.nb[2];
    return MakeReshapedView(model_->device.Get(), cache, rows, out);
  }

  // Calls fn(rows, byte size) for the first n rows of every cache tensor.
  template <typename Fn>
  xpcom::Result ForEachUsedCache(uint32_t n, Fn&& fn) const {
    if (n == 0u) return xpcom::Result::Ok;
    for (const LayerKv& kv : kv_cache_) {
      for (ITensor* cache : {kv.k.Get(), kv.v.Get()}) {
        xpcom::ComPtr<ITensor> rows;
        XPCOM_TRY(CacheRows(cache, 0u, n, rows));
        TensorDesc d{};
        XPCOM_TRY(rows->GetDesc(&d));
        XPCOM_TRY(fn(rows.Get(), static_cast<size_t>(d.ByteSize())));
      }
    }
    return xpcom::Result::Ok;
  }

  // Moves n cache rows down from one position to another. Values are copied as they are. Keys contain their
  // position, so they are turned back by the distance they move.
  xpcom::Result MoveCacheRows(uint32_t from, uint32_t to, uint32_t n) {
    INpuDevice* dev = model_->device.Get();
    const uint32_t head_dim = model_->head_dim;
    const uint32_t heads = model_->info.n_kv_heads;
    xpcom::ComPtr<IComputeGraph> graph;
    XPCOM_TRY(dev->CreateGraph(graph.Put()));
    for (const LayerKv& kv : kv_cache_) {
      xpcom::ComPtr<ITensor> v_rows, v_copy, k_rows, k;
      XPCOM_TRY(CacheRows(kv.v.Get(), from, n, v_rows));
      XPCOM_TRY(graph->CreateNodeTensor(TensorDesc::Make3D(params_.v_cache_type, head_dim, heads, n), v_copy.Put()));
      XPCOM_TRY(graph->SetRows(v_copy.Get(), v_rows.Get(), 0));  // the old and new place may overlap
      XPCOM_TRY(graph->SetRows(kv.v.Get(), v_copy.Get(), static_cast<int32_t>(to)));

      XPCOM_TRY(CacheRows(kv.k.Get(), from, n, k_rows));
      XPCOM_TRY(graph->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, head_dim, heads, n), k.Put()));
      XPCOM_TRY(graph->SetRows(k.Get(), k_rows.Get(), 0));
      if (RotatesCache(params_.k_cache_type)) XPCOM_TRY(Rotate(graph.Get(), k));
      // As a single position with n * heads heads, so that every key turns by the same angle.
      xpcom::ComPtr<ITensor> one_pos, turned;
      XPCOM_TRY(MakeReshapedView(dev, k.Get(), TensorDesc::Make3D(DataType::F32, head_dim, uint64_t{n} * heads, 1),
                                 one_pos));
      XPCOM_TRY(ApplyRoPE(graph.Get(), one_pos.Get(), static_cast<int32_t>(to) - static_cast<int32_t>(from), turned));
      k = nullptr;
      XPCOM_TRY(MakeReshapedView(dev, turned.Get(), TensorDesc::Make3D(DataType::F32, head_dim, heads, n), k));
      if (RotatesCache(params_.k_cache_type)) XPCOM_TRY(Rotate(graph.Get(), k));
      XPCOM_TRY(graph->SetRows(kv.k.Get(), k.Get(), static_cast<int32_t>(to)));
    }
    XPCOM_TRY(graph->Compile());
    return graph->Compute();
  }

  xpcom::Result ApplyRoPE(IComputeGraph* graph, ITensor* x, int32_t start_pos, xpcom::ComPtr<ITensor>& out) const {
    RoPEParams rope{};
    rope.start_pos = start_pos;
    rope.freq_base = model_->info.rope_freq_base;
    rope.freq_scale = model_->rope_freq_scale;
    rope.n_dims = model_->rope_n_dims;
    rope.SetNeox(model_->rope_neox);
    if (!model_->rope_freqs) return graph->RoPE(x, rope, out.Put());
    xpcom::Result hr = xpcom::Result::Ok;
    auto ext = xpcom::QueryInterface<IRoPEFreqExt>(graph, &hr);
    if (!ext) return xpcom::Result::ErrNotImplemented;
    return ext->RoPEWithFreqs(x, model_->rope_freqs.Get(), rope, out.Put());
  }

  // One outlier in a block makes all its other values round coarsely, and keys do have outliers. So before a
  // cache is quantized, its rows are multiplied by a Hadamard matrix, which spreads every value over the whole
  // row. The matrix is orthogonal, so rotating the queries as well leaves every attention score unchanged, and
  // it is its own inverse, so rotating the attention output undoes the rotation of the values.
  static bool RotatesCache(DataType type) noexcept { return DataTypeBlockSize(type) > 1u; }

  xpcom::Result CreateCacheRotation() {
    const uint32_t n = model_->head_dim & (~model_->head_dim + 1u);  // largest power of two that divides it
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

  // Evaluates new_tokens after the current position, then generates.
  template <typename Sample>
  xpcom::Result RunGeneration(Int32Slice new_tokens,
                              uint32_t max_new_tokens,
                              int32_t stop_token_id,
                              bool always_stop_at_end,  // also if stop_token_id is another token
                              Sample&& sample,
                              std::vector<std::string> stop_strings,
                              std::optional<uint32_t> shift_keep,
                              ITokenStreamCallback* callback,
                              xpcom::IBuffer** out_text,
                              GenerationStats* out_stats) {
    GenerationStats stats{};
    const auto eval = [&](Int32Slice tokens) {
      XPCOM_TRY(EvalTokens(tokens));
      stats.npu_opbatches += 1;
      stats.npu_fused_ops += last_fused_ops_;
      stats.npu_dsp_cycles += last_dsp_cycles_;
      return xpcom::Result::Ok;
    };

    const auto pre_t0 = std::chrono::steady_clock::now();
    XPCOM_TRY(eval(new_tokens));
    const auto dec_t0 = std::chrono::steady_clock::now();

    std::string generated_text;
    llm::StopMatcher matcher(std::move(stop_strings));
    bool cancelled = false;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
      int32_t next_id = 0;
      XPCOM_TRY(sample(&next_id));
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
        if (cur_pos_ >= params_.max_seq_len) {
          const uint32_t discard = shift_keep && *shift_keep < cur_pos_ ? (cur_pos_ - *shift_keep + 1u) / 2u : 0u;
          if (discard == 0u) break;
          XPCOM_TRY(ShiftKvCache(*shift_keep, discard));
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
  std::vector<float> logits_;
  xpcom::ComPtr<ITensor> cache_rotation_;
  uint32_t cur_pos_ = 0;
  std::vector<int32_t> kv_tokens_;  // the cur_pos_ tokens whose keys and values are in the cache
  uint32_t reused_tokens_ = 0;
  uint64_t total_reused_tokens_ = 0;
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
                                                         IChatReplyExt, IModelContextExt, ISamplerFactoryExt> {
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
      if (!supported || data_->head_dim % DataTypeBlockSize(type) != 0u) return xpcom::Result::ErrInvalidArg;
    }
    auto ctx = xpcom::MakeCom<LlamaContextImpl>(data_, p);
    XPCOM_TRY(ctx->InitKvCache());
    return ctx->QueryInterface(xpcom::InterfaceId<IInferenceContext>(),
                               reinterpret_cast<void**>(out_context));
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
        return xpcom::Result::ErrInvalidArg;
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

  static xpcom::Result LoadParsed(const llm::GgufFile& gguf, const WeightTarget& target, IModel** out_model) {
    INpuDevice* device = target.device;
    const auto* arch_mv = gguf.FindMeta("general.architecture");
    const std::string arch = (arch_mv && arch_mv->AsString()) ? *arch_mv->AsString() : "llama";
    if (!llm::IsSupportedArchitecture(arch)) {
      return xpcom::Result::ErrNotImplemented;
    }

    auto data = std::make_shared<LoadedModelData>();
    data->device = device;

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
    if (const auto* v = find_arch_meta("rope.freq_base")) {
      data->info.rope_freq_base = v->AsF32(10000.0f);
    }
    if (const auto* v = find_arch_meta("rope.scaling.type")) {
      if (const auto* st = v->AsString()) {
        if (!st->empty() && *st != "none" && *st != "linear") {
          return xpcom::Result::ErrNotImplemented;
        }
      } else {
        return xpcom::Result::ErrInvalidArg;
      }
    }
    if (const auto* v = find_arch_meta("rope.scaling.factor")) {
      const float factor = v->AsF32(1.0f);
      if (factor > 0.0f) {
        data->rope_freq_scale = 1.0f / factor;
      }
    }
    // Mistral models use the llama architecture. Qwen files are left alone: their configurations name a window
    // size even though the window is switched off.
    if (arch == "llama") {
      if (const auto* v = gguf.FindMeta("llama.attention.sliding_window")) data->sliding_window = v->AsU32();
    }
    data->rope_neox = ArchitectureUsesNeoxRope(arch);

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
    data->info.bos_token_id = data->tokenizer.BosId();
    data->info.eos_token_id = data->tokenizer.EosId();
    data->info.vocab_size = static_cast<uint32_t>(data->tokenizer.VocabSize());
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
    if (data->info.vocab_size == 0 || data->info.n_embd == 0 || data->info.n_heads == 0) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (data->info.n_kv_heads == 0 || (data->info.n_heads % data->info.n_kv_heads) != 0) {
      return xpcom::Result::ErrInvalidArg;
    }
    // Every transformer block requires at least 9 weight tensors; reject absurd block_count
    // before allocating layers to avoid OOM from corrupt GGUF metadata.
    if (data->info.n_layers > gguf.tensors.size() / 9u) {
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

    data->rope_n_dims = data->head_dim;
    if (const auto* v = find_arch_meta("rope.dimension_count")) {
      const uint32_t rd = v->AsU32(0);
      if (rd > 0 && rd <= data->head_dim) {
        data->rope_n_dims = rd;
      }
    }

    // Optional Llama 3.1/3.2 per-dimension RoPE frequency factors (1D tensor, len >= rope_n_dims/2).
    if (const llm::GgufTensorInfo* rf_ti = gguf.FindTensor("rope_freqs.weight")) {
      // Newer files store every tensor with rank 4, so the rank does not tell whether it is a vector.
      const bool is_vector = rf_ti->ne[1] == 1u && rf_ti->ne[2] == 1u && rf_ti->ne[3] == 1u;
      if (!is_vector || rf_ti->ne[0] < (data->rope_n_dims / 2u) ||
          (rf_ti->dtype != DataType::F32 && rf_ti->dtype != DataType::F16 &&
           rf_ti->dtype != DataType::BF16)) {
        return xpcom::Result::ErrInvalidArg;
      }
      XPCOM_TRY(UploadTensor(target, *rf_ti, data->rope_freqs));
    }

    // Report dominant weight type from the first attention projection if available (many real
    // Q4_K_M GGUFs keep token_embd in Q6_K/F16 while linear layers are Q4_K).
    if (const llm::GgufTensorInfo* q0 = gguf.FindTensor("blk.0.attn_q.weight")) {
      data->info.dominant_weight_type = q0->dtype;
    }

    XPCOM_TRY(UploadTensor(target, *embd_ti, data->token_embd));
    data->layers.resize(data->info.n_layers);
    for (uint32_t l = 0; l < data->info.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      XPCOM_TRY(require_tensor(p + "attn_norm.weight", data->layers[l].attn_norm));
      XPCOM_TRY(require_tensor(p + "attn_q.weight", data->layers[l].wq));
      XPCOM_TRY(require_tensor(p + "attn_k.weight", data->layers[l].wk));
      XPCOM_TRY(require_tensor(p + "attn_v.weight", data->layers[l].wv));
      XPCOM_TRY(require_tensor(p + "attn_output.weight", data->layers[l].wo));
      XPCOM_TRY(optional_tensor(p + "attn_q.bias", data->layers[l].bq));
      XPCOM_TRY(optional_tensor(p + "attn_k.bias", data->layers[l].bk));
      XPCOM_TRY(optional_tensor(p + "attn_v.bias", data->layers[l].bv));
      XPCOM_TRY(optional_tensor(p + "attn_output.bias", data->layers[l].bo));
      XPCOM_TRY(optional_tensor(p + "attn_q_norm.weight", data->layers[l].q_norm));
      XPCOM_TRY(optional_tensor(p + "attn_k_norm.weight", data->layers[l].k_norm));
      XPCOM_TRY(require_tensor(p + "ffn_norm.weight", data->layers[l].ffn_norm));
      XPCOM_TRY(require_tensor(p + "ffn_gate.weight", data->layers[l].w_gate));
      XPCOM_TRY(require_tensor(p + "ffn_up.weight", data->layers[l].w_up));
      XPCOM_TRY(require_tensor(p + "ffn_down.weight", data->layers[l].w_down));
    }
    XPCOM_TRY(require_tensor("output_norm.weight", data->output_norm));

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
