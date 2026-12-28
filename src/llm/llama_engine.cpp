#include "core/internal_factories.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "llm/gguf.hpp"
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

struct LayerWeights {
  xpcom::ComPtr<ITensor> attn_norm;
  xpcom::ComPtr<ITensor> wq;
  xpcom::ComPtr<ITensor> wk;
  xpcom::ComPtr<ITensor> wv;
  xpcom::ComPtr<ITensor> wo;
  xpcom::ComPtr<ITensor> ffn_norm;
  xpcom::ComPtr<ITensor> w_gate;
  xpcom::ComPtr<ITensor> w_up;
  xpcom::ComPtr<ITensor> w_down;
};

struct LoadedModelData {
  xpcom::ComPtr<INpuDevice> device;
  ModelInfo info{};
  std::vector<std::string> vocab;
  xpcom::ComPtr<ITensor> token_embd;
  std::vector<LayerWeights> layers;
  xpcom::ComPtr<ITensor> output_norm;
  xpcom::ComPtr<ITensor> output_weight;
};

xpcom::Result UploadTensor(INpuDevice* device,
                           const llm::GgufTensorInfo& info,
                           const ModelLoadParams& params,
                           xpcom::ComPtr<ITensor>& out_tensor) {
  uint32_t bflags = kBufferWeights;
  if (params.prefer_zero_copy_weights) {
    bflags |= kBufferZeroCopyRpcMem;
  }
  xpcom::ComPtr<IDeviceBuffer> buf;
  XPCOM_TRY(device->AllocateBuffer(static_cast<size_t>(info.byte_size), bflags, buf.Put()));
  XPCOM_TRY(buf->Write(0, xpcom::ByteSlice(info.data_ptr, static_cast<size_t>(info.byte_size))));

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

class LlamaContextImpl final : public xpcom::Implements<LlamaContextImpl, IInferenceContext> {
 public:
  LlamaContextImpl(std::shared_ptr<LoadedModelData> model, ContextParams params)
      : model_(std::move(model)), params_(params) {}

  xpcom::Result InitKvCache() {
    const uint32_t head_dim = model_->info.n_embd / model_->info.n_heads;
    const uint32_t n_kv = model_->info.n_kv_heads;
    const uint32_t max_seq = std::max(params_.max_seq_len, 1u);

    kv_cache_.resize(model_->info.n_layers);
    for (uint32_t l = 0; l < model_->info.n_layers; ++l) {
      TensorDesc kd = TensorDesc::Make3D(DataType::F32, head_dim, n_kv, max_seq);
      xpcom::ComPtr<IDeviceBuffer> kb, vb;
      XPCOM_TRY(model_->device->AllocateBuffer(
          static_cast<size_t>(kd.ByteSize()), kBufferZeroCopyRpcMem, kb.Put()));
      XPCOM_TRY(model_->device->AllocateBuffer(
          static_cast<size_t>(kd.ByteSize()), kBufferZeroCopyRpcMem, vb.Put()));
      XPCOM_TRY(model_->device->CreateTensor(kd, kb.Get(), kv_cache_[l].k.Put()));
      XPCOM_TRY(model_->device->CreateTensor(kd, vb.Get(), kv_cache_[l].v.Put()));
    }
    logits_.assign(model_->info.vocab_size, 0.0f);
    cur_pos_ = 0;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) ResetKvCache() override {
    for (auto& kv : kv_cache_) {
      TensorDesc d{};
      XPCOM_TRY(kv.k->GetDesc(&d));
      std::vector<uint8_t> zeros(static_cast<size_t>(d.ByteSize()), 0);
      XPCOM_TRY(kv.k->WriteData(xpcom::ByteSlice(zeros.data(), zeros.size())));
      XPCOM_TRY(kv.v->WriteData(xpcom::ByteSlice(zeros.data(), zeros.size())));
    }
    cur_pos_ = 0;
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
    const uint32_t head_dim = mi.n_embd / mi.n_heads;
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

      // Q, K, V projections.
      xpcom::ComPtr<ITensor> q_flat, k_flat, v_flat;
      XPCOM_TRY(graph->MulMat(lw.wq.Get(), attn_in.Get(), q_flat.Put()));
      XPCOM_TRY(graph->MulMat(lw.wk.Get(), attn_in.Get(), k_flat.Put()));
      XPCOM_TRY(graph->MulMat(lw.wv.Get(), attn_in.Get(), v_flat.Put()));

      // Zero-copy 3D views [head_dim, n_heads/n_kv_heads, n_tok].
      xpcom::ComPtr<ITensor> q_3d, k_3d, v_3d;
      XPCOM_TRY(MakeReshapedView(
          dev, q_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_heads, n_tok), q_3d));
      XPCOM_TRY(MakeReshapedView(
          dev, k_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_kv_heads, n_tok), k_3d));
      XPCOM_TRY(MakeReshapedView(
          dev, v_flat.Get(), TensorDesc::Make3D(DataType::F32, head_dim, mi.n_kv_heads, n_tok), v_3d));

      // Apply RoPE to Q and K.
      RoPEParams rope{};
      rope.start_pos = start_pos;
      rope.freq_base = mi.rope_freq_base;
      rope.freq_scale = 1.0f;
      rope.n_dims = head_dim;

      xpcom::ComPtr<ITensor> q_rope, k_rope;
      XPCOM_TRY(graph->RoPE(q_3d.Get(), rope, q_rope.Put()));
      XPCOM_TRY(graph->RoPE(k_3d.Get(), rope, k_rope.Put()));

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
      XPCOM_TRY(graph->FlashAttention(
          q_rope.Get(), kv_cache_[l].k.Get(), kv_cache_[l].v.Get(), fa, attn_3d.Put()));
      XPCOM_TRY(MakeReshapedView(
          dev, attn_3d.Get(), TensorDesc::Make2D(DataType::F32, mi.n_embd, n_tok), attn_2d));
      XPCOM_TRY(graph->MulMat(lw.wo.Get(), attn_2d.Get(), attn_proj.Put()));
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

    if (params.temperature <= 0.0f || params.top_k == 1u) {
      size_t best = 0;
      float best_val = logits_[0];
      for (size_t i = 1; i < logits_.size(); ++i) {
        if (logits_[i] > best_val) {
          best_val = logits_[i];
          best = i;
        }
      }
      *out_token_id = static_cast<int32_t>(best);
      return xpcom::Result::Ok;
    }

    // Temperature + top-k + top-p sampling with deterministic PRNG.
    if (!rng_seeded_ || last_seed_ != params.seed) {
      rng_.seed(params.seed);
      last_seed_ = params.seed;
      rng_seeded_ = true;
    }

    std::vector<size_t> order(logits_.size());
    std::iota(order.begin(), order.end(), 0);
    const size_t k = (params.top_k > 0 && params.top_k < order.size())
                         ? static_cast<size_t>(params.top_k)
                         : order.size();
    std::partial_sort(order.begin(),
                      order.begin() + static_cast<std::ptrdiff_t>(k),
                      order.end(),
                      [&](size_t a, size_t b) { return logits_[a] > logits_[b]; });

    const float max_logit = logits_[order[0]];
    std::vector<double> probs(k);
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
      const double p = std::exp(static_cast<double>(logits_[order[i]] - max_logit) /
                                static_cast<double>(params.temperature));
      probs[i] = p;
      sum += p;
    }
    for (double& p : probs) {
      p /= (sum > 0.0 ? sum : 1.0);
    }

    size_t nucleus = k;
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
      double cum = 0.0;
      for (size_t i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= static_cast<double>(params.top_p)) {
          nucleus = i + 1;
          break;
        }
      }
    }

    std::discrete_distribution<size_t> dist(
        probs.begin(), probs.begin() + static_cast<std::ptrdiff_t>(nucleus));
    *out_token_id = static_cast<int32_t>(order[dist(rng_)]);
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

    const int32_t stop_id =
        (params.stop_token_id >= 0) ? params.stop_token_id : model_->info.eos_token_id;

    uint64_t total_batches = 0;
    uint64_t total_fused = 0;
    uint64_t total_cycles = 0;

    const auto pre_t0 = std::chrono::steady_clock::now();
    XPCOM_TRY(EvalTokens(prompt_tokens));
    const auto pre_t1 = std::chrono::steady_clock::now();
    total_batches += 1;
    total_fused += last_fused_ops_;
    total_cycles += last_dsp_cycles_;

    std::string generated_text;
    uint32_t generated_count = 0;
    const auto dec_t0 = std::chrono::steady_clock::now();

    for (uint32_t step = 0; step < params.max_new_tokens; ++step) {
      int32_t next_id = 0;
      XPCOM_TRY(SampleNextToken(params.sampling, &next_id));
      if (next_id == stop_id) {
        break;
      }

      const std::string& piece =
          (next_id >= 0 && static_cast<size_t>(next_id) < model_->vocab.size())
              ? model_->vocab[static_cast<size_t>(next_id)]
              : std::string{};
      generated_text += piece;
      ++generated_count;

      if (callback != nullptr) {
        if (!callback->OnToken(next_id, xpcom::StringView(piece))) {
          break;
        }
      }

      if (step + 1 < params.max_new_tokens && cur_pos_ < params_.max_seq_len) {
        Int32Slice single(&next_id, 1);
        XPCOM_TRY(EvalTokens(single));
        total_batches += 1;
        total_fused += last_fused_ops_;
        total_cycles += last_dsp_cycles_;
      }
    }

    const auto dec_t1 = std::chrono::steady_clock::now();

    GenerationStats stats{};
    stats.prompt_tokens = static_cast<uint32_t>(prompt_tokens.length);
    stats.generated_tokens = generated_count;
    stats.prefill_ms =
        std::chrono::duration<double, std::milli>(pre_t1 - pre_t0).count();
    stats.decode_ms =
        std::chrono::duration<double, std::milli>(dec_t1 - dec_t0).count();
    stats.npu_opbatches = total_batches;
    stats.npu_fused_ops = total_fused;
    stats.npu_dsp_cycles = total_cycles;
    *out_stats = stats;

    return xpcom::CreateStringBuffer(generated_text, out_text);
  }

 private:
  struct LayerKv {
    xpcom::ComPtr<ITensor> k;
    xpcom::ComPtr<ITensor> v;
  };

  std::shared_ptr<LoadedModelData> model_;
  ContextParams params_{};
  std::vector<LayerKv> kv_cache_;
  std::vector<float> logits_;
  uint32_t cur_pos_ = 0;
  uint64_t last_fused_ops_ = 0;
  uint64_t last_dsp_cycles_ = 0;

  std::mt19937_64 rng_;
  uint64_t last_seed_ = 0;
  bool rng_seeded_ = false;
};

class LlamaModelImpl final : public xpcom::Implements<LlamaModelImpl, IModel> {
 public:
  explicit LlamaModelImpl(std::shared_ptr<LoadedModelData> data) : data_(std::move(data)) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetModelInfo(ModelInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    *out_info = data_->info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Tokenize(xpcom::StringView text,
                                            bool add_bos,
                                            MutableInt32Slice out_tokens,
                                            size_t* out_count) const override {
    XPCOM_ENSURE_ARG_POINTER(out_count);
    std::vector<int32_t> tokens;
    if (add_bos) {
      tokens.push_back(data_->info.bos_token_id);
    }

    const std::string_view sv = text.ToStd();
    size_t pos = 0;
    while (pos < sv.size()) {
      size_t best_len = 0;
      int32_t best_id = 0;
      for (size_t id = 0; id < data_->vocab.size(); ++id) {
        const std::string& tok = data_->vocab[id];
        if (!tok.empty() && tok.size() > best_len && pos + tok.size() <= sv.size() &&
            sv.compare(pos, tok.size(), tok) == 0) {
          best_len = tok.size();
          best_id = static_cast<int32_t>(id);
        }
      }
      if (best_len > 0) {
        tokens.push_back(best_id);
        pos += best_len;
      } else {
        // Fallback: map byte deterministically into valid token range (avoiding special tokens 0..2).
        const uint32_t fallback_span =
            data_->info.vocab_size > 3 ? (data_->info.vocab_size - 3) : 1;
        const int32_t id =
            static_cast<int32_t>(3u + (static_cast<uint8_t>(sv[pos]) % fallback_span));
        tokens.push_back(id);
        ++pos;
      }
    }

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
    std::string text;
    for (size_t i = 0; i < tokens.length; ++i) {
      const int32_t id = tokens.data[i];
      if (id >= 0 && static_cast<size_t>(id) < data_->vocab.size()) {
        text += data_->vocab[static_cast<size_t>(id)];
      }
    }
    return xpcom::CreateStringBuffer(text, out_text);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) TokenToPiece(int32_t token_id,
                                                xpcom::IBuffer** out_piece) const override {
    XPCOM_ENSURE_ARG_POINTER(out_piece);
    if (token_id < 0 || static_cast<size_t>(token_id) >= data_->vocab.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    return xpcom::CreateStringBuffer(data_->vocab[static_cast<size_t>(token_id)], out_piece);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateContext(ContextParams params,
                                                 IInferenceContext** out_context) override {
    XPCOM_ENSURE_ARG_POINTER(out_context);
    *out_context = nullptr;
    auto ctx = xpcom::MakeCom<LlamaContextImpl>(data_, params);
    XPCOM_TRY(ctx->InitKvCache());
    return ctx->QueryInterface(xpcom::InterfaceId<IInferenceContext>(),
                               reinterpret_cast<void**>(out_context));
  }

 private:
  std::shared_ptr<LoadedModelData> data_;
};

class ModelLoaderImpl final : public xpcom::Implements<ModelLoaderImpl, IModelLoader> {
 public:
  XPCOM_METHOD_IMPL(xpcom::Result) LoadFromFile(INpuDevice* device,
                                                xpcom::StringView gguf_path,
                                                ModelLoadParams params,
                                                IModel** out_model) override {
    XPCOM_ENSURE_ARG_POINTER(device);
    XPCOM_ENSURE_ARG_POINTER(out_model);
    *out_model = nullptr;

    std::ifstream ifs(gguf_path.ToString(), std::ios::binary | std::ios::ate);
    if (!ifs) {
      return xpcom::Result::ErrNotFound;
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
      return xpcom::Result::ErrInvalidArg;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), size)) {
      return xpcom::Result::ErrFailure;
    }
    return LoadFromMemory(device, xpcom::ByteSlice(bytes.data(), bytes.size()), params, out_model);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LoadFromMemory(INpuDevice* device,
                                                  xpcom::ByteSlice gguf_bytes,
                                                  ModelLoadParams params,
                                                  IModel** out_model) override {
    XPCOM_ENSURE_ARG_POINTER(device);
    XPCOM_ENSURE_ARG_POINTER(out_model);
    *out_model = nullptr;

    llm::GgufFile gguf;
    std::string err;
    if (!llm::ParseGguf(gguf_bytes, gguf, &err)) {
      return xpcom::Result::ErrInvalidArg;
    }

    auto data = std::make_shared<LoadedModelData>();
    data->device = device;

    const auto* arch_mv = gguf.FindMeta("general.architecture");
    const std::string arch = (arch_mv && arch_mv->AsString()) ? *arch_mv->AsString() : "llama";
    const auto* name_mv = gguf.FindMeta("general.name");
    const std::string name = (name_mv && name_mv->AsString()) ? *name_mv->AsString() : "unnamed";
    CopyCString(data->info.architecture, sizeof(data->info.architecture), arch);
    CopyCString(data->info.model_name, sizeof(data->info.model_name), name);

    if (const auto* v = gguf.FindMeta("llama.embedding_length")) data->info.n_embd = v->AsU32();
    if (const auto* v = gguf.FindMeta("llama.block_count")) data->info.n_layers = v->AsU32();
    if (const auto* v = gguf.FindMeta("llama.feed_forward_length")) data->info.n_ff = v->AsU32();
    if (const auto* v = gguf.FindMeta("llama.attention.head_count")) data->info.n_heads = v->AsU32();
    if (const auto* v = gguf.FindMeta("llama.attention.head_count_kv")) {
      data->info.n_kv_heads = v->AsU32();
    } else {
      data->info.n_kv_heads = data->info.n_heads;
    }
    if (const auto* v = gguf.FindMeta("llama.attention.layer_norm_rms_epsilon")) {
      data->info.rms_norm_eps = v->AsF32(1e-5f);
    }
    if (const auto* v = gguf.FindMeta("llama.rope.freq_base")) {
      data->info.rope_freq_base = v->AsF32(10000.0f);
    }
    if (const auto* v = gguf.FindMeta("tokenizer.ggml.bos_token_id")) {
      data->info.bos_token_id = v->AsI32(1);
    }
    if (const auto* v = gguf.FindMeta("tokenizer.ggml.eos_token_id")) {
      data->info.eos_token_id = v->AsI32(2);
    }
    if (const auto* v = gguf.FindMeta("tokenizer.ggml.tokens")) {
      if (const auto* arr = v->AsStringArray()) {
        data->vocab = *arr;
        data->info.vocab_size = static_cast<uint32_t>(arr->size());
      }
    }

    auto require_tensor = [&](const std::string& tname, xpcom::ComPtr<ITensor>& dst) -> xpcom::Result {
      const llm::GgufTensorInfo* ti = gguf.FindTensor(tname);
      if (ti == nullptr) {
        return xpcom::Result::ErrNotFound;
      }
      return UploadTensor(device, *ti, params, dst);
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
    if (data->info.n_heads == 0 || (data->info.n_embd % data->info.n_heads) != 0) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (data->info.n_kv_heads == 0 || (data->info.n_heads % data->info.n_kv_heads) != 0) {
      return xpcom::Result::ErrInvalidArg;
    }

    XPCOM_TRY(UploadTensor(device, *embd_ti, params, data->token_embd));
    data->layers.resize(data->info.n_layers);
    for (uint32_t l = 0; l < data->info.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      XPCOM_TRY(require_tensor(p + "attn_norm.weight", data->layers[l].attn_norm));
      XPCOM_TRY(require_tensor(p + "attn_q.weight", data->layers[l].wq));
      XPCOM_TRY(require_tensor(p + "attn_k.weight", data->layers[l].wk));
      XPCOM_TRY(require_tensor(p + "attn_v.weight", data->layers[l].wv));
      XPCOM_TRY(require_tensor(p + "attn_output.weight", data->layers[l].wo));
      XPCOM_TRY(require_tensor(p + "ffn_norm.weight", data->layers[l].ffn_norm));
      XPCOM_TRY(require_tensor(p + "ffn_gate.weight", data->layers[l].w_gate));
      XPCOM_TRY(require_tensor(p + "ffn_up.weight", data->layers[l].w_up));
      XPCOM_TRY(require_tensor(p + "ffn_down.weight", data->layers[l].w_down));
    }
    XPCOM_TRY(require_tensor("output_norm.weight", data->output_norm));
    XPCOM_TRY(require_tensor("output.weight", data->output_weight));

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
