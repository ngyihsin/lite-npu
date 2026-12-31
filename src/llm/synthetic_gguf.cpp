#include "llm/synthetic_gguf.hpp"

#include <cmath>
#include <cstring>
#include <random>
#include <utility>

#include "core/quant.hpp"
#include "llm/gguf.hpp"

namespace litenpu::llm {

namespace {

class Writer {
 public:
  void WriteBytes(const void* data, size_t n) {
    if (n == 0) return;
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + n);
  }

  template <typename T>
  void Write(T v) {
    WriteBytes(&v, sizeof(T));
  }

  void WriteString(const std::string& s) {
    const uint64_t len = static_cast<uint64_t>(s.size());
    Write(len);
    WriteBytes(s.data(), s.size());
  }

  void WriteKvU32(const std::string& key, uint32_t val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_UINT32);
    Write<uint32_t>(val);
  }

  void WriteKvF32(const std::string& key, float val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_FLOAT32);
    Write<float>(val);
  }

  void WriteKvBool(const std::string& key, bool val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_BOOL);
    Write<uint8_t>(val ? 1u : 0u);
  }

  void WriteKvString(const std::string& key, const std::string& val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_STRING);
    WriteString(val);
  }

  void WriteKvStringArray(const std::string& key, const std::vector<std::string>& vals) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_ARRAY);
    Write<uint32_t>(GGUF_TYPE_STRING);
    Write<uint64_t>(static_cast<uint64_t>(vals.size()));
    for (const auto& s : vals) {
      WriteString(s);
    }
  }

  void WriteKvI32Array(const std::string& key, const std::vector<int32_t>& vals) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_ARRAY);
    Write<uint32_t>(GGUF_TYPE_INT32);
    Write<uint64_t>(static_cast<uint64_t>(vals.size()));
    for (int32_t v : vals) {
      Write<int32_t>(v);
    }
  }

  void WriteKvBoolArray(const std::string& key, const std::vector<bool>& vals) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_ARRAY);
    Write<uint32_t>(GGUF_TYPE_BOOL);
    Write<uint64_t>(static_cast<uint64_t>(vals.size()));
    for (const bool v : vals) {
      Write<uint8_t>(v ? 1u : 0u);
    }
  }

  void WriteKvF32Array(const std::string& key, const std::vector<float>& vals) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_ARRAY);
    Write<uint32_t>(GGUF_TYPE_FLOAT32);
    Write<uint64_t>(static_cast<uint64_t>(vals.size()));
    for (float v : vals) {
      Write<float>(v);
    }
  }

  void AlignTo(size_t alignment) {
    const size_t rem = buf_.size() % alignment;
    if (rem != 0) {
      buf_.resize(buf_.size() + (alignment - rem), 0);
    }
  }

  size_t Size() const noexcept { return buf_.size(); }
  std::vector<uint8_t> Take() { return std::move(buf_); }

 private:
  std::vector<uint8_t> buf_;
};

}  // namespace

std::vector<uint8_t> BuildSyntheticLlamaGguf(const SyntheticLlamaConfig& cfg) {
  std::mt19937 rng(static_cast<uint32_t>(cfg.seed));

  std::vector<std::string> vocab;
  if (!cfg.custom_vocab.empty()) {
    vocab = cfg.custom_vocab;
  } else {
    // Build readable vocabulary tokens up to cfg.vocab_size.
    const std::vector<std::string> base_vocab = {
        "<unk>", "<s>", "</s>", " ", "Hello", " world", "!", ".", ",", "Qualcomm",
        " Hexagon", " NPU", " accelerates", " lite", "-npu", "-com", " C++", " ABI",
        " models", " fast", " on", " edge", " AI", " devices", " with", " HMX",
        " HVX", " zero", "-copy", " rpcmem", " and", " fusion",
    };
    vocab.reserve(cfg.vocab_size);
    for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
      if (i < base_vocab.size()) {
        vocab.push_back(base_vocab[i]);
      } else {
        vocab.push_back(" tok" + std::to_string(i));
      }
    }
  }
  const uint32_t vocab_size = static_cast<uint32_t>(vocab.size());

  struct RawTensor {
    std::string name;
    uint32_t n_dims = 2;
    uint64_t ne[4] = {1, 1, 1, 1};
    DataType dtype = DataType::F32;
    std::vector<uint8_t> bytes;
    uint64_t rel_offset = 0;
  };

  auto make_matrix = [&](const std::string& name, uint32_t cols, uint32_t rows, DataType dt) {
    RawTensor t;
    t.name = name;
    t.n_dims = 2;
    t.ne[0] = cols;
    t.ne[1] = rows;
    t.dtype = dt;

    const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
    std::normal_distribution<float> dist(0.0f, scale * 0.4f);
    std::vector<float> f32_row(cols);

    const uint64_t row_bytes = ComputeRowBytes(dt, cols);
    t.bytes.resize(static_cast<size_t>(row_bytes * rows));
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        f32_row[c] = dist(rng);
      }
      core::QuantizeRowFromF32(dt, f32_row.data(), t.bytes.data() + r * row_bytes, cols);
    }
    return t;
  };

  auto make_vec = [&](const std::string& name, uint32_t len, float value, bool random_bias) {
    RawTensor t;
    t.name = name;
    t.n_dims = 1;
    t.ne[0] = len;
    t.dtype = DataType::F32;
    t.bytes.resize(len * sizeof(float));
    auto* p = reinterpret_cast<float*>(t.bytes.data());
    if (random_bias) {
      std::normal_distribution<float> dist(0.0f, 0.05f);
      for (uint32_t i = 0; i < len; ++i) {
        p[i] = dist(rng);
      }
    } else {
      for (uint32_t i = 0; i < len; ++i) {
        p[i] = value;
      }
    }
    return t;
  };

  const uint32_t head_dim = cfg.head_dim != 0u ? cfg.head_dim : cfg.n_embd / cfg.n_heads;
  const uint32_t q_dim = head_dim * cfg.n_heads;
  const uint32_t kv_dim = head_dim * cfg.n_kv_heads;
  const std::string arch = cfg.architecture.empty() ? "llama" : cfg.architecture;

  std::vector<RawTensor> tensors;
  tensors.push_back(make_matrix("token_embd.weight", cfg.n_embd, vocab_size, cfg.weight_type));
  if (!cfg.rope_freqs.empty()) {
    RawTensor rf;
    rf.name = "rope_freqs.weight";
    rf.n_dims = 1;
    rf.ne[0] = cfg.rope_freqs.size();
    rf.dtype = DataType::F32;
    rf.bytes.resize(cfg.rope_freqs.size() * sizeof(float));
    std::memcpy(rf.bytes.data(), cfg.rope_freqs.data(), rf.bytes.size());
    tensors.push_back(std::move(rf));
  }
  const bool bert = arch == "bert", encoder = bert || arch == "nomic-bert";
  if (encoder) {
    const auto add_norm = [&](const std::string& name) {
      tensors.push_back(make_vec(name + ".weight", cfg.n_embd, 0.9f, false));
      tensors.push_back(make_vec(name + ".bias", cfg.n_embd, 0.0f, true));
    };
    const auto add_layer = [&](const std::string& name, uint32_t cols, uint32_t rows) {
      tensors.push_back(make_matrix(name + ".weight", cols, rows, cfg.weight_type));
      if (bert) tensors.push_back(make_vec(name + ".bias", rows, 0.0f, true));
    };
    if (cfg.single_token_type) {
      tensors.push_back(make_vec("token_types.weight", cfg.n_embd, 0.0f, true));
    } else {
      tensors.push_back(make_matrix("token_types.weight", cfg.n_embd, 2, DataType::F32));
    }
    if (bert) tensors.push_back(make_matrix("position_embd.weight", cfg.n_embd, cfg.context_length, DataType::F32));
    add_norm("token_embd_norm");
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      if (cfg.joint_qkv) {
        // The same weights as in three matrices.
        RawTensor joint = make_matrix(p + "attn_qkv.weight", cfg.n_embd, cfg.n_embd, cfg.weight_type);
        for (int i = 0; i < 2; ++i) {
          const RawTensor part = make_matrix("", cfg.n_embd, kv_dim, cfg.weight_type);
          joint.bytes.insert(joint.bytes.end(), part.bytes.begin(), part.bytes.end());
          joint.ne[1] += kv_dim;
        }
        tensors.push_back(std::move(joint));
      } else {
        add_layer(p + "attn_q", cfg.n_embd, cfg.n_embd);
        add_layer(p + "attn_k", cfg.n_embd, kv_dim);
        add_layer(p + "attn_v", cfg.n_embd, kv_dim);
      }
      add_layer(p + "attn_output", cfg.n_embd, cfg.n_embd);
      add_norm(p + "attn_output_norm");
      if (!bert) add_layer(p + "ffn_gate", cfg.n_embd, cfg.n_ff);
      add_layer(p + "ffn_up", cfg.n_embd, cfg.n_ff);
      add_layer(p + "ffn_down", cfg.n_ff, cfg.n_embd);
      add_norm(p + "layer_output_norm");
    }
  }
  const auto add_rms_norm = [&](const std::string& name, uint32_t len) {
    tensors.push_back(make_vec(name, len, 1.0f, cfg.random_norms));
    if (!cfg.random_norms) return;
    auto* p = reinterpret_cast<float*>(tensors.back().bytes.data());
    for (uint32_t i = 0; i < len; ++i) p[i] = 1.0f + 5.0f * p[i];
  };
  for (uint32_t l = 0; l < cfg.n_layers && !encoder; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_rms_norm(p + "attn_norm.weight", cfg.n_embd);
    tensors.push_back(make_matrix(p + "attn_q.weight", cfg.n_embd, q_dim, cfg.weight_type));
    tensors.push_back(make_matrix(p + "attn_k.weight", cfg.n_embd, kv_dim, cfg.weight_type));
    tensors.push_back(make_matrix(p + "attn_v.weight", cfg.n_embd, kv_dim, cfg.weight_type));
    if (cfg.attention_biases) {
      tensors.push_back(make_vec(p + "attn_q.bias", q_dim, 0.0f, true));
      tensors.push_back(make_vec(p + "attn_k.bias", kv_dim, 0.0f, true));
      tensors.push_back(make_vec(p + "attn_v.bias", kv_dim, 0.0f, true));
    }
    if (cfg.qk_norm) {
      add_rms_norm(p + "attn_q_norm.weight", head_dim);
      add_rms_norm(p + "attn_k_norm.weight", head_dim);
    }
    tensors.push_back(make_matrix(p + "attn_output.weight", q_dim, cfg.n_embd, cfg.weight_type));
    if (arch == "gemma2" || arch == "gemma3") {
      add_rms_norm(p + "post_attention_norm.weight", cfg.n_embd);
      add_rms_norm(p + "post_ffw_norm.weight", cfg.n_embd);
    }
    add_rms_norm(p + "ffn_norm.weight", cfg.n_embd);
    tensors.push_back(make_matrix(p + "ffn_gate.weight", cfg.n_embd, cfg.n_ff, cfg.weight_type));
    tensors.push_back(make_matrix(p + "ffn_up.weight", cfg.n_embd, cfg.n_ff, cfg.weight_type));
    tensors.push_back(make_matrix(p + "ffn_down.weight", cfg.n_ff, cfg.n_embd, cfg.weight_type));
  }
  if (!encoder) add_rms_norm("output_norm.weight", cfg.n_embd);
  if (!cfg.tied_embeddings && !encoder) {
    tensors.push_back(make_matrix("output.weight", cfg.n_embd, vocab_size, cfg.weight_type));
  }

  if (cfg.n_classes != 0u) {
    if (cfg.classifier_dense) {
      tensors.push_back(make_matrix("cls.weight", cfg.n_embd, cfg.n_embd, cfg.weight_type));
      tensors.push_back(make_vec("cls.bias", cfg.n_embd, 0.0f, true));
    }
    RawTensor scores = make_matrix("cls.output.weight", cfg.n_embd, cfg.n_classes, cfg.weight_type);
    if (cfg.n_classes == 1u) scores.n_dims = 1;
    tensors.push_back(std::move(scores));
    if (encoder) tensors.push_back(make_vec("cls.output.bias", cfg.n_classes, 0.0f, true));
  }

  constexpr uint64_t kAlign = 32;
  uint64_t cur_off = 0;
  for (auto& t : tensors) {
    t.rel_offset = cur_off;
    cur_off = (cur_off + t.bytes.size() + kAlign - 1u) / kAlign * kAlign;
  }

  Writer w;
  w.Write<uint32_t>(kGgufMagic);
  w.Write<uint32_t>(kGgufVersionMax);
  w.Write<uint64_t>(static_cast<uint64_t>(tensors.size()));
  w.Write<uint64_t>(0u);  // Patched below with exact n_kv.

  uint64_t n_kv = 0;
  w.WriteKvString("general.architecture", arch);
  ++n_kv;
  w.WriteKvString("general.name", cfg.model_name);
  ++n_kv;
  w.WriteKvU32("general.alignment", static_cast<uint32_t>(kAlign));
  ++n_kv;
  w.WriteKvU32(arch + ".context_length", cfg.context_length);
  ++n_kv;
  w.WriteKvU32(arch + ".embedding_length", cfg.n_embd);
  ++n_kv;
  w.WriteKvU32(arch + ".block_count", cfg.n_layers);
  ++n_kv;
  w.WriteKvU32(arch + ".feed_forward_length", cfg.n_ff);
  ++n_kv;
  w.WriteKvU32(arch + ".attention.head_count", cfg.n_heads);
  ++n_kv;
  w.WriteKvU32(arch + ".attention.head_count_kv", cfg.n_kv_heads);
  ++n_kv;
  w.WriteKvF32(arch + (encoder ? ".attention.layer_norm_epsilon" : ".attention.layer_norm_rms_epsilon"), cfg.rms_norm_eps);
  ++n_kv;
  w.WriteKvF32(arch + ".rope.freq_base", cfg.rope_freq_base);
  ++n_kv;
  if (!cfg.rope_scaling_type.empty()) {
    w.WriteKvString(arch + ".rope.scaling.type", cfg.rope_scaling_type);
    ++n_kv;
  }
  if (cfg.sliding_window != 0u) {
    w.WriteKvU32(arch + ".attention.sliding_window", cfg.sliding_window);
    ++n_kv;
  }
  const auto write_f32 = [&](const char* key, float value) {
    w.WriteKvF32(arch + key, value);
    ++n_kv;
  };
  if (cfg.rope_scaling_factor > 0.0f) write_f32(".rope.scaling.factor", cfg.rope_scaling_factor);
  if (cfg.attention_soft_cap >= 0.0f) write_f32(".attn_logit_softcapping", cfg.attention_soft_cap);
  if (cfg.logit_soft_cap >= 0.0f) write_f32(".final_logit_softcapping", cfg.logit_soft_cap);
  if (cfg.window_rope_freq_base > 0.0f) write_f32(".rope.freq_base_swa", cfg.window_rope_freq_base);
  if (cfg.head_dim != 0u) {
    w.WriteKvU32(arch + ".attention.key_length", cfg.head_dim);
    w.WriteKvU32(arch + ".attention.value_length", cfg.head_dim);
    n_kv += 2u;
  }
  if (!cfg.windowed_layers.empty()) {
    w.WriteKvBoolArray(arch + ".attention.sliding_window_pattern", cfg.windowed_layers);
    ++n_kv;
  } else if (cfg.sliding_window_pattern != 0u) {
    w.WriteKvU32(arch + ".attention.sliding_window_pattern", cfg.sliding_window_pattern);
    ++n_kv;
  }
  if (cfg.pooling_type >= 0) {
    w.WriteKvU32(arch + ".pooling_type", static_cast<uint32_t>(cfg.pooling_type));
    ++n_kv;
  }
  if (!cfg.causal) {
    w.WriteKvBool(arch + ".attention.causal", false);
    ++n_kv;
  }
  w.WriteKvStringArray("tokenizer.ggml.tokens", vocab);
  ++n_kv;
  w.WriteKvU32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(cfg.bos_token_id));
  ++n_kv;
  w.WriteKvU32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(cfg.eos_token_id));
  ++n_kv;

  if (!cfg.classifier_activation.empty()) {
    w.WriteKvString(arch + ".classifier.activation", cfg.classifier_activation);
    ++n_kv;
  }
  if (!cfg.rerank_template.empty()) {
    w.WriteKvString("tokenizer.chat_template.rerank", cfg.rerank_template);
    ++n_kv;
  }
  if (cfg.separator_token_id >= 0) {
    w.WriteKvU32("tokenizer.ggml.seperator_token_id", static_cast<uint32_t>(cfg.separator_token_id));
    w.WriteKvBool("tokenizer.ggml.add_sep_token", true);
    n_kv += 2u;
  }
  if (!cfg.chat_template.empty()) {
    w.WriteKvString("tokenizer.chat_template", cfg.chat_template);
    ++n_kv;
  }
  if (!cfg.add_space_prefix) {
    w.WriteKvBool("tokenizer.ggml.add_space_prefix", false);
    ++n_kv;
  }
  if (!cfg.tokenizer_model.empty()) {
    w.WriteKvString("tokenizer.ggml.model", cfg.tokenizer_model);
    ++n_kv;
  }
  if (!cfg.tokenizer_pre.empty()) {
    w.WriteKvString("tokenizer.ggml.pre", cfg.tokenizer_pre);
    ++n_kv;
  }
  if (cfg.add_eos_token) {
    w.WriteKvBool("tokenizer.ggml.add_eos_token", true);
    ++n_kv;
  }
  if (cfg.add_bos_token >= 0) {
    w.WriteKvBool("tokenizer.ggml.add_bos_token", cfg.add_bos_token != 0);
    ++n_kv;
  }
  if (!cfg.custom_merges.empty()) {
    w.WriteKvStringArray("tokenizer.ggml.merges", cfg.custom_merges);
    ++n_kv;
  }
  if (!cfg.custom_scores.empty()) {
    w.WriteKvF32Array("tokenizer.ggml.scores", cfg.custom_scores);
    ++n_kv;
  }
  if (!cfg.custom_token_types.empty()) {
    w.WriteKvI32Array("tokenizer.ggml.token_type", cfg.custom_token_types);
    ++n_kv;
  }

  for (const auto& t : tensors) {
    w.WriteString(t.name);
    w.Write<uint32_t>(t.n_dims);
    for (uint32_t d = 0; d < t.n_dims; ++d) {
      w.Write<uint64_t>(t.ne[d]);
    }
    w.Write<uint32_t>(GgmlTypeOf(t.dtype));
    w.Write<uint64_t>(t.rel_offset);
  }

  w.AlignTo(static_cast<size_t>(kAlign));
  const size_t data_start = w.Size();
  for (const auto& t : tensors) {
    const size_t target = data_start + static_cast<size_t>(t.rel_offset);
    while (w.Size() < target) {
      w.Write<uint8_t>(0);
    }
    w.WriteBytes(t.bytes.data(), t.bytes.size());
  }

  std::vector<uint8_t> out = w.Take();
  // Patch exact n_kv at byte offset 16 (magic:4, version:4, n_tensors:8, n_kv:8).
  std::memcpy(out.data() + 16, &n_kv, sizeof(n_kv));
  return out;
}

}  // namespace litenpu::llm
