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

  auto make_vec = [&](const std::string& name, uint32_t len, float value, bool random_bias, float spread = 0.05f) {
    RawTensor t;
    t.name = name;
    t.n_dims = 1;
    t.ne[0] = len;
    t.dtype = DataType::F32;
    t.bytes.resize(len * sizeof(float));
    auto* p = reinterpret_cast<float*>(t.bytes.data());
    if (random_bias) {
      std::normal_distribution<float> dist(0.0f, spread);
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

  const uint32_t head_dim = cfg.head_dim != 0u ? cfg.head_dim : cfg.n_embd / std::max(cfg.n_heads, 1u);
  const uint32_t q_dim = head_dim * cfg.n_heads;
  const uint32_t kv_dim = head_dim * cfg.n_kv_heads;
  const std::string arch = cfg.architecture.empty() ? "llama" : cfg.architecture;

  std::vector<RawTensor> tensors;
  tensors.push_back(make_matrix("token_embd.weight", cfg.n_embd, vocab_size, cfg.weight_type));
  for (const auto& [name, factors] : {std::pair{"rope_freqs.weight", &cfg.rope_freqs},
                                      std::pair{"rope_factors_long.weight", &cfg.long_rope_factors},
                                      std::pair{"rope_factors_short.weight", &cfg.short_rope_factors}}) {
    if (factors->empty()) continue;
    RawTensor rf;
    rf.name = name;
    rf.n_dims = 1;
    rf.ne[0] = factors->size();
    rf.dtype = DataType::F32;
    rf.bytes.resize(factors->size() * sizeof(float));
    std::memcpy(rf.bytes.data(), factors->data(), rf.bytes.size());
    tensors.push_back(std::move(rf));
  }
  // The same weights as in three matrices.
  const auto add_joint_qkv = [&](const std::string& p, uint32_t q_rows) {
    RawTensor joint = make_matrix(p + "attn_qkv.weight", cfg.n_embd, q_rows, cfg.weight_type);
    for (int i = 0; i < 2; ++i) {
      const RawTensor part = make_matrix("", cfg.n_embd, kv_dim, cfg.weight_type);
      joint.bytes.insert(joint.bytes.end(), part.bytes.begin(), part.bytes.end());
      joint.ne[1] += kv_dim;
    }
    tensors.push_back(std::move(joint));
  };
  const bool cohere = arch == "command-r" || arch == "cohere2";
  const bool norm_biases = arch == "gptneox" || arch == "falcon" || arch == "starcoder2" || arch == "rwkv7";
  const bool mamba = arch == "mamba" || arch == "mamba2", rwkv = arch == "rwkv7";
  const uint32_t ssm_inner = cfg.ssm_inner != 0u ? cfg.ssm_inner : 2u * cfg.n_embd;
  const bool gpt_oss = arch == "gpt-oss";
  const bool all_biases = arch == "gptneox" || arch == "starcoder2" || gpt_oss;
  const bool bert = arch == "bert", modern_bert = arch == "modern-bert", jina = arch == "jina-bert-v2";
  const bool encoder = bert || modern_bert || jina || arch == "nomic-bert";
  if (encoder) {
    const auto add_norm = [&](const std::string& name) {
      tensors.push_back(make_vec(name + ".weight", cfg.n_embd, 0.9f, cfg.random_norms, 0.3f));
      if (!modern_bert) tensors.push_back(make_vec(name + ".bias", cfg.n_embd, 0.0f, true));
    };
    const auto add_layer = [&](const std::string& name, uint32_t cols, uint32_t rows) {
      tensors.push_back(make_matrix(name + ".weight", cols, rows, cfg.weight_type));
      const bool gate = name.find("ffn_gate") != std::string::npos || (jina && rows == 2u * cfg.n_ff);
      if (bert || (jina && !gate)) tensors.push_back(make_vec(name + ".bias", rows, 0.0f, true));
    };
    if (modern_bert) {
    } else if (cfg.single_token_type) {
      tensors.push_back(make_vec("token_types.weight", cfg.n_embd, 0.0f, true));
    } else {
      tensors.push_back(make_matrix("token_types.weight", cfg.n_embd, 2, DataType::F32));
    }
    if (bert) tensors.push_back(make_matrix("position_embd.weight", cfg.n_embd, cfg.context_length, DataType::F32));
    add_norm("token_embd_norm");
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      if (cfg.joint_qkv) {
        add_joint_qkv(p, cfg.n_embd);
      } else {
        add_layer(p + "attn_q", cfg.n_embd, cfg.n_embd);
        add_layer(p + "attn_k", cfg.n_embd, kv_dim);
        add_layer(p + "attn_v", cfg.n_embd, kv_dim);
      }
      add_layer(p + "attn_output", cfg.n_embd, cfg.n_embd);
      const bool joint_gate = modern_bert || cfg.joint_gate;
      if (modern_bert) {
        if (l != 0u) add_norm(p + "attn_norm");
        add_norm(p + "ffn_norm");
      } else {
        add_norm(p + "attn_output_norm");
        add_norm(p + "layer_output_norm");
      }
      if (jina && cfg.qk_norm) {
        for (const char* name : {"attn_q_norm", "attn_k_norm", "attn_norm_2"}) add_norm(p + name);
      }
      if (!bert && !joint_gate) add_layer(p + "ffn_gate", cfg.n_embd, cfg.n_ff);
      add_layer(p + "ffn_up", cfg.n_embd, joint_gate ? 2u * cfg.n_ff : cfg.n_ff);
      add_layer(p + "ffn_down", cfg.n_ff, cfg.n_embd);
    }
    if (modern_bert) add_norm("output_norm");
  }
  const auto add_rms_norm = [&](const std::string& name, uint32_t len, uint32_t rows = 1) {
    tensors.push_back(make_vec(name, len * rows, 1.0f, cfg.random_norms));
    if (rows != 1u) {
      tensors.back().n_dims = 2;
      tensors.back().ne[0] = len;
      tensors.back().ne[1] = rows;
    }
    if (!cfg.random_norms) return;
    auto* p = reinterpret_cast<float*>(tensors.back().bytes.data());
    for (uint32_t i = 0; i < len * rows; ++i) p[i] = 1.0f + 5.0f * p[i];
  };
  // A norm over n_embd values, and the bias of a matrix, for the architectures with biases.
  const auto add_norm = [&](const std::string& name) {
    add_rms_norm(name + ".weight", cfg.n_embd);
    if (norm_biases) tensors.push_back(make_vec(name + ".bias", cfg.n_embd, 0.0f, true, cfg.bias_spread));
  };
  const auto add_bias = [&](const std::string& name, uint32_t len) {
    if (all_biases) tensors.push_back(make_vec(name + ".bias", len, 0.0f, true, cfg.bias_spread));
  };
  const auto add_matrices = [&](const std::string& name, uint32_t cols, uint32_t rows, uint32_t count) {
    tensors.push_back(make_matrix(name + ".weight", cols, rows * count, cfg.weight_type));
    tensors.back().n_dims = 3;
    tensors.back().ne[1] = rows;
    tensors.back().ne[2] = count;
  };
  // One matrix for each expert, and their biases.
  const auto add_experts = [&](const std::string& name, uint32_t cols, uint32_t rows) {
    add_matrices(name, cols, rows, cfg.n_experts);
    if (!all_biases) return;
    tensors.push_back(make_vec(name + ".bias", rows * cfg.n_experts, 0.0f, true, cfg.bias_spread));
    tensors.back().n_dims = 2;
    tensors.back().ne[0] = rows;
    tensors.back().ne[1] = cfg.n_experts;
  };
  const auto add_latent_attention = [&](const std::string& p) {
    const uint32_t heads = cfg.n_heads, plain = cfg.latent_k_dim - cfg.rope_dims;
    const auto add = [&](const char* name, uint32_t cols, uint32_t rows) {
      tensors.push_back(make_matrix(p + name + ".weight", cols, rows, cfg.weight_type));
    };
    if (cfg.q_rank != 0u) {
      add("attn_q_a", cfg.n_embd, cfg.q_rank);
      add_rms_norm(p + "attn_q_a_norm.weight", cfg.q_rank);
      add("attn_q_b", cfg.q_rank, cfg.latent_k_dim * heads);
    } else {
      add("attn_q", cfg.n_embd, cfg.latent_k_dim * heads);
    }
    add("attn_kv_a_mqa", cfg.n_embd, cfg.latent_rank + cfg.rope_dims);
    add_rms_norm(p + "attn_kv_a_norm.weight", cfg.latent_rank);
    if (cfg.joint_latent) {
      add("attn_kv_b", cfg.latent_rank, (plain + cfg.latent_v_dim) * heads);
    } else {
      add_matrices(p + "attn_k_b", plain, cfg.latent_rank, heads);
      add_matrices(p + "attn_v_b", cfg.latent_rank, cfg.latent_v_dim, heads);
    }
    add("attn_output", cfg.latent_v_dim * heads, cfg.n_embd);
  };
  const bool deepseek = arch == "deepseek" || arch == "deepseek2";
  const auto add_mamba_layer = [&](const std::string& p) {
    const bool second = arch == "mamba2";
    const uint32_t vectors = 2u * cfg.ssm_groups * cfg.ssm_state;
    const uint32_t conv = second ? ssm_inner + vectors : ssm_inner, heads = second ? cfg.ssm_rank : ssm_inner;
    const auto add_matrix = [&](const char* name, uint32_t cols, uint32_t rows) {
      tensors.push_back(make_matrix(p + name, cols, rows, cfg.weight_type));
    };
    const auto add_values = [&](const char* name, uint32_t n0, uint32_t n1, float spread) {
      tensors.push_back(make_vec(p + name, n0 * n1, 0.0f, true, spread));
      tensors.back().n_dims = 2;
      tensors.back().ne[0] = n0;
      tensors.back().ne[1] = n1;
    };
    add_norm(p + "attn_norm");
    add_matrix("ssm_in.weight", cfg.n_embd, ssm_inner + conv + (second ? heads : 0u));
    add_values("ssm_conv1d.weight", cfg.ssm_kernel, conv, 0.7f);
    tensors.push_back(make_vec(p + "ssm_conv1d.bias", conv, 0.0f, true));
    if (!second) {
      add_matrix("ssm_x.weight", ssm_inner, cfg.ssm_rank + vectors);
      add_matrix("ssm_dt.weight", cfg.ssm_rank, ssm_inner);
    }
    tensors.push_back(make_vec(p + "ssm_dt.bias", heads, 0.0f, true, 1.0f));
    add_values("ssm_a", second ? 1u : cfg.ssm_state, heads, 2.0f);
    auto* a = reinterpret_cast<float*>(tensors.back().bytes.data());
    for (size_t i = 0; i < tensors.back().bytes.size() / sizeof(float); ++i) a[i] = -std::fabs(a[i]);
    if (second) {
      add_values("ssm_d", 1, heads, 1.0f);
      add_rms_norm(p + "ssm_norm.weight", ssm_inner / cfg.ssm_groups, cfg.ssm_groups);
    } else {
      tensors.push_back(make_vec(p + "ssm_d", ssm_inner, 0.0f, true, 1.0f));
    }
    add_matrix("ssm_out.weight", ssm_inner, cfg.n_embd);
  };
  const auto add_rwkv_layer = [&](const std::string& p) {
    const uint32_t n = cfg.n_embd;
    add_norm(p + "attn_norm");
    add_norm(p + "attn_norm_2");
    tensors.push_back(make_vec(p + "time_mix_lerp_fused.weight", 6u * n, 0.0f, true, 0.7f));
    tensors.back().n_dims = 4;
    tensors.back().ne[0] = n;
    tensors.back().ne[3] = 6;
    for (const char* name : {"w", "a", "v", "g"}) {
      const std::string pair = p + "time_mix_" + name;
      const uint32_t rank = cfg.rwkv_rank + (name[0] == 'w' ? 0u : name[0] == 'g' ? 2u : 1u);  // as in the metadata
      if (name[0] != 'g') tensors.push_back(make_vec(pair + "0.weight", n, 0.0f, true, 1.0f));
      tensors.push_back(make_matrix(pair + "1.weight", n, rank, DataType::F32));
      tensors.push_back(make_matrix(pair + "2.weight", rank, n, DataType::F32));
    }
    for (const char* name : {"k_k", "k_a", "r_k"}) {
      tensors.push_back(make_vec(p + "time_mix_" + name + ".weight", n, 0.0f, true, 0.7f));
    }
    for (const char* name : {"receptance", "key", "value", "output"}) {
      tensors.push_back(make_matrix(p + "time_mix_" + name + ".weight", n, n, cfg.weight_type));
    }
    add_norm(p + "time_mix_ln");
    tensors.push_back(make_vec(p + "channel_mix_lerp_k.weight", n, 0.0f, true, 0.7f));
    tensors.back().n_dims = 3;
    tensors.push_back(make_matrix(p + "channel_mix_key.weight", n, cfg.n_ff, cfg.weight_type));
    tensors.push_back(make_matrix(p + "channel_mix_value.weight", cfg.n_ff, n, cfg.weight_type));
  };
  if (rwkv) add_norm("token_embd_norm");
  for (uint32_t l = 0; l < cfg.n_layers && (mamba || rwkv); ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    mamba ? add_mamba_layer(p) : add_rwkv_layer(p);
  }
  for (uint32_t l = 0; l < cfg.n_layers && !encoder && !mamba && !rwkv; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_norm(p + "attn_norm");
    if (cfg.second_attention_norm) add_norm(p + "attn_norm_2");
    if (arch == "bitnet") {
      tensors.push_back(make_vec(p + "attn_sub_norm.weight", q_dim, 1.0f, cfg.random_norms));
      tensors.push_back(make_vec(p + "ffn_sub_norm.weight", cfg.n_ff, 1.0f, cfg.random_norms));
    }
    if (cfg.latent_rank != 0u) {
      add_latent_attention(p);
    } else if (cfg.joint_qkv) {
      add_joint_qkv(p, q_dim);
      add_bias(p + "attn_qkv", q_dim + 2u * kv_dim);
    } else {
      tensors.push_back(make_matrix(p + "attn_q.weight", cfg.n_embd, q_dim, cfg.weight_type));
      tensors.push_back(make_matrix(p + "attn_k.weight", cfg.n_embd, kv_dim, cfg.weight_type));
      tensors.push_back(make_matrix(p + "attn_v.weight", cfg.n_embd, kv_dim, cfg.weight_type));
    }
    if (cfg.attention_biases || (all_biases && !cfg.joint_qkv)) {
      tensors.push_back(make_vec(p + "attn_q.bias", q_dim, 0.0f, true, cfg.bias_spread));
      tensors.push_back(make_vec(p + "attn_k.bias", kv_dim, 0.0f, true, cfg.bias_spread));
      tensors.push_back(make_vec(p + "attn_v.bias", kv_dim, 0.0f, true, cfg.bias_spread));
    }
    if (arch == "olmoe") {
      add_rms_norm(p + "attn_q_norm.weight", q_dim);
      add_rms_norm(p + "attn_k_norm.weight", kv_dim);
    }
    if (gpt_oss) tensors.push_back(make_vec(p + "attn_sinks.weight", cfg.n_heads, 0.0f, true, 1.0f));
    if (cfg.qk_norm) {
      add_rms_norm(p + "attn_q_norm.weight", head_dim, cohere ? cfg.n_heads : 1u);
      add_rms_norm(p + "attn_k_norm.weight", head_dim, cohere ? cfg.n_kv_heads : 1u);
    }
    if (cfg.latent_rank == 0u) tensors.push_back(make_matrix(p + "attn_output.weight", q_dim, cfg.n_embd, cfg.weight_type));
    add_bias(p + "attn_output", cfg.n_embd);
    if (arch == "gemma2" || arch == "gemma3") {
      add_rms_norm(p + "post_attention_norm.weight", cfg.n_embd);
      add_rms_norm(p + "post_ffw_norm.weight", cfg.n_embd);
    }
    if (!cohere && arch != "falcon") add_norm(p + (gpt_oss ? "post_attention_norm" : "ffn_norm"));
    if (cfg.n_experts != 0u && l >= cfg.n_dense_layers) {
      const uint32_t n_ff = cfg.n_ff_experts != 0u ? cfg.n_ff_experts : cfg.n_ff;
      tensors.push_back(make_matrix(p + "ffn_gate_inp.weight", cfg.n_embd, cfg.n_experts, DataType::F32));
      add_bias(p + "ffn_gate_inp", cfg.n_experts);
      add_experts(p + "ffn_gate_exps", cfg.n_embd, n_ff);
      add_experts(p + "ffn_up_exps", cfg.n_embd, n_ff);
      add_experts(p + "ffn_down_exps", n_ff, cfg.n_embd);
      if (cfg.expert_bias_spread > 0.0f) {
        tensors.push_back(make_vec(p + "exp_probs_b.bias", cfg.n_experts, 0.0f, true, cfg.expert_bias_spread));
      }
      if (arch != "qwen2moe" && !deepseek) continue;
      const uint32_t shared = deepseek ? n_ff * cfg.n_shared_experts : cfg.n_ff;
      if (!deepseek) tensors.push_back(make_matrix(p + "ffn_gate_inp_shexp.weight", cfg.n_embd, 1, DataType::F32));
      tensors.push_back(make_matrix(p + "ffn_gate_shexp.weight", cfg.n_embd, shared, cfg.weight_type));
      tensors.push_back(make_matrix(p + "ffn_up_shexp.weight", cfg.n_embd, shared, cfg.weight_type));
      tensors.push_back(make_matrix(p + "ffn_down_shexp.weight", shared, cfg.n_embd, cfg.weight_type));
      continue;
    }
    const bool joint_gate = arch == "phi3";
    if (!joint_gate && !norm_biases) {
      tensors.push_back(make_matrix(p + "ffn_gate.weight", cfg.n_embd, cfg.n_ff, cfg.weight_type));
    }
    tensors.push_back(make_matrix(p + "ffn_up.weight", cfg.n_embd, joint_gate ? 2u * cfg.n_ff : cfg.n_ff, cfg.weight_type));
    add_bias(p + "ffn_up", cfg.n_ff);
    tensors.push_back(make_matrix(p + "ffn_down.weight", cfg.n_ff, cfg.n_embd, cfg.weight_type));
    add_bias(p + "ffn_down", cfg.n_embd);
  }
  if (!encoder) add_norm("output_norm");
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
  w.WriteKvF32(arch + (encoder || norm_biases || cohere ? ".attention.layer_norm_epsilon" : ".attention.layer_norm_rms_epsilon"), cfg.rms_norm_eps);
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
  if (cfg.logit_scale > 0.0f) write_f32(".logit_scale", cfg.logit_scale);
  if (cfg.yarn_beta_fast > 0.0f) write_f32(".rope.scaling.yarn_beta_fast", cfg.yarn_beta_fast);
  if (cfg.yarn_beta_slow > 0.0f) write_f32(".rope.scaling.yarn_beta_slow", cfg.yarn_beta_slow);
  if (cfg.expert_scale > 0.0f) write_f32(".expert_weights_scale", cfg.expert_scale);
  if (cfg.yarn_log_multiplier > 0.0f) write_f32(".rope.scaling.yarn_log_multiplier", cfg.yarn_log_multiplier);
  if (cfg.expert_norm >= 0) {
    w.WriteKvBool(arch + ".expert_weights_norm", cfg.expert_norm != 0);
    ++n_kv;
  }
  const bool split_latent = !cfg.joint_latent;
  // Newer files give the sizes of what is cached in the usual keys.
  const uint32_t cached_k = split_latent && cfg.latent_rank != 0u ? cfg.latent_rank + cfg.rope_dims : cfg.latent_k_dim;
  const uint32_t cached_v = split_latent ? cfg.latent_rank : cfg.latent_v_dim;
  if (cfg.rope_attention_factor > 0.0f) write_f32(".rope.scaling.attn_factor", cfg.rope_attention_factor);
  for (const auto& [key, value] : {std::pair{".rope.dimension_count", cfg.rope_dims},
                                   std::pair{".rope.scaling.original_context_length", cfg.original_context_length},
                                   std::pair{".expert_count", cfg.n_experts},
                                   std::pair{".expert_used_count", cfg.n_experts_used},
                                   std::pair{".expert_feed_forward_length", cfg.n_ff_experts},
                                   std::pair{".expert_shared_count", deepseek ? cfg.n_shared_experts : 0u},
                                   std::pair{".leading_dense_block_count", cfg.n_dense_layers},
                                   std::pair{".expert_gating_func", cfg.expert_gating},
                                   std::pair{".nextn_predict_layers", cfg.n_extra_layers},
                                   std::pair{".attention.kv_lora_rank", cfg.latent_rank},
                                   std::pair{".attention.q_lora_rank", cfg.q_rank},
                                   std::pair{".attention.key_length", cached_k},
                                   std::pair{".attention.value_length", cached_v},
                                   std::pair{".attention.key_length_mla", split_latent ? cfg.latent_k_dim : 0u},
                                   std::pair{".attention.value_length_mla", split_latent ? cfg.latent_v_dim : 0u}}) {
    if (value == 0u) continue;
    w.WriteKvU32(arch + key, value);
    ++n_kv;
  }
  if (mamba) {
    for (const auto& [key, value] : {std::pair{".ssm.conv_kernel", cfg.ssm_kernel},
                                     std::pair{".ssm.inner_size", ssm_inner},
                                     std::pair{".ssm.state_size", cfg.ssm_state},
                                     std::pair{".ssm.time_step_rank", cfg.ssm_rank},
                                     std::pair{".ssm.group_count", cfg.ssm_groups}}) {
      w.WriteKvU32(arch + key, value);
      ++n_kv;
    }
    if (cfg.ssm_projection_norms) {
      w.WriteKvBool(arch + ".ssm.dt_b_c_rms", true);
      ++n_kv;
    }
  }
  if (rwkv) {
    for (const auto& [key, value] : {std::pair{".wkv.head_size", cfg.rwkv_head_size},
                                     std::pair{".token_shift_count", 2u},
                                     std::pair{".attention.decay_lora_rank", cfg.rwkv_rank},
                                     std::pair{".attention.iclr_lora_rank", cfg.rwkv_rank + 1u},
                                     std::pair{".attention.value_residual_mix_lora_rank", cfg.rwkv_rank + 1u},
                                     std::pair{".attention.gate_lora_rank", cfg.rwkv_rank + 2u}}) {
      w.WriteKvU32(arch + key, value);
      ++n_kv;
    }
  }
  if (cfg.parallel_residual >= 0) {
    w.WriteKvBool(arch + ".use_parallel_residual", cfg.parallel_residual != 0);
    ++n_kv;
  }
  if (!cfg.hidden_activation.empty()) {
    w.WriteKvString(arch + ".hidden_activation", cfg.hidden_activation);
    ++n_kv;
  }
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
