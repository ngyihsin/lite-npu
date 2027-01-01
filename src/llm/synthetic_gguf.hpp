#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "litenpu/abi_types.hpp"

namespace litenpu::llm {

// Spec parameters for generating a valid synthetic GGUF v3 binary.
struct SyntheticLlamaConfig {
  uint32_t vocab_size = 64;
  uint32_t n_layers = 2;
  uint32_t n_embd = 64;
  uint32_t n_heads = 4;
  uint32_t n_kv_heads = 2;
  uint32_t n_ff = 128;
  uint32_t context_length = 256;
  float rms_norm_eps = 1e-5f;
  float rope_freq_base = 10000.0f;
  DataType weight_type = DataType::Q4_0;
  uint64_t seed = 12345;
  std::string model_name = "TinyLlama-LiteNPU-Demo";

  // Extended architecture / tokenizer options (defaults preserve legacy TinyLlama output).
  std::string architecture = "llama";
  bool tied_embeddings = false;
  bool attention_biases = false;
  float bias_spread = 0.05f;  // standard deviation of the biases of decoders
  bool qk_norm = false;
  std::string tokenizer_model;
  std::string tokenizer_pre;
  std::string chat_template;
  bool add_space_prefix = true;
  int32_t add_bos_token = -1;  // < 0 = omit metadata key, 0 = false, > 0 = true
  bool add_eos_token = false;  // false = omit metadata key
  std::string rope_scaling_type;
  float rope_scaling_factor = 0.0f;  // 0 = omit
  std::vector<float> rope_freqs;
  uint32_t sliding_window = 0;  // 0 = omit metadata key
  uint32_t sliding_window_pattern = 0;  // so here
  std::vector<bool> windowed_layers;    // and so here; the same key, as a list
  float attention_soft_cap = -1.0f;     // < 0 = omit
  float logit_soft_cap = -1.0f;         // < 0 = omit
  float window_rope_freq_base = 0.0f;   // 0 = omit
  uint32_t head_dim = 0;                // 0 = n_embd / n_heads
  // For the architectures that have them.
  bool joint_gate = false;              // only for jina-bert-v2: one matrix has the rows of the gate and then those of up
  int32_t parallel_residual = -1;       // < 0 = omit metadata key
  std::string hidden_activation;        // empty = omit metadata key
  float logit_scale = 0.0f;             // 0 = omit
  bool second_attention_norm = false;   // Falcon 40B
  uint32_t rope_dims = 0;               // 0 = omit
  std::vector<float> short_rope_factors;
  std::vector<float> long_rope_factors;
  uint32_t original_context_length = 0;  // 0 = omit
  float rope_attention_factor = 0.0f;    // 0 = omit
  float yarn_beta_fast = 0.0f;           // 0 = omit
  float yarn_beta_slow = 0.0f;           // 0 = omit
  uint32_t n_experts = 0;                // 0 = one FFN in each layer
  uint32_t n_experts_used = 0;
  uint32_t n_ff_experts = 0;             // 0 = n_ff
  uint32_t n_shared_experts = 1;         // for the DeepSeek models
  uint32_t n_dense_layers = 0;           // the first ones, which have no experts; 0 = omit
  float expert_scale = 0.0f;             // 0 = omit
  int32_t expert_norm = -1;              // < 0 = omit metadata key
  uint32_t expert_gating = 0;            // 1 = softmax, 2 = sigmoid, 0 = omit
  float expert_bias_spread = 0.0f;       // of the bias for the selection of experts; 0 = none
  // Latent attention, for deepseek2. rope_dims must also be set.
  uint32_t latent_rank = 0;
  uint32_t q_rank = 0;                   // 0 = one matrix for the queries
  uint32_t latent_k_dim = 0;             // of each head
  uint32_t latent_v_dim = 0;
  bool joint_latent = false;             // one matrix for keys and values, as in older files
  float yarn_log_multiplier = 0.0f;      // 0 = omit
  uint32_t n_extra_layers = 0;           // of n_layers, only for predicting more tokens; 0 = omit
  // For mamba and mamba2, which also need n_heads = n_kv_heads = 0 to be as real files.
  uint32_t ssm_kernel = 4;
  uint32_t ssm_inner = 0;                // 0 = 2 * n_embd
  uint32_t ssm_state = 16;
  uint32_t ssm_rank = 4;                 // in mamba2, the number of heads
  uint32_t ssm_groups = 1;
  bool ssm_projection_norms = false;     // false = omit metadata key
  // For rwkv7.
  uint32_t rwkv_head_size = 8;
  uint32_t rwkv_rank = 4;
  bool random_norms = false;            // otherwise all norm weights are 1
  int32_t pooling_type = -1;    // as in GGUF: 0 = none, 1 = mean, 2 = CLS, 3 = last, 4 = rank; < 0 = omit
  bool causal = true;
  bool joint_qkv = false;       // one matrix instead of three; not for bert
  uint32_t n_classes = 0;       // of the classification head of a reranker; 0 = no head
  bool classifier_dense = false;       // the layer before the scores
  std::string classifier_activation;   // empty = omit metadata key
  bool single_token_type = false;      // only for encoders, as in XLM-RoBERTa
  std::string rerank_template;
  int32_t separator_token_id = -1;     // < 0 = omit; otherwise also sets add_sep_token
  std::vector<std::string> custom_vocab;
  std::vector<std::string> custom_merges;
  std::vector<float> custom_scores;
  std::vector<int32_t> custom_token_types;
  int32_t bos_token_id = 1;
  int32_t eos_token_id = 2;
};

// Builds a valid GGUF v3 model in memory, for the demo and the tests. Not part of the litenpu library.
std::vector<uint8_t> BuildSyntheticLlamaGguf(const SyntheticLlamaConfig& cfg);

}  // namespace litenpu::llm
