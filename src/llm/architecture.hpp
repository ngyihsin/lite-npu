#pragma once

#include <cstdint>
#include <string>

namespace litenpu::llm {

// The layers of models that keep a state for each sequence instead of a KV cache. See recurrent.hpp.
enum class Recurrence : uint8_t { None, Mamba, Mamba2, Rwkv7 };

enum class Activation : uint8_t { SiLU, Gelu /* approximated with tanh */, GeluErf, ReluSquared };

// What is special about a model architecture. Everything else is as in Llama. A file can change most of the numbers.
struct Architecture {
  const char* name = "";  // general.architecture
  bool encoder = false;   // each token sees the whole text; only for embeddings
  // In encoders: norms before the attention and the FFN, as in decoders, and a joint_gate. A window is then half before
  // the token and half after it.
  bool pre_norms = false;
  float max_alibi_bias = 0.0f;  // in encoders: scores fall with the distance (ALiBi) instead of RoPE; 0 = RoPE
  Recurrence recurrence = Recurrence::None;  // if there is one, only the norms below apply
  bool neox_rope = false;
  bool scaled_embeddings = false;  // by sqrt(n_embd)
  bool post_norms = false;         // also a norm after the attention and one after the FFN
  bool sub_norms = false;          // also a norm before the last matrix of the attention and of the FFN
  bool layer_norm = false;         // instead of the norm by the root mean square
  bool norm_biases = false;        // the file must have a bias for each norm
  bool biases = false;             // and for each matrix in the layers

  Activation activation = Activation::SiLU;  // of the FFN
  bool activation_in_file = false;           // the file can name another one
  uint32_t n_layers_of_gelu = 0;             // the model with this many layers has Activation::Gelu
  bool gated_ffn = true;                     // activation(gate * x) * (up * x), otherwise activation(up * x)
  bool joint_gate = false;                   // the matrix for up starts with the rows of the gate

  // Mixture of experts: for each token, a router chooses some of the FFNs of a layer.
  enum class Experts : uint8_t { None, Optional /* the file says whether it has them */, Required };
  Experts experts = Experts::None;
  bool normalized_experts = false;       // their weights are divided by their sum
  bool softmax_after_selection = false;  // over the scores of the chosen experts, not of all
  // One more FFN that works on every token. It can have a gate of its own.
  enum class SharedExpert : uint8_t { None, Gated, Plain };
  SharedExpert shared_expert = SharedExpert::None;
  bool scaled_experts = false;  // the file can have a factor for their weights, and the first layers can have none
  bool clamped_glu = false;              // quick_gelu(min(gate * x, 7)) * (clamp(up * x, -7, 7) + 1)

  // Multi-head latent attention: keys and values are made from one short vector for each token. The file then also says
  // how the weights of the experts are calculated.
  bool latent_attention = false;

  bool whole_qk_norm = false;  // the norms of Q and K are over all heads together
  bool attention_sinks = false;
  const char* ffn_norm = "ffn_norm";

  // The FFN reads the input of the layer, not the output of the attention...
  bool parallel = false;     // ...if the file does not say otherwise
  bool shared_norm = false;  // ...after the same norm as the attention, and always

  // Sliding windows. Of each window_pattern layers, the last one sees everything; 0 = all layers have the window.
  bool has_window = false;       // false = ignore the window in the file
  uint32_t default_window = 0;   // 0 = none, unless the file has one
  uint32_t window_pattern = 0;
  bool window_after_full = false;  // the first one of them sees everything, not the last one
  float window_rope_base = 0.0f;  // the layers with a window have their own RoPE; 0 = the same as the others
  bool window_rope_in_file = true;  // the file can set that base
  bool rope_in_window_only = false;  // the other layers do not know the positions

  // cap * tanh(x / cap) for the attention scores and the logits; 0 = no cap.
  float attention_soft_cap = 0.0f;
  float logit_soft_cap = 0.0f;
  bool logit_scale = false;  // the file can have a factor for the logits
  // The model with this many layers divides the attention scores by sqrt(n_embd / n_heads), not sqrt(head_dim).
  uint32_t n_layers_of_wide_scale = 0;
};

// Null if the architecture can not be run.
const Architecture* FindArchitecture(const std::string& name) noexcept;

}  // namespace litenpu::llm
