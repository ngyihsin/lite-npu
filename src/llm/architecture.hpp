#pragma once

#include <cstdint>
#include <string>

namespace litenpu::llm {

// What is special about a model architecture. Everything else is as in Llama. A file can change most of the numbers.
struct Architecture {
  const char* name = "";  // general.architecture
  bool encoder = false;   // each token sees the whole text; only for embeddings
  bool neox_rope = false;
  bool scaled_embeddings = false;  // by sqrt(n_embd)
  bool post_norms = false;         // also a norm after the attention and one after the FFN
  bool gelu = false;               // in the FFN, instead of SiLU

  // Sliding windows. Of each window_pattern layers, the last one sees everything; 0 = all layers have the window.
  bool has_window = false;       // false = ignore the window in the file
  uint32_t default_window = 0;   // 0 = none, unless the file has one
  uint32_t window_pattern = 0;
  float window_rope_base = 0.0f;  // the layers with a window have their own RoPE; 0 = the same as the others

  // cap * tanh(x / cap) for the attention scores and the logits; 0 = no cap.
  float attention_soft_cap = 0.0f;
  float logit_soft_cap = 0.0f;
  // The model with this many layers divides the attention scores by sqrt(n_embd / n_heads), not sqrt(head_dim).
  uint32_t n_layers_of_wide_scale = 0;
};

// Null if the architecture can not be run.
const Architecture* FindArchitecture(const std::string& name) noexcept;

}  // namespace litenpu::llm
