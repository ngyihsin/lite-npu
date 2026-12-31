#include "llm/architecture.hpp"

#include <array>

namespace litenpu::llm {

namespace {

constexpr Architecture Named(const char* name) {
  Architecture a{};
  a.name = name;
  return a;
}

constexpr Architecture Llama() {
  Architecture a = Named("llama");
  a.has_window = true;  // Mistral
  return a;
}

// The configurations of Qwen models name a window size even though the window is switched off.
constexpr Architecture Qwen(const char* name) {
  Architecture a = Named(name);
  a.neox_rope = true;
  return a;
}

constexpr Architecture Encoder(const char* name) {
  Architecture a = Named(name);
  a.encoder = true;
  a.neox_rope = true;
  return a;
}

constexpr Architecture Gemma() {
  Architecture a = Named("gemma");
  a.neox_rope = true;
  a.scaled_embeddings = true;
  a.activation = Activation::Gelu;
  return a;
}

constexpr Architecture Gemma2() {
  Architecture a = Gemma();
  a.name = "gemma2";
  a.post_norms = true;
  a.has_window = true;
  a.default_window = 4096;
  a.window_pattern = 2;
  a.attention_soft_cap = 50.0f;
  a.logit_soft_cap = 30.0f;
  a.n_layers_of_wide_scale = 46;  // 27B
  return a;
}

constexpr Architecture Gemma3() {
  Architecture a = Gemma();
  a.name = "gemma3";
  a.post_norms = true;
  a.has_window = true;
  a.window_pattern = 6;
  a.window_rope_base = 10000.0f;
  a.n_layers_of_wide_scale = 62;  // 27B
  return a;
}

constexpr Architecture Phi3() {
  Architecture a = Named("phi3");
  a.neox_rope = true;
  a.joint_gate = true;
  return a;
}

// Those with LayerNorm and an FFN without a gate.
constexpr Architecture Plain(const char* name) {
  Architecture a = Named(name);
  a.neox_rope = true;
  a.layer_norm = true;
  a.norm_biases = true;
  a.gated_ffn = false;
  a.activation = Activation::Gelu;
  return a;
}

constexpr Architecture StarCoder2() {
  Architecture a = Plain("starcoder2");
  a.biases = true;
  return a;
}

constexpr Architecture GptNeoX() {
  Architecture a = Plain("gptneox");
  a.biases = true;
  a.activation = Activation::GeluErf;
  a.activation_in_file = true;
  a.n_layers_of_gelu = 44;  // 20B
  a.parallel = true;
  return a;
}

constexpr Architecture Falcon() {
  Architecture a = Plain("falcon");
  a.shared_norm = true;
  return a;
}

constexpr Architecture CommandR() {
  Architecture a = Named("command-r");
  a.layer_norm = true;
  a.shared_norm = true;
  a.logit_scale = true;
  return a;
}

constexpr Architecture Cohere2() {
  Architecture a = CommandR();
  a.name = "cohere2";
  a.has_window = true;
  a.window_pattern = 4;
  a.window_rope_in_file = false;
  a.rope_in_window_only = true;
  return a;
}

constexpr std::array kArchitectures = {
    Llama(), Qwen("qwen2"), Qwen("qwen3"), Gemma(), Gemma2(), Gemma3(), Phi3(), StarCoder2(), GptNeoX(), Falcon(), CommandR(), Cohere2(),
    Encoder("bert"), Encoder("nomic-bert"),
};

}  // namespace

const Architecture* FindArchitecture(const std::string& name) noexcept {
  for (const Architecture& a : kArchitectures) {
    if (name == a.name) return &a;
  }
  return nullptr;
}

}  // namespace litenpu::llm
