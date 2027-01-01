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
  a.experts = Architecture::Experts::Optional;  // Mixtral
  a.normalized_experts = true;
  return a;
}

// The configurations of Qwen models name a window size even though the window is switched off.
constexpr Architecture Qwen(const char* name) {
  Architecture a = Named(name);
  a.neox_rope = true;
  return a;
}

// Its matrices have the values -1, 0 and 1 times a factor, which is all in their data type.
constexpr Architecture BitNet() {
  Architecture a = Named("bitnet");
  a.neox_rope = true;
  a.sub_norms = true;
  a.activation_in_file = true;
  return a;
}

constexpr Architecture Qwen2Moe() {
  Architecture a = Qwen("qwen2moe");
  a.experts = Architecture::Experts::Required;
  a.shared_expert = Architecture::SharedExpert::Gated;
  return a;
}

constexpr Architecture Qwen3Moe() {
  Architecture a = Qwen("qwen3moe");
  a.experts = Architecture::Experts::Required;
  a.normalized_experts = true;
  return a;
}

constexpr Architecture Olmoe() {
  Architecture a = Named("olmoe");
  a.neox_rope = true;
  a.experts = Architecture::Experts::Required;
  a.whole_qk_norm = true;
  return a;
}

constexpr Architecture DeepSeek() {
  Architecture a = Named("deepseek");
  a.experts = Architecture::Experts::Required;
  a.shared_expert = Architecture::SharedExpert::Plain;
  a.scaled_experts = true;
  return a;
}

// Also DeepSeek-V2.5, V3 and R1.
constexpr Architecture DeepSeek2() {
  Architecture a = DeepSeek();
  a.name = "deepseek2";
  a.latent_attention = true;
  return a;
}

constexpr Architecture GptOss() {
  Architecture a = Named("gpt-oss");
  a.neox_rope = true;
  a.biases = true;
  a.experts = Architecture::Experts::Required;
  a.softmax_after_selection = true;
  a.clamped_glu = true;
  a.attention_sinks = true;
  a.ffn_norm = "post_attention_norm";
  a.has_window = true;
  a.window_pattern = 2;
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

constexpr Architecture JinaBert2() {
  Architecture a = Encoder("jina-bert-v2");
  a.max_alibi_bias = 8.0f;
  a.activation = Activation::Gelu;
  return a;
}

constexpr Architecture ModernBert() {
  Architecture a = Encoder("modern-bert");
  a.pre_norms = true;
  a.activation = Activation::GeluErf;
  a.activation_in_file = true;
  a.joint_gate = true;
  a.has_window = true;
  a.window_pattern = 3;
  a.window_after_full = true;
  a.window_rope_base = 10000.0f;
  return a;
}

constexpr Architecture Recurrent(const char* name, Recurrence kind) {
  Architecture a = Named(name);
  a.recurrence = kind;
  a.layer_norm = a.norm_biases = kind == Recurrence::Rwkv7;
  return a;
}

constexpr std::array kArchitectures = {
    Llama(),   Qwen("qwen2"), Qwen("qwen3"), Qwen2Moe(), Qwen3Moe(),      Olmoe(),  GptOss(),
    Gemma(),   Gemma2(),      Gemma3(),      Phi3(),     StarCoder2(),    GptNeoX(), Falcon(),
    BitNet(),  CommandR(), Cohere2(),    DeepSeek(),    DeepSeek2(), Encoder("bert"), Encoder("nomic-bert"), ModernBert(), JinaBert2(),
    Recurrent("mamba", Recurrence::Mamba), Recurrent("mamba2", Recurrence::Mamba2),
    Recurrent("rwkv7", Recurrence::Rwkv7),
};

}  // namespace

const Architecture* FindArchitecture(const std::string& name) noexcept {
  for (const Architecture& a : kArchitectures) {
    if (name == a.name) return &a;
  }
  return nullptr;
}

}  // namespace litenpu::llm
