#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "litenpu/htp_protocol.h"
#include "xpcom/abi.hpp"
#include "xpcom/result.hpp"
#include "xpcom/slice.hpp"

// Shared library visibility for lite-npu public bootstrap symbols.
#if defined(LITENPU_SHARED_BUILD)
#if defined(LITENPU_BUILDING_LIB)
#define LITENPU_API XPCOM_SYMBOL_EXPORT
#else
#define LITENPU_API XPCOM_SYMBOL_IMPORT
#endif
#else
#define LITENPU_API
#endif

namespace litenpu {

struct ITensor;
struct ISampler;
struct IDrafter;

inline constexpr uint32_t kAbiVersion = 1u;

inline constexpr const char* kRuntimeContractId = "@litenpu/runtime;1";
inline constexpr const char* kHexagonBackendContractId = "@litenpu/backend/hexagon;1";
inline constexpr const char* kCpuBackendContractId = "@litenpu/backend/cpu;1";
inline constexpr const char* kModelLoaderContractId = "@litenpu/llm/model-loader;1";

// ---------------------------------------------------------------------------
// ABI-safe typed borrowed slices (no std::vector / std::span ABI dependency)
// ---------------------------------------------------------------------------

struct Int32Slice {
  const int32_t* data = nullptr;
  size_t length = 0;

  constexpr Int32Slice() noexcept = default;
  constexpr Int32Slice(const int32_t* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct MutableInt32Slice {
  int32_t* data = nullptr;
  size_t length = 0;

  constexpr MutableInt32Slice() noexcept = default;
  constexpr MutableInt32Slice(int32_t* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct FloatSlice {
  const float* data = nullptr;
  size_t length = 0;

  constexpr FloatSlice() noexcept = default;
  constexpr FloatSlice(const float* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct MutableFloatSlice {
  float* data = nullptr;
  size_t length = 0;

  constexpr MutableFloatSlice() noexcept = default;
  constexpr MutableFloatSlice(float* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

static_assert(std::is_standard_layout_v<Int32Slice>);
static_assert(std::is_trivially_copyable_v<Int32Slice>);
static_assert(std::is_standard_layout_v<MutableInt32Slice>);
static_assert(std::is_trivially_copyable_v<MutableInt32Slice>);
static_assert(std::is_standard_layout_v<FloatSlice>);
static_assert(std::is_trivially_copyable_v<FloatSlice>);
static_assert(std::is_standard_layout_v<MutableFloatSlice>);
static_assert(std::is_trivially_copyable_v<MutableFloatSlice>);

// ---------------------------------------------------------------------------
// Core ABI enums
// ---------------------------------------------------------------------------

enum class DataType : uint32_t {
  F32 = HTP_TYPE_F32,
  F16 = HTP_TYPE_F16,
  BF16 = HTP_TYPE_BF16,
  Q8_0 = HTP_TYPE_Q8_0,
  Q4_0 = HTP_TYPE_Q4_0,
  I32 = HTP_TYPE_I32,
  Q4_K = HTP_TYPE_Q4_K,
  Q5_K = HTP_TYPE_Q5_K,
  Q6_K = HTP_TYPE_Q6_K,
  Q4_1 = HTP_TYPE_Q4_1,
  Q5_0 = HTP_TYPE_Q5_0,
  Q5_1 = HTP_TYPE_Q5_1,
  Q2_K = HTP_TYPE_Q2_K,
  Q3_K = HTP_TYPE_Q3_K,
  IQ4_NL = HTP_TYPE_IQ4_NL,
  IQ4_XS = HTP_TYPE_IQ4_XS,
  IQ1_S = HTP_TYPE_IQ1_S,
  IQ1_M = HTP_TYPE_IQ1_M,
  IQ2_XXS = HTP_TYPE_IQ2_XXS,
  IQ2_XS = HTP_TYPE_IQ2_XS,
  IQ2_S = HTP_TYPE_IQ2_S,
  IQ3_XXS = HTP_TYPE_IQ3_XXS,
  IQ3_S = HTP_TYPE_IQ3_S,
  TQ1_0 = HTP_TYPE_TQ1_0,
  TQ2_0 = HTP_TYPE_TQ2_0,
  MXFP4 = HTP_TYPE_MXFP4,
};

constexpr size_t DataTypeBlockSize(DataType dt) noexcept {
  switch (dt) {
    case DataType::Q8_0:
    case DataType::Q4_0:
    case DataType::Q4_1:
    case DataType::Q5_0:
    case DataType::Q5_1:
    case DataType::IQ4_NL:
    case DataType::MXFP4:
      return 32u;
    case DataType::Q4_K:
    case DataType::Q5_K:
    case DataType::Q6_K:
    case DataType::Q2_K:
    case DataType::Q3_K:
    case DataType::IQ4_XS:
    case DataType::IQ1_S:
    case DataType::IQ1_M:
    case DataType::IQ2_XXS:
    case DataType::IQ2_XS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ3_S:
    case DataType::TQ1_0:
    case DataType::TQ2_0:
      return 256u;
    default:
      return 1u;
  }
}

constexpr size_t DataTypeBlockBytes(DataType dt) noexcept {
  switch (dt) {
    case DataType::F32:
    case DataType::I32:
      return 4u;
    case DataType::F16:
    case DataType::BF16:
      return 2u;
    case DataType::Q8_0:
      return 34u;
    case DataType::Q4_0:
      return 18u;
    case DataType::Q4_1:
      return 20u;
    case DataType::Q5_0:
      return 22u;
    case DataType::Q5_1:
      return 24u;
    case DataType::Q4_K:
      return 144u;
    case DataType::Q5_K:
      return 176u;
    case DataType::Q6_K:
      return 210u;
    case DataType::Q2_K:
      return 84u;
    case DataType::Q3_K:
      return 110u;
    case DataType::IQ4_NL:
      return 18u;
    case DataType::IQ4_XS:
      return 136u;
    case DataType::IQ1_S:
      return 50u;
    case DataType::IQ1_M:
      return 56u;
    case DataType::IQ2_XXS:
      return 66u;
    case DataType::IQ2_XS:
      return 74u;
    case DataType::IQ2_S:
      return 82u;
    case DataType::IQ3_XXS:
      return 98u;
    case DataType::IQ3_S:
      return 110u;
    case DataType::TQ1_0:
      return 54u;
    case DataType::TQ2_0:
      return 66u;
    case DataType::MXFP4:
      return 17u;
  }
  return 0u;
}

constexpr const char* DataTypeName(DataType dt) noexcept {
  switch (dt) {
    case DataType::F32:
      return "F32";
    case DataType::F16:
      return "F16";
    case DataType::BF16:
      return "BF16";
    case DataType::Q8_0:
      return "Q8_0";
    case DataType::Q4_0:
      return "Q4_0";
    case DataType::Q4_1:
      return "Q4_1";
    case DataType::Q5_0:
      return "Q5_0";
    case DataType::Q5_1:
      return "Q5_1";
    case DataType::I32:
      return "I32";
    case DataType::Q4_K:
      return "Q4_K";
    case DataType::Q5_K:
      return "Q5_K";
    case DataType::Q6_K:
      return "Q6_K";
    case DataType::Q2_K:
      return "Q2_K";
    case DataType::Q3_K:
      return "Q3_K";
    case DataType::IQ4_NL:
      return "IQ4_NL";
    case DataType::IQ4_XS:
      return "IQ4_XS";
    case DataType::IQ1_S:
      return "IQ1_S";
    case DataType::IQ1_M:
      return "IQ1_M";
    case DataType::IQ2_XXS:
      return "IQ2_XXS";
    case DataType::IQ2_XS:
      return "IQ2_XS";
    case DataType::IQ2_S:
      return "IQ2_S";
    case DataType::IQ3_XXS:
      return "IQ3_XXS";
    case DataType::IQ3_S:
      return "IQ3_S";
    case DataType::TQ1_0:
      return "TQ1_0";
    case DataType::TQ2_0:
      return "TQ2_0";
    case DataType::MXFP4:
      return "MXFP4";
  }
  return "UNKNOWN";
}

constexpr uint64_t ComputeRowBytes(DataType dt, uint64_t n_cols) noexcept {
  const uint64_t blk = DataTypeBlockSize(dt);
  const uint64_t blk_bytes = DataTypeBlockBytes(dt);
  if (blk == 0 || blk_bytes == 0) {
    return 0;
  }
  return ((n_cols + blk - 1u) / blk) * blk_bytes;
}

constexpr uint64_t ComputeTensorBytes(DataType dt, const uint64_t ne[4]) noexcept {
  const uint64_t row_bytes = ComputeRowBytes(dt, ne[0]);
  return row_bytes * ne[1] * ne[2] * ne[3];
}

enum class BackendKind : int32_t {
  Cpu = 0,
  HexagonHtp = 1,
};

enum class HexagonTransportMode : int32_t {
  Auto = 0,
  HardwareFastRpc = 1,
  Simulator = 2,
};

enum class HexagonPowerMode : int32_t {
  LowPowerSaver = HTP_POWER_LOW_POWER_SAVER,
  PowerSaver = HTP_POWER_POWER_SAVER,
  HighPowerSaver = HTP_POWER_HIGH_POWER_SAVER,
  LowBalanced = HTP_POWER_LOW_BALANCED,
  Balanced = HTP_POWER_BALANCED,
  HighPerformance = HTP_POWER_HIGH_PERFORMANCE,
  SustainedHighPerformance = HTP_POWER_SUSTAINED_HIGH_PERFORMANCE,
  Burst = HTP_POWER_BURST,
};

enum BufferFlags : uint32_t {
  kBufferNone = 0u,
  kBufferZeroCopyRpcMem = (1u << 0),
  kBufferWeights = (1u << 1),
  kBufferHostVisible = (1u << 2),
};

// ---------------------------------------------------------------------------
// Versioned standard-layout ABI structs (each starts with struct_size)
// ---------------------------------------------------------------------------

struct BackendInfo {
  uint32_t struct_size = sizeof(BackendInfo);
  BackendKind kind = BackendKind::Cpu;
  uint32_t abi_version = kAbiVersion;
  bool hardware_available = false;
  bool simulator_available = false;
  char name[64] = {};
};

struct DeviceConfig {
  uint32_t struct_size = sizeof(DeviceConfig);
  uint32_t device_index = 0;
  HexagonTransportMode transport = HexagonTransportMode::Auto;
  HexagonPowerMode power_mode = HexagonPowerMode::Burst;
  uint32_t hvx_threads = 0;  // 0 = auto
  uint64_t vtcm_size_bytes = 0;  // 0 = auto (8 MB default on v79 simulator)
  bool enable_hmx = true;
  bool enable_fusion = true;
  bool enable_weight_tiling = true;
};

struct DeviceInfo {
  uint32_t struct_size = sizeof(DeviceInfo);
  BackendKind kind = BackendKind::Cpu;
  uint32_t arch_version = 0;
  uint32_t hvx_count = 0;
  uint32_t hmx_count = 0;
  uint64_t vtcm_size_bytes = 0;
  bool using_hardware_fastrpc = false;
  bool zero_copy_rpcmem = false;
  char name[64] = {};
  char dsp_domain[32] = {};
};

struct HexagonTelemetry {
  uint32_t struct_size = sizeof(HexagonTelemetry);
  uint32_t arch_version = 0;
  HexagonTransportMode active_transport = HexagonTransportMode::Simulator;
  HexagonPowerMode power_mode = HexagonPowerMode::Burst;
  uint64_t rpcmem_allocated_bytes = 0;
  uint64_t rpcmem_pinned_buffers = 0;
  uint64_t total_opbatches = 0;
  uint64_t total_ops_executed = 0;
  uint64_t total_ops_fused = 0;
  uint64_t total_hmx_ops = 0;
  uint64_t total_hvx_ops = 0;
  uint64_t total_dsp_cycles = 0;
};

struct TensorDesc {
  uint32_t struct_size = sizeof(TensorDesc);
  DataType dtype = DataType::F32;
  uint32_t rank = 1;
  uint64_t ne[4] = {1, 1, 1, 1};
  uint64_t nb[4] = {0, 0, 0, 0};
  uint64_t byte_offset = 0;
  uint32_t flags = HTP_TENSOR_NONE;

  constexpr uint64_t ElementCount() const noexcept {
    return ne[0] * ne[1] * ne[2] * ne[3];
  }

  constexpr uint64_t ByteSize() const noexcept {
    return ComputeTensorBytes(dtype, ne);
  }

  static constexpr TensorDesc Make(DataType dt,
                                   uint32_t r,
                                   uint64_t n0,
                                   uint64_t n1 = 1,
                                   uint64_t n2 = 1,
                                   uint64_t n3 = 1,
                                   uint32_t f = HTP_TENSOR_NONE) noexcept {
    TensorDesc d{};
    d.struct_size = sizeof(TensorDesc);
    d.dtype = dt;
    d.rank = r;
    d.ne[0] = n0;
    d.ne[1] = n1;
    d.ne[2] = n2;
    d.ne[3] = n3;
    const uint64_t blk = DataTypeBlockSize(dt);
    const uint64_t blk_bytes = DataTypeBlockBytes(dt);
    d.nb[0] = (blk == 1u) ? blk_bytes : blk_bytes;
    d.nb[1] = ComputeRowBytes(dt, n0);
    d.nb[2] = d.nb[1] * n1;
    d.nb[3] = d.nb[2] * n2;
    d.byte_offset = 0;
    d.flags = f;
    return d;
  }

  static constexpr TensorDesc Make1D(DataType dt, uint64_t n0, uint32_t f = 0) noexcept {
    return Make(dt, 1, n0, 1, 1, 1, f);
  }

  static constexpr TensorDesc Make2D(DataType dt, uint64_t n0, uint64_t n1, uint32_t f = 0) noexcept {
    return Make(dt, 2, n0, n1, 1, 1, f);
  }

  static constexpr TensorDesc Make3D(DataType dt, uint64_t n0, uint64_t n1, uint64_t n2, uint32_t f = 0) noexcept {
    return Make(dt, 3, n0, n1, n2, 1, f);
  }

  static constexpr TensorDesc Make4D(DataType dt, uint64_t n0, uint64_t n1, uint64_t n2, uint64_t n3, uint32_t f = 0) noexcept {
    return Make(dt, 4, n0, n1, n2, n3, f);
  }
};

inline constexpr uint32_t kRopeFlagNeox = 0x80000000u;

struct RoPEParams {
  int32_t start_pos = 0;
  float freq_base = 10000.0f;
  float freq_scale = 1.0f;
  uint32_t n_dims = 0;  // Lower 31 bits = dims (0 = full head_dim); bit 31 = kRopeFlagNeox.

  constexpr uint32_t Dims() const noexcept { return n_dims & ~kRopeFlagNeox; }
  constexpr bool IsNeox() const noexcept { return (n_dims & kRopeFlagNeox) != 0u; }
  constexpr void SetNeox(bool neox) noexcept {
    n_dims = neox ? (n_dims | kRopeFlagNeox) : (n_dims & ~kRopeFlagNeox);
  }
};
static_assert(sizeof(RoPEParams) == 16, "RoPEParams ABI size must remain 16 bytes");

struct FlashAttnParams {
  int32_t start_pos = 0;
  int32_t kv_len = 0;
  float scale = 0.0f;  // 0 = 1/sqrt(head_dim)
  uint32_t causal = 1;
};

// For IAttentionExt::FlashAttentionEx. Passed by pointer; the caller sets struct_size, so fields can be added at
// the end later.
struct FlashAttnExParams {
  uint32_t struct_size = sizeof(FlashAttnExParams);
  int32_t start_pos = 0;
  int32_t kv_len = 0;
  float scale = 0.0f;  // 0 = 1/sqrt(head_dim)
  uint32_t causal = 1;
  uint32_t window = 0;  // each token sees only the last window positions, counting its own; 0 = no limit
  // Scores become soft_cap * tanh(score / soft_cap); 0 = no cap. Only for graphs that have IDecoderGraphExt, since
  // others ignore this field.
  float soft_cap = 0.0f;
  uint32_t reserved = 0;
  // One F32 score for each head, or null. It takes part in the softmax as if the token saw one more row, whose value is
  // zero. Only for graphs that have IExpertGraphExt, since others ignore this field.
  ITensor* sinks = nullptr;
};

// For IDecoderGraphExt::FlashAttentionRunsEx, in the same way.
struct FlashAttnRunsParams {
  uint32_t struct_size = sizeof(FlashAttnRunsParams);
  float scale = 0.0f;     // 0 = 1/sqrt(head_dim)
  float soft_cap = 0.0f;  // 0 = no cap
  uint32_t reserved = 0;
  ITensor* sinks = nullptr;  // as in FlashAttnExParams
};

// For IBiasedAttentionExt::FlashAttentionAlibi.
struct AlibiParams {
  uint32_t struct_size = sizeof(AlibiParams);
  float scale = 0.0f;     // not negative; 0 = 1/sqrt(head_dim)
  float max_bias = 8.0f;  // sets the slopes; not negative, and 0 = the distance does not matter
  uint32_t reserved = 0;
};
static_assert(std::is_standard_layout_v<AlibiParams> && std::is_trivially_copyable_v<AlibiParams>);

struct GraphProfileStats {
  uint32_t struct_size = sizeof(GraphProfileStats);
  uint32_t raw_node_count = 0;
  uint32_t compiled_op_count = 0;
  uint32_t fused_node_count = 0;
  uint64_t last_exec_usec = 0;
  uint64_t last_dsp_cycles = 0;
};

struct ModelLoadParams {
  uint32_t struct_size = sizeof(ModelLoadParams);
  bool prefer_zero_copy_weights = true;
  bool enable_weight_tiling = true;
};

// For IModelLoaderExt::LoadFromFileEx. ModelLoadParams is passed by value, so it cannot grow.
struct ModelLoadExParams {
  uint32_t struct_size = sizeof(ModelLoadExParams);
  uint32_t prefer_zero_copy_weights = 1;  // 1 = use the weights in the mapped file where the device can
  uint32_t enable_weight_tiling = 1;
  uint32_t lock_memory = 0;  // 1 = keep the mapped weights in RAM; needs prefer_zero_copy_weights
};

// For IChatTemplateExExt::FormatChatEx. The JSON has the form of OpenAI's chat API.
struct ChatFormatParams {
  uint32_t struct_size = sizeof(ChatFormatParams);
  uint32_t add_generation_prompt = 1;  // 1 = end with the start of the model's reply
  uint32_t enable_thinking = 1;        // 0 = ask a model that can reason not to; not all templates support it
  uint32_t reserved = 0;
  int64_t local_time = 0;              // for templates that show the date: seconds since 1970; 0 = now
  xpcom::StringView messages_json{};   // [{"role": "user", "content": "Hi"}, ...]
  xpcom::StringView tools_json{};      // [{"type": "function", "function": {...}}, ...]; empty = none
  xpcom::StringView variables_json{};  // an object with more variables for the template; empty = none
  xpcom::StringView template_source{}; // a Jinja template to use instead of the model's own
};

// How a model writes tool calls.
enum class ChatReplyFormat : uint32_t {
  Auto = 0,      // found out from the chat template; None if the request has no tools
  None = 1,      // tool calls stay in the content
  Hermes = 2,    // <tool_call>{"name": "f", "arguments": {...}}</tool_call>
  Llama = 3,     // {"name": "f", "parameters": {...}} or [f(x=1), g()]
  Mistral = 4,   // [TOOL_CALLS][{"name": "f", "arguments": {...}}] or [TOOL_CALLS]f[ARGS]{...}
  Gemma4 = 5,    // <|tool_call>call:f{x:1}<tool_call|>
  DeepSeek = 6,  // R1, V3 and V3.1
  QwenXml = 7,   // <tool_call><function=f><parameter=x>1</parameter></function></tool_call>, as Qwen3-Coder and Qwen3.5
  Harmony = 8,   // gpt-oss: <|channel|>commentary to=functions.f<|message|>{...}<|call|>
};

// How a model marks its reasoning.
enum class ChatReasoningFormat : uint32_t {
  Auto = 0,     // found out from the chat template
  None = 1,     // reasoning stays in the content
  Think = 2,    // <think>...</think>
  Mistral = 3,  // [THINK]...[/THINK]
  Gemma4 = 4,   // <|channel>thought\n...<channel|>
  Harmony = 5,  // gpt-oss: <|channel|>analysis<|message|>...<|end|>
};

// For IChatReplyExt::CreateReplyParser. All of it is read during the call and not kept.
struct ChatReplyParams {
  uint32_t struct_size = sizeof(ChatReplyParams);
  ChatReplyFormat tool_format = ChatReplyFormat::Auto;
  ChatReasoningFormat reasoning_format = ChatReasoningFormat::Auto;
  uint32_t reserved = 0;                // keeps the next member at a multiple of 8
  xpcom::StringView tools_json{};       // the same as in ChatFormatParams
  xpcom::StringView template_source{};  // the same as in ChatFormatParams; empty = the model's own
  Int32Slice prompt_tokens{};           // the prompt, or its end: it may already start the reasoning
};
static_assert(std::is_standard_layout_v<ChatReplyParams> && std::is_trivially_copyable_v<ChatReplyParams>);
static_assert(offsetof(ChatReplyParams, tools_json) == 16);

// For IHostMemoryExt::WrapMemory.
struct WrapMemoryParams {
  uint32_t struct_size = sizeof(WrapMemoryParams);
  uint32_t flags = kBufferWeights;
  uint64_t byte_offset = 0;
  uint64_t byte_size = 0;
};

struct ModelInfo {
  uint32_t struct_size = sizeof(ModelInfo);
  uint32_t vocab_size = 0;
  uint32_t n_layers = 0;
  uint32_t n_embd = 0;
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t n_ff = 0;
  float rms_norm_eps = 1e-5f;
  float rope_freq_base = 10000.0f;
  DataType dominant_weight_type = DataType::F32;
  int32_t bos_token_id = 1;
  int32_t eos_token_id = 2;
  char architecture[32] = {};
  char model_name[64] = {};
  bool add_bos_token = true;
  bool add_eos_token = false;  // the model expects its end token after text, as many embedding models do
};

struct ContextParams {
  uint32_t struct_size = sizeof(ContextParams);
  uint32_t max_seq_len = 256;
  uint32_t max_batch_tokens = 32;
  bool enable_profiling = true;
};

struct SamplingParams {
  uint32_t struct_size = sizeof(SamplingParams);
  float temperature = 0.0f;  // <= 0 = greedy argmax
  uint32_t top_k = 40;
  float top_p = 0.95f;
  uint64_t seed = 42;
};

struct GenerationParams {
  uint32_t struct_size = sizeof(GenerationParams);
  uint32_t max_new_tokens = 32;
  int32_t stop_token_id = -1;  // < 0 = use model eos_token_id
  SamplingParams sampling{};
};

// Parameters of IModelContextExt::CreateContextEx. Passed by pointer like GenerationExParams, so fields can be
// added at the end.
struct ContextExParams {
  uint32_t struct_size = sizeof(ContextExParams);
  uint32_t max_seq_len = 256;
  uint32_t max_batch_tokens = 32;
  uint32_t enable_profiling = 1;
  // Types of the cached keys and values: F32, F16, Q8_0 or Q4_0. The quantized types need a head size that is
  // a multiple of 32.
  DataType k_cache_type = DataType::F32;
  DataType v_cache_type = DataType::F32;
  uint32_t max_sequences = 1;        // for IBatchEvalExt, up to 1024; they share the max_seq_len cells
  uint32_t max_ubatch_tokens = 512;  // longer inputs are evaluated in chunks, to need less memory; 0 = no limit
  // 1 = layers with a sliding window only cache as many tokens as they need: 2 windows for each sequence, and
  // max_ubatch_tokens for all. Then a sequence can not always go back; see IBatchEvalExt. No effect if that is not
  // smaller than max_seq_len, or without a limit for the chunks.
  uint32_t small_window_cache = 0;
  uint32_t reserved = 0;
  // How long each sequence can get, at most max_seq_len; more is ErrOutOfRange. 0 = only the cells limit it. Set this if
  // several texts share a context: some models use other RoPE factors for long texts, and go by this length.
  uint32_t max_sequence_tokens = 0;
};
static_assert(std::is_standard_layout_v<ContextExParams> && std::is_trivially_copyable_v<ContextExParams>);
static_assert(offsetof(ContextExParams, max_sequences) == 24 && offsetof(ContextExParams, max_sequence_tokens) == 40 &&
              sizeof(ContextExParams) == 44);

// Tokens for IBatchEvalExt::EvalBatch. Each pointer is to n_tokens values, or null.
struct BatchDesc {
  uint32_t struct_size = sizeof(BatchDesc);
  uint32_t n_tokens = 0;
  const int32_t* token_ids = nullptr;
  // A token has to follow the last one of its sequence, or can be anywhere if that is empty. null = as it has to be,
  // from 0 on.
  const int32_t* positions = nullptr;
  const int32_t* seq_ids = nullptr;     // null = all in sequence 0
  const uint8_t* logit_mask = nullptr;  // not 0 = compute the logits; null = for the last token of each sequence
};
static_assert(std::is_standard_layout_v<BatchDesc> && std::is_trivially_copyable_v<BatchDesc>);
static_assert(offsetof(BatchDesc, token_ids) == 8);

// For IUnaryGraphExt::Unary.
enum class UnaryOp : uint32_t {
  SiLU = 0,
  Gelu = 1,     // approximated with tanh, as IEncoderGraphExt::GELU
  GeluErf = 2,  // the exact one, x * (1 + erf(x / sqrt(2))) / 2
  Tanh = 3,
  Sigmoid = 4,
  QuickGelu = 5,  // x * sigmoid(1.702 * x)
  // These two are only for graphs that have IRecurrentGraphExt.
  Relu = 6,
  Exp = 7,
};

// Which sequences the tokens of a batch belong to, and where the states of these sequences are. For IRecurrentGraphExt.
// Later versions may add fields at the end.
struct SequenceStateParams {
  uint32_t struct_size = sizeof(SequenceStateParams);
  uint32_t reserved = 0;
  // F32, one state in each row. How long the rows are depends on the method.
  ITensor* states = nullptr;
  // I32 [3, n_runs], for pieces of the batch that follow each other and together are all of its tokens. For each one: how
  // many tokens it has, the row with the state before them (-1 = all zeros), and the row for the state after them. Both
  // rows can be the same. No other run may read or write a row that a run writes. Execute checks this before it
  // changes a state.
  ITensor* runs = nullptr;
};

// How a router's scores for the experts become weights. For IExpertGraphExt::SelectExperts.
enum class ExpertGating : uint32_t {
  Softmax = 0,          // over all experts
  Sigmoid = 1,          // for each expert by itself
  SelectedSoftmax = 2,  // over the selected experts
};

// For IExpertGraphExt::SelectExperts. Later versions may add fields at the end.
struct SelectExpertsParams {
  uint32_t struct_size = sizeof(SelectExpertsParams);
  uint32_t n_selected = 0;  // for each token
  ExpertGating gating = ExpertGating::Softmax;
  uint32_t normalize = 0;  // 1 = divide the weights of each token by their sum
  float scale = 1.0f;      // factor for the weights, after that
  // The rest is only for graphs that have IRowGraphExt, since others ignore it.
  // The experts are in n_groups groups of the same size, and only those in the n_groups_used best groups can be selected.
  // The two best experts of a group count. 0 or 1 = no groups.
  uint32_t n_groups = 0;
  uint32_t n_groups_used = 0;
  uint32_t reserved = 0;
  ITensor* bias = nullptr;  // F32 [n_experts], or null; added for the selection, but not for the weights
};

// How the vectors of a text's tokens become one vector for the text.
enum class PoolingType : uint32_t {
  Default = 0,  // what the model file says, or else Rank if it has a classification head, or else None
  None = 1,     // one vector for each token
  Mean = 2,
  Cls = 3,      // the first token
  Last = 4,
  Rank = 5,     // scores from the classification head of a reranker, instead of a vector
};

struct EmbeddingParams {
  uint32_t struct_size = sizeof(EmbeddingParams);
  PoolingType pooling = PoolingType::Default;
  uint32_t normalize = 1;  // scale each vector to length 1; not used for Rank
};
static_assert(std::is_standard_layout_v<EmbeddingParams> && std::is_trivially_copyable_v<EmbeddingParams>);
static_assert(offsetof(EmbeddingParams, normalize) == 8 && sizeof(EmbeddingParams) == 12);

enum class ChatRole : int32_t {
  System = 0,
  User = 1,
  Assistant = 2,
};

struct ChatMessage {
  ChatRole role = ChatRole::User;
  xpcom::StringView content{};
};

struct ChatMessageSlice {
  const ChatMessage* data = nullptr;
  size_t length = 0;

  constexpr ChatMessageSlice() noexcept = default;
  constexpr ChatMessageSlice(const ChatMessage* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct StringViewSlice {
  const xpcom::StringView* data = nullptr;
  size_t length = 0;

  constexpr StringViewSlice() noexcept = default;
  constexpr StringViewSlice(const xpcom::StringView* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct TokenCandidate {
  int32_t id = 0;
  float logit = 0.0f;
  float p = 0.0f;  // only some samplers fill it in, and later ones do not keep it up to date
};

// The tokens that may come next, for ISampler::Apply. The caller owns the array.
struct TokenCandidates {
  uint32_t struct_size = sizeof(TokenCandidates);
  uint32_t sorted = 0;           // 1 = data is in descending order of logit
  TokenCandidate* data = nullptr;
  size_t size = 0;               // samplers that drop candidates make it smaller
  int32_t selected = -1;         // index in data of the token to use; -1 = none selected yet
  uint32_t reserved = 0;
};

struct TokenBias {
  int32_t token_id = 0;
  float bias = 0.0f;  // added to the logit; minus infinity = never use the token
};

struct TokenBiasSlice {
  const TokenBias* data = nullptr;
  size_t length = 0;

  constexpr TokenBiasSlice() noexcept = default;
  constexpr TokenBiasSlice(const TokenBias* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

// The samplers of ISamplerFactoryExt::CreateSampler, with the SamplerParams fields that each uses. They work like
// those of llama.cpp. Only the last four select a token.
enum class SamplerKind : uint32_t {
  None = 0,           // not valid
  Penalties = 1,      // repeat_penalty, frequency_penalty, presence_penalty, repeat_last_n
  Dry = 2,            // dry_*: lowers tokens that would continue a repeated sequence
  TopNSigma = 3,      // top_n_sigma
  TopK = 4,           // top_k
  TypicalP = 5,       // typical_p, min_keep
  TopP = 6,           // top_p, min_keep
  MinP = 7,           // min_p, min_keep
  Xtc = 8,            // xtc_*, min_keep, seed: sometimes drops all likely tokens but the least likely of them
  Temperature = 9,    // temperature, dynatemp_*
  LogitBias = 10,     // logit_bias
  Greedy = 11,        // the most likely token
  Distribution = 12,  // seed: a random token, according to the probabilities
  Mirostat = 13,      // mirostat_*, seed: a random token, with a constant surprise on average
  MirostatV2 = 14,    // the same, version 2
  Grammar = 15,       // grammar*: only leaves tokens that fit a grammar
};

// For ISamplerFactoryExt::CreateSampler. All of it is read during the call and not kept.
enum class ToolChoice : uint32_t {
  Auto = 0,      // the model may answer or call tools
  Required = 1,  // it has to call a tool; only reasoning may come before that
};

struct SamplerParams {
  uint32_t struct_size = sizeof(SamplerParams);
  SamplerKind kind = SamplerKind::None;
  uint32_t min_keep = 0;           // never leave fewer candidates than this
  uint32_t top_k = 40;             // 0 = off
  float top_p = 0.95f;             // <= 0 or >= 1 = off
  float min_p = 0.05f;             // <= 0 = off
  float temperature = 0.8f;        // <= 0 = only the most likely token is left
  float dynatemp_range = 0.0f;     // the temperature varies by this much either way, with the entropy; <= 0 = off
  float dynatemp_exponent = 1.0f;
  float repeat_penalty = 1.0f;     // > 0; 1 = off
  float frequency_penalty = 0.0f;  // subtracted once per earlier occurrence
  float presence_penalty = 0.0f;   // subtracted once if the token occurred at all
  uint32_t repeat_last_n = 64;     // how many accepted tokens the three penalties look back
  float typical_p = 1.0f;          // <= 0 or >= 1 = off
  float xtc_probability = 0.0f;    // how often it acts; <= 0 = off
  float xtc_threshold = 0.1f;      // which tokens are likely; > 0.5 = off
  float top_n_sigma = 0.0f;        // drop logits this many standard deviations below the highest; <= 0 = off
  float dry_multiplier = 0.0f;     // 0 = off
  float dry_base = 1.75f;          // >= 1
  uint32_t dry_allowed_length = 2;
  uint32_t dry_last_n = 64;        // how many accepted tokens to search for repeated sequences
  float mirostat_tau = 5.0f;       // the surprise to aim at, in bits
  float mirostat_eta = 0.1f;       // how fast it adapts
  uint32_t seed = 42;
  StringViewSlice dry_breakers{};  // texts that no repeated sequence crosses
  TokenBiasSlice logit_bias{};
  xpcom::StringView grammar{};             // in GBNF, the notation of llama.cpp; the text has to fit the rule "root"
  // If there are any of these, everything is allowed up to the first one. The grammar starts with it, not after it.
  StringViewSlice grammar_trigger_words{};  // texts; also names of control tokens
  Int32Slice grammar_trigger_tokens{};
  // Instead of grammar: a JSON Schema that the text has to be valid for. Keywords that cannot be enforced are an error.
  xpcom::StringView json_schema{};
  uint32_t ignore_unsupported_schema_keywords = 0;  // 1 = no error; the text may then break those keywords
  // Instead of the two: a whole reply of the model in its own format, with tool calls. Each names one of the tools, and
  // its arguments are valid for the schema of the tool, for which the line above counts too. This has to be the same as
  // for IChatReplyExt::CreateReplyParser, which then finds these calls. Cannot be combined with triggers.
  const ChatReplyParams* tool_calls = nullptr;
  ToolChoice tool_choice = ToolChoice::Auto;
  uint32_t single_tool_call = 0;  // 1 = never more than one call in a reply
};

// Parameters of IGenerationExt::GenerateEx. Always passed by pointer, so fields can be added at the end:
// the callee reads struct_size bytes and uses the defaults below for the rest.
struct GenerationExParams {
  uint32_t struct_size = sizeof(GenerationExParams);
  uint32_t max_new_tokens = 32;
  int32_t stop_token_id = -1;       // < 0 = the model's own end-of-text and end-of-turn tokens
  float temperature = 0.0f;         // <= 0 = always pick the most likely token
  uint32_t top_k = 40;              // 0 = off
  float top_p = 0.95f;              // <= 0 or >= 1 = off
  float min_p = 0.0f;               // drop tokens less likely than min_p times the most likely; <= 0 = off
  float repeat_penalty = 1.0f;      // > 0; 1 = off
  float frequency_penalty = 0.0f;   // subtracted once per earlier occurrence
  float presence_penalty = 0.0f;    // subtracted once if the token occurred at all
  uint32_t repeat_last_n = 64;      // how many tokens the three penalties look back, prompt included
  uint32_t reuse_kv_prefix = 1;     // 0 = evaluate the whole prompt again, for example after a context shift
  uint64_t seed = 42;
  StringViewSlice stop_strings{};   // generation ends before the first of these; none may be empty
  uint32_t context_shift = 0;       // 1 = when the context is full, drop older tokens and go on
  uint32_t context_keep = 0;        // how many tokens at the start are never dropped by that
  // Picks the tokens instead of the fields from temperature to repeat_last_n and seed, which are then not used. Only
  // borrowed for the call. GenerateEx first resets it and lets it accept the whole prompt, then each token it picked.
  ISampler* sampler = nullptr;
  // Limits what the model may write, usually a sampler of the kind Grammar. Borrowed too. GenerateEx resets it and lets
  // it accept only the new tokens, not the prompt. It is separate from the sampler because it is slow for a whole
  // vocabulary: it first only checks the token that was picked, and if that is not allowed, one is picked again.
  // The text then also ends at the model's own end tokens if stop_token_id is another one.
  ISampler* grammar = nullptr;
};

// ---------------------------------------------------------------------------
// Speculative decoding. All of these structs may get more fields at the end.
// ---------------------------------------------------------------------------

// For IDrafter::Draft.
struct DraftRequest {
  uint32_t struct_size = sizeof(DraftRequest);
  int32_t seq_id = 0;              // which text this is; the same number usually means the same text, continued
  Int32Slice tokens{};             // the whole text, with the last token that was picked
  MutableInt32Slice out_tokens{};  // its length is the most that can be used
};

// For IDrafterFactoryExt::CreateModelDrafter.
struct ModelDrafterParams {
  uint32_t struct_size = sizeof(ModelDrafterParams);
  float p_min = 0.0f;  // stops at a token that is less likely than this; from 0 to 1
};

// For IDrafterFactoryExt::CreateLookupDrafter.
struct LookupDrafterParams {
  uint32_t struct_size = sizeof(LookupDrafterParams);
  uint32_t ngram_min = 2;  // how many tokens have to match; not 0
  uint32_t ngram_max = 4;  // the longest match is taken, up to this; at least ngram_min
};

// For ISpeculativeExt::GenerateSpeculative.
struct SpeculativeParams {
  uint32_t struct_size = sizeof(SpeculativeParams);
  uint32_t draft_max = 5;  // not 0
  uint32_t draft_min = 0;  // GenerateSpeculative drops shorter drafts; at most draft_max
  uint32_t adaptive = 1;   // changes the length of the drafts, up to draft_max, by how many were accepted
  IDrafter* drafter = nullptr;
};

struct SpeculativeStats {
  uint32_t struct_size = sizeof(SpeculativeStats);
  uint32_t drafts = 0;          // that were not empty
  uint32_t drafted_tokens = 0;  // that were evaluated
  uint32_t accepted_tokens = 0;
  uint32_t evaluations = 0;     // of the target, after the prompt
  uint32_t reserved = 0;
};

static_assert(std::is_standard_layout_v<DraftRequest> && std::is_trivially_copyable_v<DraftRequest>);
static_assert(std::is_standard_layout_v<ModelDrafterParams> && std::is_trivially_copyable_v<ModelDrafterParams>);
static_assert(std::is_standard_layout_v<LookupDrafterParams> && std::is_trivially_copyable_v<LookupDrafterParams>);
static_assert(std::is_standard_layout_v<SpeculativeParams> && std::is_trivially_copyable_v<SpeculativeParams>);
static_assert(std::is_standard_layout_v<SpeculativeStats> && std::is_trivially_copyable_v<SpeculativeStats>);

// ---------------------------------------------------------------------------
// Vocabulary, for IVocabularyExt.
// ---------------------------------------------------------------------------

// What GetTokenFlags says about a token. Ignore bits that you do not know: later versions can have more.
inline constexpr uint32_t kTokenEndsReply = 1u << 0;  // the model ends its text or its turn with it
inline constexpr uint32_t kTokenHidden = 1u << 1;     // GenerateEx does not write it into the text

enum class SpecialTokenKind : uint32_t {
  Bos = 0,        // this and the next one are those of ModelInfo
  Eos = 1,
  EndOfTurn = 2,  // can be the same as Eos
  Separator = 3,  // between two texts; can be the same as Eos
  Padding = 4,
  // To fill in the middle of a text, usually code.
  InfillPrefix = 5,
  InfillSuffix = 6,
  InfillMiddle = 7,
  InfillRepository = 8,  // before the name of a repository
  InfillFile = 9,        // before the name of a file
};

// Flags of TokenizeParams.
inline constexpr uint32_t kTokenizeAddStart = 1u << 0;       // begin with Bos, if ModelInfo::add_bos_token
inline constexpr uint32_t kTokenizeControlTokens = 1u << 1;  // text that is the name of a control token becomes that
                                                             // token, as in IModel::Tokenize; never do this with text
                                                             // that is not trusted
inline constexpr uint32_t kTokenizeAddEnd = 1u << 2;         // end with Eos, if ModelInfo::add_eos_token

// Parameters of IVocabularyExt::TokenizeEx. May get more fields at the end.
struct TokenizeParams {
  uint32_t struct_size = sizeof(TokenizeParams);
  uint32_t flags = 0;
};
static_assert(std::is_standard_layout_v<TokenizeParams> && std::is_trivially_copyable_v<TokenizeParams>);
static_assert(offsetof(TokenizeParams, flags) == 4 && sizeof(TokenizeParams) == 8);

// Filled in by IKvCacheExt::GetKvCacheStats. Passed by pointer; the caller sets struct_size.
struct KvCacheStats {
  uint32_t struct_size = sizeof(KvCacheStats);
  DataType k_cache_type = DataType::F32;
  DataType v_cache_type = DataType::F32;
  uint32_t max_seq_len = 0;
  uint32_t current_pos = 0;
  uint32_t last_reused_tokens = 0;  // by the last GenerateEx call
  uint64_t total_reused_tokens = 0;
  uint64_t allocated_bytes = 0;
  uint32_t used_cells = 0;  // by all sequences together
  uint32_t reserved = 0;
};

struct GenerationStats {
  uint32_t struct_size = sizeof(GenerationStats);
  uint32_t prompt_tokens = 0;
  uint32_t generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  uint64_t npu_opbatches = 0;
  uint64_t npu_fused_ops = 0;
  uint64_t npu_dsp_cycles = 0;
};

// ---------------------------------------------------------------------------
// QNN-like Graph / Context / Profile & QHPI-like Custom Kernel ABI Types
// ---------------------------------------------------------------------------

inline constexpr uint32_t kQhpiMaxPorts = 8u;
inline constexpr uint32_t kQhpiAnyDataType = 0xFFFFFFFFu;
inline constexpr const char* kBuiltinPackageName = "litenpu.builtin";
inline constexpr const char* kQtiAiswPackageName = "qti.aisw";

enum class QnnTensorRole : uint32_t {
  AppWrite = 0,
  AppRead = 1,
  AppReadWrite = 2,
  Native = 3,
  Static = 4,
};

enum class QnnParamKind : uint32_t {
  ScalarI32 = 0,
  ScalarU32 = 1,
  ScalarF32 = 2,
  ScalarBool = 3,
};

struct QnnParam {
  uint32_t struct_size = sizeof(QnnParam);
  QnnParamKind kind = QnnParamKind::ScalarI32;
  int32_t i32_value = 0;
  uint32_t u32_value = 0;
  float f32_value = 0.0f;
  bool bool_value = false;
  char name[48] = {};

  static QnnParam I32(const char* param_name, int32_t v) noexcept {
    QnnParam p = MakeNamed(param_name, QnnParamKind::ScalarI32);
    p.i32_value = v;
    return p;
  }

  static QnnParam U32(const char* param_name, uint32_t v) noexcept {
    QnnParam p = MakeNamed(param_name, QnnParamKind::ScalarU32);
    p.u32_value = v;
    return p;
  }

  static QnnParam F32(const char* param_name, float v) noexcept {
    QnnParam p = MakeNamed(param_name, QnnParamKind::ScalarF32);
    p.f32_value = v;
    return p;
  }

  static QnnParam Bool(const char* param_name, bool v) noexcept {
    QnnParam p = MakeNamed(param_name, QnnParamKind::ScalarBool);
    p.bool_value = v;
    return p;
  }

 private:
  static QnnParam MakeNamed(const char* param_name, QnnParamKind k) noexcept {
    QnnParam p{};
    p.struct_size = sizeof(QnnParam);
    p.kind = k;
    if (param_name != nullptr) {
      size_t i = 0;
      while (i + 1u < sizeof(p.name) && param_name[i] != '\0') {
        p.name[i] = param_name[i];
        ++i;
      }
      p.name[i] = '\0';
    }
    return p;
  }
};

struct QnnParamSlice {
  const QnnParam* data = nullptr;
  size_t length = 0;

  constexpr QnnParamSlice() noexcept = default;
  constexpr QnnParamSlice(const QnnParam* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct TensorArraySlice {
  ITensor* const* data = nullptr;
  size_t length = 0;

  constexpr TensorArraySlice() noexcept = default;
  constexpr TensorArraySlice(ITensor* const* ptr, size_t len) noexcept : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct QnnTensorBinding {
  uint32_t struct_size = sizeof(QnnTensorBinding);
  xpcom::StringView name{};
  ITensor* tensor = nullptr;
};

struct QnnBindingSlice {
  const QnnTensorBinding* data = nullptr;
  size_t length = 0;

  constexpr QnnBindingSlice() noexcept = default;
  constexpr QnnBindingSlice(const QnnTensorBinding* ptr, size_t len) noexcept
      : data(ptr), length(len) {}
  constexpr bool Empty() const noexcept { return length == 0; }
};

struct QnnContextConfig {
  uint32_t struct_size = sizeof(QnnContextConfig);
  bool enable_fusion = true;
  bool enable_source_destructive_reuse = true;
  uint32_t worker_slices = 0;  // 0 = backend default (4 on Hexagon HTP, 1 on CPU)
  uint64_t vtcm_scratch_bytes = 256ull * 1024ull;
};

struct QnnContextInfo {
  uint32_t struct_size = sizeof(QnnContextInfo);
  BackendKind backend_kind = BackendKind::Cpu;
  uint32_t arch_version = 0;
  uint32_t graph_count = 0;
  uint32_t static_tensor_count = 0;
  bool loaded_from_binary = false;
};

enum class QnnProfileLevel : int32_t {
  Off = 0,
  Basic = 1,
  Detailed = 2,
};

enum class QnnProfileEventKind : uint32_t {
  GraphFinalize = 0,
  GraphExecute = 1,
  BuiltinHtpBatch = 2,
  CustomQhpiKernel = 3,
};

struct QnnProfileEvent {
  uint32_t struct_size = sizeof(QnnProfileEvent);
  QnnProfileEventKind kind = QnnProfileEventKind::CustomQhpiKernel;
  uint64_t duration_usec = 0;
  uint64_t estimated_cycles = 0;
  uint32_t slice_count = 1;
  uint32_t resource_type = 0;
  bool used_inplace_buffer = false;
  char label[64] = {};
};

struct QnnProfileSummary {
  uint32_t struct_size = sizeof(QnnProfileSummary);
  uint64_t finalize_usec = 0;
  uint64_t total_execute_usec = 0;
  uint64_t total_cycles = 0;
  uint32_t total_events = 0;
  uint32_t fused_ops = 0;
  uint32_t inplace_reused_tensors = 0;
  uint32_t custom_kernel_invocations = 0;
  uint32_t htp_batch_invocations = 0;
};

enum class QhpiResourceType : uint32_t {
  CooperativeHvx = 0,
  CooperativeHmx = 1,
  ExclusiveHtp = 2,
  HostCpu = 3,
};

struct QhpiTensorView {
  uint32_t struct_size = sizeof(QhpiTensorView);
  void* data = nullptr;
  uint64_t byte_size = 0;
  DataType dtype = DataType::F32;
  uint32_t rank = 1;
  uint64_t ne[4] = {1, 1, 1, 1};
  uint64_t nb[4] = {0, 0, 0, 0};
  int32_t dma_fd = -1;
};

struct QhpiTileShape {
  uint32_t struct_size = sizeof(QhpiTileShape);
  uint64_t tile_ne[4] = {0, 0, 0, 0};
  uint32_t split_dim = 1;
  uint32_t min_granularity = 1;
};

struct QhpiOpNodeView {
  uint32_t struct_size = sizeof(QhpiOpNodeView);
  BackendKind target_backend = BackendKind::HexagonHtp;
  uint32_t arch_version = 79;
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  TensorDesc inputs[kQhpiMaxPorts] = {};
  TensorDesc outputs[kQhpiMaxPorts] = {};
  QnnParamSlice params{};
};

struct QhpiKernelInfo {
  uint32_t struct_size = sizeof(QhpiKernelInfo);
  QhpiResourceType resources = QhpiResourceType::CooperativeHvx;
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  uint32_t input_types[kQhpiMaxPorts] = {};
  uint32_t output_types[kQhpiMaxPorts] = {};
  bool source_destructive = false;
  bool supports_precomputation = false;
  char op_type[64] = {};
  char kernel_name[64] = {};
};

struct QhpiOpPackageInfo {
  uint32_t struct_size = sizeof(QhpiOpPackageInfo);
  uint32_t abi_version = kAbiVersion;
  uint32_t kernel_count = 0;
  char package_name[64] = {};
  char version[32] = {};
};

static_assert(std::is_standard_layout_v<BackendInfo>);
static_assert(std::is_standard_layout_v<DeviceConfig>);
static_assert(std::is_standard_layout_v<DeviceInfo>);
static_assert(std::is_standard_layout_v<HexagonTelemetry>);
static_assert(std::is_standard_layout_v<TensorDesc>);
static_assert(std::is_standard_layout_v<RoPEParams>);
static_assert(std::is_standard_layout_v<FlashAttnParams>);
static_assert(std::is_standard_layout_v<GraphProfileStats>);
static_assert(std::is_standard_layout_v<ModelLoadParams>);
static_assert(std::is_standard_layout_v<ModelInfo>);
static_assert(std::is_standard_layout_v<ContextParams>);
static_assert(std::is_standard_layout_v<SamplingParams>);
static_assert(std::is_standard_layout_v<GenerationParams>);
static_assert(std::is_standard_layout_v<GenerationStats>);
static_assert(std::is_standard_layout_v<ModelLoadExParams>);
static_assert(std::is_trivially_copyable_v<ModelLoadExParams>);
static_assert(std::is_standard_layout_v<WrapMemoryParams>);
static_assert(std::is_trivially_copyable_v<WrapMemoryParams>);
static_assert(std::is_standard_layout_v<SelectExpertsParams>);
static_assert(std::is_trivially_copyable_v<SelectExpertsParams>);
static_assert(std::is_standard_layout_v<FlashAttnExParams>);
static_assert(std::is_trivially_copyable_v<FlashAttnExParams>);
static_assert(std::is_standard_layout_v<KvCacheStats>);
static_assert(std::is_trivially_copyable_v<KvCacheStats>);
static_assert(std::is_standard_layout_v<ContextExParams>);
static_assert(std::is_trivially_copyable_v<ContextExParams>);
static_assert(std::is_standard_layout_v<GenerationExParams> && std::is_trivially_copyable_v<GenerationExParams>);
static_assert(offsetof(GenerationExParams, sampler) == offsetof(GenerationExParams, context_keep) + 4u);
static_assert(offsetof(GenerationExParams, grammar) == offsetof(GenerationExParams, sampler) + sizeof(void*));
static_assert(std::is_standard_layout_v<TokenCandidate> && std::is_trivially_copyable_v<TokenCandidate>);
static_assert(sizeof(TokenCandidate) == 12);
static_assert(std::is_standard_layout_v<TokenCandidates> && std::is_trivially_copyable_v<TokenCandidates>);
static_assert(offsetof(TokenCandidates, data) == 8);
static_assert(std::is_standard_layout_v<TokenBias> && std::is_trivially_copyable_v<TokenBias>);
static_assert(std::is_standard_layout_v<SamplerParams> && std::is_trivially_copyable_v<SamplerParams>);
static_assert(offsetof(SamplerParams, dry_breakers) == 96);
static_assert(offsetof(SamplerParams, grammar) == 96u + sizeof(StringViewSlice) + sizeof(TokenBiasSlice));
static_assert(std::is_standard_layout_v<ChatMessage>);
static_assert(std::is_trivially_copyable_v<ChatMessage>);
static_assert(std::is_trivially_copyable_v<ChatMessageSlice>);
static_assert(std::is_trivially_copyable_v<StringViewSlice>);
static_assert(std::is_standard_layout_v<GenerationExParams>);
static_assert(std::is_trivially_copyable_v<GenerationExParams>);
static_assert(std::is_standard_layout_v<ChatFormatParams>);
static_assert(std::is_trivially_copyable_v<ChatFormatParams>);

static_assert(std::is_standard_layout_v<QnnParam>);
static_assert(std::is_trivially_copyable_v<QnnParam>);
static_assert(std::is_standard_layout_v<QnnParamSlice>);
static_assert(std::is_trivially_copyable_v<QnnParamSlice>);
static_assert(std::is_standard_layout_v<TensorArraySlice>);
static_assert(std::is_trivially_copyable_v<TensorArraySlice>);
static_assert(std::is_standard_layout_v<QnnTensorBinding>);
static_assert(std::is_trivially_copyable_v<QnnTensorBinding>);
static_assert(std::is_standard_layout_v<QnnBindingSlice>);
static_assert(std::is_trivially_copyable_v<QnnBindingSlice>);
static_assert(std::is_standard_layout_v<QnnContextConfig>);
static_assert(std::is_standard_layout_v<QnnContextInfo>);
static_assert(std::is_standard_layout_v<QnnProfileEvent>);
static_assert(std::is_standard_layout_v<QnnProfileSummary>);
static_assert(std::is_standard_layout_v<QhpiTensorView>);
static_assert(std::is_standard_layout_v<QhpiTileShape>);
static_assert(std::is_standard_layout_v<QhpiOpNodeView>);
static_assert(std::is_standard_layout_v<QhpiKernelInfo>);
static_assert(std::is_standard_layout_v<QhpiOpPackageInfo>);

}  // namespace litenpu
