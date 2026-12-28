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
};

constexpr size_t DataTypeBlockSize(DataType dt) noexcept {
  switch (dt) {
    case DataType::Q8_0:
    case DataType::Q4_0:
      return 32u;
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
    case DataType::I32:
      return "I32";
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

struct RoPEParams {
  int32_t start_pos = 0;
  float freq_base = 10000.0f;
  float freq_scale = 1.0f;
  uint32_t n_dims = 0;  // 0 = full head_dim
};

struct FlashAttnParams {
  int32_t start_pos = 0;
  int32_t kv_len = 0;
  float scale = 0.0f;  // 0 = 1/sqrt(head_dim)
  uint32_t causal = 1;
};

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

}  // namespace litenpu
