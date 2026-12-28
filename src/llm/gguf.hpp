#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "litenpu/abi_types.hpp"
#include "xpcom/slice.hpp"

namespace litenpu::llm {

struct GgufTensorInfo {
  std::string name;
  uint32_t n_dims = 0;
  uint64_t ne[4] = {1, 1, 1, 1};
  DataType dtype = DataType::F32;
  uint64_t relative_offset = 0;
  uint64_t byte_size = 0;
  const uint8_t* data_ptr = nullptr;
};

struct GgufMetadataValue {
  using Variant = std::variant<uint8_t,
                               int8_t,
                               uint16_t,
                               int16_t,
                               uint32_t,
                               int32_t,
                               float,
                               bool,
                               std::string,
                               uint64_t,
                               int64_t,
                               double,
                               std::vector<std::string>,
                               std::vector<int32_t>,
                               std::vector<float>>;
  Variant value;

  uint32_t AsU32(uint32_t def = 0) const noexcept;
  int32_t AsI32(int32_t def = 0) const noexcept;
  float AsF32(float def = 0.0f) const noexcept;
  const std::string* AsString() const noexcept;
  const std::vector<std::string>* AsStringArray() const noexcept;
};

struct GgufFile {
  uint32_t version = 0;
  uint64_t alignment = 32;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, GgufMetadataValue> metadata;
  std::vector<GgufTensorInfo> tensors;
  std::unordered_map<std::string, size_t> tensor_index;

  const GgufMetadataValue* FindMeta(const std::string& key) const;
  const GgufTensorInfo* FindTensor(const std::string& name) const;
};

// Parses a GGUF v3 binary buffer in memory (zero-copy tensor data_ptr views).
bool ParseGguf(xpcom::ByteSlice bytes, GgufFile& out, std::string* out_error = nullptr);

// Spec parameters for generating a valid synthetic TinyLlama GGUF v3 binary.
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
};

// Builds a spec-compliant GGUF v3 Llama model in memory (exported via LITENPU_API
// so CLI demo and unit tests can construct test models directly).
LITENPU_API std::vector<uint8_t> BuildSyntheticLlamaGguf(const SyntheticLlamaConfig& cfg);

}  // namespace litenpu::llm
