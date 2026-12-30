#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "litenpu/abi_types.hpp"
#include "xpcom/com_ptr.hpp"
#include "xpcom/implements.hpp"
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
  uint32_t shard = 0;  // index of the file it is in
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
  bool AsBool(bool def = false) const noexcept;
  const std::string* AsString() const noexcept;
  const std::vector<std::string>* AsStringArray() const noexcept;
  const std::vector<int32_t>* AsI32Array() const noexcept;
  const std::vector<float>* AsF32Array() const noexcept;
};

// A metadata entry as it is stored: key, type and value.
struct GgufRawKv {
  std::string key;
  xpcom::ByteSlice encoded;
};

struct GgufFile {
  uint32_t version = 0;
  uint64_t alignment = 32;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, GgufMetadataValue> metadata;
  std::vector<GgufRawKv> raw_kvs;  // every entry in file order, also those of types that metadata leaves out
  std::vector<GgufTensorInfo> tensors;
  std::unordered_map<std::string, size_t> tensor_index;

  const GgufMetadataValue* FindMeta(const std::string& key) const;
  const GgufTensorInfo* FindTensor(const std::string& name) const;
};

// Cross-platform read-only memory-mapped file (POSIX mmap / Windows MapViewOfFile)
// for GGUF model loading without copying the full file into an extra heap buffer.
class MappedFile {
 public:
  MappedFile() noexcept = default;
  ~MappedFile() noexcept;

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;

  xpcom::Result Open(const std::string& path) noexcept;
  void Close() noexcept;

  // Asks the system to read the file in soon, for weights that are used in place.
  void Prefetch() const noexcept;
  // Keeps the file in RAM until it is closed. False if the system does not allow it.
  bool Lock() const noexcept;

  bool IsOpen() const noexcept { return data_ != nullptr; }
  xpcom::ByteSlice Bytes() const noexcept { return xpcom::ByteSlice(data_, size_); }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#if defined(_WIN32)
  void* file_handle_ = nullptr;
  void* mapping_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

// A mapped file that lives as long as something refers to it.
class MappedFileBuffer final : public xpcom::Implements<MappedFileBuffer, xpcom::IBuffer> {
 public:
  explicit MappedFileBuffer(MappedFile file) noexcept : file_(std::move(file)) {}

  XPCOM_METHOD_IMPL(const uint8_t*) Data() const override { return file_.Bytes().data; }
  XPCOM_METHOD_IMPL(size_t) Size() const override { return file_.Bytes().length; }
  const MappedFile& File() const noexcept { return file_; }

 private:
  MappedFile file_;
};

// The number that stands for a type in GGUF files.
uint32_t GgmlTypeOf(DataType dt) noexcept;

// True for the values of general.architecture that can be run.
bool IsSupportedArchitecture(const std::string& arch) noexcept;

// True for one file of a model that is split over several.
bool IsGgufShard(const GgufFile& gguf);

// Maps and parses a model file. For the first file of a split model, named like name-00001-of-00003.gguf, it also
// maps the others in the same folder and lists all their tensors in out. ErrNotFound if a file is missing,
// ErrInvalidArg if the files do not belong together or path is not the first one.
xpcom::Result OpenGgufFiles(const std::string& path,
                            GgufFile& out,
                            std::vector<xpcom::ComPtr<MappedFileBuffer>>& files);

// Parses a GGUF v2/v3 binary buffer in memory (non-owning tensor data_ptr views).
LITENPU_API bool ParseGguf(xpcom::ByteSlice bytes, GgufFile& out, std::string* out_error = nullptr);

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
  bool qk_norm = false;
  std::string tokenizer_model;
  std::string tokenizer_pre;
  std::string chat_template;
  bool add_space_prefix = true;
  int32_t add_bos_token = -1;  // < 0 = omit metadata key, 0 = false, > 0 = true
  std::string rope_scaling_type;
  std::vector<float> rope_freqs;
  uint32_t sliding_window = 0;  // 0 = omit metadata key
  std::vector<std::string> custom_vocab;
  std::vector<std::string> custom_merges;
  std::vector<float> custom_scores;
  std::vector<int32_t> custom_token_types;
  int32_t bos_token_id = 1;
  int32_t eos_token_id = 2;
};

// Builds a spec-compliant GGUF v3 model in memory (exported via LITENPU_API
// so CLI demo and unit tests can construct test models directly).
LITENPU_API std::vector<uint8_t> BuildSyntheticLlamaGguf(const SyntheticLlamaConfig& cfg);

}  // namespace litenpu::llm
