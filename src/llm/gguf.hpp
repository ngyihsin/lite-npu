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

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" little-endian
constexpr uint32_t kGgufVersionMax = 3u;

enum GgufValueType : uint32_t {
  GGUF_TYPE_UINT8 = 0,
  GGUF_TYPE_INT8 = 1,
  GGUF_TYPE_UINT16 = 2,
  GGUF_TYPE_INT16 = 3,
  GGUF_TYPE_UINT32 = 4,
  GGUF_TYPE_INT32 = 5,
  GGUF_TYPE_FLOAT32 = 6,
  GGUF_TYPE_BOOL = 7,
  GGUF_TYPE_STRING = 8,
  GGUF_TYPE_ARRAY = 9,
  GGUF_TYPE_UINT64 = 10,
  GGUF_TYPE_INT64 = 11,
  GGUF_TYPE_FLOAT64 = 12,
};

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
                               std::vector<float>,
                               std::vector<uint8_t>>;
  Variant value;

  uint32_t AsU32(uint32_t def = 0) const noexcept;
  int32_t AsI32(int32_t def = 0) const noexcept;
  float AsF32(float def = 0.0f) const noexcept;
  bool AsBool(bool def = false) const noexcept;
  const std::string* AsString() const noexcept;
  const std::vector<std::string>* AsStringArray() const noexcept;
  const std::vector<int32_t>* AsI32Array() const noexcept;  // of int32, uint32 or bool
  const std::vector<float>* AsF32Array() const noexcept;
  const std::vector<uint8_t>* AsByteArray() const noexcept;  // of uint8 or int8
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
  bool has_unknown_type = false;  // a tensor has a type that is not in DataType, so ParseGguf failed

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

// True for those in which each token sees the whole text. They only make embeddings.
bool IsEncoderArchitecture(const std::string& arch) noexcept;

// True for one file of a model that is split over several.
bool IsGgufShard(const GgufFile& gguf);

// Maps and parses a model file. For the first file of a split model, named like name-00001-of-00003.gguf, it also
// maps the others in the same folder and lists all their tensors in out. ErrNotFound if a file is missing,
// ErrInvalidArg if the files do not belong together or path is not the first one.
xpcom::Result OpenGgufFiles(const std::string& path,
                            GgufFile& out,
                            std::vector<xpcom::ComPtr<MappedFileBuffer>>& files);

// Parses a GGUF v2/v3 binary buffer in memory (non-owning tensor data_ptr views).
bool ParseGguf(xpcom::ByteSlice bytes, GgufFile& out, std::string* out_error = nullptr);

}  // namespace litenpu::llm
