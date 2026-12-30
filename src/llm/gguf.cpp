#include "llm/gguf.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/quant.hpp"

namespace litenpu::llm {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" little-endian
constexpr uint32_t kGgufVersionMin = 2u;
constexpr uint32_t kGgufVersionMax = 3u;
constexpr uint32_t kMaxArrayNestingDepth = 16u;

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

enum GgmlTensorType : uint32_t {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q4_1 = 3,
  GGML_TYPE_Q5_0 = 6,
  GGML_TYPE_Q5_1 = 7,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q2_K = 10,
  GGML_TYPE_Q3_K = 11,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q5_K = 13,
  GGML_TYPE_Q6_K = 14,
  GGML_TYPE_IQ2_XXS = 16,
  GGML_TYPE_IQ2_XS = 17,
  GGML_TYPE_IQ3_XXS = 18,
  GGML_TYPE_IQ1_S = 19,
  GGML_TYPE_IQ3_S = 21,
  GGML_TYPE_IQ2_S = 22,
  GGML_TYPE_IQ1_M = 29,
  GGML_TYPE_TQ1_0 = 34,
  GGML_TYPE_TQ2_0 = 35,
  GGML_TYPE_MXFP4 = 39,
  GGML_TYPE_IQ4_NL = 20,
  GGML_TYPE_IQ4_XS = 23,
  GGML_TYPE_I32 = 26,
  GGML_TYPE_BF16 = 30,
};

size_t MinValueWireBytes(uint32_t vtype) noexcept {
  switch (vtype) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:
      return 1u;
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
      return 2u;
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32:
      return 4u;
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64:
    case GGUF_TYPE_STRING:
      return 8u;
    case GGUF_TYPE_ARRAY:
      return 12u;
    default:
      return 0u;
  }
}

bool MapGgmlType(uint32_t t, DataType& out) noexcept {
  switch (t) {
    case GGML_TYPE_F32:
      out = DataType::F32;
      return true;
    case GGML_TYPE_F16:
      out = DataType::F16;
      return true;
    case GGML_TYPE_Q4_0:
      out = DataType::Q4_0;
      return true;
    case GGML_TYPE_Q4_1:
      out = DataType::Q4_1;
      return true;
    case GGML_TYPE_Q5_0:
      out = DataType::Q5_0;
      return true;
    case GGML_TYPE_Q5_1:
      out = DataType::Q5_1;
      return true;
    case GGML_TYPE_Q8_0:
      out = DataType::Q8_0;
      return true;
    case GGML_TYPE_Q4_K:
      out = DataType::Q4_K;
      return true;
    case GGML_TYPE_Q5_K:
      out = DataType::Q5_K;
      return true;
    case GGML_TYPE_Q6_K:
      out = DataType::Q6_K;
      return true;
    case GGML_TYPE_Q2_K:
      out = DataType::Q2_K;
      return true;
    case GGML_TYPE_Q3_K:
      out = DataType::Q3_K;
      return true;
    case GGML_TYPE_IQ4_NL:
      out = DataType::IQ4_NL;
      return true;
    case GGML_TYPE_IQ4_XS:
      out = DataType::IQ4_XS;
      return true;
    case GGML_TYPE_IQ1_S:
      out = DataType::IQ1_S;
      return true;
    case GGML_TYPE_IQ1_M:
      out = DataType::IQ1_M;
      return true;
    case GGML_TYPE_IQ2_XXS:
      out = DataType::IQ2_XXS;
      return true;
    case GGML_TYPE_IQ2_XS:
      out = DataType::IQ2_XS;
      return true;
    case GGML_TYPE_IQ2_S:
      out = DataType::IQ2_S;
      return true;
    case GGML_TYPE_IQ3_XXS:
      out = DataType::IQ3_XXS;
      return true;
    case GGML_TYPE_IQ3_S:
      out = DataType::IQ3_S;
      return true;
    case GGML_TYPE_TQ1_0:
      out = DataType::TQ1_0;
      return true;
    case GGML_TYPE_TQ2_0:
      out = DataType::TQ2_0;
      return true;
    case GGML_TYPE_MXFP4:
      out = DataType::MXFP4;
      return true;
    case GGML_TYPE_I32:
      out = DataType::I32;
      return true;
    case GGML_TYPE_BF16:
      out = DataType::BF16;
      return true;
    default:
      return false;
  }
}

uint32_t ToGgmlType(DataType dt) noexcept {
  switch (dt) {
    case DataType::F32:
      return GGML_TYPE_F32;
    case DataType::F16:
      return GGML_TYPE_F16;
    case DataType::Q4_0:
      return GGML_TYPE_Q4_0;
    case DataType::Q4_1:
      return GGML_TYPE_Q4_1;
    case DataType::Q5_0:
      return GGML_TYPE_Q5_0;
    case DataType::Q5_1:
      return GGML_TYPE_Q5_1;
    case DataType::Q8_0:
      return GGML_TYPE_Q8_0;
    case DataType::Q4_K:
      return GGML_TYPE_Q4_K;
    case DataType::Q5_K:
      return GGML_TYPE_Q5_K;
    case DataType::Q6_K:
      return GGML_TYPE_Q6_K;
    case DataType::Q2_K:
      return GGML_TYPE_Q2_K;
    case DataType::Q3_K:
      return GGML_TYPE_Q3_K;
    case DataType::IQ4_NL:
      return GGML_TYPE_IQ4_NL;
    case DataType::IQ4_XS:
      return GGML_TYPE_IQ4_XS;
    case DataType::IQ1_S:
      return GGML_TYPE_IQ1_S;
    case DataType::IQ1_M:
      return GGML_TYPE_IQ1_M;
    case DataType::IQ2_XXS:
      return GGML_TYPE_IQ2_XXS;
    case DataType::IQ2_XS:
      return GGML_TYPE_IQ2_XS;
    case DataType::IQ2_S:
      return GGML_TYPE_IQ2_S;
    case DataType::IQ3_XXS:
      return GGML_TYPE_IQ3_XXS;
    case DataType::IQ3_S:
      return GGML_TYPE_IQ3_S;
    case DataType::TQ1_0:
      return GGML_TYPE_TQ1_0;
    case DataType::TQ2_0:
      return GGML_TYPE_TQ2_0;
    case DataType::MXFP4:
      return GGML_TYPE_MXFP4;
    case DataType::I32:
      return GGML_TYPE_I32;
    case DataType::BF16:
      return GGML_TYPE_BF16;
  }
  return GGML_TYPE_F32;
}

class Reader {
 public:
  Reader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  size_t Pos() const noexcept { return pos_; }
  size_t Remaining() const noexcept { return size_ - pos_; }

  bool ReadBytes(void* out, size_t n) noexcept {
    if (n > size_ - pos_) return false;
    if (n > 0) {
      std::memcpy(out, data_ + pos_, n);
      pos_ += n;
    }
    return true;
  }

  template <typename T>
  bool Read(T& out) noexcept {
    return ReadBytes(&out, sizeof(T));
  }

  bool ReadString(std::string& out) {
    uint64_t len = 0;
    if (!Read(len) || len > Remaining()) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0) {
      std::memcpy(out.data(), data_ + pos_, static_cast<size_t>(len));
      pos_ += static_cast<size_t>(len);
    }
    return true;
  }

  bool SkipValue(uint32_t vtype, uint32_t depth = 0) {
    if (depth > kMaxArrayNestingDepth) {
      return false;
    }
    switch (vtype) {
      case GGUF_TYPE_UINT8:
      case GGUF_TYPE_INT8:
      case GGUF_TYPE_BOOL:
        return Skip(1);
      case GGUF_TYPE_UINT16:
      case GGUF_TYPE_INT16:
        return Skip(2);
      case GGUF_TYPE_UINT32:
      case GGUF_TYPE_INT32:
      case GGUF_TYPE_FLOAT32:
        return Skip(4);
      case GGUF_TYPE_UINT64:
      case GGUF_TYPE_INT64:
      case GGUF_TYPE_FLOAT64:
        return Skip(8);
      case GGUF_TYPE_STRING: {
        uint64_t len = 0;
        if (!Read(len) || len > Remaining()) return false;
        return Skip(static_cast<size_t>(len));
      }
      case GGUF_TYPE_ARRAY: {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!Read(elem_type) || !Read(count)) return false;
        const size_t min_elem = MinValueWireBytes(elem_type);
        if (min_elem == 0 || count > Remaining() / min_elem) {
          return false;
        }
        for (uint64_t i = 0; i < count; ++i) {
          if (!SkipValue(elem_type, depth + 1u)) return false;
        }
        return true;
      }
      default:
        return false;
    }
  }

 private:
  bool Skip(size_t n) noexcept {
    if (n > size_ - pos_) return false;
    pos_ += n;
    return true;
  }

  const uint8_t* data_;
  size_t size_;
  size_t pos_ = 0;
};

class Writer {
 public:
  void WriteBytes(const void* data, size_t n) {
    if (n == 0) return;
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + n);
  }

  template <typename T>
  void Write(T v) {
    WriteBytes(&v, sizeof(T));
  }

  void WriteString(const std::string& s) {
    const uint64_t len = static_cast<uint64_t>(s.size());
    Write(len);
    WriteBytes(s.data(), s.size());
  }

  void WriteKvU32(const std::string& key, uint32_t val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_UINT32);
    Write<uint32_t>(val);
  }

  void WriteKvI32(const std::string& key, int32_t val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_INT32);
    Write<int32_t>(val);
  }

  void WriteKvF32(const std::string& key, float val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_FLOAT32);
    Write<float>(val);
  }

  void WriteKvBool(const std::string& key, bool val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_BOOL);
    Write<uint8_t>(val ? 1u : 0u);
  }

  void WriteKvString(const std::string& key, const std::string& val) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_STRING);
    WriteString(val);
  }

  void WriteKvStringArray(const std::string& key, const std::vector<std::string>& vals) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_ARRAY);
    Write<uint32_t>(GGUF_TYPE_STRING);
    Write<uint64_t>(static_cast<uint64_t>(vals.size()));
    for (const auto& s : vals) {
      WriteString(s);
    }
  }

  void WriteKvI32Array(const std::string& key, const std::vector<int32_t>& vals) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_ARRAY);
    Write<uint32_t>(GGUF_TYPE_INT32);
    Write<uint64_t>(static_cast<uint64_t>(vals.size()));
    for (int32_t v : vals) {
      Write<int32_t>(v);
    }
  }

  void WriteKvF32Array(const std::string& key, const std::vector<float>& vals) {
    WriteString(key);
    Write<uint32_t>(GGUF_TYPE_ARRAY);
    Write<uint32_t>(GGUF_TYPE_FLOAT32);
    Write<uint64_t>(static_cast<uint64_t>(vals.size()));
    for (float v : vals) {
      Write<float>(v);
    }
  }

  void AlignTo(size_t alignment) {
    const size_t rem = buf_.size() % alignment;
    if (rem != 0) {
      buf_.resize(buf_.size() + (alignment - rem), 0);
    }
  }

  size_t Size() const noexcept { return buf_.size(); }
  std::vector<uint8_t> Take() { return std::move(buf_); }

 private:
  std::vector<uint8_t> buf_;
};

bool CheckedAddU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

bool CheckedMulU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
    return false;
  }
  out = a * b;
  return true;
}

bool CheckedAlignUpU64(uint64_t value, uint64_t align, uint64_t& out) noexcept {
  if (align <= 1) {
    out = value;
    return true;
  }
  const uint64_t rem = value % align;
  if (rem == 0) {
    out = value;
    return true;
  }
  return CheckedAddU64(value, align - rem, out);
}

bool CheckedComputeRowBytes(DataType dt, uint64_t n_cols, uint64_t& out) noexcept {
  const uint64_t blk = DataTypeBlockSize(dt);
  const uint64_t blk_bytes = DataTypeBlockBytes(dt);
  if (blk == 0 || blk_bytes == 0) {
    return false;
  }
  uint64_t padded = 0;
  if (!CheckedAddU64(n_cols, blk - 1u, padded)) {
    return false;
  }
  return CheckedMulU64(padded / blk, blk_bytes, out);
}

bool CheckedComputeTensorBytes(DataType dt, const uint64_t ne[4], uint64_t& out) noexcept {
  uint64_t row_bytes = 0;
  if (!CheckedComputeRowBytes(dt, ne[0], row_bytes)) {
    return false;
  }
  if (row_bytes > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  uint64_t acc = row_bytes;
  for (int d = 1; d < 4; ++d) {
    if (!CheckedMulU64(acc, ne[d], acc)) {
      return false;
    }
  }
  if (acc > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  out = acc;
  return true;
}

uint64_t AlignUpU64(uint64_t value, uint64_t align) noexcept {
  uint64_t out = value;
  (void)CheckedAlignUpU64(value, align, out);
  return out;
}

}  // namespace

uint32_t GgufMetadataValue::AsU32(uint32_t def) const noexcept {
  if (const auto* p = std::get_if<uint32_t>(&value)) return *p;
  if (const auto* p = std::get_if<int32_t>(&value)) return static_cast<uint32_t>(*p);
  if (const auto* p = std::get_if<uint64_t>(&value)) return static_cast<uint32_t>(*p);
  if (const auto* p = std::get_if<int64_t>(&value)) return static_cast<uint32_t>(*p);
  if (const auto* p = std::get_if<uint16_t>(&value)) return *p;
  if (const auto* p = std::get_if<uint8_t>(&value)) return *p;
  return def;
}

int32_t GgufMetadataValue::AsI32(int32_t def) const noexcept {
  if (const auto* p = std::get_if<int32_t>(&value)) return *p;
  if (const auto* p = std::get_if<uint32_t>(&value)) return static_cast<int32_t>(*p);
  if (const auto* p = std::get_if<int64_t>(&value)) return static_cast<int32_t>(*p);
  if (const auto* p = std::get_if<uint64_t>(&value)) return static_cast<int32_t>(*p);
  return def;
}

float GgufMetadataValue::AsF32(float def) const noexcept {
  if (const auto* p = std::get_if<float>(&value)) return *p;
  if (const auto* p = std::get_if<double>(&value)) return static_cast<float>(*p);
  return def;
}

bool GgufMetadataValue::AsBool(bool def) const noexcept {
  if (const auto* p = std::get_if<bool>(&value)) return *p;
  if (const auto* p = std::get_if<uint8_t>(&value)) return *p != 0;
  if (const auto* p = std::get_if<uint32_t>(&value)) return *p != 0;
  if (const auto* p = std::get_if<int32_t>(&value)) return *p != 0;
  return def;
}

const std::string* GgufMetadataValue::AsString() const noexcept {
  return std::get_if<std::string>(&value);
}

const std::vector<std::string>* GgufMetadataValue::AsStringArray() const noexcept {
  return std::get_if<std::vector<std::string>>(&value);
}

const std::vector<int32_t>* GgufMetadataValue::AsI32Array() const noexcept {
  return std::get_if<std::vector<int32_t>>(&value);
}

const std::vector<float>* GgufMetadataValue::AsF32Array() const noexcept {
  return std::get_if<std::vector<float>>(&value);
}

const GgufMetadataValue* GgufFile::FindMeta(const std::string& key) const {
  auto it = metadata.find(key);
  return it != metadata.end() ? &it->second : nullptr;
}

const GgufTensorInfo* GgufFile::FindTensor(const std::string& name) const {
  auto it = tensor_index.find(name);
  return it != tensor_index.end() ? &tensors[it->second] : nullptr;
}

MappedFile::~MappedFile() noexcept { Close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_),
      size_(other.size_),
#if defined(_WIN32)
      file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_) {
  other.file_handle_ = nullptr;
  other.mapping_handle_ = nullptr;
#else
      fd_(other.fd_) {
  other.fd_ = -1;
#endif
  other.data_ = nullptr;
  other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    Close();
    data_ = other.data_;
    size_ = other.size_;
#if defined(_WIN32)
    file_handle_ = other.file_handle_;
    mapping_handle_ = other.mapping_handle_;
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

xpcom::Result MappedFile::Open(const std::string& path) noexcept {
  Close();
  if (path.empty()) {
    return xpcom::Result::ErrInvalidArg;
  }
#if defined(_WIN32)
  HANDLE fh = ::CreateFileA(path.c_str(),
                            GENERIC_READ,
                            FILE_SHARE_READ,
                            nullptr,
                            OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL,
                            nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    const DWORD err = ::GetLastError();
    if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
      return xpcom::Result::ErrNotFound;
    }
    return xpcom::Result::ErrFailure;
  }
  LARGE_INTEGER sz{};
  if (!::GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) {
    ::CloseHandle(fh);
    return xpcom::Result::ErrInvalidArg;
  }
  HANDLE mh = ::CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (mh == nullptr) {
    ::CloseHandle(fh);
    return xpcom::Result::ErrFailure;
  }
  void* view = ::MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (view == nullptr) {
    ::CloseHandle(mh);
    ::CloseHandle(fh);
    return xpcom::Result::ErrFailure;
  }
  file_handle_ = fh;
  mapping_handle_ = mh;
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(sz.QuadPart);
  return xpcom::Result::Ok;
#else
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return xpcom::Result::ErrNotFound;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return xpcom::Result::ErrInvalidArg;
  }
  const size_t sz = static_cast<size_t>(st.st_size);
  void* view = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (view == MAP_FAILED) {
    ::close(fd);
    return xpcom::Result::ErrFailure;
  }
#if defined(MADV_SEQUENTIAL)
  (void)::madvise(view, sz, MADV_SEQUENTIAL);
#endif
  fd_ = fd;
  data_ = static_cast<const uint8_t*>(view);
  size_ = sz;
  return xpcom::Result::Ok;
#endif
}

void MappedFile::Close() noexcept {
#if defined(_WIN32)
  if (data_ != nullptr) {
    ::UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (mapping_handle_ != nullptr) {
    ::CloseHandle(static_cast<HANDLE>(mapping_handle_));
    mapping_handle_ = nullptr;
  }
  if (file_handle_ != nullptr) {
    ::CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ != nullptr && size_ > 0) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_ = 0;
}

void MappedFile::Prefetch() const noexcept {
#if defined(MADV_WILLNEED) && !defined(_WIN32)
  if (data_ != nullptr) {
    (void)::madvise(const_cast<uint8_t*>(data_), size_, MADV_NORMAL);
    (void)::madvise(const_cast<uint8_t*>(data_), size_, MADV_WILLNEED);
  }
#endif
}

bool MappedFile::Lock() const noexcept {
  if (data_ == nullptr) return false;
#if defined(_WIN32)
  void* view = const_cast<uint8_t*>(data_);
  if (::VirtualLock(view, size_)) return true;
  // A process may only lock a little less than its minimum working set, which is small by default.
  SIZE_T min_size = 0;
  SIZE_T max_size = 0;
  if (!::GetProcessWorkingSetSize(::GetCurrentProcess(), &min_size, &max_size)) return false;
  const SIZE_T more = size_ + (1u << 20);
  return ::SetProcessWorkingSetSize(::GetCurrentProcess(), min_size + more, max_size + more) &&
         ::VirtualLock(view, size_);
#else
  return ::mlock(data_, size_) == 0;
#endif
}

uint32_t GgmlTypeOf(DataType dt) noexcept { return ToGgmlType(dt); }

bool IsSupportedArchitecture(const std::string& arch) noexcept {
  return arch == "llama" || arch == "qwen2" || arch == "qwen3";
}

bool IsGgufShard(const GgufFile& gguf) {
  const auto* count = gguf.FindMeta("split.count");
  return count != nullptr && count->AsU32() > 1u;
}

xpcom::Result OpenGgufFiles(const std::string& path,
                            GgufFile& out,
                            std::vector<xpcom::ComPtr<MappedFileBuffer>>& files) {
  files.clear();
  const auto open = [&files](const std::string& file_path, GgufFile& gguf) {
    MappedFile mapped;
    XPCOM_TRY(mapped.Open(file_path));
    files.push_back(xpcom::MakeCom<MappedFileBuffer>(std::move(mapped)));
    return ParseGguf(files.back()->File().Bytes(), gguf) ? xpcom::Result::Ok : xpcom::Result::ErrInvalidArg;
  };
  XPCOM_TRY(open(path, out));
  if (!IsGgufShard(out)) return xpcom::Result::Ok;

  const uint32_t count = out.FindMeta("split.count")->AsU32();
  const auto suffix = [count](uint32_t number) {
    char text[40];
    std::snprintf(text, sizeof(text), "-%05u-of-%05u.gguf", number, count);
    return std::string(text);
  };
  const std::string first = suffix(1);
  const auto* no = out.FindMeta("split.no");
  const auto* total = out.FindMeta("split.tensors.count");
  if (count > 0xFFFFu || no == nullptr || no->AsU32(1) != 0u || total == nullptr || path.size() < first.size() ||
      path.compare(path.size() - first.size(), first.size(), first) != 0) {
    return xpcom::Result::ErrInvalidArg;
  }
  const std::string prefix = path.substr(0, path.size() - first.size());

  for (uint32_t i = 1; i < count; ++i) {
    GgufFile part;
    XPCOM_TRY(open(prefix + suffix(i + 1u), part));
    const auto* part_no = part.FindMeta("split.no");
    const auto* part_count = part.FindMeta("split.count");
    if (part_no == nullptr || part_no->AsU32() != i || part_count == nullptr || part_count->AsU32() != count) {
      return xpcom::Result::ErrInvalidArg;
    }
    for (GgufTensorInfo& t : part.tensors) {
      t.shard = i;
      if (!out.tensor_index.emplace(t.name, out.tensors.size()).second) return xpcom::Result::ErrInvalidArg;
      out.tensors.push_back(std::move(t));
    }
  }
  return out.tensors.size() == total->AsU32() ? xpcom::Result::Ok : xpcom::Result::ErrInvalidArg;
}

bool ParseGguf(xpcom::ByteSlice bytes, GgufFile& out, std::string* out_error) {
  auto fail = [&](const char* msg) {
    if (out_error != nullptr) *out_error = msg;
    return false;
  };

  if (bytes.data == nullptr || bytes.length < 24) {
    return fail("GGUF buffer too small");
  }

  Reader r(bytes.data, bytes.length);
  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (!r.Read(magic) || !r.Read(version) || !r.Read(n_tensors) || !r.Read(n_kv)) {
    return fail("Failed to read GGUF header");
  }
  if (magic != kGgufMagic) {
    return fail("Invalid GGUF magic");
  }
  if (version < kGgufVersionMin || version > kGgufVersionMax) {
    return fail("Unsupported GGUF version (expected v2 or v3)");
  }

  if (n_kv > r.Remaining() / 12u) {
    return fail("GGUF metadata count exceeds buffer size");
  }

  out = GgufFile{};
  out.version = version;

  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vtype = 0;
    const size_t start = r.Pos();
    const auto keep_raw = [&] { out.raw_kvs.push_back({key, xpcom::ByteSlice(bytes.data + start, r.Pos() - start)}); };
    if (!r.ReadString(key) || !r.Read(vtype)) {
      return fail("Failed to read GGUF metadata key/type");
    }

    GgufMetadataValue mv{};
    bool ok = true;
    switch (vtype) {
      case GGUF_TYPE_UINT8: {
        uint8_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_INT8: {
        int8_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_UINT16: {
        uint16_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_INT16: {
        int16_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_UINT32: {
        uint32_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_INT32: {
        int32_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_FLOAT32: {
        float v = 0.0f;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_BOOL: {
        uint8_t v = 0;
        ok = r.Read(v);
        mv.value = (v != 0);
        break;
      }
      case GGUF_TYPE_STRING: {
        std::string v;
        ok = r.ReadString(v);
        mv.value = std::move(v);
        break;
      }
      case GGUF_TYPE_UINT64: {
        uint64_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_INT64: {
        int64_t v = 0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_FLOAT64: {
        double v = 0.0;
        ok = r.Read(v);
        mv.value = v;
        break;
      }
      case GGUF_TYPE_ARRAY: {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!r.Read(elem_type) || !r.Read(count)) {
          return fail("Failed to read GGUF array header");
        }
        const size_t min_elem = MinValueWireBytes(elem_type);
        if (min_elem == 0 || count > r.Remaining() / min_elem) {
          return fail("GGUF array count exceeds remaining buffer");
        }
        if (elem_type == GGUF_TYPE_STRING) {
          std::vector<std::string> arr;
          arr.reserve(static_cast<size_t>(count));
          for (uint64_t j = 0; j < count; ++j) {
            std::string s;
            if (!r.ReadString(s)) return fail("Failed to read GGUF string array element");
            arr.push_back(std::move(s));
          }
          mv.value = std::move(arr);
        } else if (elem_type == GGUF_TYPE_INT32 || elem_type == GGUF_TYPE_UINT32) {
          std::vector<int32_t> arr(static_cast<size_t>(count));
          for (uint64_t j = 0; j < count; ++j) {
            if (!r.Read(arr[static_cast<size_t>(j)])) return fail("Failed to read int32 array");
          }
          mv.value = std::move(arr);
        } else if (elem_type == GGUF_TYPE_FLOAT32) {
          std::vector<float> arr(static_cast<size_t>(count));
          for (uint64_t j = 0; j < count; ++j) {
            if (!r.Read(arr[static_cast<size_t>(j)])) return fail("Failed to read float32 array");
          }
          mv.value = std::move(arr);
        } else {
          for (uint64_t j = 0; j < count; ++j) {
            if (!r.SkipValue(elem_type, 1u)) return fail("Failed to skip GGUF array element");
          }
          keep_raw();
          continue;
        }
        break;
      }
      default:
        return fail("Unknown GGUF metadata type");
    }

    if (!ok) {
      return fail("Failed to read GGUF metadata value");
    }
    keep_raw();
    out.metadata[std::move(key)] = std::move(mv);
  }

  if (const auto* align_mv = out.FindMeta("general.alignment")) {
    const uint32_t a = align_mv->AsU32(32);
    if (a > 0) out.alignment = a;
  }

  if (n_tensors > r.Remaining() / 24u) {
    return fail("GGUF tensor count exceeds buffer size");
  }

  out.tensors.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo ti{};
    if (!r.ReadString(ti.name) || !r.Read(ti.n_dims)) {
      return fail("Failed to read GGUF tensor header");
    }
    if (ti.n_dims == 0 || ti.n_dims > 4) {
      return fail("Invalid GGUF tensor rank");
    }
    for (uint32_t d = 0; d < ti.n_dims; ++d) {
      if (!r.Read(ti.ne[d])) {
        return fail("Failed to read GGUF tensor dim");
      }
      if (ti.ne[d] == 0 || ti.ne[d] > std::numeric_limits<uint32_t>::max()) {
        return fail("Invalid GGUF tensor dimension");
      }
    }
    uint32_t ggml_type = 0;
    if (!r.Read(ggml_type) || !r.Read(ti.relative_offset)) {
      return fail("Failed to read GGUF tensor type/offset");
    }
    if (!MapGgmlType(ggml_type, ti.dtype)) {
      return fail("Unsupported GGUF tensor quantization type");
    }
    if (!CheckedComputeTensorBytes(ti.dtype, ti.ne, ti.byte_size)) {
      return fail("GGUF tensor size overflow or exceeds 4 GiB limit");
    }
    out.tensor_index[ti.name] = out.tensors.size();
    out.tensors.push_back(std::move(ti));
  }

  // The first file of a split model may hold only metadata, and then need not be padded.
  if (n_tensors == 0) return true;

  if (!CheckedAlignUpU64(static_cast<uint64_t>(r.Pos()), out.alignment, out.data_offset) ||
      out.data_offset > bytes.length) {
    return fail("GGUF data section out of bounds");
  }

  for (auto& ti : out.tensors) {
    uint64_t abs_off = 0;
    if (!CheckedAddU64(out.data_offset, ti.relative_offset, abs_off) ||
        abs_off > bytes.length || ti.byte_size > bytes.length - abs_off) {
      return fail("GGUF tensor payload out of bounds");
    }
    ti.data_ptr = bytes.data + abs_off;
  }

  return true;
}

std::vector<uint8_t> BuildSyntheticLlamaGguf(const SyntheticLlamaConfig& cfg) {
  std::mt19937 rng(static_cast<uint32_t>(cfg.seed));

  std::vector<std::string> vocab;
  if (!cfg.custom_vocab.empty()) {
    vocab = cfg.custom_vocab;
  } else {
    // Build readable vocabulary tokens up to cfg.vocab_size.
    const std::vector<std::string> base_vocab = {
        "<unk>", "<s>", "</s>", " ", "Hello", " world", "!", ".", ",", "Qualcomm",
        " Hexagon", " NPU", " accelerates", " lite", "-npu", "-com", " C++", " ABI",
        " models", " fast", " on", " edge", " AI", " devices", " with", " HMX",
        " HVX", " zero", "-copy", " rpcmem", " and", " fusion",
    };
    vocab.reserve(cfg.vocab_size);
    for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
      if (i < base_vocab.size()) {
        vocab.push_back(base_vocab[i]);
      } else {
        vocab.push_back(" tok" + std::to_string(i));
      }
    }
  }
  const uint32_t vocab_size = static_cast<uint32_t>(vocab.size());

  struct RawTensor {
    std::string name;
    uint32_t n_dims = 2;
    uint64_t ne[4] = {1, 1, 1, 1};
    DataType dtype = DataType::F32;
    std::vector<uint8_t> bytes;
    uint64_t rel_offset = 0;
  };

  auto make_matrix = [&](const std::string& name, uint32_t cols, uint32_t rows, DataType dt) {
    RawTensor t;
    t.name = name;
    t.n_dims = 2;
    t.ne[0] = cols;
    t.ne[1] = rows;
    t.dtype = dt;

    const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
    std::normal_distribution<float> dist(0.0f, scale * 0.4f);
    std::vector<float> f32_row(cols);

    const uint64_t row_bytes = ComputeRowBytes(dt, cols);
    t.bytes.resize(static_cast<size_t>(row_bytes * rows));
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        f32_row[c] = dist(rng);
      }
      core::QuantizeRowFromF32(dt, f32_row.data(), t.bytes.data() + r * row_bytes, cols);
    }
    return t;
  };

  auto make_vec = [&](const std::string& name, uint32_t len, float value, bool random_bias) {
    RawTensor t;
    t.name = name;
    t.n_dims = 1;
    t.ne[0] = len;
    t.dtype = DataType::F32;
    t.bytes.resize(len * sizeof(float));
    auto* p = reinterpret_cast<float*>(t.bytes.data());
    if (random_bias) {
      std::normal_distribution<float> dist(0.0f, 0.05f);
      for (uint32_t i = 0; i < len; ++i) {
        p[i] = dist(rng);
      }
    } else {
      for (uint32_t i = 0; i < len; ++i) {
        p[i] = value;
      }
    }
    return t;
  };

  const uint32_t head_dim = cfg.n_embd / cfg.n_heads;
  const uint32_t kv_dim = head_dim * cfg.n_kv_heads;
  const std::string arch = cfg.architecture.empty() ? "llama" : cfg.architecture;

  std::vector<RawTensor> tensors;
  tensors.push_back(make_matrix("token_embd.weight", cfg.n_embd, vocab_size, cfg.weight_type));
  if (!cfg.rope_freqs.empty()) {
    RawTensor rf;
    rf.name = "rope_freqs.weight";
    rf.n_dims = 1;
    rf.ne[0] = cfg.rope_freqs.size();
    rf.dtype = DataType::F32;
    rf.bytes.resize(cfg.rope_freqs.size() * sizeof(float));
    std::memcpy(rf.bytes.data(), cfg.rope_freqs.data(), rf.bytes.size());
    tensors.push_back(std::move(rf));
  }
  for (uint32_t l = 0; l < cfg.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    tensors.push_back(make_vec(p + "attn_norm.weight", cfg.n_embd, 1.0f, false));
    tensors.push_back(make_matrix(p + "attn_q.weight", cfg.n_embd, cfg.n_embd, cfg.weight_type));
    tensors.push_back(make_matrix(p + "attn_k.weight", cfg.n_embd, kv_dim, cfg.weight_type));
    tensors.push_back(make_matrix(p + "attn_v.weight", cfg.n_embd, kv_dim, cfg.weight_type));
    if (cfg.attention_biases) {
      tensors.push_back(make_vec(p + "attn_q.bias", cfg.n_embd, 0.0f, true));
      tensors.push_back(make_vec(p + "attn_k.bias", kv_dim, 0.0f, true));
      tensors.push_back(make_vec(p + "attn_v.bias", kv_dim, 0.0f, true));
    }
    if (cfg.qk_norm) {
      tensors.push_back(make_vec(p + "attn_q_norm.weight", head_dim, 1.0f, false));
      tensors.push_back(make_vec(p + "attn_k_norm.weight", head_dim, 1.0f, false));
    }
    tensors.push_back(make_matrix(p + "attn_output.weight", cfg.n_embd, cfg.n_embd, cfg.weight_type));
    tensors.push_back(make_vec(p + "ffn_norm.weight", cfg.n_embd, 1.0f, false));
    tensors.push_back(make_matrix(p + "ffn_gate.weight", cfg.n_embd, cfg.n_ff, cfg.weight_type));
    tensors.push_back(make_matrix(p + "ffn_up.weight", cfg.n_embd, cfg.n_ff, cfg.weight_type));
    tensors.push_back(make_matrix(p + "ffn_down.weight", cfg.n_ff, cfg.n_embd, cfg.weight_type));
  }
  tensors.push_back(make_vec("output_norm.weight", cfg.n_embd, 1.0f, false));
  if (!cfg.tied_embeddings) {
    tensors.push_back(make_matrix("output.weight", cfg.n_embd, vocab_size, cfg.weight_type));
  }

  constexpr uint64_t kAlign = 32;
  uint64_t cur_off = 0;
  for (auto& t : tensors) {
    t.rel_offset = cur_off;
    cur_off = AlignUpU64(cur_off + static_cast<uint64_t>(t.bytes.size()), kAlign);
  }

  Writer w;
  w.Write<uint32_t>(kGgufMagic);
  w.Write<uint32_t>(kGgufVersionMax);
  w.Write<uint64_t>(static_cast<uint64_t>(tensors.size()));
  w.Write<uint64_t>(0u);  // Patched below with exact n_kv.

  uint64_t n_kv = 0;
  w.WriteKvString("general.architecture", arch);
  ++n_kv;
  w.WriteKvString("general.name", cfg.model_name);
  ++n_kv;
  w.WriteKvU32("general.alignment", static_cast<uint32_t>(kAlign));
  ++n_kv;
  w.WriteKvU32(arch + ".context_length", cfg.context_length);
  ++n_kv;
  w.WriteKvU32(arch + ".embedding_length", cfg.n_embd);
  ++n_kv;
  w.WriteKvU32(arch + ".block_count", cfg.n_layers);
  ++n_kv;
  w.WriteKvU32(arch + ".feed_forward_length", cfg.n_ff);
  ++n_kv;
  w.WriteKvU32(arch + ".attention.head_count", cfg.n_heads);
  ++n_kv;
  w.WriteKvU32(arch + ".attention.head_count_kv", cfg.n_kv_heads);
  ++n_kv;
  w.WriteKvF32(arch + ".attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
  ++n_kv;
  w.WriteKvF32(arch + ".rope.freq_base", cfg.rope_freq_base);
  ++n_kv;
  if (!cfg.rope_scaling_type.empty()) {
    w.WriteKvString(arch + ".rope.scaling.type", cfg.rope_scaling_type);
    ++n_kv;
  }
  if (cfg.sliding_window != 0u) {
    w.WriteKvU32(arch + ".attention.sliding_window", cfg.sliding_window);
    ++n_kv;
  }
  w.WriteKvStringArray("tokenizer.ggml.tokens", vocab);
  ++n_kv;
  w.WriteKvI32("tokenizer.ggml.bos_token_id", cfg.bos_token_id);
  ++n_kv;
  w.WriteKvI32("tokenizer.ggml.eos_token_id", cfg.eos_token_id);
  ++n_kv;

  if (!cfg.chat_template.empty()) {
    w.WriteKvString("tokenizer.chat_template", cfg.chat_template);
    ++n_kv;
  }
  if (!cfg.add_space_prefix) {
    w.WriteKvBool("tokenizer.ggml.add_space_prefix", false);
    ++n_kv;
  }
  if (!cfg.tokenizer_model.empty()) {
    w.WriteKvString("tokenizer.ggml.model", cfg.tokenizer_model);
    ++n_kv;
  }
  if (!cfg.tokenizer_pre.empty()) {
    w.WriteKvString("tokenizer.ggml.pre", cfg.tokenizer_pre);
    ++n_kv;
  }
  if (cfg.add_bos_token >= 0) {
    w.WriteKvBool("tokenizer.ggml.add_bos_token", cfg.add_bos_token != 0);
    ++n_kv;
  }
  if (!cfg.custom_merges.empty()) {
    w.WriteKvStringArray("tokenizer.ggml.merges", cfg.custom_merges);
    ++n_kv;
  }
  if (!cfg.custom_scores.empty()) {
    w.WriteKvF32Array("tokenizer.ggml.scores", cfg.custom_scores);
    ++n_kv;
  }
  if (!cfg.custom_token_types.empty()) {
    w.WriteKvI32Array("tokenizer.ggml.token_type", cfg.custom_token_types);
    ++n_kv;
  }

  for (const auto& t : tensors) {
    w.WriteString(t.name);
    w.Write<uint32_t>(t.n_dims);
    for (uint32_t d = 0; d < t.n_dims; ++d) {
      w.Write<uint64_t>(t.ne[d]);
    }
    w.Write<uint32_t>(ToGgmlType(t.dtype));
    w.Write<uint64_t>(t.rel_offset);
  }

  w.AlignTo(static_cast<size_t>(kAlign));
  const size_t data_start = w.Size();
  for (const auto& t : tensors) {
    const size_t target = data_start + static_cast<size_t>(t.rel_offset);
    while (w.Size() < target) {
      w.Write<uint8_t>(0);
    }
    w.WriteBytes(t.bytes.data(), t.bytes.size());
  }

  std::vector<uint8_t> out = w.Take();
  // Patch exact n_kv at byte offset 16 (magic:4, version:4, n_tensors:8, n_kv:8).
  std::memcpy(out.data() + 16, &n_kv, sizeof(n_kv));
  return out;
}

}  // namespace litenpu::llm
