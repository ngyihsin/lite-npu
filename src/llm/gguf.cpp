#include "llm/gguf.hpp"

#include <cmath>
#include <cstring>
#include <random>

#include "core/quant.hpp"

namespace litenpu::llm {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" little-endian
constexpr uint32_t kGgufVersion = 3u;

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
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_I32 = 26,
  GGML_TYPE_BF16 = 30,
};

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
    case GGML_TYPE_Q8_0:
      out = DataType::Q8_0;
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
    case DataType::Q8_0:
      return GGML_TYPE_Q8_0;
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
    if (!Read(len) || len > size_ - pos_) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0) {
      std::memcpy(out.data(), data_ + pos_, static_cast<size_t>(len));
      pos_ += static_cast<size_t>(len);
    }
    return true;
  }

  bool SkipValue(uint32_t vtype) {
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
        return Read(len) && Skip(static_cast<size_t>(len));
      }
      case GGUF_TYPE_ARRAY: {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!Read(elem_type) || !Read(count)) return false;
        for (uint64_t i = 0; i < count; ++i) {
          if (!SkipValue(elem_type)) return false;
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

uint64_t AlignUpU64(uint64_t value, uint64_t align) noexcept {
  if (align <= 1) return value;
  return ((value + align - 1u) / align) * align;
}

}  // namespace

uint32_t GgufMetadataValue::AsU32(uint32_t def) const noexcept {
  if (const auto* p = std::get_if<uint32_t>(&value)) return *p;
  if (const auto* p = std::get_if<int32_t>(&value)) return static_cast<uint32_t>(*p);
  if (const auto* p = std::get_if<uint64_t>(&value)) return static_cast<uint32_t>(*p);
  return def;
}

int32_t GgufMetadataValue::AsI32(int32_t def) const noexcept {
  if (const auto* p = std::get_if<int32_t>(&value)) return *p;
  if (const auto* p = std::get_if<uint32_t>(&value)) return static_cast<int32_t>(*p);
  return def;
}

float GgufMetadataValue::AsF32(float def) const noexcept {
  if (const auto* p = std::get_if<float>(&value)) return *p;
  if (const auto* p = std::get_if<double>(&value)) return static_cast<float>(*p);
  return def;
}

const std::string* GgufMetadataValue::AsString() const noexcept {
  return std::get_if<std::string>(&value);
}

const std::vector<std::string>* GgufMetadataValue::AsStringArray() const noexcept {
  return std::get_if<std::vector<std::string>>(&value);
}

const GgufMetadataValue* GgufFile::FindMeta(const std::string& key) const {
  auto it = metadata.find(key);
  return it != metadata.end() ? &it->second : nullptr;
}

const GgufTensorInfo* GgufFile::FindTensor(const std::string& name) const {
  auto it = tensor_index.find(name);
  return it != tensor_index.end() ? &tensors[it->second] : nullptr;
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
  if (version != kGgufVersion) {
    return fail("Unsupported GGUF version (expected v3)");
  }

  out = GgufFile{};
  out.version = version;

  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vtype = 0;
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
        if (elem_type == GGUF_TYPE_STRING) {
          std::vector<std::string> arr;
          arr.reserve(static_cast<size_t>(count));
          for (uint64_t j = 0; j < count; ++j) {
            std::string s;
            if (!r.ReadString(s)) return fail("Failed to read GGUF string array element");
            arr.push_back(std::move(s));
          }
          mv.value = std::move(arr);
        } else if (elem_type == GGUF_TYPE_INT32) {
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
            if (!r.SkipValue(elem_type)) return fail("Failed to skip GGUF array element");
          }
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
    out.metadata[std::move(key)] = std::move(mv);
  }

  if (const auto* align_mv = out.FindMeta("general.alignment")) {
    const uint32_t a = align_mv->AsU32(32);
    if (a > 0) out.alignment = a;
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
    }
    uint32_t ggml_type = 0;
    if (!r.Read(ggml_type) || !r.Read(ti.relative_offset)) {
      return fail("Failed to read GGUF tensor type/offset");
    }
    if (!MapGgmlType(ggml_type, ti.dtype)) {
      return fail("Unsupported GGUF tensor quantization type");
    }
    ti.byte_size = ComputeTensorBytes(ti.dtype, ti.ne);
    out.tensor_index[ti.name] = out.tensors.size();
    out.tensors.push_back(std::move(ti));
  }

  out.data_offset = AlignUpU64(static_cast<uint64_t>(r.Pos()), out.alignment);
  if (out.data_offset > bytes.length) {
    return fail("GGUF data section out of bounds");
  }

  for (auto& ti : out.tensors) {
    const uint64_t abs_off = out.data_offset + ti.relative_offset;
    if (abs_off > bytes.length || ti.byte_size > bytes.length - abs_off) {
      return fail("GGUF tensor payload out of bounds");
    }
    ti.data_ptr = bytes.data + abs_off;
  }

  return true;
}

std::vector<uint8_t> BuildSyntheticLlamaGguf(const SyntheticLlamaConfig& cfg) {
  std::mt19937 rng(static_cast<uint32_t>(cfg.seed));

  // Build readable vocabulary tokens up to cfg.vocab_size.
  const std::vector<std::string> base_vocab = {
      "<unk>", "<s>", "</s>", " ", "Hello", " world", "!", ".", ",", "Qualcomm",
      " Hexagon", " NPU", " accelerates", " lite", "-npu", "-com", " C++", " ABI",
      " models", " fast", " on", " edge", " AI", " devices", " with", " HMX",
      " HVX", " zero", "-copy", " rpcmem", " and", " fusion",
  };
  std::vector<std::string> vocab;
  vocab.reserve(cfg.vocab_size);
  for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
    if (i < base_vocab.size()) {
      vocab.push_back(base_vocab[i]);
    } else {
      vocab.push_back(" tok" + std::to_string(i));
    }
  }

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

  auto make_norm = [&](const std::string& name, uint32_t len) {
    RawTensor t;
    t.name = name;
    t.n_dims = 1;
    t.ne[0] = len;
    t.dtype = DataType::F32;
    t.bytes.resize(len * sizeof(float));
    auto* p = reinterpret_cast<float*>(t.bytes.data());
    for (uint32_t i = 0; i < len; ++i) {
      p[i] = 1.0f;
    }
    return t;
  };

  const uint32_t head_dim = cfg.n_embd / cfg.n_heads;
  const uint32_t kv_dim = head_dim * cfg.n_kv_heads;

  std::vector<RawTensor> tensors;
  tensors.push_back(make_matrix("token_embd.weight", cfg.n_embd, cfg.vocab_size, cfg.weight_type));
  for (uint32_t l = 0; l < cfg.n_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    tensors.push_back(make_norm(p + "attn_norm.weight", cfg.n_embd));
    tensors.push_back(make_matrix(p + "attn_q.weight", cfg.n_embd, cfg.n_embd, cfg.weight_type));
    tensors.push_back(make_matrix(p + "attn_k.weight", cfg.n_embd, kv_dim, cfg.weight_type));
    tensors.push_back(make_matrix(p + "attn_v.weight", cfg.n_embd, kv_dim, cfg.weight_type));
    tensors.push_back(make_matrix(p + "attn_output.weight", cfg.n_embd, cfg.n_embd, cfg.weight_type));
    tensors.push_back(make_norm(p + "ffn_norm.weight", cfg.n_embd));
    tensors.push_back(make_matrix(p + "ffn_gate.weight", cfg.n_embd, cfg.n_ff, cfg.weight_type));
    tensors.push_back(make_matrix(p + "ffn_up.weight", cfg.n_embd, cfg.n_ff, cfg.weight_type));
    tensors.push_back(make_matrix(p + "ffn_down.weight", cfg.n_ff, cfg.n_embd, cfg.weight_type));
  }
  tensors.push_back(make_norm("output_norm.weight", cfg.n_embd));
  tensors.push_back(make_matrix("output.weight", cfg.n_embd, cfg.vocab_size, cfg.weight_type));

  constexpr uint64_t kAlign = 32;
  uint64_t cur_off = 0;
  for (auto& t : tensors) {
    t.rel_offset = cur_off;
    cur_off = AlignUpU64(cur_off + static_cast<uint64_t>(t.bytes.size()), kAlign);
  }

  Writer w;
  w.Write<uint32_t>(kGgufMagic);
  w.Write<uint32_t>(kGgufVersion);
  w.Write<uint64_t>(static_cast<uint64_t>(tensors.size()));
  w.Write<uint64_t>(13u);  // number of metadata KV entries below

  w.WriteKvString("general.architecture", "llama");
  w.WriteKvString("general.name", cfg.model_name);
  w.WriteKvU32("general.alignment", static_cast<uint32_t>(kAlign));
  w.WriteKvU32("llama.context_length", cfg.context_length);
  w.WriteKvU32("llama.embedding_length", cfg.n_embd);
  w.WriteKvU32("llama.block_count", cfg.n_layers);
  w.WriteKvU32("llama.feed_forward_length", cfg.n_ff);
  w.WriteKvU32("llama.attention.head_count", cfg.n_heads);
  w.WriteKvU32("llama.attention.head_count_kv", cfg.n_kv_heads);
  w.WriteKvF32("llama.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
  w.WriteKvF32("llama.rope.freq_base", cfg.rope_freq_base);
  w.WriteKvStringArray("tokenizer.ggml.tokens", vocab);
  w.WriteKvI32("tokenizer.ggml.bos_token_id", 1);
  // Wait: recount KV entries above -> actually 13 + eos_token_id = 14! Let's fix header count cleanly.
  w.WriteKvI32("tokenizer.ggml.eos_token_id", 2);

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
  // Patch exact n_kv = 14 at byte offset 16 (magic:4, version:4, n_tensors:8, n_kv:8).
  const uint64_t exact_n_kv = 14u;
  std::memcpy(out.data() + 16, &exact_n_kv, sizeof(exact_n_kv));
  return out;
}

}  // namespace litenpu::llm
