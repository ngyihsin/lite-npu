#include "llm/importance_matrix.hpp"

#include <cmath>
#include <cstring>
#include <utility>

#include "llm/gguf.hpp"

namespace litenpu::llm {

namespace {

std::vector<float> ReadFloats(const uint8_t* data, size_t n) {
  std::vector<float> values(n);
  if (n != 0u) std::memcpy(values.data(), data, n * sizeof(float));
  return values;
}

bool RemoveSuffix(std::string& text, const std::string& suffix) {
  if (text.size() <= suffix.size() || text.compare(text.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
  text.resize(text.size() - suffix.size());
  return true;
}

// Returns what is wrong, or an empty string.
std::string LoadGguf(const GgufFile& gguf, ImportanceMatrix& out) {
  const auto* datasets = gguf.FindMeta("imatrix.datasets");
  const auto* chunks = gguf.FindMeta("imatrix.chunk_count");
  if (datasets == nullptr || chunks == nullptr || gguf.FindMeta("imatrix.chunk_size") == nullptr) {
    return "is a GGUF file, but not an importance matrix";
  }
  if (const auto* names = datasets->AsStringArray(); names != nullptr && !names->empty()) out.dataset = names->front();
  out.chunks = chunks->AsU32(0);

  for (const GgufTensorInfo& sums : gguf.tensors) {
    std::string name = sums.name;
    if (!RemoveSuffix(name, ".in_sum2")) continue;
    const GgufTensorInfo* counts = gguf.FindTensor(name + ".counts");
    if (counts == nullptr || sums.dtype != DataType::F32 || counts->dtype != DataType::F32) {
      return "has no usable counts for " + name;
    }
    std::vector<float> values = ReadFloats(sums.data_ptr, static_cast<size_t>(sums.byte_size / sizeof(float)));
    const std::vector<float> per_part =
        ReadFloats(counts->data_ptr, static_cast<size_t>(counts->byte_size / sizeof(float)));
    if (values.size() % per_part.size() != 0u) return "has a wrong number of counts for " + name;
    // Models with experts have one count for each expert.
    const size_t columns = values.size() / per_part.size();
    for (size_t i = 0; i < values.size(); ++i) {
      const float count = std::round(per_part[i / columns]);
      values[i] = count > 0.0f ? values[i] / count : 1.0f;
    }
    out.columns[name] = std::move(values);
  }
  return {};
}

// The older format: a count of entries, then for each its name, number of calls and values, then optionally the number
// of chunks and the dataset. Numbers are 32-bit and little-endian.
std::string LoadDat(xpcom::ByteSlice bytes, ImportanceMatrix& out) {
  const std::string kBroken = "is not an importance matrix, or is damaged";
  size_t at = 0;
  const auto read_number = [&](int32_t& value) {
    if (bytes.length - at < sizeof(value)) return false;
    std::memcpy(&value, bytes.data + at, sizeof(value));
    at += sizeof(value);
    return true;
  };
  const auto read_text = [&](std::string& text) {
    int32_t size = 0;
    if (!read_number(size) || size < 0 || bytes.length - at < static_cast<size_t>(size)) return false;
    text.assign(reinterpret_cast<const char*>(bytes.data + at), static_cast<size_t>(size));
    at += static_cast<size_t>(size);
    return true;
  };

  int32_t entries = 0;
  if (!read_number(entries) || entries < 1) return kBroken;
  for (int32_t e = 0; e < entries; ++e) {
    std::string name;
    int32_t calls = 0;
    int32_t count = 0;
    if (!read_text(name) || !read_number(calls) || !read_number(count) || count < 1 ||
        (bytes.length - at) / sizeof(float) < static_cast<size_t>(count)) {
      return kBroken;
    }
    std::vector<float> values = ReadFloats(bytes.data + at, static_cast<size_t>(count));
    at += values.size() * sizeof(float);
    if (calls > 0) {
      for (float& v : values) v /= static_cast<float>(calls);
    }
    out.columns[name] = std::move(values);
  }
  int32_t chunks = 0;
  if (read_number(chunks) && chunks > 0) out.chunks = static_cast<uint32_t>(chunks);
  if (!read_text(out.dataset)) out.dataset.clear();
  return {};
}

std::string Load(const std::string& path, ImportanceMatrix& out) {
  MappedFile file;
  if (xpcom::Failed(file.Open(path))) return "cannot be read";
  const xpcom::ByteSlice bytes = file.Bytes();
  uint32_t magic = 0;
  if (bytes.length >= sizeof(magic)) std::memcpy(&magic, bytes.data, sizeof(magic));
  std::string problem;
  if (magic == kGgufMagic) {
    GgufFile gguf;
    std::string reason;
    if (!ParseGguf(bytes, gguf, &reason)) return "cannot be read: " + reason;
    problem = LoadGguf(gguf, out);
  } else {
    problem = LoadDat(bytes, out);
  }
  if (!problem.empty()) return problem;
  if (out.columns.empty()) return "holds no data";
  for (const auto& [name, values] : out.columns) {
    for (float v : values) {
      if (!std::isfinite(v) || v < 0.0f) return "has a bad value for " + name;
    }
  }
  return {};
}

}  // namespace

bool LoadImportanceMatrix(const std::string& path, ImportanceMatrix& out, std::string* error) {
  out = {};
  const std::string problem = Load(path, out);
  if (problem.empty()) return true;
  if (error != nullptr) *error = path + " " + problem;
  return false;
}

}  // namespace litenpu::llm
