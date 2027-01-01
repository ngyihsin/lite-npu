#include "llm/architecture.hpp"
#include "llm/gguf_quantize.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "core/quant.hpp"
#include "core/thread_pool.hpp"
#include "llm/gguf.hpp"
#include "llm/importance_matrix.hpp"

namespace litenpu::llm {

namespace {

// A type for whole files. K-quants come in mixes (S, M, L) that keep some matrices in a larger type.
enum class Mix : uint32_t {  // values of general.file_type
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q8_0 = 7,
  Q5_0 = 8,
  Q5_1 = 9,
  Q2_K = 10,
  Q3_K_S = 11,
  Q3_K_M = 12,
  Q3_K_L = 13,
  Q4_K_S = 14,
  Q4_K_M = 15,
  Q5_K_S = 16,
  Q5_K_M = 17,
  Q6_K = 18,
  Q2_K_S = 21,
  IQ4_NL = 25,
  IQ4_XS = 30,
  BF16 = 32,
};

struct MixInfo {
  const char* name;
  Mix mix;
  DataType base;
};

constexpr MixInfo kMixes[] = {
    {"Q2_K_S", Mix::Q2_K_S, DataType::Q2_K},    {"Q2_K", Mix::Q2_K, DataType::Q2_K},
    {"Q3_K_S", Mix::Q3_K_S, DataType::Q3_K},    {"Q3_K_M", Mix::Q3_K_M, DataType::Q3_K},
    {"Q3_K_L", Mix::Q3_K_L, DataType::Q3_K},    {"IQ4_XS", Mix::IQ4_XS, DataType::IQ4_XS},
    {"IQ4_NL", Mix::IQ4_NL, DataType::IQ4_NL},  {"Q4_0", Mix::Q4_0, DataType::Q4_0},
    {"Q4_1", Mix::Q4_1, DataType::Q4_1},        {"Q4_K_S", Mix::Q4_K_S, DataType::Q4_K},
    {"Q4_K_M", Mix::Q4_K_M, DataType::Q4_K},    {"Q5_0", Mix::Q5_0, DataType::Q5_0},
    {"Q5_1", Mix::Q5_1, DataType::Q5_1},        {"Q5_K_S", Mix::Q5_K_S, DataType::Q5_K},
    {"Q5_K_M", Mix::Q5_K_M, DataType::Q5_K},    {"Q6_K", Mix::Q6_K, DataType::Q6_K},
    {"Q8_0", Mix::Q8_0, DataType::Q8_0},        {"F16", Mix::F16, DataType::F16},
    {"BF16", Mix::BF16, DataType::BF16},        {"F32", Mix::F32, DataType::F32},
};

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error(message); }

MixInfo FindMix(std::string name) {
  for (char& c : name) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  for (const MixInfo& info : kMixes) {
    if (name == info.name) return info;
  }
  Fail("unknown type " + name + "; use one of: " + QuantizeTypeNames());
}

bool IsQuantized(DataType dt) noexcept { return DataTypeBlockSize(dt) > 1u; }

bool Contains(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

// The layer in a name like blk.12.attn_v.weight, or -1.
int LayerOf(const std::string& name) noexcept {
  int layer = -1;
  return std::sscanf(name.c_str(), "blk.%d.", &layer) == 1 ? layer : -1;
}

// The small matrices of Mamba and RWKV, which llama.cpp keeps as they are too.
bool IsSmallRecurrentWeight(const std::string& name) {
  for (const char* part :
       {"ssm_conv1d", "time_mix_first.weight", "time_mix_w0.weight", "time_mix_w1.weight", "time_mix_w2.weight",
        "time_mix_v0.weight", "time_mix_v1.weight", "time_mix_v2.weight", "time_mix_a0.weight", "time_mix_a1.weight",
        "time_mix_a2.weight", "time_mix_g1.weight", "time_mix_g2.weight", "time_mix_decay_w1.weight",
        "time_mix_decay_w2.weight", "time_mix_lerp_fused.weight"}) {
    if (Contains(name, part)) return true;
  }
  return false;
}

// Only matrices that are multiplied or looked up are converted.
bool IsConverted(const GgufTensorInfo& t) {
  constexpr const char kEnd[] = "weight";
  constexpr size_t kEndSize = sizeof(kEnd) - 1u;
  // Files may store a vector as a matrix with one row, so the rank does not tell.
  const bool is_matrix = t.ne[1] > 1u || t.ne[2] > 1u || t.ne[3] > 1u;
  return is_matrix && t.name.size() >= kEndSize &&
         t.name.compare(t.name.size() - kEndSize, kEndSize, kEnd) == 0 && !Contains(t.name, "_norm.weight") &&
         !Contains(t.name, "ffn_gate_inp.weight") && !IsSmallRecurrentWeight(t.name);
}

struct ModelShape {
  int layers = 0;
  uint32_t heads_per_kv_head = 1;
  bool tied_embeddings = true;
  bool is_70b = false;
  bool falcon = false;
  bool eight_experts = false;  // Mixtral, whose attention is a small part of the file
  bool has_importance = false;
};

ModelShape ReadShape(const GgufFile& gguf) {
  const auto* arch_value = gguf.FindMeta("general.architecture");
  const std::string* arch = arch_value != nullptr ? arch_value->AsString() : nullptr;
  if (arch == nullptr || !IsSupportedArchitecture(*arch) || IsEncoderArchitecture(*arch)) {
    Fail("unsupported model architecture" + (arch != nullptr ? " " + *arch : std::string()));
  }
  const auto number = [&](const char* key, uint32_t otherwise) {
    const auto* v = gguf.FindMeta(*arch + key);
    return v != nullptr ? v->AsU32(otherwise) : otherwise;
  };
  ModelShape shape;
  shape.eight_experts = number(".expert_count", 0) == 8u;
  const uint32_t layers = number(".block_count", 0);
  const uint32_t heads = number(".attention.head_count", 0);
  const uint32_t kv_heads = number(".attention.head_count_kv", heads);
  const bool recurrent = FindArchitecture(*arch)->recurrence != Recurrence::None;  // these have no attention
  if (layers == 0u || layers > 0xFFFFu || (!recurrent && (heads == 0u || kv_heads == 0u))) Fail("missing or bad model metadata");
  shape.layers = static_cast<int>(layers);
  shape.heads_per_kv_head = recurrent ? 1u : heads / kv_heads;
  shape.tied_embeddings = gguf.FindTensor("output.weight") == nullptr;
  shape.is_70b = layers == 80u && (*arch == "llama" || *arch == "qwen2");
  shape.falcon = *arch == "falcon";
  return shape;
}

// The rules of llama_tensor_get_type_impl in llama.cpp, for the types and architectures supported here.
DataType PickType(const MixInfo& info, const std::string& name, const ModelShape& shape) {
  const Mix mix = info.mix;
  const DataType base = info.base;
  const int layer = LayerOf(name);
  const int n = shape.layers;
  const bool more_bits = layer < n / 8 || layer >= 7 * n / 8 || (layer - n / 8) % 3 == 2;

  if (name == "output.weight" || (shape.tied_embeddings && name == "token_embd.weight")) {
    return base == DataType::Q8_0 || shape.falcon ? DataType::Q8_0 : DataType::Q6_K;
  }
  if (shape.eight_experts) {
    for (const char* part : {"attn_v.weight", "attn_qkv.weight", "attn_kv_b.weight", "attn_k.weight"}) {
      if (Contains(name, part)) return DataType::Q8_0;
    }
    if (Contains(name, "attn_output.weight")) {
      const bool more = mix == Mix::Q2_K || mix == Mix::Q3_K_S || mix == Mix::Q3_K_M || mix == Mix::Q4_K_S ||
                        mix == Mix::Q4_K_M || mix == Mix::IQ4_NL || mix == Mix::IQ4_XS;
      return more ? DataType::Q5_K : base;
    }
  }
  if (Contains(name, "attn_v.weight") || Contains(name, "attn_qkv.weight") || Contains(name, "attn_kv_b.weight")) {
    const bool shared = shape.heads_per_kv_head >= 4u;
    DataType type = base;
    if (mix == Mix::Q2_K_S && shared) type = DataType::Q4_K;
    if ((mix == Mix::IQ4_NL || mix == Mix::IQ4_XS) && shared) type = DataType::Q5_K;
    if (mix == Mix::Q2_K) type = shared ? DataType::Q4_K : DataType::Q3_K;
    if (mix == Mix::Q3_K_M) type = layer < 2 ? DataType::Q5_K : DataType::Q4_K;
    if (mix == Mix::Q3_K_L) type = DataType::Q5_K;
    if ((mix == Mix::Q4_K_M || mix == Mix::Q5_K_M) && more_bits) type = DataType::Q6_K;
    if (mix == Mix::Q4_K_S && layer < 4) type = DataType::Q5_K;
    if (shape.is_70b && (type == DataType::Q3_K || type == DataType::Q4_K)) type = DataType::Q5_K;
    return type;
  }
  if (Contains(name, "ffn_down")) {
    if (mix == Mix::Q2_K) return DataType::Q3_K;
    if (mix == Mix::Q3_K_M) {
      if (layer < n / 16) return DataType::Q5_K;
      return shape.falcon && !more_bits ? DataType::Q3_K : DataType::Q4_K;
    }
    if (mix == Mix::Q3_K_L) return shape.falcon ? DataType::Q4_K : DataType::Q5_K;
    if (mix == Mix::Q4_K_M && shape.falcon) {
      if (layer < n / 16) return DataType::Q6_K;
      return more_bits ? DataType::Q5_K : DataType::Q4_K;
    }
    if ((mix == Mix::Q4_K_M || mix == Mix::Q5_K_M) && more_bits) return DataType::Q6_K;
    if (layer < n / 8) {
      if (mix == Mix::Q4_K_S) return shape.falcon ? DataType::Q4_K : DataType::Q5_K;
      if (mix == Mix::Q2_K_S) return DataType::Q4_K;
      if ((mix == Mix::IQ4_NL || mix == Mix::IQ4_XS) && !shape.has_importance) return DataType::Q5_K;
      if (mix == Mix::Q4_0 && shape.has_importance) return DataType::Q4_1;
      if (mix == Mix::Q5_0 && shape.has_importance) return DataType::Q5_1;
    }
    return base;
  }
  if (Contains(name, "attn_output.weight")) {
    if (shape.falcon) return mix == Mix::Q3_K_L ? DataType::Q4_K : base;
    if (mix == Mix::Q2_K) return DataType::Q3_K;
    if (mix == Mix::Q3_K_M) return DataType::Q4_K;
    if (mix == Mix::Q3_K_L) return DataType::Q5_K;
  }
  return base;
}

// The type itself if rows of cols weights can hold it, or else the closest one that fits.
DataType FitToRow(DataType type, uint64_t cols) noexcept {
  const auto fits = [cols](DataType dt) { return cols % DataTypeBlockSize(dt) == 0u; };
  if (fits(type)) return type;
  DataType smaller_blocks = DataType::F16;
  if (type == DataType::Q2_K || type == DataType::Q3_K) smaller_blocks = DataType::Q4_0;
  if (type == DataType::IQ4_XS) smaller_blocks = DataType::IQ4_NL;
  if (type == DataType::Q4_K) smaller_blocks = DataType::Q5_0;
  if (type == DataType::Q5_K) smaller_blocks = DataType::Q5_1;
  if (type == DataType::Q6_K) smaller_blocks = DataType::Q8_0;
  return fits(smaller_blocks) ? smaller_blocks : DataType::F16;
}

struct PlannedTensor {
  const GgufTensorInfo* source = nullptr;
  DataType type = DataType::F32;
  uint64_t bytes = 0;
  bool fallback = false;
  const std::vector<float>* importance = nullptr;  // for all columns of the first expert, then of the next one
};

std::vector<PlannedTensor> PlanTensors(const GgufFile& gguf,
                                       const MixInfo& mix,
                                       const ImportanceMatrix& importance,
                                       const QuantizeOptions& options) {
  ModelShape shape = ReadShape(gguf);
  shape.has_importance = !importance.columns.empty();
  std::vector<PlannedTensor> plan;
  plan.reserve(gguf.tensors.size());
  for (const GgufTensorInfo& t : gguf.tensors) {
    PlannedTensor p;
    p.source = &t;
    p.type = t.dtype;
    if (IsConverted(t)) {
      DataType wanted = mix.base;
      if (IsQuantized(wanted) && !options.pure) wanted = PickType(mix, t.name, shape);
      p.type = FitToRow(wanted, t.ne[0]);
      p.fallback = p.type != wanted;
    }
    if (p.type != t.dtype && IsQuantized(t.dtype) && !options.allow_requantize) {
      Fail(t.name + " is already quantized (" + DataTypeName(t.dtype) +
           "). Start from an F16, BF16 or F32 model, or allow requantizing, which loses quality");
    }
    if (p.type != t.dtype && IsQuantized(p.type)) {
      const bool is_embedding = t.name == "token_embd.weight";
      if (const auto found = importance.columns.find(t.name); found != importance.columns.end()) {
        const uint64_t columns = t.ne[0] * t.ne[2];
        if (found->second.size() == columns) {
          p.importance = &found->second;
        } else if (!is_embedding) {
          Fail("the importance matrix belongs to another model: " + t.name + " has " + std::to_string(columns) +
               " columns, not " + std::to_string(found->second.size()));
        }
      }
      if (mix.mix == Mix::Q2_K_S && p.type == DataType::Q2_K && p.importance == nullptr && !is_embedding) {
        Fail(shape.has_importance ? "the importance matrix has no data for " + t.name
                                  : std::string("Q2_K_S needs an importance matrix"));
      }
    }
    p.bytes = p.type == t.dtype ? t.byte_size : ComputeTensorBytes(p.type, t.ne);
    plan.push_back(p);
  }
  // By layer, then by name, with the tensors outside the layers first.
  std::sort(plan.begin(), plan.end(), [](const PlannedTensor& a, const PlannedTensor& b) {
    const int layer_a = LayerOf(a.source->name);
    const int layer_b = LayerOf(b.source->name);
    return layer_a != layer_b ? layer_a < layer_b : a.source->name < b.source->name;
  });
  return plan;
}

uint64_t AlignUp(uint64_t value, uint64_t alignment) noexcept {
  return (value + alignment - 1u) / alignment * alignment;
}

// The last part of a path, cut to the length that llama-quantize stores.
std::string FileNameForMetadata(const std::string& path) {
  return std::filesystem::path(path).filename().string().substr(0, 127);
}

std::string BuildHeader(const GgufFile& gguf,
                        const std::vector<PlannedTensor>& plan,
                        Mix mix,
                        const ImportanceMatrix& importance,
                        const std::string& importance_path) {
  std::string kvs;
  uint64_t n_kvs = 0;
  const auto put = [](std::string& to, auto value) { to.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
  const auto put_string = [&](std::string& to, const std::string& text) {
    put(to, static_cast<uint64_t>(text.size()));
    to += text;
  };
  const std::string kVersionKey = "general.quantization_version";
  const std::string kFileTypeKey = "general.file_type";
  const std::string kImportanceFileKey = "quantize.imatrix.file";
  const std::string kImportanceDatasetKey = "quantize.imatrix.dataset";
  const std::string kImportanceEntriesKey = "quantize.imatrix.entries_count";
  const std::string kImportanceChunksKey = "quantize.imatrix.chunks_count";
  const bool has_importance = !importance.columns.empty();
  for (const GgufRawKv& kv : gguf.raw_kvs) {
    if (kv.key == kVersionKey || kv.key == kFileTypeKey || kv.key == "split.no" || kv.key == "split.count" ||
        kv.key == "split.tensors.count") {
      continue;
    }
    if (has_importance && (kv.key == kImportanceFileKey || (kv.key == kImportanceDatasetKey && !importance.dataset.empty()) ||
                           kv.key == kImportanceEntriesKey || (kv.key == kImportanceChunksKey && importance.chunks != 0u))) {
      continue;
    }
    kvs.append(reinterpret_cast<const char*>(kv.encoded.data), kv.encoded.length);
    ++n_kvs;
  }
  constexpr uint32_t kTypeUint32 = 4;
  constexpr uint32_t kTypeString = 8;
  constexpr uint32_t kQuantizationVersion = 2;
  const auto put_number = [&](const std::string& key, uint32_t value) {
    put_string(kvs, key);
    put(kvs, kTypeUint32);
    put(kvs, value);
    ++n_kvs;
  };
  put_number(kVersionKey, kQuantizationVersion);
  put_number(kFileTypeKey, static_cast<uint32_t>(mix));
  const auto put_text = [&](const std::string& key, const std::string& value) {
    put_string(kvs, key);
    put(kvs, kTypeString);
    put_string(kvs, value);
    ++n_kvs;
  };
  if (has_importance) {
    put_text(kImportanceFileKey, FileNameForMetadata(importance_path));
    if (!importance.dataset.empty()) put_text(kImportanceDatasetKey, FileNameForMetadata(importance.dataset));
    put_number(kImportanceEntriesKey, static_cast<uint32_t>(importance.columns.size()));
    if (importance.chunks != 0u) put_number(kImportanceChunksKey, importance.chunks);
  }

  std::string header = "GGUF";
  put(header, uint32_t{3});
  put(header, static_cast<uint64_t>(plan.size()));
  put(header, n_kvs);
  header += kvs;
  uint64_t offset = 0;
  for (const PlannedTensor& p : plan) {
    put_string(header, p.source->name);
    put(header, p.source->n_dims);
    for (uint32_t d = 0; d < p.source->n_dims; ++d) put(header, p.source->ne[d]);
    put(header, GgmlTypeOf(p.type));
    put(header, offset);
    offset = AlignUp(offset + p.bytes, gguf.alignment);
  }
  header.resize(static_cast<size_t>(AlignUp(header.size(), gguf.alignment)), '\0');
  return header;
}

// Converts a tensor some rows at a time, so that memory use does not depend on its size.
void WriteConverted(const PlannedTensor& p, core::ThreadPool& pool, std::ofstream& out) {
  const GgufTensorInfo& t = *p.source;
  const auto cols = static_cast<size_t>(t.ne[0]);
  const uint64_t rows = t.ne[1] * t.ne[2] * t.ne[3];
  const size_t bytes_in = static_cast<size_t>(ComputeRowBytes(t.dtype, cols));
  const size_t bytes_out = static_cast<size_t>(ComputeRowBytes(p.type, cols));
  constexpr uint64_t kWeightsAtOnce = 1u << 23;
  const uint64_t rows_at_once = std::clamp<uint64_t>(kWeightsAtOnce / cols, 1u, rows);
  const float* importance = p.importance != nullptr ? p.importance->data() : nullptr;
  std::vector<uint8_t> converted(static_cast<size_t>(rows_at_once) * bytes_out);

  for (uint64_t first = 0; first < rows; first += rows_at_once) {
    const auto n = static_cast<size_t>(std::min(rows_at_once, rows - first));
    const uint8_t* source = t.data_ptr + first * bytes_in;
    std::atomic<bool> finite{true};
    std::atomic<bool> encoded{true};
    const size_t min_chunk = std::max<size_t>(1u, 16384u / cols);
    core::ParallelFor(&pool, n, min_chunk, [&](size_t begin, size_t end) {
      std::vector<float> row(cols);
      for (size_t r = begin; r < end; ++r) {
        core::DequantizeRowToF32(t.dtype, source + r * bytes_in, row.data(), cols);
        if (!std::all_of(row.begin(), row.end(), [](float v) { return std::isfinite(v); })) finite = false;
        if (!finite) return;
        const uint64_t expert = (first + r) / t.ne[1] % t.ne[2];
        const float* of_row = importance != nullptr ? importance + expert * cols : nullptr;
        if (!core::QuantizeRowWithImportance(p.type, row.data(), of_row, converted.data() + r * bytes_out, cols)) {
          encoded = false;
        }
      }
    });
    if (!finite) Fail(t.name + " contains a value that is not a finite number");
    if (!encoded) Fail(std::string("cannot write type ") + DataTypeName(p.type));
    out.write(reinterpret_cast<const char*>(converted.data()), static_cast<std::streamsize>(n * bytes_out));
  }
}

// Removes the unfinished output file, unless it was given its final name.
struct TemporaryFile {
  std::filesystem::path path;
  ~TemporaryFile() {
    std::error_code ignored;
    if (!path.empty()) std::filesystem::remove(path, ignored);
  }
};

void Quantize(const QuantizeOptions& options) {
  namespace fs = std::filesystem;
  const MixInfo mix = FindMix(options.type);
  if (options.output.empty()) Fail("no output file given");

  GgufFile gguf;
  std::vector<xpcom::ComPtr<MappedFileBuffer>> files;
  const xpcom::Result opened = OpenGgufFiles(options.input, gguf, files);
  if (opened == xpcom::Result::ErrNotFound) Fail("cannot find " + options.input + " or one of its parts");
  if (xpcom::Failed(opened)) Fail(options.input + " is not a GGUF model that can be read");

  ImportanceMatrix importance;
  std::string reason;
  if (!options.imatrix.empty() && !LoadImportanceMatrix(options.imatrix, importance, &reason)) Fail(reason);

  const std::vector<PlannedTensor> plan = PlanTensors(gguf, mix, importance, options);
  const std::string header = BuildHeader(gguf, plan, mix.mix, importance, options.imatrix);

  // The inputs stay mapped while the output is written, so it goes to another file first.
  std::error_code not_there;
  if (fs::equivalent(options.input, options.output + ".tmp", not_there)) Fail("the input is the temporary output file");
  TemporaryFile temporary{options.output + ".tmp"};
  std::ofstream out(temporary.path, std::ios::binary | std::ios::trunc);
  if (!out) {
    temporary.path.clear();
    Fail("cannot write to " + options.output + ".tmp");
  }
  out.write(header.data(), static_cast<std::streamsize>(header.size()));

  core::ThreadPool pool(options.threads);
  for (size_t i = 0; i < plan.size(); ++i) {
    const PlannedTensor& p = plan[i];
    if (options.on_tensor) {
      options.on_tensor({i, plan.size(), p.source->name, p.source->dtype, p.type, p.source->byte_size, p.bytes, p.fallback,
                         p.importance != nullptr});
    }
    if (p.type == p.source->dtype) {
      out.write(reinterpret_cast<const char*>(p.source->data_ptr), static_cast<std::streamsize>(p.bytes));
    } else {
      WriteConverted(p, pool, out);
    }
    const std::string padding(static_cast<size_t>(AlignUp(p.bytes, gguf.alignment) - p.bytes), '\0');
    out.write(padding.data(), static_cast<std::streamsize>(padding.size()));
    if (!out) Fail("writing to " + options.output + ".tmp failed; is the disk full?");
  }
  out.close();
  if (!out) Fail("writing to " + options.output + ".tmp failed; is the disk full?");

  for (auto& file : files) file.Reset();  // Windows cannot replace a mapped file
  std::error_code failed;
  fs::rename(temporary.path, options.output, failed);
  if (failed) Fail("cannot replace " + options.output + ": " + failed.message());
  temporary.path.clear();
}

}  // namespace

std::string QuantizeTypeNames() {
  std::string names;
  for (const MixInfo& info : kMixes) {
    if (!names.empty()) names += ' ';
    names += info.name;
  }
  return names;
}

std::string FileTypeName(uint32_t file_type) {
  for (const MixInfo& info : kMixes) {
    if (static_cast<uint32_t>(info.mix) == file_type) return info.name;
  }
  return {};
}

bool QuantizeGguf(const QuantizeOptions& options, std::string* error) {
  try {
    Quantize(options);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

}  // namespace litenpu::llm
