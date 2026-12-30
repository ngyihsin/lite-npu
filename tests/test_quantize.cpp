#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "core/quant.hpp"
#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"
#include "llm/gguf_quantize.hpp"
#include "test_harness.hpp"

using namespace litenpu;

namespace {

namespace fs = std::filesystem;

// A folder that is removed at the end of the test.
struct TempFolder {
  fs::path path;
  explicit TempFolder(const std::string& name) : path(fs::temp_directory_path() / (name + std::to_string(std::random_device{}()))) {
    fs::create_directories(path);
  }
  ~TempFolder() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
  std::string File(const char* name) const { return (path / name).string(); }
};

void WriteFile(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Rows of 256 weights, the shortest that K-quants can hold.
llm::SyntheticLlamaConfig WideModel(uint32_t layers) {
  llm::SyntheticLlamaConfig cfg{};
  cfg.n_layers = layers;
  cfg.n_embd = 256;
  cfg.n_ff = 256;
  cfg.weight_type = DataType::F32;
  return cfg;
}

llm::QuantizeOptions Options(const std::string& in, const std::string& out, const char* type) {
  llm::QuantizeOptions options;
  options.input = in;
  options.output = out;
  options.type = type;
  options.threads = 2;
  return options;
}

struct Parsed {
  std::vector<uint8_t> bytes;
  llm::GgufFile gguf;
  const llm::GgufTensorInfo* Find(const std::string& name) const {
    const auto it = gguf.tensor_index.find(name);
    return it == gguf.tensor_index.end() ? nullptr : &gguf.tensors[it->second];
  }
  DataType TypeOf(const std::string& name) const {
    const auto* t = Find(name);
    return t != nullptr ? t->dtype : DataType::I32;
  }
};

bool Parse(const std::string& path, Parsed& out) {
  out.bytes = ReadFile(path);
  return llm::ParseGguf(xpcom::ByteSlice(out.bytes.data(), out.bytes.size()), out.gguf);
}

std::vector<float> Values(const llm::GgufTensorInfo& t) {
  const auto cols = static_cast<size_t>(t.ne[0]);
  const auto rows = static_cast<size_t>(t.ne[1]);
  const auto row_bytes = static_cast<size_t>(ComputeRowBytes(t.dtype, cols));
  std::vector<float> values(cols * rows);
  for (size_t r = 0; r < rows; ++r) core::DequantizeRowToF32(t.dtype, t.data_ptr + r * row_bytes, &values[r * cols], cols);
  return values;
}

size_t Find(const std::vector<uint8_t>& bytes, const std::string& text) {
  return std::string(bytes.begin(), bytes.end()).find(text);
}

}  // namespace

TEST_CASE(EveryTypeKeepsMetadataAndValues) {
  const TempFolder folder("litenpu_test_quantize_types_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  WriteFile(in, llm::BuildSyntheticLlamaGguf(WideModel(1)));
  Parsed source;
  ASSERT_TRUE(Parse(in, source));

  const struct {
    const char* type;
    uint32_t file_type;
    double max_error;  // root mean square, relative to the values
  } cases[] = {{"F32", 0, 0.0},      {"F16", 1, 0.001},    {"BF16", 32, 0.005},   {"Q8_0", 7, 0.01},
               {"Q6_K", 18, 0.03},   {"Q5_K_M", 17, 0.05}, {"Q5_K_S", 16, 0.05},  {"Q5_0", 8, 0.06},
               {"Q5_1", 9, 0.05},    {"Q4_K_M", 15, 0.09}, {"q4_k_s", 14, 0.09},  {"Q4_0", 2, 0.12},
               {"Q4_1", 3, 0.1},     {"Q3_K_L", 13, 0.17}, {"Q3_K_M", 12, 0.17},  {"Q3_K_S", 11, 0.17},
               {"Q2_K", 10, 0.33}};
  for (const auto& c : cases) {
    std::string error;
    size_t reports = 0;
    llm::QuantizeOptions options = Options(in, out, c.type);
    options.on_tensor = [&](const llm::QuantizeTensorReport& t) { reports += t.index == reports ? 1u : 1000u; };
    if (!llm::QuantizeGguf(options, &error)) std::fprintf(stderr, "  %s: %s\n", c.type, error.c_str());
    Parsed result;
    ASSERT_TRUE(Parse(out, result));
    EXPECT_EQ(reports, source.gguf.tensors.size());
    ASSERT_TRUE(result.gguf.tensors.size() == source.gguf.tensors.size());

    // All entries in the same order, then the two new ones.
    ASSERT_TRUE(result.gguf.raw_kvs.size() == source.gguf.raw_kvs.size() + 2u);
    for (size_t i = 0; i < source.gguf.raw_kvs.size(); ++i) {
      const auto& a = source.gguf.raw_kvs[i].encoded;
      const auto& b = result.gguf.raw_kvs[i].encoded;
      EXPECT_TRUE(a.length == b.length && std::memcmp(a.data, b.data, a.length) == 0);
    }
    const auto file_type = result.gguf.metadata.find("general.file_type");
    ASSERT_TRUE(file_type != result.gguf.metadata.end());
    EXPECT_EQ(std::get<uint32_t>(file_type->second.value), c.file_type);

    double squared_error = 0.0;
    double squared = 0.0;
    for (const auto& t : source.gguf.tensors) {
      const auto* q = result.Find(t.name);
      ASSERT_TRUE(q != nullptr);
      if (t.ne[1] == 1u) EXPECT_EQ(q->dtype, t.dtype);
      const std::vector<float> before = Values(t);
      const std::vector<float> after = Values(*q);
      ASSERT_TRUE(before.size() == after.size());
      if (t.ne[1] == 1u) {
        EXPECT_TRUE(before == after);
        continue;
      }
      for (size_t i = 0; i < before.size(); ++i) {
        squared_error += std::pow(static_cast<double>(before[i]) - after[i], 2);
        squared += std::pow(static_cast<double>(before[i]), 2);
      }
    }
    const double relative = std::sqrt(squared_error / squared);
    if (relative > c.max_error) std::fprintf(stderr, "  %s: error %f\n", c.type, relative);
    EXPECT_TRUE(relative <= c.max_error);
  }
}

TEST_CASE(MixesUseLargerTypesForSensitiveMatrices) {
  const TempFolder folder("litenpu_test_quantize_mix_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  WriteFile(in, llm::BuildSyntheticLlamaGguf(WideModel(8)));

  Parsed q;
  ASSERT_TRUE(llm::QuantizeGguf(Options(in, out, "Q4_K_M"), nullptr) && Parse(out, q));
  EXPECT_EQ(q.TypeOf("output.weight"), DataType::Q6_K);
  EXPECT_EQ(q.TypeOf("token_embd.weight"), DataType::Q4_K);
  for (int layer = 0; layer < 8; ++layer) {
    const std::string block = "blk." + std::to_string(layer) + ".";
    // The first and last eighth, and every third layer between.
    const bool larger = layer == 0 || layer == 3 || layer == 6 || layer == 7;
    EXPECT_EQ(q.TypeOf(block + "attn_v.weight"), larger ? DataType::Q6_K : DataType::Q4_K);
    EXPECT_EQ(q.TypeOf(block + "ffn_down.weight"), larger ? DataType::Q6_K : DataType::Q4_K);
    EXPECT_EQ(q.TypeOf(block + "attn_q.weight"), DataType::Q4_K);
    EXPECT_EQ(q.TypeOf(block + "attn_norm.weight"), DataType::F32);
  }

  llm::QuantizeOptions pure = Options(in, out, "Q4_K_M");
  pure.pure = true;
  Parsed p;
  ASSERT_TRUE(llm::QuantizeGguf(pure, nullptr) && Parse(out, p));
  EXPECT_EQ(p.TypeOf("output.weight"), DataType::Q4_K);
  EXPECT_EQ(p.TypeOf("blk.0.ffn_down.weight"), DataType::Q4_K);

  // The same matrix is used for input and output.
  llm::SyntheticLlamaConfig tied = WideModel(3);
  tied.tied_embeddings = true;
  WriteFile(in, llm::BuildSyntheticLlamaGguf(tied));
  Parsed t;
  ASSERT_TRUE(llm::QuantizeGguf(Options(in, out, "Q3_K_M"), nullptr) && Parse(out, t));
  EXPECT_EQ(t.TypeOf("token_embd.weight"), DataType::Q6_K);
  EXPECT_EQ(t.TypeOf("blk.1.attn_v.weight"), DataType::Q5_K);
  EXPECT_EQ(t.TypeOf("blk.2.attn_v.weight"), DataType::Q4_K);
}

TEST_CASE(ShortRowsAndVectorsStayValid) {
  const TempFolder folder("litenpu_test_quantize_short_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  llm::SyntheticLlamaConfig cfg{};  // rows of 64 and 128 weights: too short for K-quants
  cfg.weight_type = DataType::F16;
  cfg.rope_freqs.assign(8, 1.5f);
  std::vector<uint8_t> bytes = llm::BuildSyntheticLlamaGguf(cfg);

  // Store the frequencies with rank 2, as some programs do: [8, 1] instead of [8]. The header grows by 8 bytes.
  const std::string name = "rope_freqs.weight";
  const size_t at = Find(bytes, name) + name.size();
  bytes[at] = 2;
  bytes.insert(bytes.begin() + static_cast<std::ptrdiff_t>(at) + 12, {1, 0, 0, 0, 0, 0, 0, 0});
  llm::GgufFile header;
  // Drop 8 bytes of padding again, or add 24.
  const bool had_room = llm::ParseGguf(xpcom::ByteSlice(bytes.data(), bytes.size()), header);
  ASSERT_TRUE(had_room);
  const auto data_at = static_cast<size_t>(header.data_offset);
  size_t old_data_at = 0;
  {
    const std::vector<uint8_t> original = llm::BuildSyntheticLlamaGguf(cfg);
    llm::GgufFile parsed;
    ASSERT_TRUE(llm::ParseGguf(xpcom::ByteSlice(original.data(), original.size()), parsed));
    old_data_at = static_cast<size_t>(parsed.data_offset) + 8u;
  }
  if (data_at < old_data_at) {
    bytes.erase(bytes.begin() + static_cast<std::ptrdiff_t>(data_at), bytes.begin() + static_cast<std::ptrdiff_t>(old_data_at));
  } else {
    bytes.insert(bytes.begin() + static_cast<std::ptrdiff_t>(old_data_at), data_at - old_data_at, 0);
  }
  WriteFile(in, bytes);

  size_t fallbacks = 0;
  llm::QuantizeOptions options = Options(in, out, "Q4_K_M");
  options.on_tensor = [&](const llm::QuantizeTensorReport& t) { fallbacks += t.fallback ? 1u : 0u; };
  Parsed q;
  ASSERT_TRUE(llm::QuantizeGguf(options, nullptr) && Parse(out, q));
  EXPECT_EQ(fallbacks, size_t{16});
  EXPECT_EQ(q.TypeOf("output.weight"), DataType::Q8_0);
  EXPECT_EQ(q.TypeOf("blk.0.attn_q.weight"), DataType::Q5_0);
  EXPECT_EQ(q.TypeOf(name), DataType::F32);
  EXPECT_TRUE(Values(*q.Find(name)) == std::vector<float>(8, 1.5f));

  // The result runs.
  auto rt = sdk::AcquireRuntime();
  ASSERT_TRUE(rt != nullptr);
  xpcom::ComPtr<INpuBackend> backend;
  ASSERT_TRUE(xpcom::Succeeded(rt->FindBackend(BackendKind::Cpu, backend.Put())));
  xpcom::ComPtr<INpuDevice> device;
  ASSERT_TRUE(xpcom::Succeeded(backend->CreateDevice(DeviceConfig{}, device.Put())));
  auto model = sdk::LoadModelFromFile(rt.Get(), device.Get(), out);
  EXPECT_TRUE(model != nullptr);
}

TEST_CASE(ThreadsDoNotChangeTheFileAndItCanReplaceTheInput) {
  const TempFolder folder("litenpu_test_quantize_threads_");
  const std::string in = folder.File("in.gguf");
  WriteFile(in, llm::BuildSyntheticLlamaGguf(WideModel(1)));
  llm::QuantizeOptions one = Options(in, folder.File("one.gguf"), "Q5_K_M");
  one.threads = 1;
  llm::QuantizeOptions four = Options(in, folder.File("four.gguf"), "Q5_K_M");
  four.threads = 4;
  ASSERT_TRUE(llm::QuantizeGguf(one, nullptr));
  ASSERT_TRUE(llm::QuantizeGguf(four, nullptr));
  const std::vector<uint8_t> expected = ReadFile(one.output);
  EXPECT_TRUE(expected == ReadFile(four.output));

  ASSERT_TRUE(llm::QuantizeGguf(Options(in, in, "Q5_K_M"), nullptr));
  EXPECT_TRUE(expected == ReadFile(in));
}

TEST_CASE(FailuresLeaveTheOutputAlone) {
  const TempFolder folder("litenpu_test_quantize_errors_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  const std::vector<uint8_t> old = {1, 2, 3};
  WriteFile(out, old);
  const auto fails_with = [&](const llm::QuantizeOptions& options, const char* part) {
    std::string error;
    const bool failed = !llm::QuantizeGguf(options, &error);
    if (error.find(part) == std::string::npos) std::fprintf(stderr, "  got: %s\n", error.c_str());
    return failed && error.find(part) != std::string::npos && ReadFile(out) == old && !fs::exists(out + ".tmp");
  };

  const llm::SyntheticLlamaConfig cfg = WideModel(1);
  const std::vector<uint8_t> good = llm::BuildSyntheticLlamaGguf(cfg);
  EXPECT_TRUE(fails_with(Options(in, out, "Q4_0"), "cannot find"));
  WriteFile(in, good);
  EXPECT_TRUE(fails_with(Options(in, out, "Q9_Z"), "unknown type"));
  WriteFile(in, old);
  EXPECT_TRUE(fails_with(Options(in, out, "Q4_0"), "not a GGUF model"));

  std::vector<uint8_t> bad = good;
  llm::GgufFile gguf;
  ASSERT_TRUE(llm::ParseGguf(xpcom::ByteSlice(bad.data(), bad.size()), gguf));
  const auto& tensor = gguf.tensors[gguf.tensor_index.at("blk.0.ffn_up.weight")];
  const float infinite = std::numeric_limits<float>::infinity();
  std::memcpy(bad.data() + (tensor.data_ptr - bad.data()) + 4000, &infinite, sizeof(infinite));
  WriteFile(in, bad);
  EXPECT_TRUE(fails_with(Options(in, out, "Q4_K_M"), "not a finite number"));

  llm::SyntheticLlamaConfig other = cfg;
  other.architecture = "falcon";
  WriteFile(in, llm::BuildSyntheticLlamaGguf(other));
  EXPECT_TRUE(fails_with(Options(in, out, "Q4_0"), "unsupported model architecture falcon"));

  llm::SyntheticLlamaConfig quantized = cfg;
  quantized.weight_type = DataType::Q8_0;
  WriteFile(in, llm::BuildSyntheticLlamaGguf(quantized));
  llm::QuantizeOptions again = Options(in, out, "Q4_0");
  EXPECT_TRUE(fails_with(again, "already quantized"));
  again.allow_requantize = true;
  EXPECT_TRUE(llm::QuantizeGguf(again, nullptr));
}

int main() { return ::litenpu_test::RunAll("test_quantize"); }
