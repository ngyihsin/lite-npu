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
#include "gguf_rank4.hpp"
#include "llm/gguf.hpp"
#include "llm/gguf_quantize.hpp"
#include "llm/importance_matrix.hpp"
#include "llm/synthetic_gguf.hpp"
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

// Files as llama-imatrix writes them.
struct ImatrixEntry {
  std::string name;
  std::vector<float> sums;
  float count = 1.0f;
  std::vector<float> more_counts = {};  // of the other experts
};

template <typename T>
void Put(std::vector<uint8_t>& to, T value) {
  const auto* p = reinterpret_cast<const uint8_t*>(&value);
  to.insert(to.end(), p, p + sizeof(T));
}

template <typename Size>
void PutText(std::vector<uint8_t>& to, const std::string& text) {
  Put(to, static_cast<Size>(text.size()));
  to.insert(to.end(), text.begin(), text.end());
}

std::vector<uint8_t> DatImatrix(const std::vector<ImatrixEntry>& entries, int32_t chunks, const std::string& dataset) {
  std::vector<uint8_t> out;
  Put(out, static_cast<int32_t>(entries.size()));
  for (const auto& e : entries) {
    PutText<int32_t>(out, e.name);
    Put(out, static_cast<int32_t>(e.count));
    Put(out, static_cast<int32_t>(e.sums.size()));
    for (float v : e.sums) Put(out, v);
  }
  Put(out, chunks);
  PutText<int32_t>(out, dataset);
  return out;
}

std::vector<uint8_t> GgufImatrix(const std::vector<ImatrixEntry>& entries, uint32_t chunks, const std::string& dataset) {
  std::vector<uint8_t> out;
  Put(out, llm::kGgufMagic);
  Put(out, uint32_t{3});
  Put(out, static_cast<uint64_t>(entries.size() * 2u));
  Put(out, uint64_t{3});
  PutText<uint64_t>(out, "imatrix.datasets");
  Put(out, uint32_t{9});  // array
  Put(out, uint32_t{8});  // of strings
  Put(out, uint64_t{1});
  PutText<uint64_t>(out, dataset);
  PutText<uint64_t>(out, "imatrix.chunk_count");
  Put(out, uint32_t{4});
  Put(out, chunks);
  PutText<uint64_t>(out, "imatrix.chunk_size");
  Put(out, uint32_t{4});
  Put(out, uint32_t{512});
  std::vector<uint8_t> data;
  const auto tensor = [&](const std::string& name, const std::vector<float>& values) {
    PutText<uint64_t>(out, name);
    Put(out, uint32_t{1});
    Put(out, static_cast<uint64_t>(values.size()));
    Put(out, uint32_t{0});  // F32
    Put(out, static_cast<uint64_t>(data.size()));
    for (float v : values) Put(data, v);
    data.resize((data.size() + 31u) / 32u * 32u);
  };
  for (const auto& e : entries) {
    tensor(e.name + ".in_sum2", e.sums);
    std::vector<float> counts = {e.count};
    counts.insert(counts.end(), e.more_counts.begin(), e.more_counts.end());
    tensor(e.name + ".counts", counts);
  }
  out.resize((out.size() + 31u) / 32u * 32u);
  out.insert(out.end(), data.begin(), data.end());
  return out;
}

// One entry for every matrix of a model. Every eighth column matters 1000 times as much as the others.
std::vector<ImatrixEntry> EntriesFor(const llm::GgufFile& gguf) {
  std::vector<ImatrixEntry> entries;
  for (const auto& t : gguf.tensors) {
    if (t.ne[1] == 1u || t.name == "token_embd.weight") continue;
    ImatrixEntry e{t.name, std::vector<float>(static_cast<size_t>(t.ne[0]), 4.0f), 4.0f};
    for (size_t i = 0; i < e.sums.size(); i += 8u) e.sums[i] = 4000.0f;
    entries.push_back(e);
  }
  return entries;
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
               {"Q2_K", 10, 0.33},   {"IQ4_NL", 25, 0.09}, {"IQ4_XS", 30, 0.09}};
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

// Falcon has its own rules, and its joint matrix for Q, K and V counts as the one for V. The rows are
// too short for K-quants, which is faster: Q3_K becomes Q4_0, Q4_K Q5_0, Q5_K Q5_1, and Q6_K Q8_0.
TEST_CASE(FalconHasItsOwnMix) {
  const TempFolder folder("litenpu_test_quantize_falcon_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  llm::SyntheticLlamaConfig cfg = WideModel(32);
  cfg.n_embd = cfg.n_ff = 32;
  cfg.architecture = "falcon";
  cfg.joint_qkv = true;
  WriteFile(in, llm::BuildSyntheticLlamaGguf(cfg));
  const struct {
    const char* mix;
    DataType down[4];  // of layers 1, 2, 4 and 6
    DataType qkv;      // of layer 4
    DataType attn_output;
  } cases[] = {
      {"Q4_K_M", {DataType::Q8_0, DataType::Q5_1, DataType::Q5_0, DataType::Q5_1}, DataType::Q5_0, DataType::Q5_0},
      {"Q3_K_M", {DataType::Q5_1, DataType::Q5_0, DataType::Q4_0, DataType::Q5_0}, DataType::Q5_0, DataType::Q4_0},
      {"Q3_K_L", {DataType::Q5_0, DataType::Q5_0, DataType::Q5_0, DataType::Q5_0}, DataType::Q5_1, DataType::Q5_0},
      {"Q4_K_S", {DataType::Q5_0, DataType::Q5_0, DataType::Q5_0, DataType::Q5_0}, DataType::Q5_0, DataType::Q5_0},
  };
  for (const auto& c : cases) {
    Parsed q;
    ASSERT_TRUE(llm::QuantizeGguf(Options(in, out, c.mix), nullptr) && Parse(out, q));
    EXPECT_EQ(q.TypeOf("output.weight"), DataType::Q8_0);
    const int layers[] = {1, 2, 4, 6};
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(q.TypeOf("blk." + std::to_string(layers[i]) + ".ffn_down.weight"), c.down[i]);
    }
    EXPECT_EQ(q.TypeOf("blk.4.attn_qkv.weight"), c.qkv);
    EXPECT_EQ(q.TypeOf("blk.4.attn_output.weight"), c.attn_output);
  }
}

// These have no attention heads. Their small matrices and the convolution stay as they are, as in llama.cpp.
TEST_CASE(RecurrentModelsKeepTheirSmallMatrices) {
  const TempFolder folder("litenpu_test_quantize_recurrent_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  for (const char* arch : {"mamba", "mamba2", "rwkv7"}) {
    llm::SyntheticLlamaConfig cfg = WideModel(2);
    cfg.architecture = arch;
    cfg.n_embd = cfg.n_ff = 64;
    cfg.n_heads = cfg.n_kv_heads = 0;
    cfg.ssm_rank = cfg.rwkv_rank = 32;  // wide enough for blocks
    cfg.rwkv_head_size = 32;
    cfg.ssm_kernel = 32;
    WriteFile(in, llm::BuildSyntheticLlamaGguf(cfg));
    Parsed q;
    ASSERT_TRUE(llm::QuantizeGguf(Options(in, out, "Q8_0"), nullptr) && Parse(out, q));
    const bool rwkv = std::string(arch) == "rwkv7";
    for (const char* name : {"ssm_conv1d", "time_mix_w1", "time_mix_w2", "time_mix_a1", "time_mix_a2", "time_mix_v1",
                             "time_mix_v2", "time_mix_g1", "time_mix_g2", "time_mix_lerp_fused"}) {
      if ((name[0] == 't') == rwkv) EXPECT_EQ(q.TypeOf("blk.1." + std::string(name) + ".weight"), DataType::F32);
    }
    for (const char* name : {"ssm_in", "ssm_out", "time_mix_key", "time_mix_output", "channel_mix_value"}) {
      if ((name[0] != 's') == rwkv) EXPECT_EQ(q.TypeOf("blk.1." + std::string(name) + ".weight"), DataType::Q8_0);
    }
  }
}

TEST_CASE(EightExpertsHaveTheirOwnMix) {
  const TempFolder folder("litenpu_test_quantize_experts_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  const struct {
    uint32_t experts;
    const char* mix;
    DataType attn_v, attn_k, attn_output, down;  // of layer 1
  } cases[] = {
      {8, "Q4_K_M", DataType::Q8_0, DataType::Q8_0, DataType::Q5_1, DataType::Q5_0},
      {8, "Q2_K", DataType::Q8_0, DataType::Q8_0, DataType::Q5_1, DataType::Q4_0},
      {8, "Q3_K_L", DataType::Q8_0, DataType::Q8_0, DataType::Q4_0, DataType::Q5_1},
      {8, "IQ4_NL", DataType::Q8_0, DataType::Q8_0, DataType::Q5_1, DataType::IQ4_NL},
      {8, "Q5_K_S", DataType::Q8_0, DataType::Q8_0, DataType::Q5_1, DataType::Q5_1},
      {8, "Q6_K", DataType::Q8_0, DataType::Q8_0, DataType::Q8_0, DataType::Q8_0},
      {8, "Q4_0", DataType::Q8_0, DataType::Q8_0, DataType::Q4_0, DataType::Q4_0},
      {4, "Q2_K", DataType::Q4_0, DataType::Q4_0, DataType::Q4_0, DataType::Q4_0},
      {4, "Q4_K_M", DataType::Q5_0, DataType::Q5_0, DataType::Q5_0, DataType::Q5_0},
  };
  for (const auto& c : cases) {
    llm::SyntheticLlamaConfig cfg = WideModel(8);
    cfg.n_embd = cfg.n_ff = 32;  // so that the types are those for short rows
    cfg.n_experts = c.experts;
    cfg.n_experts_used = 2;
    WriteFile(in, llm::BuildSyntheticLlamaGguf(cfg));
    Parsed q;
    ASSERT_TRUE(llm::QuantizeGguf(Options(in, out, c.mix), nullptr) && Parse(out, q));
    EXPECT_EQ(q.TypeOf("blk.1.attn_v.weight"), c.attn_v);
    EXPECT_EQ(q.TypeOf("blk.1.attn_k.weight"), c.attn_k);
    EXPECT_EQ(q.TypeOf("blk.1.attn_output.weight"), c.attn_output);
    EXPECT_EQ(q.TypeOf("blk.1.ffn_down_exps.weight"), c.down);
    EXPECT_EQ(q.TypeOf("blk.1.ffn_gate_inp.weight"), DataType::F32);
    EXPECT_EQ(q.Find("blk.1.ffn_down_exps.weight")->ne[2], uint64_t{c.experts});
  }
}

// The matrix for keys and values in older DeepSeek files is as sensitive as that for values.
TEST_CASE(LatentAttentionHasItsOwnMix) {
  const TempFolder folder("litenpu_test_quantize_latent_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  for (const auto& [experts, joint, first] :
       {std::tuple{2u, true, DataType::Q6_K}, std::tuple{8u, true, DataType::Q8_0}, std::tuple{2u, false, DataType::Q4_K}}) {
    llm::SyntheticLlamaConfig cfg = WideModel(1);
    cfg.architecture = "deepseek2";
    cfg.n_heads = cfg.n_kv_heads = 1;
    cfg.n_experts = experts;
    cfg.n_experts_used = 1;
    cfg.n_ff_experts = 256;
    cfg.latent_rank = cfg.rope_dims = 256;
    cfg.latent_k_dim = 512;
    cfg.latent_v_dim = 32;
    cfg.joint_latent = joint;
    cfg.expert_bias_spread = 0.1f;
    WriteFile(in, llm::BuildSyntheticLlamaGguf(cfg));
    Parsed q;
    ASSERT_TRUE(llm::QuantizeGguf(Options(in, out, "Q4_K_M"), nullptr) && Parse(out, q));
    EXPECT_EQ(q.TypeOf(joint ? "blk.0.attn_kv_b.weight" : "blk.0.attn_k_b.weight"), first);
    EXPECT_EQ(q.TypeOf("blk.0.attn_kv_a_mqa.weight"), DataType::Q4_K);
    EXPECT_EQ(q.TypeOf("blk.0.attn_kv_a_norm.weight"), DataType::F32);
    EXPECT_EQ(q.TypeOf("blk.0.exp_probs_b.bias"), DataType::F32);
  }
}

// Each expert is converted as it would be alone, with its own part of the matrix.
TEST_CASE(EachExpertHasItsOwnImportance) {
  const TempFolder folder("litenpu_test_quantize_experts_imatrix_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  const std::string matrix = folder.File("m.gguf");
  llm::SyntheticLlamaConfig cfg = WideModel(1);
  cfg.n_experts = 3;
  cfg.n_experts_used = 1;
  WriteFile(in, llm::BuildSyntheticLlamaGguf(cfg));
  Parsed source;
  ASSERT_TRUE(Parse(in, source));
  const std::string name = "blk.0.ffn_up_exps.weight";
  std::vector<ImatrixEntry> entries;
  for (const auto& t : source.gguf.tensors) {
    if (t.ne[1] == 1u || t.name == "token_embd.weight") continue;
    ImatrixEntry e{t.name, std::vector<float>(static_cast<size_t>(t.ne[0] * t.ne[2]), 4.0f), 4.0f, {}};
    if (t.ne[2] == 3u) {
      e.more_counts = {2.0f, 0.0f};  // the last expert was never used
      for (size_t i = 0; i < 512u; i += i < 256u ? 8u : 5u) e.sums[i] = 4000.0f;
    }
    entries.push_back(e);
  }
  WriteFile(matrix, GgufImatrix(entries, 12, "text.txt"));
  llm::QuantizeOptions options = Options(in, out, "Q4_K_S");
  options.imatrix = matrix;
  Parsed q;
  ASSERT_TRUE(llm::QuantizeGguf(options, nullptr) && Parse(out, q));
  const auto& before = *source.Find(name);
  const auto& after = *q.Find(name);
  ASSERT_TRUE(after.dtype == DataType::Q4_K && after.ne[2] == 3u);
  const size_t row_bytes = static_cast<size_t>(ComputeRowBytes(after.dtype, 256));
  std::vector<uint8_t> row(row_bytes);
  for (size_t r = 0; r < 3u * 256u; ++r) {
    const size_t expert = r / 256u;
    std::vector<float> importance(256, expert == 0u ? 1.0f : expert == 1u ? 2.0f : 1.0f);
    for (size_t i = 0; expert < 2u && i < 512u; i += i < 256u ? 8u : 5u) {
      if (i / 256u == expert) importance[i % 256u] = expert == 0u ? 1000.0f : 2000.0f;
    }
    std::vector<float> values(256);
    std::memcpy(values.data(), before.data_ptr + r * 1024u, 1024u);
    ASSERT_TRUE(core::QuantizeRowWithImportance(after.dtype, values.data(), importance.data(), row.data(), 256));
    ASSERT_TRUE(std::memcmp(row.data(), after.data_ptr + r * row_bytes, row_bytes) == 0);
  }

  // A matrix with the columns of only one expert belongs to another model.
  for (ImatrixEntry& e : entries) {
    if (e.name == name) {
      e.sums.resize(256);
      e.more_counts.clear();
    }
  }
  WriteFile(matrix, GgufImatrix(entries, 12, "text.txt"));
  std::string error;
  EXPECT_TRUE(!llm::QuantizeGguf(options, &error));
  EXPECT_TRUE(error.find("another model") != std::string::npos);
}

TEST_CASE(ImportanceMatrixHoldsMeans) {
  const TempFolder folder("litenpu_test_quantize_imatrix_read_");
  const std::vector<ImatrixEntry> entries = {{"a.weight", {2.0f, 6.0f}, 4.0f}, {"b.weight", {3.0f}, 1.0f}};
  const std::string dat = folder.File("m.dat");
  const std::string gguf = folder.File("m.gguf");
  WriteFile(dat, DatImatrix(entries, 12, "text.txt"));
  WriteFile(gguf, GgufImatrix(entries, 12, "text.txt"));
  for (const std::string& path : {dat, gguf}) {
    llm::ImportanceMatrix matrix;
    ASSERT_TRUE(llm::LoadImportanceMatrix(path, matrix, nullptr));
    EXPECT_EQ(matrix.columns.size(), size_t{2});
    EXPECT_TRUE(matrix.columns["a.weight"] == (std::vector<float>{0.5f, 1.5f}));
    EXPECT_TRUE(matrix.columns["b.weight"] == std::vector<float>{3.0f});
    EXPECT_EQ(matrix.dataset, std::string("text.txt"));
    EXPECT_EQ(matrix.chunks, 12u);
  }

  // Columns that were never used count as 1, so that they are not lost.
  llm::ImportanceMatrix unused;
  WriteFile(gguf, GgufImatrix({{"a.weight", {0.0f, 0.0f}, 0.0f}}, 12, "text.txt"));
  ASSERT_TRUE(llm::LoadImportanceMatrix(gguf, unused, nullptr));
  EXPECT_TRUE(unused.columns["a.weight"] == (std::vector<float>{1.0f, 1.0f}));
}

TEST_CASE(ImportanceMatrixImprovesTheColumnsThatMatter) {
  const TempFolder folder("litenpu_test_quantize_imatrix_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  const std::string dat = folder.File("m.dat");
  const std::string gguf = folder.File("m.gguf");
  WriteFile(in, llm::BuildSyntheticLlamaGguf(WideModel(1)));
  Parsed source;
  ASSERT_TRUE(Parse(in, source));
  std::vector<ImatrixEntry> entries = EntriesFor(source.gguf);
  WriteFile(dat, DatImatrix(entries, 12, "some/folder/text.txt"));
  WriteFile(gguf, GgufImatrix(entries, 12, "some/folder/text.txt"));

  const std::string name = "blk.0.attn_q.weight";
  const std::vector<float> before = Values(*source.Find(name));
  const auto error_where_it_matters = [&](const Parsed& q) {
    const std::vector<float> after = Values(*q.Find(name));
    double sum = 0.0;
    for (size_t i = 0; i < before.size(); i += 8u) sum += std::pow(static_cast<double>(before[i]) - after[i], 2);
    return sum;
  };
  for (const char* type : {"Q3_K_S", "Q4_K_S", "Q4_0", "Q4_1", "IQ4_XS"}) {
    Parsed plain;
    ASSERT_TRUE(llm::QuantizeGguf(Options(in, out, type), nullptr) && Parse(out, plain));
    llm::QuantizeOptions options = Options(in, out, type);
    options.imatrix = dat;
    size_t weighted = 0;
    options.on_tensor = [&](const llm::QuantizeTensorReport& t) { weighted += t.weighted ? 1u : 0u; };
    Parsed with;
    ASSERT_TRUE(llm::QuantizeGguf(options, nullptr) && Parse(out, with));
    EXPECT_EQ(weighted, entries.size());
    EXPECT_EQ(with.TypeOf(name), plain.TypeOf(name));
    if (!(error_where_it_matters(with) < 0.9 * error_where_it_matters(plain))) {
      std::fprintf(stderr, "  %s: %g, plain %g\n", type, error_where_it_matters(with), error_where_it_matters(plain));
    }
    EXPECT_TRUE(error_where_it_matters(with) < 0.9 * error_where_it_matters(plain));

    if (std::string(type) != "Q4_0") continue;
    // The GGUF file holds the same matrix.
    options.imatrix = gguf;
    Parsed same;
    ASSERT_TRUE(llm::QuantizeGguf(options, nullptr) && Parse(out, same));
    EXPECT_TRUE(Values(*same.Find(name)) == Values(*with.Find(name)));
    const auto text = [&](const char* key) {
      const auto* v = same.gguf.FindMeta(key);
      return v != nullptr && v->AsString() != nullptr ? *v->AsString() : std::string();
    };
    EXPECT_EQ(text("quantize.imatrix.file"), std::string("m.gguf"));
    EXPECT_EQ(text("quantize.imatrix.dataset"), std::string("text.txt"));
    ASSERT_TRUE(same.gguf.FindMeta("quantize.imatrix.chunks_count") != nullptr);
    EXPECT_EQ(same.gguf.FindMeta("quantize.imatrix.chunks_count")->AsU32(0), 12u);
    ASSERT_TRUE(same.gguf.FindMeta("quantize.imatrix.entries_count") != nullptr);
    EXPECT_EQ(same.gguf.FindMeta("quantize.imatrix.entries_count")->AsU32(0), static_cast<uint32_t>(entries.size()));
  }

  // Converting again replaces the entries about the matrix instead of adding a second set, which no reader accepts.
  llm::QuantizeOptions again = Options(out, folder.File("again.gguf"), "Q4_0");
  again.allow_requantize = true;
  again.imatrix = dat;
  Parsed replaced;
  ASSERT_TRUE(llm::QuantizeGguf(again, nullptr) && Parse(again.output, replaced));
  EXPECT_EQ(replaced.gguf.raw_kvs.size(), source.gguf.raw_kvs.size() + 6u);
  EXPECT_EQ(*replaced.gguf.FindMeta("quantize.imatrix.file")->AsString(), std::string("m.dat"));
}

TEST_CASE(ImportanceMatrixChangesTheMix) {
  const TempFolder folder("litenpu_test_quantize_imatrix_mix_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  const std::string matrix = folder.File("m.dat");
  WriteFile(in, llm::BuildSyntheticLlamaGguf(WideModel(8)));
  Parsed source;
  ASSERT_TRUE(Parse(in, source));
  std::vector<ImatrixEntry> entries = EntriesFor(source.gguf);
  WriteFile(matrix, DatImatrix(entries, 1, ""));

  const struct {
    const char* type;
    DataType plain;
    DataType weighted;
  } cases[] = {{"IQ4_XS", DataType::Q5_K, DataType::IQ4_XS},
               {"Q4_0", DataType::Q4_0, DataType::Q4_1}};
  for (const auto& c : cases) {
    llm::QuantizeOptions options = Options(in, out, c.type);
    Parsed q;
    ASSERT_TRUE(llm::QuantizeGguf(options, nullptr) && Parse(out, q));
    EXPECT_EQ(q.TypeOf("blk.0.ffn_down.weight"), c.plain);
    options.imatrix = matrix;
    ASSERT_TRUE(llm::QuantizeGguf(options, nullptr) && Parse(out, q));
    EXPECT_EQ(q.TypeOf("blk.0.ffn_down.weight"), c.weighted);
    EXPECT_EQ(q.TypeOf("blk.1.ffn_down.weight"), q.TypeOf("blk.1.attn_q.weight"));
  }

  llm::QuantizeOptions smallest = Options(in, out, "Q2_K_S");
  smallest.imatrix = matrix;
  Parsed q;
  ASSERT_TRUE(llm::QuantizeGguf(smallest, nullptr) && Parse(out, q));
  EXPECT_EQ(q.TypeOf("blk.0.ffn_down.weight"), DataType::Q4_K);
  EXPECT_EQ(q.TypeOf("blk.1.ffn_down.weight"), DataType::Q2_K);
  EXPECT_EQ(q.TypeOf("blk.0.attn_v.weight"), DataType::Q2_K);
}

TEST_CASE(ShortRowsAndVectorsStayValid) {
  const TempFolder folder("litenpu_test_quantize_short_");
  const std::string in = folder.File("in.gguf");
  const std::string out = folder.File("out.gguf");
  llm::SyntheticLlamaConfig cfg{};  // rows of 64 and 128 weights: too short for K-quants
  cfg.weight_type = DataType::F16;
  cfg.rope_freqs.assign(8, 1.5f);
  std::vector<uint8_t> bytes = llm::BuildSyntheticLlamaGguf(cfg);
  const std::string name = "rope_freqs.weight";
  ::litenpu_test::StoreVectorWithRank4(bytes, name, cfg.model_name);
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

  // Importance matrices that cannot be used.
  llm::QuantizeOptions weighted = Options(in, out, "Q2_K_S");
  WriteFile(in, good);
  EXPECT_TRUE(fails_with(weighted, "Q2_K_S needs an importance matrix"));
  Parsed source;
  ASSERT_TRUE(Parse(in, source));
  std::vector<ImatrixEntry> entries = EntriesFor(source.gguf);
  weighted.imatrix = folder.File("m.dat");
  EXPECT_TRUE(fails_with(weighted, "m.dat cannot be read"));
  std::vector<uint8_t> matrix = DatImatrix({entries[0]}, 1, "");
  WriteFile(weighted.imatrix, matrix);
  EXPECT_TRUE(fails_with(weighted, "the importance matrix has no data for"));
  for (size_t size : {size_t{3}, size_t{6}, size_t{20}, size_t{40}, matrix.size() - 12u}) {
    WriteFile(weighted.imatrix, std::vector<uint8_t>(matrix.begin(), matrix.begin() + static_cast<std::ptrdiff_t>(size)));
    EXPECT_TRUE(fails_with(weighted, "damaged"));
  }
  WriteFile(weighted.imatrix, good);
  EXPECT_TRUE(fails_with(weighted, "not an importance matrix"));
  entries[1].sums.resize(64);
  WriteFile(weighted.imatrix, DatImatrix(entries, 1, ""));
  EXPECT_TRUE(fails_with(weighted, "belongs to another model"));
  entries[1].sums[0] = std::numeric_limits<float>::quiet_NaN();
  WriteFile(weighted.imatrix, DatImatrix(entries, 1, ""));
  EXPECT_TRUE(fails_with(weighted, "bad value"));

  std::vector<uint8_t> bad = good;
  llm::GgufFile gguf;
  ASSERT_TRUE(llm::ParseGguf(xpcom::ByteSlice(bad.data(), bad.size()), gguf));
  const auto& tensor = gguf.tensors[gguf.tensor_index.at("blk.0.ffn_up.weight")];
  const float infinite = std::numeric_limits<float>::infinity();
  std::memcpy(bad.data() + (tensor.data_ptr - bad.data()) + 4000, &infinite, sizeof(infinite));
  WriteFile(in, bad);
  EXPECT_TRUE(fails_with(Options(in, out, "Q4_K_M"), "not a finite number"));

  llm::SyntheticLlamaConfig other = cfg;
  other.architecture = "unknown";
  WriteFile(in, llm::BuildSyntheticLlamaGguf(other));
  EXPECT_TRUE(fails_with(Options(in, out, "Q4_0"), "unsupported model architecture unknown"));

  llm::SyntheticLlamaConfig quantized = cfg;
  quantized.weight_type = DataType::Q8_0;
  WriteFile(in, llm::BuildSyntheticLlamaGguf(quantized));
  llm::QuantizeOptions again = Options(in, out, "Q4_0");
  EXPECT_TRUE(fails_with(again, "already quantized"));
  again.allow_requantize = true;
  EXPECT_TRUE(llm::QuantizeGguf(again, nullptr));
}

int main() { return ::litenpu_test::RunAll("test_quantize"); }
