// Compares model architectures with a plain implementation of what they should calculate.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using xpcom::Result;

namespace {

using Vector = std::vector<double>;
using Rows = std::vector<Vector>;

// What the test expects of a model, stated separately from the tables of the library.
struct Expected {
  double embedding_scale = 1.0;
  bool gelu = false;
  double rope_base = 10000.0;
  double rope_scale = 1.0;
  double window_rope_base = 10000.0;
  double window_rope_scale = 1.0;
  uint32_t window = 0;
  std::function<bool(uint32_t layer)> windowed = [](uint32_t) { return false; };
  double attention_scale = 0.0;
  double attention_cap = 0.0;
  double logit_cap = 0.0;
};

// Evaluates a decoder with F32 weights, with nothing cached and nothing fast.
class Reference {
 public:
  Reference(const std::vector<uint8_t>& gguf, const llm::SyntheticLlamaConfig& cfg, Expected expected)
      : cfg_(cfg), e_(std::move(expected)) {
    EXPECT_TRUE(llm::ParseGguf(xpcom::ByteSlice(gguf.data(), gguf.size()), file_));
    head_dim_ = cfg.head_dim != 0u ? cfg.head_dim : cfg.n_embd / cfg.n_heads;
  }

  // The logits after each token.
  Rows Logits(const std::vector<int32_t>& text) const {
    Rows h;
    for (int32_t id : text) {
      h.push_back(Row("token_embd.weight", static_cast<size_t>(id)));
      for (double& v : h.back()) v *= e_.embedding_scale;
    }
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      Rows attention = Attention(p, l, h);
      for (size_t i = 0; i < h.size(); ++i) {
        Add(h[i], Has(p + "post_attention_norm.weight") ? Norm(attention[i], p + "post_attention_norm.weight")
                                                        : attention[i]);
        const Vector x = Norm(h[i], p + "ffn_norm.weight");
        Vector gate = Multiply(p + "ffn_gate.weight", x);
        const Vector up = Multiply(p + "ffn_up.weight", x);
        for (size_t c = 0; c < gate.size(); ++c) gate[c] = Activation(gate[c]) * up[c];
        const Vector out = Multiply(p + "ffn_down.weight", gate);
        Add(h[i], Has(p + "post_ffw_norm.weight") ? Norm(out, p + "post_ffw_norm.weight") : out);
      }
    }
    Rows logits;
    for (const Vector& v : h) {
      logits.push_back(Multiply(Has("output.weight") ? "output.weight" : "token_embd.weight",
                                Norm(v, "output_norm.weight")));
      for (double& x : logits.back()) x = Cap(x, e_.logit_cap);
    }
    return logits;
  }

 private:
  bool Has(const std::string& name) const { return file_.FindTensor(name) != nullptr; }
  static double Cap(double x, double cap) { return cap > 0.0 ? cap * std::tanh(x / cap) : x; }
  static void Add(Vector& a, const Vector& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
  }
  double Activation(double x) const {
    if (!e_.gelu) return x / (1.0 + std::exp(-x));
    return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979) * (x + 0.044715 * x * x * x)));
  }

  Vector Row(const std::string& name, size_t r) const {
    const llm::GgufTensorInfo* t = file_.FindTensor(name);
    EXPECT_TRUE(t != nullptr);
    if (t == nullptr) return {};
    std::vector<float> row(static_cast<size_t>(t->ne[0]));
    std::memcpy(row.data(), t->data_ptr + r * row.size() * sizeof(float), row.size() * sizeof(float));
    return Vector(row.begin(), row.end());
  }

  Vector Multiply(const std::string& name, const Vector& x) const {
    const llm::GgufTensorInfo* t = file_.FindTensor(name);
    Vector out;
    for (size_t r = 0; t != nullptr && r < t->ne[1]; ++r) {
      const Vector row = Row(name, r);
      double sum = 0.0;
      for (size_t c = 0; c < row.size(); ++c) sum += row[c] * x[c];
      out.push_back(sum);
    }
    return out;
  }

  // Of each piece of x that is as long as the weights.
  Vector Norm(Vector x, const std::string& name) const {
    const Vector weight = Row(name, 0);
    for (size_t begin = 0; begin < x.size(); begin += weight.size()) {
      double squares = 0.0;
      for (size_t c = 0; c < weight.size(); ++c) squares += x[begin + c] * x[begin + c];
      const double root = std::sqrt(squares / static_cast<double>(weight.size()) + double{cfg_.rms_norm_eps});
      for (size_t c = 0; c < weight.size(); ++c) x[begin + c] *= weight[c] / root;
    }
    return x;
  }

  // Turns pairs with half the head between them (NeoX), or pairs of neighbours.
  void Rotate(double* head, size_t position, bool windowed) const {
    const bool neox = cfg_.architecture != "llama";
    const size_t half = head_dim_ / 2u;
    for (size_t i = 0; i < half; ++i) {
      const double base = windowed ? e_.window_rope_base : e_.rope_base;
      const double angle = static_cast<double>(position) * (windowed ? e_.window_rope_scale : e_.rope_scale) *
                           std::pow(base, -2.0 * static_cast<double>(i) / head_dim_);
      double& a = head[neox ? i : 2u * i];
      double& b = head[neox ? i + half : 2u * i + 1u];
      const double turned = a * std::cos(angle) - b * std::sin(angle);
      b = a * std::sin(angle) + b * std::cos(angle);
      a = turned;
    }
  }

  Rows Attention(const std::string& p, uint32_t layer, const Rows& h) const {
    const bool windowed = e_.windowed(layer);
    Rows q, k, v, out;
    for (size_t i = 0; i < h.size(); ++i) {
      const Vector x = Norm(h[i], p + "attn_norm.weight");
      q.push_back(Multiply(p + "attn_q.weight", x));
      k.push_back(Multiply(p + "attn_k.weight", x));
      v.push_back(Multiply(p + "attn_v.weight", x));
      if (Has(p + "attn_q_norm.weight")) {
        q[i] = Norm(q[i], p + "attn_q_norm.weight");
        k[i] = Norm(k[i], p + "attn_k_norm.weight");
      }
      for (size_t at = 0; at < q[i].size(); at += head_dim_) Rotate(q[i].data() + at, i, windowed);
      for (size_t at = 0; at < k[i].size(); at += head_dim_) Rotate(k[i].data() + at, i, windowed);
      Vector joined(q[i].size());
      const size_t first = windowed && i + 1u > e_.window ? i + 1u - e_.window : 0u;
      for (size_t head = 0; head < cfg_.n_heads; ++head) {
        const size_t kv = head / (cfg_.n_heads / cfg_.n_kv_heads) * head_dim_;
        double total = 0.0;
        for (size_t t = first; t <= i; ++t) {
          double score = 0.0;
          for (size_t d = 0; d < head_dim_; ++d) score += q[i][head * head_dim_ + d] * k[t][kv + d];
          const double scale = e_.attention_scale > 0.0 ? e_.attention_scale : 1.0 / std::sqrt(double{1.0} * head_dim_);
          const double weight = std::exp(Cap(score * scale, e_.attention_cap));
          total += weight;
          for (size_t d = 0; d < head_dim_; ++d) joined[head * head_dim_ + d] += weight * v[t][kv + d];
        }
        for (size_t d = 0; d < head_dim_; ++d) joined[head * head_dim_ + d] /= total;
      }
      out.push_back(Multiply(p + "attn_output.weight", joined));
    }
    return out;
  }

  llm::SyntheticLlamaConfig cfg_;
  Expected e_;
  llm::GgufFile file_;
  uint32_t head_dim_ = 0;
};

struct Model {
  xpcom::ComPtr<IRuntime> rt = sdk::AcquireRuntime();
  xpcom::ComPtr<INpuDevice> dev;
  std::vector<uint8_t> gguf;
  xpcom::ComPtr<IModel> model;
  Result result = Result::Ok;

  Model(BackendKind backend, const llm::SyntheticLlamaConfig& cfg) : gguf(llm::BuildSyntheticLlamaGguf(cfg)) {
    if (backend != BackendKind::Cpu) EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), Result::Ok);
    dev = sdk::CreateDevice(rt.Get(), backend);
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &result);
  }
};

const std::vector<int32_t> kText = {1, 5, 9, 13, 4, 8, 22, 31, 17, 40, 3, 3, 58, 27, 6, 11};

constexpr uint32_t kDim = 8, kCells = 5;  // of the caches in the test of graph operations

// The largest difference between the logits of the library, evaluated some tokens at a time, and the expected ones.
double WorstDifference(const Model& m, const Rows& expected, size_t step) {
  ContextExParams p{};
  p.max_seq_len = 32;
  auto ctx = sdk::CreateContextEx(m.model.Get(), p);
  EXPECT_TRUE(ctx != nullptr);
  if (!ctx) return 1e9;
  double worst = 0.0;
  std::vector<float> logits(expected[0].size());
  for (size_t at = 0; at < kText.size(); at += step) {
    const size_t n = std::min(step, kText.size() - at);
    EXPECT_EQ(ctx->EvalTokens(Int32Slice(kText.data() + at, n)), Result::Ok);
    EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
    for (size_t i = 0; i < logits.size(); ++i) worst = std::max(worst, std::fabs(logits[i] - expected[at + n - 1u][i]));
  }
  return worst;
}

// The same for one batch in which the tokens of two copies of the text alternate.
double WorstBatchDifference(const Model& m, const Rows& expected) {
  ContextExParams p{};
  p.max_seq_len = 64;
  p.max_sequences = 2;
  auto ctx = sdk::CreateContextEx(m.model.Get(), p);
  auto eval = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
  EXPECT_TRUE(eval != nullptr);
  if (!eval) return 1e9;
  sdk::Batch batch;
  for (int32_t id : kText) {
    for (int32_t seq : {0, 1}) batch.Add(id, seq, true);
  }
  BatchDesc desc = batch.Get();
  EXPECT_EQ(eval->EvalBatch(&desc), Result::Ok);
  double worst = 0.0;
  std::vector<float> logits(expected[0].size());
  for (uint32_t i = 0; i < 2u * kText.size(); ++i) {
    EXPECT_EQ(eval->GetBatchLogits(i, MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
    for (size_t c = 0; c < logits.size(); ++c) worst = std::max(worst, std::fabs(logits[c] - expected[i / 2u][c]));
  }
  return worst;
}

llm::SyntheticLlamaConfig SmallModel(const char* arch, uint32_t layers) {
  llm::SyntheticLlamaConfig cfg{};
  cfg.architecture = arch;
  cfg.n_layers = layers;
  cfg.n_embd = 32;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 12;  // not n_embd / n_heads
  cfg.n_ff = 48;
  cfg.weight_type = DataType::F32;
  cfg.random_norms = true;
  cfg.tied_embeddings = true;
  return cfg;
}

struct Case {
  const char* name;
  llm::SyntheticLlamaConfig cfg;
  Expected expected;
};

std::vector<Case> GemmaCases() {
  std::vector<Case> cases;
  Expected gemma;
  gemma.gelu = true;
  gemma.embedding_scale = std::sqrt(32.0);
  cases.push_back({"gemma", SmallModel("gemma", 2), gemma});

  Expected e = gemma;
  e.attention_cap = 50.0;
  e.logit_cap = 30.0;
  llm::SyntheticLlamaConfig cfg = SmallModel("gemma2", 3);
  cases.push_back({"gemma2", cfg, e});
  cfg.sliding_window = e.window = 4;
  e.windowed = [](uint32_t layer) { return layer % 2u == 0u; };
  cfg.attention_soft_cap = 0.5f;
  cfg.logit_soft_cap = 0.75f;
  e.attention_cap = 0.5;
  e.logit_cap = 0.75;
  cases.push_back({"gemma2 with a window and caps", cfg, e});
  cfg.n_layers = 46;
  e.attention_scale = 1.0 / std::sqrt(8.0);  // n_embd / n_heads
  cases.push_back({"gemma2 27B", cfg, e});

  e = gemma;
  e.rope_base = 1000000.0;
  e.rope_scale = 0.125;
  cfg = SmallModel("gemma3", 7);
  cfg.qk_norm = true;
  cfg.rope_freq_base = 1000000.0f;
  cfg.rope_scaling_type = "linear";
  cfg.rope_scaling_factor = 8.0f;
  cases.push_back({"gemma3 without a window", cfg, e});
  cfg.sliding_window = e.window = 4;
  e.windowed = [](uint32_t layer) { return layer != 5u; };
  cases.push_back({"gemma3", cfg, e});
  cfg.window_rope_freq_base = 300.0f;
  e.window_rope_base = 300.0;
  cfg.logit_soft_cap = 0.5f;
  e.logit_cap = 0.5;
  cfg.sliding_window_pattern = 3;
  e.windowed = [](uint32_t layer) { return layer % 3u != 2u; };
  cases.push_back({"gemma3 with other settings", cfg, e});
  cfg.windowed_layers = {false, true, true, false, false, true, false};
  e.windowed = [list = cfg.windowed_layers](uint32_t layer) { return static_cast<bool>(list[layer]); };
  cases.push_back({"gemma3 with a list of layers", cfg, e});
  cfg.windowed_layers.clear();
  cfg.n_layers = 62;
  e.windowed = [](uint32_t layer) { return layer % 3u != 2u; };
  e.attention_scale = 1.0 / std::sqrt(8.0);
  cases.push_back({"gemma3 27B", cfg, e});
  return cases;
}

}  // namespace

TEST_CASE(ArchitecturesMatchThePlainImplementation) {
  {
    std::vector<Case> cases = GemmaCases();
    // Llama too, as a check of the plain implementation.
    cases.push_back({"llama", SmallModel("llama", 2), Expected{}});
    for (const Case& c : cases) {
      Rows expected;
      for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
        Model m(backend, c.cfg);
        EXPECT_TRUE(m.model != nullptr);
        if (!m.model) continue;
        if (expected.empty()) expected = Reference(m.gguf, c.cfg, c.expected).Logits(kText);
        for (size_t step : {size_t{1}, size_t{5}, kText.size()}) {
          const double worst = WorstDifference(m, expected, step);
          if (worst > 3e-4) std::cerr << c.name << ", " << step << " at a time: " << worst << "\n";
          EXPECT_TRUE(worst < 3e-4);
        }
        EXPECT_TRUE(WorstBatchDifference(m, expected) < 3e-4);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

// With one layer, a key only depends on its token and position. So a text that is moved to the start of the cache must
// give what it gives alone, which needs the RoPE of that layer.
TEST_CASE(ShiftUsesTheRopeOfEachLayer) {
  {
    for (bool windowed : {false, true}) {
      llm::SyntheticLlamaConfig cfg = SmallModel("gemma3", 1);
      cfg.qk_norm = true;
      cfg.rope_freq_base = 1000000.0f;
      cfg.window_rope_freq_base = 100.0f;
      cfg.sliding_window = 100;
      cfg.windowed_layers = {windowed};
      Model m(BackendKind::Cpu, cfg);
      std::vector<float> logits[2];
      for (int moved = 0; moved < 2; ++moved) {
        ContextExParams p{};
        p.max_seq_len = 32;
        auto ctx = sdk::CreateContextEx(m.model.Get(), p);
        const size_t skip = moved != 0 ? 0u : 6u;
        const size_t n = kText.size() - 1u - skip;
        EXPECT_EQ(ctx->EvalTokens(Int32Slice(kText.data() + skip, n)), Result::Ok);
        if (moved != 0) {
          auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get());
          EXPECT_EQ(cache->ShiftKvCache(0, 6), Result::Ok);
        }
        EXPECT_EQ(ctx->EvalTokens(Int32Slice(&kText.back(), 1)), Result::Ok);
        logits[moved].resize(cfg.vocab_size);
        EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(logits[moved].data(), cfg.vocab_size)), Result::Ok);
      }
      double worst = 0.0;
      for (size_t i = 0; i < logits[0].size(); ++i) worst = std::max(worst, std::fabs(double{logits[0][i]} - logits[1][i]));
      EXPECT_TRUE(worst < 1e-4);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(FilesWithMissingPartsAreRefused) {
  {
    llm::SyntheticLlamaConfig cfg = SmallModel("gemma3", 3);
    cfg.sliding_window = 4;
    cfg.windowed_layers = {true, false};  // one is missing
    EXPECT_EQ(Model(BackendKind::Cpu, cfg).result, Result::ErrInvalidArg);
    cfg.windowed_layers.clear();
    Model good(BackendKind::Cpu, cfg);
    EXPECT_EQ(good.result, Result::Ok);
    // Without one of the norms.
    for (const std::string name : {"blk.1.post_attention_norm.weight", "blk.2.post_ffw_norm.weight"}) {
      std::vector<uint8_t> gguf = good.gguf;
      const auto at = std::search(gguf.begin(), gguf.end(), name.begin(), name.end());
      EXPECT_TRUE(at != gguf.end());
      *at = 'x';
      Result hr = Result::Ok;
      auto model = sdk::LoadModelFromMemory(good.rt.Get(), good.dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr);
      EXPECT_TRUE(model == nullptr);
      EXPECT_EQ(hr, Result::ErrNotFound);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(DecoderGraphOperationsFollowTheirFormulas) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      Model m(backend, SmallModel("llama", 1));
      const auto make = [&](TensorDesc desc, const void* data) {
        xpcom::ComPtr<IDeviceBuffer> buffer;
        xpcom::ComPtr<ITensor> tensor;
        EXPECT_EQ(m.dev->AllocateBuffer(static_cast<size_t>(desc.ByteSize()), 0u, buffer.Put()), Result::Ok);
        EXPECT_EQ(m.dev->CreateTensor(desc, buffer.Get(), tensor.Put()), Result::Ok);
        EXPECT_EQ(tensor->WriteData(xpcom::ByteSlice(static_cast<const uint8_t*>(data), static_cast<size_t>(desc.ByteSize()))),
                  Result::Ok);
        return tensor;
      };
      const auto wave = [](uint32_t n, float f) {
        std::vector<float> data(size_t{kDim} * n);
        for (size_t i = 0; i < data.size(); ++i) data[i] = 2.0f * std::sin(static_cast<float>(i) * f);
        return data;
      };
      const std::vector<float> q = wave(1, 0.7f), k = wave(kCells, 0.3f), v = wave(kCells, 0.9f);
      auto tq = make(TensorDesc::Make3D(DataType::F32, kDim, 1, 1), q.data());
      auto tk = make(TensorDesc::Make3D(DataType::F32, kDim, 1, kCells), k.data());
      auto tv = make(TensorDesc::Make3D(DataType::F32, kDim, 1, kCells), v.data());
      const int32_t run[] = {0, kCells}, row[] = {0, 1, 4};  // all but the first cell
      auto runs = make(TensorDesc::Make2D(DataType::I32, 2, 1), run);
      auto rows = make(TensorDesc::Make2D(DataType::I32, 3, 1), row);

      const auto formula = [&](double scale, double cap) {
        Vector sum(kDim);
        double total = 0.0;
        for (uint32_t t = 1; t < kCells; ++t) {
          double score = 0.0;
          for (uint32_t d = 0; d < kDim; ++d) score += double{q[d]} * k[t * kDim + d];
          score *= scale;
          const double weight = std::exp(cap > 0.0 ? cap * std::tanh(score / cap) : score);
          total += weight;
          for (uint32_t d = 0; d < kDim; ++d) sum[d] += weight * v[t * kDim + d];
        }
        for (double& x : sum) x /= total;
        return sum;
      };
      // Runs the operation that add makes, and returns the worst difference from expected.
      const auto worst = [&](const Vector& expected, const std::function<Result(IComputeGraph*, ITensor**)>& add) {
        xpcom::ComPtr<IComputeGraph> graph;
        xpcom::ComPtr<ITensor> out;
        EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
        EXPECT_EQ(add(graph.Get(), out.Put()), Result::Ok);
        EXPECT_EQ(graph->Compile(), Result::Ok);
        EXPECT_EQ(graph->Compute(), Result::Ok);
        std::vector<float> got(expected.size());
        EXPECT_EQ(out->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(got.data()), got.size() * sizeof(float))),
                  Result::Ok);
        double most = 0.0;
        for (size_t i = 0; i < got.size(); ++i) most = std::max(most, std::fabs(got[i] - expected[i]));
        return most;
      };
      FlashAttnRunsParams p{};
      p.scale = 0.5f;
      p.soft_cap = 1.5f;
      const auto by_runs = [&](IComputeGraph* graph, ITensor** out) {
        auto ext = xpcom::QueryInterface<IDecoderGraphExt>(graph);
        return ext->FlashAttentionRunsEx(tq.Get(), tk.Get(), tv.Get(), runs.Get(), rows.Get(), &p, out);
      };
      EXPECT_TRUE(worst(formula(0.5, 1.5), by_runs) < 1e-5);
      p.struct_size = offsetof(FlashAttnRunsParams, soft_cap);  // a caller that does not know about caps
      EXPECT_TRUE(worst(formula(0.5, 0.0), by_runs) < 1e-5);
      p.struct_size = offsetof(FlashAttnRunsParams, scale);
      EXPECT_TRUE(worst(formula(1.0 / std::sqrt(8.0), 0.0), by_runs) < 1e-5);

      FlashAttnExParams x{};
      x.start_pos = kCells - 1;
      x.kv_len = kCells;
      x.window = kCells - 1u;
      x.scale = 0.5f;
      x.soft_cap = 1.5f;
      const auto by_window = [&](IComputeGraph* graph, ITensor** out) {
        auto ext = xpcom::QueryInterface<IAttentionExt>(graph);
        return ext->FlashAttentionEx(tq.Get(), tk.Get(), tv.Get(), &x, out);
      };
      EXPECT_TRUE(worst(formula(0.5, 1.5), by_window) < 1e-5);
      x.struct_size = offsetof(FlashAttnExParams, soft_cap);
      EXPECT_TRUE(worst(formula(0.5, 0.0), by_window) < 1e-5);

      Vector bent;
      for (float value : v) bent.push_back(std::tanh(double{value}));
      EXPECT_TRUE(worst(bent, [&](IComputeGraph* graph, ITensor** out) {
        return xpcom::QueryInterface<IDecoderGraphExt>(graph)->Tanh(tv.Get(), out);
      }) < 1e-6);

      xpcom::ComPtr<IComputeGraph> graph;
      EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
      auto ext = xpcom::QueryInterface<IDecoderGraphExt>(graph.Get());
      xpcom::ComPtr<ITensor> out;
      p.struct_size = 0;
      EXPECT_EQ(ext->FlashAttentionRunsEx(tq.Get(), tk.Get(), tv.Get(), runs.Get(), rows.Get(), &p, out.Put()),
                Result::ErrInvalidArg);
      EXPECT_EQ(ext->FlashAttentionRunsEx(tq.Get(), tk.Get(), tv.Get(), runs.Get(), rows.Get(), nullptr, out.Put()),
                Result::ErrInvalidPointer);
      EXPECT_EQ(ext->Tanh(nullptr, out.Put()), Result::ErrInvalidPointer);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

int main() { return litenpu_test::RunAll("test_architectures"); }
