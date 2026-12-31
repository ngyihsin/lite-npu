// Compares Mamba, Mamba 2 and RWKV-7 with a plain implementation, and checks what sequences do with their states.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"
#include "xpcom/implements.hpp"

using namespace litenpu;
using xpcom::Result;

namespace {

using Vector = std::vector<double>;
using Rows = std::vector<Vector>;

double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double Silu(double x) { return x * Sigmoid(x); }

Vector Zip(const Vector& a, const Vector& b, const std::function<double(double, double)>& fn) {
  Vector out(a.size());
  for (size_t i = 0; i < a.size(); ++i) out[i] = fn(a[i], b[i % b.size()]);
  return out;
}
Vector Sum(const Vector& a, const Vector& b) {
  return Zip(a, b, [](double x, double y) { return x + y; });
}
Vector Product(const Vector& a, const Vector& b) {
  return Zip(a, b, [](double x, double y) { return x * y; });
}
Vector Map(Vector v, const std::function<double(double)>& fn) {
  for (double& x : v) x = fn(x);
  return v;
}
Vector Part(const Vector& v, size_t first, size_t n) {
  const auto at = v.begin() + static_cast<std::ptrdiff_t>(first);
  return Vector(at, at + static_cast<std::ptrdiff_t>(n));
}

// Evaluates one whole text with F32 weights, token by token.
class Reference {
 public:
  Reference(const std::vector<uint8_t>& gguf, const llm::SyntheticLlamaConfig& cfg) : cfg_(cfg) {
    EXPECT_TRUE(llm::ParseGguf(xpcom::ByteSlice(gguf.data(), gguf.size()), file_));
  }

  Rows Logits(const std::vector<int32_t>& text) const {
    Rows h;
    const Vector embeddings = All("token_embd.weight");
    for (int32_t id : text) h.push_back(Part(embeddings, static_cast<size_t>(id) * cfg_.n_embd, cfg_.n_embd));
    const bool rwkv = cfg_.architecture == "rwkv7";
    if (rwkv) {
      for (Vector& v : h) v = LayerNorm(v, "token_embd_norm");
    }
    Rows first_values;
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      rwkv ? Rwkv(p, first_values, h) : Mamba(p, h);
    }
    for (Vector& v : h) {
      v = rwkv ? LayerNorm(v, "output_norm") : Product(RmsNorm(v), All("output_norm.weight"));
      v = Multiply("token_embd.weight", v);
    }
    return h;
  }

 private:
  void Mamba(const std::string& p, Rows& h) const {
    const bool second = cfg_.architecture == "mamba2";
    const size_t inner = 2u * cfg_.n_embd, d = cfg_.ssm_state, k = cfg_.ssm_kernel;
    const size_t groups = second ? cfg_.ssm_groups : 1u, heads = second ? cfg_.ssm_rank : inner;
    const size_t conv = second ? inner + 2u * groups * d : inner, head_size = inner / heads;
    Rows inputs, gates, steps;
    for (const Vector& v : h) {
      const Vector all = Multiply(p + "ssm_in.weight", Product(RmsNorm(v), All(p + "attn_norm.weight")));
      gates.push_back(Part(all, second ? 0u : inner, inner));
      inputs.push_back(Part(all, second ? inner : 0u, conv));
      if (second) steps.push_back(Part(all, inner + conv, heads));
    }
    const Vector kernel = All(p + "ssm_conv1d.weight"), a = All(p + "ssm_a"), skip = All(p + "ssm_d");
    Rows state(inner, Vector(d));
    for (size_t t = 0; t < h.size(); ++t) {
      Vector x = All(p + "ssm_conv1d.bias");
      for (size_t i = 0; i < conv; ++i) {
        for (size_t back = 0; back < k && back <= t; ++back) x[i] += kernel[i * k + (k - 1u - back)] * inputs[t - back][i];
      }
      x = Map(x, Silu);
      Vector b, c, step;
      if (second) {
        b = Part(x, inner, groups * d);
        c = Part(x, inner + groups * d, groups * d);
        step = steps[t];
      } else {
        const Vector all = Multiply(p + "ssm_x.weight", x);
        step = Part(all, 0, cfg_.ssm_rank);
        b = Part(all, cfg_.ssm_rank, d);
        c = Part(all, cfg_.ssm_rank + d, d);
        if (cfg_.ssm_projection_norms) {
          for (Vector* v : {&step, &b, &c}) *v = RmsNorm(*v);
        }
        step = Multiply(p + "ssm_dt.weight", step);
      }
      step = Sum(step, All(p + "ssm_dt.bias"));
      Vector y(inner);
      for (size_t i = 0; i < inner; ++i) {
        const size_t head = i / head_size, group = head / (heads / groups);
        const double size = std::log(1.0 + std::exp(step[head]));
        for (size_t j = 0; j < d; ++j) {
          double& s = state[i][j];
          s = s * std::exp(size * (second ? a[head] : a[i * d + j])) + size * b[group * d + j] * x[i];
          y[i] += c[group * d + j] * s;
        }
        y[i] = (y[i] + x[i] * skip[second ? head : i]) * Silu(gates[t][i]);
      }
      if (second) {
        Vector normed;
        for (size_t g = 0; g < groups; ++g) {
          const Vector part = RmsNorm(Part(y, g * inner / groups, inner / groups));
          normed.insert(normed.end(), part.begin(), part.end());
        }
        y = Product(normed, All(p + "ssm_norm.weight"));
      }
      h[t] = Sum(h[t], Multiply(p + "ssm_out.weight", y));
    }
  }

  void Rwkv(const std::string& p, Rows& first_values, Rows& h) const {
    const size_t n = cfg_.n_embd, size = cfg_.rwkv_head_size;
    const Vector lerps = All(p + "time_mix_lerp_fused.weight"), zeros(n);
    const auto mix = [](const Vector& x, const Vector& previous, const Vector& share) {
      Vector out = x;
      for (size_t i = 0; i < x.size(); ++i) out[i] += (previous[i] - x[i]) * share[i];
      return out;
    };
    const auto pair = [&](const char* name, const Vector& x, const std::function<double(double)>& between) {
      const std::string at = p + "time_mix_" + name;
      return Multiply(at + "2.weight", Map(Multiply(at + "1.weight", x), between));
    };
    const auto same = [](double x) { return x; };
    const bool first_layer = first_values.empty();
    Rows state(n, Vector(size));
    Vector previous = zeros;
    for (size_t t = 0; t < h.size(); ++t) {
      const Vector x = LayerNorm(h[t], p + "attn_norm");
      Vector in[6];
      for (size_t i = 0; i < 6u; ++i) in[i] = mix(x, previous, Part(lerps, i * n, n));
      previous = x;
      const Vector r = Multiply(p + "time_mix_receptance.weight", in[0]);
      const Vector w = Map(Sum(pair("w", in[1], [](double v) { return std::tanh(v); }), All(p + "time_mix_w0.weight")),
                           [](double v) { return std::exp(-0.606531 * Sigmoid(v)); });
      Vector k = Multiply(p + "time_mix_key.weight", in[2]);
      Vector v = Multiply(p + "time_mix_value.weight", in[3]);
      const Vector a = Map(Sum(pair("a", in[4], same), All(p + "time_mix_a0.weight")), Sigmoid);
      const Vector g = pair("g", in[5], Sigmoid);
      if (first_layer) {
        first_values.push_back(v);
      } else {
        v = mix(v, first_values[t], Map(Sum(pair("v", in[3], same), All(p + "time_mix_v0.weight")), Sigmoid));
      }
      Vector unit = Product(k, All(p + "time_mix_k_k.weight"));
      const Vector k_a = All(p + "time_mix_k_a.weight"), r_k = All(p + "time_mix_r_k.weight");
      for (size_t i = 0; i < n; ++i) k[i] *= 1.0 + k_a[i] * (a[i] - 1.0);
      Vector y;
      for (size_t first = 0; first < n; first += size) {
        double square = 0.0, bonus = 0.0;
        for (size_t j = first; j < first + size; ++j) {
          square += unit[j] * unit[j];
          bonus += k[j] * r[j] * r_k[j];
        }
        for (size_t j = first; j < first + size; ++j) unit[j] /= std::sqrt(square);
        Vector out(size);
        for (size_t i = 0; i < size; ++i) {
          Vector& s = state[first + i];
          double seen = 0.0;
          for (size_t j = 0; j < size; ++j) seen -= unit[first + j] * s[j];
          for (size_t j = 0; j < size; ++j) {
            const size_t at = first + j;
            s[j] = s[j] * w[at] + v[first + i] * k[at] + seen * unit[at] * a[at];
            out[i] += s[j] * r[at];
          }
        }
        out = Centered(out, 64e-5);
        for (size_t i = 0; i < size; ++i) {
          y.push_back(out[i] * All(p + "time_mix_ln.weight")[first + i] + All(p + "time_mix_ln.bias")[first + i] +
                      v[first + i] * bonus);
        }
      }
      h[t] = Sum(h[t], Multiply(p + "time_mix_output.weight", Product(y, g)));
    }
    previous = zeros;
    for (Vector& v : h) {
      const Vector x = LayerNorm(v, p + "attn_norm_2");
      const Vector k = Multiply(p + "channel_mix_key.weight", mix(x, previous, All(p + "channel_mix_lerp_k.weight")));
      previous = x;
      v = Sum(v, Multiply(p + "channel_mix_value.weight", Map(k, [](double c) { return c > 0.0 ? c * c : 0.0; })));
    }
  }

  Vector All(const std::string& name) const {
    const llm::GgufTensorInfo* t = file_.FindTensor(name);
    EXPECT_TRUE(t != nullptr);
    if (t == nullptr) return {};
    const auto* values = reinterpret_cast<const float*>(t->data_ptr);
    return Vector(values, values + t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
  }
  Vector Multiply(const std::string& name, const Vector& x) const {
    const Vector m = All(name);
    Vector out(m.size() / x.size());
    for (size_t i = 0; i < m.size(); ++i) out[i / x.size()] += m[i] * x[i % x.size()];
    return out;
  }
  Vector RmsNorm(const Vector& x) const {
    double square = 0.0;
    for (double v : x) square += v * v;
    const double scale = 1.0 / std::sqrt(square / static_cast<double>(x.size()) + double{cfg_.rms_norm_eps});
    return Map(x, [&](double v) { return v * scale; });
  }
  static Vector Centered(const Vector& x, double eps) {
    double mean = 0.0, square = 0.0;
    for (double v : x) mean += v / static_cast<double>(x.size());
    for (double v : x) square += (v - mean) * (v - mean) / static_cast<double>(x.size());
    return Map(x, [&](double v) { return (v - mean) / std::sqrt(square + eps); });
  }
  Vector LayerNorm(const Vector& x, const std::string& name) const {
    return Sum(Product(Centered(x, double{cfg_.rms_norm_eps}), All(name + ".weight")), All(name + ".bias"));
  }

  llm::SyntheticLlamaConfig cfg_;
  llm::GgufFile file_;
};

// Can be told to fail after some graphs.
class FailingDevice : public xpcom::Implements<FailingDevice, INpuDevice> {
 public:
  explicit FailingDevice(INpuDevice* device) : device_(device) {}
  int graphs_left = 1000000;

  XPCOM_METHOD_IMPL(Result) GetDeviceInfo(DeviceInfo* out_info) const override {
    return device_->GetDeviceInfo(out_info);
  }
  XPCOM_METHOD_IMPL(Result) AllocateBuffer(size_t byte_size, uint32_t flags, IDeviceBuffer** out_buffer) override {
    return device_->AllocateBuffer(byte_size, flags, out_buffer);
  }
  XPCOM_METHOD_IMPL(Result) CreateTensor(TensorDesc desc, IDeviceBuffer* buffer, ITensor** out_tensor) override {
    return device_->CreateTensor(desc, buffer, out_tensor);
  }
  XPCOM_METHOD_IMPL(Result) CreateGraph(IComputeGraph** out_graph) override {
    if (graphs_left == 0) return Result::ErrFailure;
    --graphs_left;
    return device_->CreateGraph(out_graph);
  }
  XPCOM_METHOD_IMPL(Result) Synchronize() override { return device_->Synchronize(); }

 private:
  xpcom::ComPtr<INpuDevice> device_;
};

struct Model {
  xpcom::ComPtr<IRuntime> rt = sdk::AcquireRuntime();
  xpcom::ComPtr<FailingDevice> dev;
  std::vector<uint8_t> gguf;
  xpcom::ComPtr<IModel> model;
  Result result = Result::Ok;

  Model(BackendKind backend, const llm::SyntheticLlamaConfig& cfg)
      : Model(backend, llm::BuildSyntheticLlamaGguf(cfg)) {}
  Model(BackendKind backend, std::vector<uint8_t> file) : gguf(std::move(file)) {
    if (backend != BackendKind::Cpu) EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), Result::Ok);
    auto device = sdk::CreateDevice(rt.Get(), backend);
    dev = xpcom::MakeCom<FailingDevice>(device.Get());
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &result);
  }
};

struct Context {
  xpcom::ComPtr<IInferenceContext> ctx;
  xpcom::ComPtr<IBatchEvalExt> batch;
  xpcom::ComPtr<IKvCacheExt> cache;

  Context(const Model& m, uint32_t sequences, uint32_t chunk = 0, uint32_t len = 64) {
    ContextExParams p{};
    p.max_seq_len = len;
    p.max_sequences = sequences;
    p.max_ubatch_tokens = chunk;
    p.k_cache_type = DataType::Q8_0;  // which these models ignore
    ctx = sdk::CreateContextEx(m.model.Get(), p);
    EXPECT_TRUE(ctx != nullptr);
    batch = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
    cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get());
  }

  Result Eval(const std::vector<int32_t>& tokens) { return ctx->EvalTokens(Int32Slice(tokens.data(), tokens.size())); }
  // Evaluates tokens of one sequence, and returns the logits of the last one.
  std::vector<float> Next(const std::vector<int32_t>& tokens, int32_t seq = 0) {
    sdk::Batch b;
    for (int32_t id : tokens) b.Add(id, seq);
    BatchDesc desc = b.Get();
    desc.logit_mask = nullptr;
    EXPECT_EQ(batch->EvalBatch(&desc), Result::Ok);
    std::vector<float> logits(64);
    EXPECT_EQ(batch->GetBatchLogits(desc.n_tokens - 1u, MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
    return logits;
  }
  uint32_t Length(int32_t seq) const {
    uint32_t n = 0;
    EXPECT_EQ(batch->GetSeqLength(seq, &n), Result::Ok);
    return n;
  }
};

const std::vector<int32_t> kText = {1, 5, 9, 13, 4, 8, 22, 31, 17, 40, 3, 3, 58, 27, 6, 11};

double Worst(const std::vector<float>& got, const Vector& expected) {
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double difference = std::fabs(double{got[i]} - expected[i]);
    if (!(difference <= worst)) worst = difference;  // also NaN
  }
  return worst;
}

llm::SyntheticLlamaConfig Small(const char* arch) {
  llm::SyntheticLlamaConfig cfg{};
  cfg.architecture = arch;
  cfg.n_layers = 3;
  cfg.n_embd = 32;
  cfg.n_heads = cfg.n_kv_heads = 0;
  cfg.n_ff = 48;
  cfg.weight_type = DataType::F32;
  cfg.random_norms = true;
  cfg.tied_embeddings = true;
  cfg.ssm_state = 13;  // also has values that do not fill a SIMD register
  if (std::string(arch) == "mamba2") cfg.ssm_rank = 8;
  return cfg;
}

std::vector<llm::SyntheticLlamaConfig> Variants() {
  std::vector<llm::SyntheticLlamaConfig> all = {Small("mamba"), Small("mamba2"), Small("rwkv7")};
  llm::SyntheticLlamaConfig cfg = Small("mamba");
  cfg.ssm_projection_norms = true;  // Falcon Mamba
  cfg.ssm_kernel = 2;
  all.push_back(cfg);
  cfg = Small("mamba2");
  cfg.ssm_groups = 4;
  cfg.ssm_state = 16;
  all.push_back(cfg);
  cfg.ssm_kernel = 6;
  cfg.ssm_state = 1;  // the same shape of ssm_a as in Mamba
  all.push_back(cfg);
  cfg = Small("rwkv7");
  cfg.rwkv_head_size = 32;  // one head
  all.push_back(cfg);
  return all;
}

const char* const kArchitectures[] = {"mamba", "mamba2", "rwkv7"};

// For the graph operations.
struct Ops {
  Model m;
  explicit Ops(BackendKind backend) : m(backend, Small("rwkv7")) {}

  template <typename T>
  xpcom::ComPtr<ITensor> Make(TensorDesc desc, const std::vector<T>& data) const {
    xpcom::ComPtr<IDeviceBuffer> buffer;
    xpcom::ComPtr<ITensor> tensor;
    const auto size = static_cast<size_t>(desc.ByteSize());
    EXPECT_EQ(size, data.size() * sizeof(T));
    EXPECT_EQ(m.dev->AllocateBuffer(size, 0u, buffer.Put()), Result::Ok);
    EXPECT_EQ(m.dev->CreateTensor(desc, buffer.Get(), tensor.Put()), Result::Ok);
    EXPECT_EQ(tensor->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(data.data()), size)), Result::Ok);
    return tensor;
  }
  static std::vector<float> Read(ITensor* t) {
    TensorDesc d{};
    EXPECT_EQ(t->GetDesc(&d), Result::Ok);
    std::vector<float> v(static_cast<size_t>(d.ElementCount()));
    EXPECT_EQ(t->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(v.data()), v.size() * sizeof(float))), Result::Ok);
    return v;
  }
  using Build = std::function<Result(IRecurrentGraphExt*, ITensor**)>;
  Result Run(const Build& build, std::vector<float>& out) const {
    xpcom::ComPtr<IComputeGraph> graph;
    xpcom::ComPtr<ITensor> t;
    EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
    auto ext = xpcom::QueryInterface<IRecurrentGraphExt>(graph.Get());
    EXPECT_TRUE(ext != nullptr);
    EXPECT_EQ(build(ext.Get(), t.Put()), Result::Ok);
    EXPECT_EQ(graph->Compile(), Result::Ok);
    XPCOM_TRY(graph->Compute());
    out = Read(t.Get());
    return Result::Ok;
  }
  Result Refused(const Build& build) const {
    xpcom::ComPtr<IComputeGraph> graph;
    xpcom::ComPtr<ITensor> t;
    EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
    return build(xpcom::QueryInterface<IRecurrentGraphExt>(graph.Get()).Get(), t.Put());
  }
};

TensorDesc F32(uint64_t n0, uint64_t n1 = 1, uint64_t n2 = 1) { return TensorDesc::Make3D(DataType::F32, n0, n1, n2); }

std::vector<float> Random(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> v(n);
  for (float& x : v) x = static_cast<float>(rng() % 2001u) / 1000.0f - 1.0f;
  return v;
}

SequenceStateParams At(ITensor* states, ITensor* runs) {
  SequenceStateParams p{};
  p.states = states;
  p.runs = runs;
  return p;
}

}  // namespace

TEST_CASE(ModelsMatchThePlainImplementation) {
  for (const llm::SyntheticLlamaConfig& cfg : Variants()) {
    Rows expected;
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      Model m(backend, cfg);
      EXPECT_EQ(m.result, Result::Ok);
      if (!m.model) continue;
      if (expected.empty()) expected = Reference(m.gguf, cfg).Logits(kText);
      // Some tokens at a time, in batches or in the chunks of one batch.
      for (size_t step : {size_t{1}, size_t{2}, size_t{5}, kText.size()}) {
        Context c(m, 1), chunks(m, 1, static_cast<uint32_t>(step));
        double worst = 0.0;
        for (size_t at = 0; at < kText.size(); at += step) {
          const size_t end = std::min(at + step, kText.size());
          const std::vector<int32_t> part(kText.begin() + static_cast<std::ptrdiff_t>(at),
                                          kText.begin() + static_cast<std::ptrdiff_t>(end));
          worst = std::max(worst, Worst(c.Next(part), expected[end - 1u]));
        }
        worst = std::max(worst, Worst(chunks.Next(kText), expected.back()));
        if (!(worst < 2e-5)) std::cerr << cfg.architecture << ", " << step << " at a time: " << worst << "\n";
        EXPECT_TRUE(worst < 2e-5);
      }
      // Two texts whose tokens alternate, where one starts later.
      for (uint32_t chunk : {0u, 7u}) {
        Context c(m, 3, chunk);
        sdk::Batch batch;
        std::vector<size_t> places;
        for (size_t i = 0; i < kText.size(); ++i) {
          for (int32_t seq : {2, 0}) {
            if (seq == 0 && i < 3u) continue;
            places.push_back(seq == 0 ? i - 3u : i);
            batch.Add(kText[places.back()], seq, true);
          }
        }
        BatchDesc desc = batch.Get();
        EXPECT_EQ(c.batch->EvalBatch(&desc), Result::Ok);
        for (uint32_t i = 0; i < places.size(); ++i) {
          std::vector<float> logits(64);
          EXPECT_EQ(c.batch->GetBatchLogits(i, MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
          EXPECT_TRUE(Worst(logits, expected[places[i]]) < 2e-5);
        }
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(SequencesKeepTheirStates) {
  for (const char* arch : kArchitectures) {
    Model m(BackendKind::Cpu, Small(arch));
    const Rows expected = Reference(m.gguf, Small(arch)).Logits(kText);
    const std::vector<int32_t> start(kText.begin(), kText.begin() + 8), rest(kText.begin() + 8, kText.end());
    const auto right = [&](const std::vector<float>& logits) { return Worst(logits, expected.back()) < 2e-5; };
    Context c(m, 3, 3);
    EXPECT_EQ(c.Eval(start), Result::Ok);

    // Copies share a state until one goes on. All sequences are in use, which is when the fewest rows are free.
    for (int32_t to : {1, 2}) EXPECT_EQ(c.batch->SeqCopy(0, to, 0, -1), Result::Ok);
    (void)c.Next({7, 7, 7}, 1);
    (void)c.Next({9}, 2);
    EXPECT_TRUE(right(c.Next(rest, 0)));
    EXPECT_EQ(c.batch->SeqRemove(0, 0, -1), Result::Ok);
    EXPECT_EQ(c.Length(0), 0u);
    EXPECT_TRUE(right(c.Next(kText, 0)));  // starts from zeros again
    EXPECT_EQ(c.batch->SeqKeep(1), Result::Ok);
    EXPECT_EQ(c.Length(0), 0u);
    EXPECT_EQ(c.Length(1), 11u);
    EXPECT_EQ(c.batch->SeqCopy(0, 1, 0, -1), Result::Ok);  // of an empty one
    EXPECT_EQ(c.Length(1), 0u);
    EXPECT_TRUE(right(c.Next(kText, 1)));

    // All sequences in one batch, after they were copies of each other.
    EXPECT_EQ(c.batch->SeqRemove(1, 0, -1), Result::Ok);
    (void)c.Next(start, 0);
    for (int32_t to : {1, 2}) EXPECT_EQ(c.batch->SeqCopy(0, to, 0, 8), Result::Ok);
    sdk::Batch batch;
    for (int32_t id : rest) {
      for (int32_t seq : {0, 1, 2}) batch.Add(seq == 1 ? 7 : id, seq, true);
    }
    BatchDesc desc = batch.Get();
    EXPECT_EQ(c.batch->EvalBatch(&desc), Result::Ok);
    for (uint32_t i : {desc.n_tokens - 3u, desc.n_tokens - 1u}) {
      std::vector<float> logits(64);
      EXPECT_EQ(c.batch->GetBatchLogits(i, MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
      EXPECT_TRUE(right(logits));
    }

    // What a state can't do changes nothing.
    Context s(m, 2);
    (void)s.Next(start);
    (void)s.Next(kText, 1);
    EXPECT_EQ(s.batch->SeqRemove(0, 4, -1), Result::ErrNotImplemented);
    EXPECT_EQ(s.batch->SeqRemove(0, 0, 4), Result::ErrNotImplemented);
    EXPECT_EQ(s.batch->SeqRemove(0, 8, -1), Result::Ok);  // nothing is there
    EXPECT_EQ(s.batch->SeqCopy(0, 1, 0, 4), Result::ErrNotImplemented);
    EXPECT_EQ(s.batch->SeqCopy(0, 1, 0, 8), Result::ErrNotImplemented);  // would leave the end of the other one
    EXPECT_EQ(s.batch->SeqCopy(0, 1, 2, -1), Result::ErrNotImplemented);
    EXPECT_EQ(s.batch->SeqShift(0, 0, -1, 1), Result::ErrNotImplemented);
    EXPECT_EQ(s.cache->TruncateKvCache(5), Result::ErrNotImplemented);
    EXPECT_EQ(s.cache->TruncateKvCache(9), Result::ErrOutOfRange);
    EXPECT_EQ(s.cache->TruncateKvCache(8), Result::Ok);
    EXPECT_EQ(s.cache->ShiftKvCache(1, 2), Result::ErrNotImplemented);
    EXPECT_EQ(s.Length(0), 8u);
    EXPECT_TRUE(right(s.Next(rest)));
    EXPECT_EQ(s.cache->TruncateKvCache(0), Result::Ok);
    EXPECT_TRUE(right(s.Next(kText)));
    EXPECT_EQ(s.ctx->ResetKvCache(), Result::Ok);
    EXPECT_EQ(s.Length(1), 0u);
    EXPECT_TRUE(right(s.Next(kText)));

    KvCacheStats stats{};
    EXPECT_EQ(s.cache->GetKvCacheStats(&stats), Result::Ok);
    EXPECT_TRUE(stats.k_cache_type == DataType::F32 && stats.v_cache_type == DataType::F32);
    // Two rows for each of the two sequences.
    const uint64_t values = std::string(arch) == "rwkv7"    ? 32u + 32u * 8u + 32u
                            : std::string(arch) == "mamba2" ? 3u * (64u + 26u) + 64u * 13u
                                                            : 3u * 64u + 64u * 13u;
    EXPECT_EQ(stats.allocated_bytes, 4u * 3u * values * sizeof(float));
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(FailedBatchesChangeNoState) {
  for (const char* arch : kArchitectures) {
    Model m(BackendKind::Cpu, Small(arch));
    const Rows expected = Reference(m.gguf, Small(arch)).Logits(kText);
    const std::vector<int32_t> start(kText.begin(), kText.begin() + 8), rest(kText.begin() + 8, kText.end());
    Context c(m, 1, 2);
    EXPECT_EQ(c.Eval(start), Result::Ok);
    for (int good : {0, 1, 3}) {
      m.dev->graphs_left = good;
      EXPECT_EQ(c.Eval({50, 51, 52, 53, 54, 55, 56, 57}), Result::ErrFailure);
      EXPECT_EQ(c.Length(0), 8u);
    }
    m.dev->graphs_left = 1000000;
    EXPECT_TRUE(Worst(c.Next(rest), expected.back()) < 2e-5);

    // Two sequences with states of their own go on in one batch, which fails at first.
    Context two(m, 2, 6);
    (void)two.Next(start, 0);
    (void)two.Next({kText[0], kText[1]}, 1);
    sdk::Batch batch;
    for (size_t i = 8; i < kText.size(); ++i) {
      batch.Add(kText[i], 0, true);
      batch.Add(kText[i - 6u], 1, true);
    }
    BatchDesc desc = batch.Get();
    for (int good : {0, 1, 2}) {
      m.dev->graphs_left = good;
      EXPECT_EQ(two.batch->EvalBatch(&desc), Result::ErrFailure);
    }
    m.dev->graphs_left = 1000000;
    EXPECT_EQ(two.batch->EvalBatch(&desc), Result::Ok);
    for (uint32_t i = 0; i < desc.n_tokens; ++i) {
      std::vector<float> logits(64);
      EXPECT_EQ(two.batch->GetBatchLogits(i, MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
      EXPECT_TRUE(Worst(logits, expected[i % 2u == 0u ? 8u + i / 2u : 2u + i / 2u]) < 2e-5);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(StatesCanBeSavedAndLoaded) {
  for (const char* arch : kArchitectures) {
    Model m(BackendKind::Cpu, Small(arch));
    const Rows expected = Reference(m.gguf, Small(arch)).Logits(kText);
    const std::vector<int32_t> start(kText.begin(), kText.begin() + 8), rest(kText.begin() + 8, kText.end());
    Context from(m, 1), to(m, 2);
    xpcom::ComPtr<xpcom::IBuffer> empty, saved;
    EXPECT_EQ(from.cache->SaveState(empty.Put()), Result::Ok);
    EXPECT_EQ(from.Eval(start), Result::Ok);
    EXPECT_EQ(from.cache->SaveState(saved.Put()), Result::Ok);
    const auto bytes = [](xpcom::IBuffer* b) {
      const xpcom::ByteSlice s = b->AsByteSlice();
      return std::vector<uint8_t>(s.data, s.data + s.length);
    };
    const std::vector<uint8_t> state = bytes(saved.Get()), nothing = bytes(empty.Get());
    const auto load = [&](Context& c, const std::vector<uint8_t>& s) { return c.cache->LoadState(xpcom::ByteSlice(s.data(), s.size())); };
    (void)to.Next(kText);
    (void)to.Next({4, 5}, 1);
    EXPECT_EQ(to.batch->SeqCopy(1, 0, 0, -1), Result::Ok);  // the state is then also the one of the other sequence
    EXPECT_EQ(load(to, state), Result::Ok);
    EXPECT_EQ(to.Length(0), 8u);
    EXPECT_TRUE(Worst(to.Next(rest), expected.back()) < 2e-5);
    Context other(m, 1);
    const std::vector<float> alone = other.Next({4, 5, 6});
    EXPECT_TRUE(to.Next({6}, 1) == alone);
    EXPECT_EQ(load(to, nothing), Result::Ok);
    EXPECT_EQ(to.Length(0), 0u);
    EXPECT_TRUE(Worst(to.Next(kText), expected.back()) < 2e-5);

    std::vector<uint8_t> bad = state;
    bad.pop_back();
    EXPECT_EQ(load(to, bad), Result::ErrInvalidArg);
    llm::SyntheticLlamaConfig cfg = Small(arch);
    cfg.seed = 77;
    Model twin(BackendKind::Cpu, cfg);
    Context c(twin, 1);
    EXPECT_EQ(load(c, state), Result::ErrInvalidArg);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GenerationReusesAStateOnlyIfTheTextGoesOn) {
  for (const char* arch : kArchitectures) {
    Model m(BackendKind::Cpu, Small(arch));
    Context c(m, 1, 0, 40), fresh(m, 1, 0, 40);
    const auto generate = [](Context& context, std::vector<int32_t> prompt, bool reuse, uint32_t n, uint32_t* reused) {
      GenerationExParams p{};
      p.max_new_tokens = n;
      p.temperature = 0.0f;
      p.reuse_kv_prefix = reuse ? 1u : 0u;
      p.context_shift = 1;
      p.stop_token_id = 1000;  // no token
      auto ext = xpcom::QueryInterface<IGenerationExt>(context.ctx.Get());
      xpcom::ComPtr<xpcom::IBuffer> text;
      GenerationStats stats{};
      EXPECT_EQ(ext->GenerateEx(Int32Slice(prompt.data(), prompt.size()), &p, nullptr, text.Put(), &stats), Result::Ok);
      EXPECT_EQ(ext->GetReusedTokenCount(reused), Result::Ok);
      if (!text) return std::string();
      const xpcom::ByteSlice s = text->AsByteSlice();
      return std::string(reinterpret_cast<const char*>(s.data), s.length);
    };
    uint32_t reused = 0;
    std::vector<int32_t> prompt(kText.begin(), kText.begin() + 6);
    (void)generate(c, prompt, true, 1, &reused);  // the only new token is not evaluated
    EXPECT_EQ(reused, 0u);
    prompt.insert(prompt.end(), {12, 14, 16});
    std::string expected = generate(fresh, prompt, false, 4, &reused);
    EXPECT_TRUE(generate(c, prompt, true, 4, &reused) == expected);
    EXPECT_EQ(reused, 6u);
    prompt[4] = 33;
    expected = generate(fresh, prompt, false, 4, &reused);
    EXPECT_TRUE(generate(c, prompt, true, 4, &reused) == expected);
    EXPECT_EQ(reused, 0u);
    // Stops when the context is full, since a state can't forget its first tokens.
    (void)generate(c, prompt, false, 100, &reused);
    EXPECT_EQ(c.Length(0), 40u);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(EmbeddingsLeaveOtherSequencesAlone) {
  for (const char* arch : kArchitectures) {
    Model m(BackendKind::Cpu, Small(arch));
    const Rows expected = Reference(m.gguf, Small(arch)).Logits(kText);
    Context c(m, 2, 3), alone(m, 2);
    const std::vector<int32_t> start(kText.begin(), kText.begin() + 8), rest(kText.begin() + 8, kText.end());
    for (int32_t seq : {0, 1}) (void)c.Next(start, seq);
    const auto embed = [](Context& context, const std::vector<std::pair<int32_t, int32_t>>& tokens, int32_t seq) {
      sdk::Batch b;
      for (const auto& [id, s] : tokens) b.Add(id, s);
      BatchDesc desc = b.Get();
      desc.logit_mask = nullptr;
      EmbeddingParams p{};
      p.pooling = PoolingType::Mean;
      auto ext = xpcom::QueryInterface<IEmbeddingExt>(context.ctx.Get());
      EXPECT_EQ(ext->Embed(&desc, &p), Result::Ok);
      std::vector<float> v(32);
      EXPECT_EQ(ext->GetEmbedding(seq, MutableFloatSlice(v.data(), v.size())), Result::Ok);
      return v;
    };
    for (int round = 0; round < 3; ++round) {
      const std::vector<float> both = embed(c, {{3, 1}, {5, 0}, {8, 1}, {6, 0}, {7, 0}}, 0);
      const std::vector<float> one = embed(alone, {{5, 0}, {6, 0}, {7, 0}}, 0);
      for (size_t i = 0; i < one.size(); ++i) EXPECT_TRUE(std::fabs(both[i] - one[i]) < 1e-5f);
    }
    for (int32_t seq : {0, 1}) EXPECT_TRUE(Worst(c.Next(rest, seq), expected.back()) < 2e-5);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(BadFilesAreRefused) {
  {
    using Change = std::function<void(llm::SyntheticLlamaConfig&)>;
    const auto refused = [](const char* arch, const Change& change) {
      llm::SyntheticLlamaConfig cfg = Small(arch);
      change(cfg);
      return Model(BackendKind::Cpu, cfg).result;
    };
    EXPECT_EQ(refused("mamba", [](auto& c) { c.ssm_kernel = 1; }), Result::ErrInvalidArg);
    EXPECT_EQ(refused("mamba2", [](auto& c) { c.ssm_rank = 6; }), Result::ErrInvalidArg);  // 64 / 6
    EXPECT_EQ(refused("mamba2", [](auto& c) { c.ssm_groups = 3; }), Result::ErrInvalidArg);
    EXPECT_EQ(refused("rwkv7", [](auto& c) { c.rwkv_head_size = 5; }), Result::ErrInvalidArg);
    EXPECT_EQ(refused("rwkv7", [](auto& c) { c.rwkv_head_size = 0; }), Result::ErrInvalidArg);

    // Other names or sizes in the bytes of the file.
    const auto patched = [](const char* arch, const std::string& from, const std::string& to, const uint32_t* value) {
      std::vector<uint8_t> file = llm::BuildSyntheticLlamaGguf(Small(arch));
      const auto at = std::search(file.begin(), file.end(), from.begin(), from.end());
      EXPECT_TRUE(at != file.end());
      if (at == file.end()) return Result::Ok;
      std::copy(to.begin(), to.end(), at);
      // After a key is its type, which has four bytes.
      if (value != nullptr) std::memcpy(&*at + from.size() + 4u, value, sizeof(*value));
      return Model(BackendKind::Cpu, std::move(file)).result;
    };
    for (const char* name : {"blk.1.ssm_in", "blk.1.ssm_conv1d", "blk.2.ssm_a", "blk.2.ssm_d", "blk.0.ssm_out"}) {
      std::string other = name;
      other.back() = '?';
      for (const char* arch : {"mamba", "mamba2"}) EXPECT_EQ(patched(arch, name, other, nullptr), Result::ErrNotFound);
    }
    for (const char* name : {"blk.1.time_mix_w1", "blk.1.time_mix_v2", "blk.0.time_mix_g1", "blk.1.time_mix_lerp_fused",
                             "blk.2.channel_mix_key", "token_embd_norm", "blk.0.time_mix_ln"}) {
      std::string other = name;
      other.back() = '?';
      EXPECT_EQ(patched("rwkv7", name, other, nullptr), Result::ErrNotFound);
    }
    for (uint32_t size : {0u, 1u, 63u, 0x7FFFFFFFu, 0xFFFFFFFFu}) {
      for (std::string key : {"ssm.conv_kernel", "ssm.inner_size", "ssm.state_size", "ssm.time_step_rank"}) {
        EXPECT_EQ(patched("mamba", key, key, &size), Result::ErrInvalidArg);
        EXPECT_EQ(patched("mamba2", key, key, &size), Result::ErrInvalidArg);
      }
      EXPECT_EQ(patched("rwkv7", "wkv.head_size", "wkv.head_size", &size), size == 1u ? Result::Ok : Result::ErrInvalidArg);
    }
    const uint32_t shifts = 1;
    EXPECT_EQ(patched("rwkv7", "token_shift_count", "token_shift_count", &shifts), Result::ErrNotImplemented);
    EXPECT_EQ(patched("rwkv7", "blk.0.time_mix_v0", "blk.0.time_mix_v?", nullptr), Result::Ok);  // not used there
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GraphOperationsFollowTheirFormulas) {
  for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
    const Ops ops(backend);
    std::vector<float> out;

    // Two tokens after a state with the tokens (1, 2) and (3, 4), and one token of a new sequence.
    for (DataType type : {DataType::F32, DataType::F16}) {
      auto x = ops.Make(F32(2, 3), std::vector<float>{5, 6, 7, 8, 9, 10});
      auto kernel = type == DataType::F32
                        ? ops.Make(TensorDesc::Make2D(type, 3, 2), std::vector<float>{1, 0, 0, 4, 2, 1})
                        : ops.Make(TensorDesc::Make2D(type, 3, 2), std::vector<uint16_t>{0x3C00, 0, 0, 0x4400, 0x4000, 0x3C00});
      auto states = ops.Make(F32(4, 3), std::vector<float>{0, 0, 0, 0, 1, 2, 3, 4, 90, 91, 92, 93});
      auto runs = ops.Make(TensorDesc::Make2D(DataType::I32, 3, 2), std::vector<int32_t>{2, 1, 0, 1, -1, 2});
      SequenceStateParams p = At(states.Get(), runs.Get());
      EXPECT_EQ(ops.Run([&](IRecurrentGraphExt* g, ITensor** t) { return g->CausalConv(x.Get(), kernel.Get(), &p, t); }, out), Result::Ok);
      EXPECT_TRUE(out == (std::vector<float>{1, 4 * 2 + 2 * 4 + 6, 3, 4 * 4 + 2 * 6 + 8, 0, 10}));
      EXPECT_TRUE(Ops::Read(states.Get()) == (std::vector<float>{5, 6, 7, 8, 1, 2, 3, 4, 0, 0, 9, 10}));
    }
    // One token, so that the state moves up by one. In place gives the same as from another row.
    {
      auto x = ops.Make(F32(1, 1), std::vector<float>{4});
      auto kernel = ops.Make(F32(4, 1), std::vector<float>{1, 10, 100, 1000});
      for (int32_t write : {0, 1}) {
        auto states = ops.Make(F32(3, 2), std::vector<float>{1, 2, 3, 7, 7, 7});
        auto runs = ops.Make(TensorDesc::Make2D(DataType::I32, 3, 1), std::vector<int32_t>{1, 0, write});
        SequenceStateParams p = At(states.Get(), runs.Get());
        EXPECT_EQ(ops.Run([&](IRecurrentGraphExt* g, ITensor** t) { return g->CausalConv(x.Get(), kernel.Get(), &p, t); }, out), Result::Ok);
        EXPECT_TRUE(out == std::vector<float>{4321});
        EXPECT_TRUE(Ops::Read(states.Get()) ==
                    (write == 0 ? std::vector<float>{2, 3, 4, 7, 7, 7} : std::vector<float>{1, 2, 3, 2, 3, 4}));
      }
    }

    // The two scans against their formulas, with a state in place, another one that moves, and a new one.
    constexpr size_t kTokens = 6, kHeads = 4, kSize = 3, kState = 9, kGroups = 2, kInner = kHeads * kSize;
    const std::vector<int32_t> run_list = {3, 0, 0, 2, 1, 3, 1, -1, 2};
    auto runs = ops.Make(TensorDesc::Make2D(DataType::I32, 3, 3), run_list);
    const auto for_tokens = [&](const std::function<void(size_t token, Vector& state)>& fn, const std::vector<float>& before) {
      const size_t size = before.size() / 4u;
      Vector after(before.begin(), before.end());
      size_t token = 0;
      for (size_t r = 0; r < run_list.size(); r += 3u) {
        Vector state(size);
        if (run_list[r + 1] >= 0) state = Part(Vector(before.begin(), before.end()), static_cast<size_t>(run_list[r + 1]) * size, size);
        for (int32_t i = 0; i < run_list[r]; ++i) fn(token++, state);
        std::copy(state.begin(), state.end(), after.begin() + run_list[r + 2] * static_cast<std::ptrdiff_t>(size));
      }
      return after;
    };
    for (const bool one_decay : {false, true}) {
      const size_t decays = one_decay ? 1u : kState;
      const std::vector<float> x = Random(kInner * kTokens, 1), step = Random(kHeads * kTokens, 2);
      std::vector<float> a = Random(decays * kHeads, 3);
      a[0] = -400.0f;  // e^x of this is below the smallest float
      const std::vector<float> b = Random(kState * kGroups * kTokens, 4), c = Random(kState * kGroups * kTokens, 5);
      const std::vector<float> before = Random(kState * kInner * 4u, 6);
      auto states = ops.Make(F32(kState * kInner, 4), before);
      SequenceStateParams p = At(states.Get(), runs.Get());
      auto tx = ops.Make(F32(kInner, kTokens), x), ts = ops.Make(F32(kHeads, kTokens), step), ta = ops.Make(F32(decays, kHeads), a);
      auto tb = ops.Make(F32(kState, kGroups, kTokens), b), tc = ops.Make(F32(kState, kGroups, kTokens), c);
      EXPECT_EQ(ops.Run([&](IRecurrentGraphExt* g, ITensor** t) {
        return g->SelectiveScan(tx.Get(), ts.Get(), ta.Get(), tb.Get(), tc.Get(), &p, t);
      }, out), Result::Ok);
      Vector expected(kInner * kTokens);
      const Vector after = for_tokens([&](size_t t, Vector& s) {
        for (size_t i = 0; i < kInner; ++i) {
          const size_t h = i / kSize, at = (t * kGroups + h / (kHeads / kGroups)) * kState;
          const double d = std::log(1.0 + std::exp(double{step[t * kHeads + h]}));
          for (size_t j = 0; j < kState; ++j) {
            double& v = s[i * kState + j];
            v = v * std::exp(d * a[h * decays + (one_decay ? 0u : j)]) + d * b[at + j] * x[t * kInner + i];
            expected[t * kInner + i] += c[at + j] * v;
          }
        }
      }, before);
      EXPECT_TRUE(Worst(out, expected) < 2e-6);
      EXPECT_TRUE(Worst(Ops::Read(states.Get()), after) < 3e-6);  // the values go up to 8
    }
    {
      constexpr size_t kLong = 11, kAll = kLong * kHeads;
      std::vector<float> in[6];
      xpcom::ComPtr<ITensor> t[6];
      for (uint32_t i = 0; i < 6u; ++i) {
        in[i] = Random(kAll * kTokens, 10u + i);
        t[i] = ops.Make(F32(kLong, kHeads, kTokens), in[i]);
      }
      const std::vector<float> before = Random(kAll * kLong * 4u, 20);
      auto states = ops.Make(F32(kAll * kLong, 4), before);
      SequenceStateParams p = At(states.Get(), runs.Get());
      EXPECT_EQ(ops.Run([&](IRecurrentGraphExt* g, ITensor** result) {
        return g->Rwkv7Scan(t[0].Get(), t[1].Get(), t[2].Get(), t[3].Get(), t[4].Get(), t[5].Get(), &p, result);
      }, out), Result::Ok);
      Vector expected(kAll * kTokens);
      const Vector after = for_tokens([&](size_t token, Vector& s) {
        for (size_t i = 0; i < kAll; ++i) {
          const size_t head = token * kAll + i / kLong * kLong;
          double m = 0.0;
          for (size_t j = 0; j < kLong; ++j) m += in[4][head + j] * s[i * kLong + j];
          for (size_t j = 0; j < kLong; ++j) {
            double& v = s[i * kLong + j];
            v = v * in[1][head + j] + double{in[3][token * kAll + i]} * in[2][head + j] + m * in[5][head + j];
            expected[token * kAll + i] += in[0][head + j] * v;
          }
        }
      }, before);
      EXPECT_TRUE(Worst(out, expected) < 2e-5);
      EXPECT_TRUE(Worst(Ops::Read(states.Get()), after) < 1e-5);
    }

    auto sums = ops.Make(F32(3, 1, 2), std::vector<float>{1, 2, 3, 4, 5, 6});
    EXPECT_EQ(ops.Run([&](IRecurrentGraphExt* g, ITensor** t) { return g->SumRows(sums.Get(), t); }, out), Result::Ok);
    EXPECT_TRUE(out == (std::vector<float>{6, 15}));
    // Relu, Exp, and a factor for each row, which these models also need.
    xpcom::ComPtr<IComputeGraph> graph;
    xpcom::ComPtr<ITensor> relu, exp, scaled;
    EXPECT_EQ(ops.m.dev->CreateGraph(graph.Put()), Result::Ok);
    auto unary = xpcom::QueryInterface<IUnaryGraphExt>(graph.Get());
    auto values = ops.Make(F32(2, 2), std::vector<float>{-1, 0, 1, 2}), factors = ops.Make(F32(1, 2), std::vector<float>{3, 5});
    EXPECT_EQ(unary->Unary(UnaryOp::Relu, values.Get(), relu.Put()), Result::Ok);
    EXPECT_EQ(unary->Unary(UnaryOp::Exp, values.Get(), exp.Put()), Result::Ok);
    EXPECT_EQ(graph->Mul(values.Get(), factors.Get(), scaled.Put()), Result::Ok);
    EXPECT_EQ(graph->Compile(), Result::Ok);
    EXPECT_EQ(graph->Compute(), Result::Ok);
    EXPECT_TRUE(Ops::Read(relu.Get()) == (std::vector<float>{0, 0, 1, 2}));
    EXPECT_TRUE(Worst(Ops::Read(exp.Get()), {std::exp(-1.0), 1.0, std::exp(1.0), std::exp(2.0)}) < 1e-6);
    EXPECT_TRUE(Ops::Read(scaled.Get()) == (std::vector<float>{-3, 0, 5, 10}));
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GraphOperationsRefuseBadInput) {
  for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
    const Ops ops(backend);
    std::vector<float> out;
    auto x = ops.Make(F32(2, 4), Random(8, 1)), kernel = ops.Make(F32(2, 2), Random(4, 2));
    const std::vector<float> before = Random(6, 3);
    auto states = ops.Make(F32(2, 3), before);
    const auto runs = [&](std::vector<int32_t> list) {
      return ops.Make(TensorDesc::Make2D(DataType::I32, 3, list.size() / 3u), list);
    };
    const auto conv = [&](ITensor* in, ITensor* weights, SequenceStateParams p) {
      return Ops::Build([=](IRecurrentGraphExt* g, ITensor** t) mutable { return g->CausalConv(in, weights, &p, t); });
    };
    // The lists are only read when the graph runs. Nothing may change then.
    constexpr int32_t kMax = 0x7FFFFFFF;
    for (const std::vector<int32_t>& list : std::vector<std::vector<int32_t>>{
             {3, -1, 0},                 // too few tokens
             {5, -1, 0},                 // too many
             {2, -1, 0, 3, -1, 1},
             {-1, -1, 0, 5, -1, 1},
             {kMax, -1, 0, kMax, -1, 1, 6, -1, 2},
             {4, -2, 0},                 // rows that do not exist
             {4, 3, 0},
             {4, 0, -1},
             {4, 0, 3},
             {2, -1, 1, 2, -1, 1},       // two states in the same row
             {2, 0, 1, 2, 1, 2},         // reads what another run writes, in both orders
             {2, 1, 2, 2, 0, 1},
         }) {
      auto bad = runs(list);
      EXPECT_TRUE(xpcom::Failed(ops.Run(conv(x.Get(), kernel.Get(), At(states.Get(), bad.Get())), out)));
      EXPECT_TRUE(Ops::Read(states.Get()) == before);
    }
    auto good = runs({4, 0, 0});
    auto shared = runs({2, 0, 1, 0, 0, 2, 2, 0, 0});  // another run writes the row that all read
    EXPECT_TRUE(xpcom::Failed(ops.Run(conv(x.Get(), kernel.Get(), At(states.Get(), shared.Get())), out)));
    shared = runs({4, 0, 1, 0, 0, 2});  // two can read the same row, and a run can be empty
    EXPECT_EQ(ops.Run(conv(x.Get(), kernel.Get(), At(states.Get(), shared.Get())), out), Result::Ok);
    EXPECT_EQ(Ops::Read(states.Get())[4], before[0]);

    // Shapes, when the graph is built.
    const SequenceStateParams p = At(states.Get(), good.Get());
    auto narrow = ops.Make(F32(1, 4), Random(4, 1)), wide = ops.Make(F32(4, 2), Random(8, 1)), one = ops.Make(F32(1, 2), Random(2, 1));
    EXPECT_EQ(ops.Refused(conv(narrow.Get(), kernel.Get(), p)), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused(conv(x.Get(), wide.Get(), p)), Result::ErrInvalidArg);  // needs longer states
    EXPECT_EQ(ops.Refused(conv(x.Get(), one.Get(), p)), Result::ErrInvalidArg);   // no state at all
    EXPECT_EQ(ops.Refused(conv(good.Get(), kernel.Get(), p)), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused(conv(x.Get(), kernel.Get(), At(states.Get(), x.Get()))), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused(conv(x.Get(), kernel.Get(), At(good.Get(), good.Get()))), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused(conv(x.Get(), kernel.Get(), At(nullptr, good.Get()))), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused(conv(x.Get(), kernel.Get(), At(states.Get(), nullptr))), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused(conv(nullptr, kernel.Get(), p)), Result::ErrInvalidPointer);
    EXPECT_EQ(ops.Refused([&](IRecurrentGraphExt* g, ITensor** t) { return g->CausalConv(x.Get(), kernel.Get(), nullptr, t); }),
              Result::ErrInvalidPointer);
    SequenceStateParams old = p;
    old.struct_size = 0;
    EXPECT_EQ(ops.Refused(conv(x.Get(), kernel.Get(), old)), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused([&](IRecurrentGraphExt* g, ITensor** t) { return g->SumRows(good.Get(), t); }), Result::ErrInvalidArg);
    EXPECT_EQ(ops.Refused([&](IRecurrentGraphExt* g, ITensor** t) { return g->SumRows(nullptr, t); }), Result::ErrInvalidPointer);

    // One of the inputs of the scans has another shape. The names are the numbers of the inputs.
    const std::vector<TensorDesc> scan = {F32(4, 4), F32(2, 4), F32(3, 2), F32(3, 4), F32(3, 4), F32(12, 2)};
    const std::vector<TensorDesc> rwkv = {F32(2, 2, 4), F32(2, 2, 4), F32(2, 2, 4), F32(2, 2, 4),
                                          F32(2, 2, 4), F32(2, 2, 4), F32(8, 2)};
    const auto build = [&](std::vector<TensorDesc> shapes, size_t null) {
      std::vector<xpcom::ComPtr<ITensor>> t;
      for (const TensorDesc& d : shapes) t.push_back(ops.Make(d, std::vector<float>(static_cast<size_t>(d.ElementCount()))));
      if (null < t.size()) t[null] = nullptr;
      return ops.Refused([&](IRecurrentGraphExt* g, ITensor** result) {
        SequenceStateParams s = At(t.back().Get(), good.Get());
        return shapes.size() == 6u
                   ? g->SelectiveScan(t[0].Get(), t[1].Get(), t[2].Get(), t[3].Get(), t[4].Get(), &s, result)
                   : g->Rwkv7Scan(t[0].Get(), t[1].Get(), t[2].Get(), t[3].Get(), t[4].Get(), t[5].Get(), &s, result);
      });
    };
    for (const std::vector<TensorDesc>& shapes : {scan, rwkv}) {
      EXPECT_EQ(build(shapes, 99), Result::Ok);
      for (size_t i = 0; i < shapes.size(); ++i) {
        std::vector<TensorDesc> other = shapes;
        other[i] = F32(shapes[i].ne[0] + 3u, shapes[i].ne[1], shapes[i].ne[2]);
        EXPECT_EQ(build(other, 99), Result::ErrInvalidArg);
        if (i + 1u < shapes.size()) {
          other[i] = F32(shapes[i].ne[0], shapes[i].ne[1] + 1u, shapes[i].ne[2]);
          EXPECT_EQ(build(other, 99), Result::ErrInvalidArg);
          EXPECT_EQ(build(shapes, i), Result::ErrInvalidPointer);
        }
      }
    }

    // Parts of rows that are not F32 are refused when the graph is built.
    xpcom::ComPtr<IComputeGraph> graph;
    xpcom::ComPtr<ITensor> t;
    EXPECT_EQ(ops.m.dev->CreateGraph(graph.Put()), Result::Ok);
    auto rows = xpcom::QueryInterface<IRowGraphExt>(graph.Get());
    EXPECT_EQ(rows->SliceRows(good.Get(), 0, 1, t.Put()), Result::ErrInvalidArg);
    EXPECT_EQ(rows->JoinRows(good.Get(), good.Get(), t.Put()), Result::ErrInvalidArg);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

int main() { return litenpu_test::RunAll("test_recurrent"); }
