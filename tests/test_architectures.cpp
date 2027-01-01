// Compares model architectures with a plain implementation of what they should calculate.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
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
  bool exact_gelu = false;
  bool relu_squared = false;
  bool encoder = false;
  std::vector<double> alibi_slopes;  // of the heads, if they are used instead of RoPE
  bool layer_norm = false;
  bool parallel = false;
  bool neox_rope = true;
  bool rope_in_window_only = false;
  double logit_scale = 1.0;
  double rope_base = 10000.0;
  double rope_scale = 1.0;
  double window_rope_base = 10000.0;
  double window_rope_scale = 1.0;
  bool long_factors = false;
  uint32_t window = 0;
  std::function<bool(uint32_t layer)> windowed = [](uint32_t) { return false; };
  double attention_scale = 0.0;
  double attention_cap = 0.0;
  double logit_cap = 0.0;
  bool normalized_experts = false;
  bool softmax_after_selection = false;
  bool clamped_glu = false;
  std::vector<double> yarn;  // what the RoPE frequencies are multiplied by
  double rope_magnitude = 1.0;
  bool sigmoid_experts = false;
  double expert_scale = 1.0;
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
    for (uint32_t l = 0; l + cfg_.n_extra_layers < cfg_.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      const Rows attention = Attention(p, l, h);
      const Rows before = h;
      for (size_t i = 0; i < h.size(); ++i) {
        const bool norm_of_ffn = Has(p + "attn_sinks.weight");  // the name has another meaning in gpt-oss
        Add(h[i], Has(p + "post_attention_norm.weight") && !norm_of_ffn ? Norm(attention[i], p + "post_attention_norm.weight")
                                                        : attention[i]);
        const Vector& read = e_.parallel ? before[i] : h[i];
        const Vector x = Norm(read, p + (norm_of_ffn                 ? "post_attention_norm.weight"
                                         : Has(p + "ffn_norm.weight") ? "ffn_norm.weight"
                                                                      : "attn_norm.weight"));
        if (Has(p + "ffn_gate_inp.weight")) {
          Add(h[i], Experts(p, x));
          continue;
        }
        Vector up = Multiply(p + "ffn_up.weight", x);
        Vector gate;
        if (Has(p + "ffn_gate.weight")) {
          gate = Multiply(p + "ffn_gate.weight", x);
        } else if (up.size() == 2u * cfg_.n_ff) {
          gate.assign(up.begin(), up.begin() + cfg_.n_ff);
          up.erase(up.begin(), up.begin() + cfg_.n_ff);
        }
        for (size_t c = 0; c < up.size(); ++c) up[c] = gate.empty() ? Activation(up[c]) : Activation(gate[c]) * up[c];
        if (Has(p + "ffn_sub_norm.weight")) up = Norm(up, p + "ffn_sub_norm.weight");
        const Vector out = Multiply(p + "ffn_down.weight", up);
        Add(h[i], Has(p + "post_ffw_norm.weight") ? Norm(out, p + "post_ffw_norm.weight") : out);
      }
    }
    Rows logits;
    for (const Vector& v : h) {
      logits.push_back(Multiply(Has("output.weight") ? "output.weight" : "token_embd.weight",
                                Norm(v, "output_norm.weight")));
      for (double& x : logits.back()) x = Cap(x * e_.logit_scale, e_.logit_cap);
    }
    return logits;
  }

  // The vector of each token, from an encoder.
  Rows Vectors(const std::vector<int32_t>& text) const {
    Rows h;
    for (int32_t id : text) {
      h.push_back(Row("token_embd.weight", static_cast<size_t>(id)));
      if (Has("token_types.weight")) Add(h.back(), Row("token_types.weight", 0));
      h.back() = Norm(h.back(), "token_embd_norm.weight");
    }
    const bool before = Has("output_norm.weight");  // the norms are before the layers
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      const Rows attention = Attention(p, l, h);
      for (size_t i = 0; i < h.size(); ++i) {
        const Vector in = h[i];
        Add(h[i], attention[i]);
        if (!before) h[i] = Norm(h[i], p + "attn_output_norm.weight");
        if (Has(p + "attn_norm_2.weight")) {
          Add(h[i], in);
          h[i] = Norm(h[i], p + "attn_norm_2.weight");
        }
        const Vector x = before ? Norm(h[i], p + "ffn_norm.weight") : h[i];
        Vector up = Multiply(p + "ffn_up.weight", x), gate;
        if (up.size() == 2u * cfg_.n_ff) {
          gate.assign(up.begin(), up.begin() + cfg_.n_ff);
          up.erase(up.begin(), up.begin() + cfg_.n_ff);
        } else {
          gate = Multiply(p + "ffn_gate.weight", x);
        }
        for (size_t c = 0; c < up.size(); ++c) up[c] *= Activation(gate[c]);
        Add(h[i], Multiply(p + "ffn_down.weight", up));
        if (!before) h[i] = Norm(h[i], p + "layer_output_norm.weight");
      }
    }
    if (before) {
      for (Vector& v : h) v = Norm(v, "output_norm.weight");
    }
    return h;
  }

 private:
  bool Has(const std::string& name) const { return file_.FindTensor(name) != nullptr; }
  static double Cap(double x, double cap) { return cap > 0.0 ? cap * std::tanh(x / cap) : x; }
  static void Add(Vector& a, const Vector& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
  }
  double Activation(double x) const {
    if (e_.relu_squared) return x > 0.0 ? x * x : 0.0;
    if (e_.exact_gelu) return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
    if (!e_.gelu) return x / (1.0 + std::exp(-x));
    return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979) * (x + 0.044715 * x * x * x)));
  }

  // The selected experts, one after another, and the shared one.
  Vector Experts(const std::string& p, const Vector& x) const {
    Vector scores = Multiply(p + "ffn_gate_inp.weight", x);
    double total = 0.0, selected = 0.0;
    for (double& s : scores) {
      s = e_.sigmoid_experts ? 1.0 / (1.0 + std::exp(-s)) : std::exp(s);
      total += s;
    }
    if (e_.sigmoid_experts) total = 1.0;
    Vector rank = scores;
    for (double& r : rank) r /= total;
    if (Has(p + "exp_probs_b.bias")) Add(rank, Row(p + "exp_probs_b.bias", 0));
    std::vector<size_t> order(scores.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rank[a] > rank[b]; });
    for (size_t i = 0; i < cfg_.n_experts_used; ++i) selected += scores[order[i]];
    if (e_.normalized_experts || e_.softmax_after_selection) total = selected;
    Vector sum(x.size());
    for (size_t i = 0; i < cfg_.n_experts_used; ++i) {
      const size_t e = order[i];
      Vector up = Multiply(p + "ffn_up_exps.weight", x, e);
      const Vector gate = Multiply(p + "ffn_gate_exps.weight", x, e);
      for (size_t c = 0; c < up.size(); ++c) {
        if (e_.clamped_glu) {
          const double g = std::min(gate[c], 7.0);
          up[c] = g / (1.0 + std::exp(-1.702 * g)) * (std::clamp(up[c], -7.0, 7.0) + 1.0);
        } else {
          up[c] *= Activation(gate[c]);
        }
      }
      const Vector out = Multiply(p + "ffn_down_exps.weight", up, e);
      for (size_t c = 0; c < sum.size(); ++c) sum[c] += e_.expert_scale * scores[e] / total * out[c];
    }
    if (Has(p + "ffn_up_shexp.weight")) {
      Vector up = Multiply(p + "ffn_up_shexp.weight", x);
      const Vector gate = Multiply(p + "ffn_gate_shexp.weight", x);
      for (size_t c = 0; c < up.size(); ++c) up[c] *= Activation(gate[c]);
      const Vector out = Multiply(p + "ffn_down_shexp.weight", up);
      const std::string gate_name = p + "ffn_gate_inp_shexp.weight";
      const double weight = Has(gate_name) ? 1.0 / (1.0 + std::exp(-Multiply(gate_name, x)[0])) : 1.0;
      for (size_t c = 0; c < sum.size(); ++c) sum[c] += weight * out[c];
    }
    return sum;
  }

  Vector Row(const std::string& name, size_t r) const {
    const llm::GgufTensorInfo* t = file_.FindTensor(name);
    EXPECT_TRUE(t != nullptr);
    if (t == nullptr) return {};
    std::vector<float> row(static_cast<size_t>(t->ne[0]));
    std::memcpy(row.data(), t->data_ptr + r * row.size() * sizeof(float), row.size() * sizeof(float));
    return Vector(row.begin(), row.end());
  }

  // With the bias that belongs to the matrix, if there is one.
  Vector Multiply(const std::string& name, const Vector& x, size_t expert = 0) const {
    const llm::GgufTensorInfo* t = file_.FindTensor(name);
    Vector out;
    for (size_t r = 0; t != nullptr && r < t->ne[1]; ++r) {
      const Vector row = Row(name, expert * static_cast<size_t>(t->ne[1]) + r);
      double sum = 0.0;
      for (size_t c = 0; c < row.size(); ++c) sum += row[c] * x[c];
      out.push_back(sum);
    }
    const std::string bias = BiasOf(name);
    if (Has(bias)) Add(out, Row(bias, expert));
    return out;
  }

  static std::string BiasOf(const std::string& name) { return name.substr(0, name.rfind('.')) + ".bias"; }

  // Of each piece of x that is as long as the weights. If there are more rows of weights, each piece has its own.
  Vector Norm(Vector x, const std::string& name) const {
    const size_t rows = static_cast<size_t>(file_.FindTensor(name)->ne[1]);
    Vector weight = Row(name, 0);
    for (size_t begin = 0; begin < x.size(); begin += weight.size()) {
      if (rows > 1u) weight = Row(name, begin / weight.size());
      if (e_.layer_norm) {
        double mean = 0.0;
        for (size_t c = 0; c < weight.size(); ++c) mean += x[begin + c] / static_cast<double>(weight.size());
        for (size_t c = 0; c < weight.size(); ++c) x[begin + c] -= mean;
      }
      double squares = 0.0;
      for (size_t c = 0; c < weight.size(); ++c) squares += x[begin + c] * x[begin + c];
      const double root = std::sqrt(squares / static_cast<double>(weight.size()) + double{cfg_.rms_norm_eps});
      for (size_t c = 0; c < weight.size(); ++c) x[begin + c] *= weight[c] / root;
    }
    if (Has(BiasOf(name))) Add(x, Row(BiasOf(name), 0));
    return x;
  }

  // Turns pairs with half the head between them (NeoX), or pairs of neighbours.
  void Rotate(double* head, size_t position, bool windowed) const {
    const size_t dims = cfg_.rope_dims != 0u ? cfg_.rope_dims : head_dim_;
    const size_t half = dims / 2u;
    const std::vector<float>& factors = e_.long_factors ? cfg_.long_rope_factors : cfg_.short_rope_factors;
    const double size = (cfg_.rope_attention_factor > 0.0f ? double{cfg_.rope_attention_factor} : 1.0) * e_.rope_magnitude;
    for (size_t i = 0; i < half; ++i) {
      const double base = windowed ? e_.window_rope_base : e_.rope_base;
      const double angle = static_cast<double>(position) * (windowed ? e_.window_rope_scale : e_.rope_scale) *
                           std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(dims)) /
                           (factors.empty() ? 1.0 : double{factors[i]}) * (e_.yarn.empty() ? 1.0 : e_.yarn[i]);
      double& a = head[e_.neox_rope ? i : 2u * i];
      double& b = head[e_.neox_rope ? i + half : 2u * i + 1u];
      const double turned = size * (a * std::cos(angle) - b * std::sin(angle));
      b = size * (a * std::sin(angle) + b * std::cos(angle));
      a = turned;
    }
  }

  // As in the paper on DeepSeek-V2: with keys and values for each head.
  Rows LatentAttention(const std::string& p, const Rows& h) const {
    const size_t rot = cfg_.rope_dims, k_dim = cfg_.latent_k_dim, plain = k_dim - rot, v_dim = cfg_.latent_v_dim;
    struct Head {
      Vector q, k, v;
    };
    std::vector<std::vector<Head>> tokens;
    Rows out;
    for (size_t i = 0; i < h.size(); ++i) {
      const Vector x = Norm(h[i], p + "attn_norm.weight");
      const Vector q = Has(p + "attn_q_a.weight")
                           ? Multiply(p + "attn_q_b.weight", Norm(Multiply(p + "attn_q_a.weight", x), p + "attn_q_a_norm.weight"))
                           : Multiply(p + "attn_q.weight", x);
      const Vector both = Multiply(p + "attn_kv_a_mqa.weight", x);
      const auto middle = both.begin() + static_cast<std::ptrdiff_t>(cfg_.latent_rank);
      const Vector latent = Norm(Vector(both.begin(), middle), p + "attn_kv_a_norm.weight");
      const Vector joint = Has(p + "attn_kv_b.weight") ? Multiply(p + "attn_kv_b.weight", latent) : Vector();
      tokens.emplace_back(cfg_.n_heads);
      for (size_t n = 0; n < cfg_.n_heads; ++n) {
        Head& head = tokens.back()[n];
        head.q.assign(q.begin() + static_cast<std::ptrdiff_t>(n * k_dim), q.begin() + static_cast<std::ptrdiff_t>((n + 1u) * k_dim));
        if (joint.empty()) {
          head.k.resize(plain);
          for (size_t r = 0; r < cfg_.latent_rank; ++r) {
            const Vector row = Row(p + "attn_k_b.weight", n * cfg_.latent_rank + r);
            for (size_t c = 0; c < plain; ++c) head.k[c] += row[c] * latent[r];
          }
          head.v = Multiply(p + "attn_v_b.weight", latent, n);
        } else {
          const auto at = joint.begin() + static_cast<std::ptrdiff_t>(n * (plain + v_dim));
          head.k.assign(at, at + static_cast<std::ptrdiff_t>(plain));
          head.v.assign(at + static_cast<std::ptrdiff_t>(plain), at + static_cast<std::ptrdiff_t>(plain + v_dim));
        }
        head.k.insert(head.k.end(), middle, both.end());
        Rotate(head.q.data() + plain, i, false);
        Rotate(head.k.data() + plain, i, false);
      }
      Vector joined;
      for (size_t n = 0; n < cfg_.n_heads; ++n) {
        double total = 0.0;
        Vector sum(v_dim);
        for (size_t t = 0; t <= i; ++t) {
          double score = 0.0;
          for (size_t d = 0; d < k_dim; ++d) score += tokens[i][n].q[d] * tokens[t][n].k[d];
          const double weight = std::exp(score * (e_.attention_scale > 0.0 ? e_.attention_scale : 1.0 / std::sqrt(static_cast<double>(k_dim))));
          total += weight;
          for (size_t d = 0; d < v_dim; ++d) sum[d] += weight * tokens[t][n].v[d];
        }
        for (double s : sum) joined.push_back(s / total);
      }
      out.push_back(Multiply(p + "attn_output.weight", joined));
    }
    return out;
  }

  Rows Attention(const std::string& p, uint32_t layer, const Rows& h) const {
    if (cfg_.latent_rank != 0u) return LatentAttention(p, h);
    const bool windowed = e_.windowed(layer);
    Rows q, k, v, out;
    for (size_t i = 0; i < h.size(); ++i) {
      const std::string norm = p + (Has(p + "attn_norm_2.weight") ? "attn_norm_2.weight" : "attn_norm.weight");
      const Vector x = e_.encoder && !Has(p + "attn_norm.weight") ? h[i] : Norm(h[i], norm);
      if (Has(p + "attn_qkv.weight")) {
        const Vector all = Multiply(p + "attn_qkv.weight", x);
        const auto k_at = all.begin() + cfg_.n_heads * head_dim_, v_at = k_at + cfg_.n_kv_heads * head_dim_;
        q.emplace_back(all.begin(), k_at);
        k.emplace_back(k_at, v_at);
        v.emplace_back(v_at, all.end());
      } else {
        q.push_back(Multiply(p + "attn_q.weight", x));
        k.push_back(Multiply(p + "attn_k.weight", x));
        v.push_back(Multiply(p + "attn_v.weight", x));
      }
      if (Has(p + "attn_q_norm.weight")) {
        q[i] = Norm(q[i], p + "attn_q_norm.weight");
        k[i] = Norm(k[i], p + "attn_k_norm.weight");
      }
      if (e_.alibi_slopes.empty() && (windowed || !e_.rope_in_window_only)) {
        for (size_t at = 0; at < q[i].size(); at += head_dim_) Rotate(q[i].data() + at, i, windowed);
        for (size_t at = 0; at < k[i].size(); at += head_dim_) Rotate(k[i].data() + at, i, windowed);
      }
    }
    for (size_t i = 0; i < h.size(); ++i) {
      Vector joined(q[i].size());
      const size_t half = e_.window / 2u, last = !e_.encoder ? i : windowed ? std::min(i + half, h.size() - 1u) : h.size() - 1u;
      const size_t first = e_.encoder ? (windowed && i > half ? i - half : 0u) : windowed && i + 1u > e_.window ? i + 1u - e_.window : 0u;
      for (size_t head = 0; head < cfg_.n_heads; ++head) {
        const size_t kv = head / (cfg_.n_heads / cfg_.n_kv_heads) * head_dim_;
        double total = 0.0;
        for (size_t t = first; t <= last; ++t) {
          double score = 0.0;
          for (size_t d = 0; d < head_dim_; ++d) score += q[i][head * head_dim_ + d] * k[t][kv + d];
          const double scale = e_.attention_scale > 0.0 ? e_.attention_scale : 1.0 / std::sqrt(double{1.0} * head_dim_);
          const double distance = t < i ? static_cast<double>(i - t) : static_cast<double>(t - i);
          const double bias = e_.alibi_slopes.empty() ? 0.0 : -e_.alibi_slopes[head] * distance;
          const double weight = std::exp(Cap(score * scale, e_.attention_cap) + bias);
          total += weight;
          for (size_t d = 0; d < head_dim_; ++d) joined[head * head_dim_ + d] += weight * v[t][kv + d];
        }
        if (Has(p + "attn_sinks.weight")) total += std::exp(Row(p + "attn_sinks.weight", 0)[head]);
        for (size_t d = 0; d < head_dim_; ++d) joined[head * head_dim_ + d] /= total;
      }
      if (Has(p + "attn_sub_norm.weight")) joined = Norm(joined, p + "attn_sub_norm.weight");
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

std::vector<Case> OtherCases() {
  std::vector<Case> cases;
  // Llama too, as a check of the plain implementation.
  Expected llama;
  llama.neox_rope = false;
  cases.push_back({"llama", SmallModel("llama", 2), llama});

  Expected e;
  llm::SyntheticLlamaConfig cfg = SmallModel("bitnet", 2);
  cases.push_back({"bitnet", cfg, e});
  cfg.hidden_activation = "relu2";
  e.relu_squared = true;
  cases.push_back({"bitnet with squares", cfg, e});

  e = {};
  cfg = SmallModel("phi3", 2);
  cases.push_back({"phi3", cfg, e});
  cfg.joint_qkv = true;
  cfg.tied_embeddings = false;
  cfg.rope_dims = 8;  // of 12
  cfg.short_rope_factors = {1.0f, 1.1f, 1.3f, 1.5f};
  cfg.long_rope_factors = {1.0f, 2.0f, 5.0f, 9.0f};
  cfg.rope_attention_factor = 1.19f;
  cfg.rope_scaling_type = "longrope";
  cfg.original_context_length = 64;
  cases.push_back({"phi3 with short contexts", cfg, e});
  cfg.original_context_length = 31;  // the contexts in the test have 32 or 64
  e.long_factors = true;
  cases.push_back({"phi3 with long contexts", cfg, e});

  e = {};
  e.layer_norm = true;
  e.gelu = true;
  cases.push_back({"starcoder2", SmallModel("starcoder2", 2), e});

  cfg = SmallModel("gptneox", 2);
  cfg.joint_qkv = true;
  cfg.n_kv_heads = cfg.n_heads;
  cfg.head_dim = 0;
  cfg.rope_dims = 2;
  cfg.bias_spread = 1.0f;  // large enough that the two kinds of GELU differ
  e.exact_gelu = true;
  e.parallel = true;
  cases.push_back({"gptneox", cfg, e});
  cfg.parallel_residual = 0;
  e.parallel = false;
  cases.push_back({"gptneox one after another", cfg, e});
  cfg.parallel_residual = 1;
  cfg.hidden_activation = "gelu_fast";
  e.parallel = true;
  e.exact_gelu = false;
  cases.push_back({"gptneox with another activation", cfg, e});
  cfg.hidden_activation.clear();
  cfg.n_layers = 44;
  cases.push_back({"gptneox 20B", cfg, e});

  cfg = SmallModel("falcon", 2);
  cfg.joint_qkv = true;
  cfg.n_kv_heads = 1;
  cfg.head_dim = 0;
  cases.push_back({"falcon", cfg, e});
  cfg.second_attention_norm = true;
  cfg.n_kv_heads = 2;
  cases.push_back({"falcon 40B", cfg, e});

  cfg = SmallModel("command-r", 2);
  e.gelu = false;
  e.neox_rope = false;
  cases.push_back({"command-r without a scale", cfg, e});
  cfg.logit_scale = 0.0625f;
  cfg.qk_norm = true;  // Command-R+
  e.logit_scale = 0.0625;
  cases.push_back({"command-r", cfg, e});
  cfg.qk_norm = false;
  cfg.logit_scale = 0.5f;
  e.logit_scale = 0.5;
  cfg.architecture = "cohere2";
  cfg.n_layers = 5;
  cfg.sliding_window = e.window = 4;
  cfg.window_rope_freq_base = 300.0f;  // ignored
  e.rope_in_window_only = true;
  e.windowed = [](uint32_t layer) { return layer != 3u; };
  cases.push_back({"cohere2", cfg, e});
  return cases;
}

std::vector<Case> ExpertCases() {
  std::vector<Case> cases;
  const auto model = [](const char* arch, uint32_t experts, uint32_t used) {
    llm::SyntheticLlamaConfig cfg = SmallModel(arch, 2);
    cfg.n_experts = experts;
    cfg.n_experts_used = used;
    cfg.n_ff_experts = 24;
    return cfg;
  };
  Expected e;
  e.neox_rope = false;
  e.normalized_experts = true;
  cases.push_back({"mixtral", model("llama", 8, 2), e});
  cases.push_back({"llama with one expert for a token", model("llama", 4, 1), e});
  cases.push_back({"llama with all experts", model("llama", 3, 3), e});

  e = {};
  llm::SyntheticLlamaConfig cfg = model("qwen2moe", 6, 3);
  cfg.attention_biases = true;
  cases.push_back({"qwen2moe", cfg, e});
  cases.push_back({"olmoe", model("olmoe", 6, 3), e});
  e.normalized_experts = true;
  cfg = model("qwen3moe", 6, 3);
  cfg.qk_norm = true;
  cases.push_back({"qwen3moe", cfg, e});

  e = {};
  e.softmax_after_selection = true;
  e.clamped_glu = true;
  cfg = model("gpt-oss", 6, 3);
  cfg.n_layers = 4;
  cfg.bias_spread = 4.0f;  // large enough for the limits of the activation
  cfg.sliding_window = e.window = 4;
  e.windowed = [](uint32_t layer) { return layer % 2u == 0u; };
  cases.push_back({"gpt-oss", cfg, e});

  // YaRN, with 12 dimensions and the base 10000. The ramp goes from dimension 1 to 3 with 256 tokens and
  // turns from 8 to 0.5: 12 * log(256 / (8 * 2 pi)) / (2 * log(10000)) = 1.06, and 2.87 for 0.5, which is rounded up to 3.
  cfg.rope_scaling_type = "yarn";
  cfg.rope_scaling_factor = 4.0f;
  cfg.original_context_length = 256;
  cfg.yarn_beta_fast = 8.0f;
  cfg.yarn_beta_slow = 0.5f;
  e.yarn = {1.0, 1.0, 0.625, 0.25, 0.25, 0.25};
  e.rope_magnitude = 1.0 + 0.1 * std::log(4.0);
  cases.push_back({"gpt-oss with YaRN", cfg, e});
  cfg = SmallModel("llama", 2);
  cfg.rope_scaling_type = "yarn";
  cfg.rope_scaling_factor = 4.0f;
  cfg.original_context_length = 4096;
  cfg.rope_attention_factor = 1.25f;
  e = {};
  e.neox_rope = false;
  // With 32 and 1 turns: 1.96 and 4.22, so from 1 to 5.
  e.yarn = {1.0, 1.0, 1.0 - 0.75 / 4.0, 1.0 - 0.75 / 2.0, 1.0 - 0.75 * 0.75, 0.25};
  e.rope_magnitude = 1.0 + 0.1 * std::log(4.0);
  cases.push_back({"llama with YaRN", cfg, e});
  return cases;
}

llm::SyntheticLlamaConfig LatentModel() {
  llm::SyntheticLlamaConfig cfg = SmallModel("deepseek2", 3);
  cfg.head_dim = 0;
  cfg.n_kv_heads = 1;  // the number that is cached
  cfg.n_experts = 6;
  cfg.n_experts_used = 3;
  cfg.n_ff_experts = 24;
  cfg.n_shared_experts = 2;
  cfg.n_dense_layers = 1;
  cfg.rope_dims = 4;
  cfg.latent_rank = 12;
  cfg.latent_k_dim = 14;
  cfg.latent_v_dim = 6;
  return cfg;
}

std::vector<Case> DeepSeekCases() {
  std::vector<Case> cases;
  Expected e;
  e.neox_rope = false;
  llm::SyntheticLlamaConfig cfg = SmallModel("deepseek", 3);
  cfg.n_experts = 6;
  cfg.n_experts_used = 3;
  cfg.n_ff_experts = 24;
  cfg.n_shared_experts = 2;
  cfg.n_dense_layers = 1;
  cases.push_back({"deepseek", cfg, e});
  cfg.expert_scale = 0.5f;
  e.expert_scale = 0.5;
  cases.push_back({"deepseek with a scale", cfg, e});

  e.expert_scale = 1.0;
  cfg = LatentModel();
  cases.push_back({"deepseek2 without a matrix for smaller queries", cfg, e});
  cfg.joint_latent = true;
  cfg.n_kv_heads = cfg.n_heads;
  cfg.q_rank = 10;
  cases.push_back({"deepseek2 from an older file", cfg, e});
  cfg.latent_v_dim = 20;  // more than the keys have
  cases.push_back({"deepseek2 with long values", cfg, e});
  // V3
  cfg = LatentModel();
  cfg.q_rank = 10;
  cfg.expert_gating = 2;
  cfg.expert_norm = 1;
  cfg.expert_scale = 2.5f;
  cfg.expert_bias_spread = 0.5f;
  cfg.n_extra_layers = 1;
  e.sigmoid_experts = e.normalized_experts = true;
  e.expert_scale = 2.5;
  cases.push_back({"deepseek2 as V3", cfg, e});
  cfg.expert_gating = 1;
  cfg.expert_norm = 0;
  e.sigmoid_experts = e.normalized_experts = false;
  cases.push_back({"deepseek2 with a bias and softmax", cfg, e});

  // YaRN, with 4 dimensions, 64 tokens and a factor of 8. With 32 turns, 4 * log(64 / (32 * 2 pi)) / (2 * log(10000)) is
  // negative, so the ramp starts at 0. With 1 turn it is 0.50, which is rounded up to 1.
  cfg.rope_scaling_type = "yarn";
  cfg.rope_scaling_factor = 8.0f;
  cfg.original_context_length = 64;
  e.yarn = {1.0, 0.125};
  e.rope_magnitude = 1.0 + 0.1 * std::log(8.0);
  e.attention_scale = e.rope_magnitude * e.rope_magnitude / std::sqrt(14.0);
  cases.push_back({"deepseek2 with YaRN", cfg, e});
  cfg.yarn_log_multiplier = 0.0707f;  // V2-Lite
  e.rope_magnitude = 1.0;
  const double size = 1.0 + double{0.0707f} * std::log(8.0);
  e.attention_scale = size * size / std::sqrt(14.0);
  cases.push_back({"deepseek2 with YaRN for the scores", cfg, e});
  return cases;
}

}  // namespace

TEST_CASE(ArchitecturesMatchThePlainImplementation) {
  {
    std::vector<Case> cases = GemmaCases();
    for (Case& c : OtherCases()) cases.push_back(std::move(c));
    for (Case& c : ExpertCases()) cases.push_back(std::move(c));
    for (Case& c : DeepSeekCases()) cases.push_back(std::move(c));
    for (const Case& c : cases) {
      Rows expected;
      for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
        Model m(backend, c.cfg);
        EXPECT_TRUE(m.model != nullptr);
        if (!m.model) continue;
        if (expected.empty()) expected = Reference(m.gguf, c.cfg, c.expected).Logits(kText);
        for (size_t step : {size_t{1}, size_t{5}, kText.size()}) {
          const double worst = WorstDifference(m, expected, step);
          if (worst > 1e-5) std::cerr << c.name << ", " << step << " at a time: " << worst << "\n";
          EXPECT_TRUE(worst < 1e-5);
        }
        EXPECT_TRUE(WorstBatchDifference(m, expected) < 1e-5);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(EncodersMatchThePlainImplementation) {
  {
    std::vector<Case> cases;
    Expected e;
    e.encoder = e.layer_norm = e.exact_gelu = true;
    llm::SyntheticLlamaConfig cfg = SmallModel("modern-bert", 5);
    cfg.head_dim = 0;
    cfg.n_kv_heads = cfg.n_heads;
    cfg.causal = false;
    cases.push_back({"modern-bert without a window", cfg, e});
    cfg.joint_qkv = true;
    cfg.sliding_window = e.window = 4;
    e.window_rope_base = 10000.0;  // without freq_base_swa in the file
    e.windowed = [](uint32_t layer) { return layer % 3u != 0u; };
    cfg.rope_freq_base = 10.0f;  // far from the above, so that it shows if the window used this
    e.rope_base = 10.0;
    cases.push_back({"modern-bert with the usual RoPE for the window", cfg, e});
    cfg.rope_freq_base = 500.0f;
    e.rope_base = 500.0;
    cfg.window_rope_freq_base = 300.0f;
    e.window_rope_base = 300.0;
    e.windowed = [](uint32_t layer) { return layer % 3u != 0u; };
    for (uint32_t window : {1u, 4u, 7u, 100u}) {
      cfg.sliding_window = e.window = window;
      cases.push_back({"modern-bert", cfg, e});
    }
    cfg.sliding_window = e.window = 6;
    cfg.sliding_window_pattern = 2;
    cfg.hidden_activation = "silu";
    e.exact_gelu = false;
    e.windowed = [](uint32_t layer) { return layer % 2u != 0u; };
    cases.push_back({"modern-bert with other settings", cfg, e});
    cfg.windowed_layers = {true, false, false, true, true};
    cfg.hidden_activation = "gelu_new";
    e.gelu = true;
    e.windowed = [list = cfg.windowed_layers](uint32_t layer) { return static_cast<bool>(list[layer]); };
    cases.push_back({"modern-bert with a list of layers", cfg, e});

    e = {};
    e.encoder = e.layer_norm = e.gelu = true;
    e.alibi_slopes = {0.25, 0.0625, 0.015625, 0.00390625};  // 2^-2, 2^-4, 2^-6 and 2^-8
    cfg = SmallModel("jina-bert-v2", 2);
    cfg.head_dim = 0;
    cfg.n_kv_heads = cfg.n_heads;
    cfg.causal = false;
    cases.push_back({"jina-bert-v2", cfg, e});
    cfg.joint_gate = true;
    cases.push_back({"jina-bert-v2 with a joint gate", cfg, e});
    cfg.qk_norm = true;
    cases.push_back({"jina-bert-v2 with more norms", cfg, e});
    cfg.n_heads = cfg.n_kv_heads = 2;
    e.alibi_slopes = {0.0625, 0.00390625};
    cases.push_back({"jina-bert-v2 with two heads", cfg, e});

    for (const Case& c : cases) {
      for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
        Model m(backend, c.cfg);
        EXPECT_EQ(m.result, Result::Ok);
        if (!m.model) continue;
        const std::vector<int32_t> other(kText.begin() + 3, kText.begin() + 12);
        const Reference plain(m.gguf, c.cfg, c.expected);
        const Rows expected[] = {plain.Vectors(kText), plain.Vectors(other)};
        ContextExParams p{};
        p.max_seq_len = 32;
        p.max_sequences = 2;
        p.small_window_cache = 1;  // has no meaning here
        auto ctx = sdk::CreateContextEx(m.model.Get(), p);
        auto embed = xpcom::QueryInterface<IEmbeddingExt>(ctx.Get());
        sdk::Batch batch;
        for (int32_t id : kText) batch.Add(id, 1, true);
        for (int32_t id : other) batch.Add(id, 0, true);
        BatchDesc desc = batch.Get();
        EmbeddingParams ep{};
        ep.pooling = PoolingType::None;
        ep.normalize = 0;
        EXPECT_EQ(embed->Embed(&desc, &ep), Result::Ok);
        double worst = 0.0;
        std::vector<float> got(c.cfg.n_embd);
        for (uint32_t i = 0; i < kText.size() + other.size(); ++i) {
          EXPECT_EQ(embed->GetTokenEmbedding(i, MutableFloatSlice(got.data(), got.size())), Result::Ok);
          const Vector& want = i < kText.size() ? expected[0][i] : expected[1][i - kText.size()];
          for (size_t k = 0; k < got.size(); ++k) worst = std::max(worst, std::fabs(got[k] - want[k]));
        }
        if (!(worst < 1e-4)) std::cerr << "  " << c.name << ": " << worst << "\n";
        EXPECT_TRUE(worst < 1e-4);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(AlibiFollowsItsFormula) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      Model m(backend, SmallModel("llama", 1));
      const auto make = [&](TensorDesc desc, const void* data) {
        xpcom::ComPtr<IDeviceBuffer> buffer;
        xpcom::ComPtr<ITensor> tensor;
        EXPECT_EQ(m.dev->AllocateBuffer(static_cast<size_t>(desc.ByteSize()), 0u, buffer.Put()), Result::Ok);
        EXPECT_EQ(m.dev->CreateTensor(desc, buffer.Get(), tensor.Put()), Result::Ok);
        if (data != nullptr) {
          EXPECT_EQ(tensor->WriteData(xpcom::ByteSlice(static_cast<const uint8_t*>(data), static_cast<size_t>(desc.ByteSize()))),
                    Result::Ok);
        }
        return tensor;
      };
      const auto wave = [](size_t n, float f) {
        std::vector<float> data(n);
        for (size_t i = 0; i < n; ++i) data[i] = 2.0f * std::sin(static_cast<float>(i) * f);
        return data;
      };
      constexpr uint32_t kTokens = 2;
      const int32_t run[] = {4, 1, 0, 3}, row[] = {0, 0, 4, 50, 1, 1, 2, 7};  // cells 4, 0, 1, 2 and cells 1, 2
      const int32_t where[] = {40, 52, 50, -1, 49};                           // cell 3 is not read
      const std::vector<std::vector<uint32_t>> seen = {{4, 0, 1, 2}, {1, 2}};
      const auto runs = make(TensorDesc::Make2D(DataType::I32, 2, 2), run);
      const auto rows = make(TensorDesc::Make2D(DataType::I32, 4, kTokens), row);
      const auto positions = make(TensorDesc::Make1D(DataType::I32, kCells), where);
      // The slopes by hand: 6 heads have those of 4 heads, and then every second one of 8 heads.
      const std::vector<std::pair<uint32_t, Vector>> slopes = {
          {1, {1.0 / 256}}, {6, {0.25, 0.0625, 1.0 / 64, 1.0 / 256, 0.5, 0.125}},
          {8, {0.5, 0.25, 0.125, 0.0625, 1.0 / 32, 1.0 / 64, 1.0 / 128, 1.0 / 256}}};
      for (const auto& [heads, slope] : slopes) {
        const std::vector<float> q = wave(size_t{kDim} * heads * kTokens, 0.7f), k = wave(size_t{kDim} * heads * kCells, 0.3f),
                                 v = wave(size_t{kDim} * heads * kCells, 0.9f);
        const auto tq = make(TensorDesc::Make3D(DataType::F32, kDim, heads, kTokens), q.data());
        const auto tk = make(TensorDesc::Make3D(DataType::F32, kDim, heads, kCells), k.data());
        const auto tv = make(TensorDesc::Make3D(DataType::F32, kDim, heads, kCells), v.data());
        AlibiParams p{};
        const auto worst = [&, n_heads = heads, steps = slope](double scale, double times) {
          xpcom::ComPtr<IComputeGraph> graph;
          xpcom::ComPtr<ITensor> out;
          EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
          auto ext = xpcom::QueryInterface<IBiasedAttentionExt>(graph.Get());
          EXPECT_EQ(ext->FlashAttentionAlibi(tq.Get(), tk.Get(), tv.Get(), runs.Get(), rows.Get(), positions.Get(), &p, out.Put()),
                    Result::Ok);
          EXPECT_EQ(graph->Compile(), Result::Ok);
          EXPECT_EQ(graph->Compute(), Result::Ok);
          std::vector<float> got(size_t{kDim} * n_heads * kTokens);
          EXPECT_EQ(out->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(got.data()), got.size() * sizeof(float))),
                    Result::Ok);
          double most = 0.0;
          for (uint32_t t = 0; t < kTokens; ++t) {
            for (uint32_t h = 0; h < n_heads; ++h) {
              Vector sum(kDim);
              double total = 0.0;
              for (uint32_t cell : seen[t]) {
                double score = 0.0;
                for (uint32_t d = 0; d < kDim; ++d) {
                  score += double{q[(size_t{t} * n_heads + h) * kDim + d]} * k[(size_t{cell} * n_heads + h) * kDim + d];
                }
                const double weight = std::exp(score * scale - times * steps[h] * std::abs(row[4u * t + 3u] - where[cell]));
                total += weight;
                for (uint32_t d = 0; d < kDim; ++d) sum[d] += weight * v[(size_t{cell} * n_heads + h) * kDim + d];
              }
              for (uint32_t d = 0; d < kDim; ++d) {
                most = std::max(most, std::fabs(got[(size_t{t} * n_heads + h) * kDim + d] - sum[d] / total));
              }
            }
          }
          return most;
        };
        EXPECT_TRUE(worst(1.0 / std::sqrt(8.0), 1.0) < 1e-5);
        p.scale = 0.125f;
        EXPECT_TRUE(worst(0.125, 1.0) < 1e-5);
        p.max_bias = 0.0f;
        EXPECT_TRUE(worst(0.125, 0.0) < 1e-5);
        p.struct_size = offsetof(AlibiParams, max_bias);  // a caller that only knows about the scale
        EXPECT_TRUE(worst(0.125, 1.0) < 1e-5);
      }

      xpcom::ComPtr<IComputeGraph> graph;
      EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
      auto ext = xpcom::QueryInterface<IBiasedAttentionExt>(graph.Get());
      const auto q = make(TensorDesc::Make3D(DataType::F32, kDim, 2, kTokens), nullptr);
      const auto kv = make(TensorDesc::Make3D(DataType::F32, kDim, 2, kCells), nullptr);
      const auto add = [&](ITensor* aq, ITensor* ak, ITensor* av, ITensor* ar, ITensor* aw, ITensor* ap, AlibiParams p) {
        xpcom::ComPtr<ITensor> out;
        return ext->FlashAttentionAlibi(aq, ak, av, ar, aw, ap, &p, out.Put());
      };
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::Ok);
      const auto three_heads = make(TensorDesc::Make3D(DataType::F32, kDim, 3, kCells), nullptr);
      const auto int_kv = make(TensorDesc::Make3D(DataType::I32, kDim, 2, kCells), nullptr);
      // With the size of a proper tensor, so that the buffer is large enough.
      const auto view = [&](TensorDesc desc) {
        xpcom::ComPtr<IDeviceBuffer> buffer;
        xpcom::ComPtr<ITensor> tensor;
        EXPECT_EQ(m.dev->AllocateBuffer(4096, 0u, buffer.Put()), Result::Ok);
        EXPECT_EQ(m.dev->CreateTensor(desc, buffer.Get(), tensor.Put()), Result::Ok);
        return tensor;
      };
      const auto short_blocks = view(TensorDesc::Make3D(DataType::Q8_0, kDim, 2, kCells));
      const auto no_heads = view(TensorDesc::Make3D(DataType::F32, kDim, 0, kTokens));
      const auto no_tokens = view(TensorDesc::Make3D(DataType::F32, kDim, 2, 0));
      const auto no_token_rows = view(TensorDesc::Make2D(DataType::I32, 4, 0));
      const auto fewer = make(TensorDesc::Make3D(DataType::F32, kDim, 2, kCells - 1u), nullptr);
      const auto short_rows = make(TensorDesc::Make2D(DataType::I32, 3, kTokens), nullptr);
      const auto one_row = make(TensorDesc::Make2D(DataType::I32, 4, 1), nullptr);
      const auto few_positions = make(TensorDesc::Make1D(DataType::I32, kCells - 1u), nullptr);
      const auto float_positions = make(TensorDesc::Make1D(DataType::F32, kCells), nullptr);
      EXPECT_EQ(add(q.Get(), three_heads.Get(), three_heads.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), int_kv.Get(), kv.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), int_kv.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      // Rows of 8 values are only a quarter of a block.
      EXPECT_EQ(add(q.Get(), short_blocks.Get(), kv.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), short_blocks.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(no_heads.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(no_tokens.Get(), kv.Get(), kv.Get(), runs.Get(), no_token_rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), fewer.Get(), runs.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), rows.Get(), rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), short_rows.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), one_row.Get(), positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), few_positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), float_positions.Get(), {}), Result::ErrInvalidArg);
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), nullptr, {}), Result::ErrInvalidPointer);
      for (float bad : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        AlibiParams p{};
        p.max_bias = bad;
        EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), positions.Get(), p), Result::ErrInvalidArg);
        p = {};
        p.scale = bad;
        EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), positions.Get(), p), Result::ErrInvalidArg);
      }
      AlibiParams p{};
      p.struct_size = 0;
      EXPECT_EQ(add(q.Get(), kv.Get(), kv.Get(), runs.Get(), rows.Get(), positions.Get(), p), Result::ErrInvalidArg);
      // Rows outside of the caches are found when the graph runs.
      for (const std::vector<int32_t>& bad : {std::vector<int32_t>{0, 0, 5, 0, 0, 0, 1, 0}, {3, 0, 1, 0, 0, 0, 1, 0}, {-1, 0, 1, 0, 0, 0, 1, 0}}) {
        xpcom::ComPtr<IComputeGraph> other;
        xpcom::ComPtr<ITensor> out;
        EXPECT_EQ(m.dev->CreateGraph(other.Put()), Result::Ok);
        auto alibi = xpcom::QueryInterface<IBiasedAttentionExt>(other.Get());
        const auto outside = make(TensorDesc::Make2D(DataType::I32, 4, kTokens), bad.data());
        AlibiParams params{};
        EXPECT_EQ(alibi->FlashAttentionAlibi(q.Get(), kv.Get(), kv.Get(), runs.Get(), outside.Get(), positions.Get(), &params, out.Put()),
                  Result::Ok);
        EXPECT_EQ(other->Compile(), Result::Ok);
        EXPECT_TRUE(xpcom::Failed(other->Compute()));
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

// With one layer, a key only depends on its token and position. So a text that is moved to the start of the cache must
// give what it gives alone, which needs the RoPE of that layer.
TEST_CASE(ShiftUsesTheRopeOfEachLayer) {
  {
    std::vector<llm::SyntheticLlamaConfig> configs;
    for (bool windowed : {false, true}) {
      llm::SyntheticLlamaConfig cfg = SmallModel("gemma3", 1);
      cfg.qk_norm = true;
      cfg.rope_freq_base = 1000000.0f;
      cfg.window_rope_freq_base = 100.0f;
      cfg.sliding_window = 100;
      cfg.windowed_layers = {windowed};
      configs.push_back(cfg);
      cfg = SmallModel("cohere2", 1);  // has no RoPE without a window
      cfg.sliding_window = 100;
      cfg.windowed_layers = {windowed};
      configs.push_back(cfg);
      cfg = SmallModel("phi3", 1);
      cfg.rope_dims = 8;
      cfg.short_rope_factors = {1.0f, 1.1f, 1.3f, 1.5f};
      cfg.long_rope_factors = {1.0f, 2.0f, 5.0f, 9.0f};
      cfg.rope_attention_factor = 1.19f;
      cfg.original_context_length = windowed ? 16 : 32;  // the context has 32
      configs.push_back(cfg);
      cfg = LatentModel();  // where only a part of each key has the position
      cfg.n_layers = 1;
      cfg.joint_latent = windowed;
      cfg.n_kv_heads = windowed ? cfg.n_heads : 1u;
      configs.push_back(cfg);
    }
    for (const llm::SyntheticLlamaConfig& cfg : configs) {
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

TEST_CASE(LatentVectorsAreCachedInsteadOfKeysAndValues) {
  {
    llm::SyntheticLlamaConfig cfg = LatentModel();
    cfg.latent_rank = 28;  // with the 4 values for the position, the rows can be quantized
    cfg.latent_k_dim = 40;
    cfg.latent_v_dim = 32;
    for (bool joint : {false, true}) {
      cfg.joint_latent = joint;
      cfg.n_kv_heads = joint ? cfg.n_heads : 1u;
      if (joint) cfg.latent_k_dim = 64;
      Model m(BackendKind::Cpu, cfg);
      ASSERT_TRUE(m.model != nullptr);
      std::vector<float> exact(cfg.vocab_size), logits(cfg.vocab_size);
      for (DataType type : {DataType::F32, DataType::F16, DataType::Q8_0}) {
        ContextExParams p{};
        p.max_seq_len = 32;
        p.k_cache_type = p.v_cache_type = type;
        auto ctx = sdk::CreateContextEx(m.model.Get(), p);
        auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get());
        KvCacheStats stats{};
        EXPECT_EQ(cache->GetKvCacheStats(&stats), Result::Ok);
        const uint64_t per_token = joint ? 4u * (ComputeRowBytes(type, 64) + ComputeRowBytes(type, 32)) : ComputeRowBytes(type, 32);
        EXPECT_EQ(stats.allocated_bytes, 3u * 32u * per_token);
        EXPECT_EQ(ctx->EvalTokens(Int32Slice(kText.data(), 10)), Result::Ok);
        // A copy of the state must go on in the same way.
        xpcom::ComPtr<xpcom::IBuffer> state;
        EXPECT_EQ(cache->SaveState(state.Put()), Result::Ok);
        EXPECT_EQ(uint64_t{state->Size()}, 48u + 10u * 4u + 4u * cfg.vocab_size + 3u * 10u * per_token);
        auto copy = sdk::CreateContextEx(m.model.Get(), p);
        EXPECT_EQ(xpcom::QueryInterface<IKvCacheExt>(copy.Get())->LoadState(xpcom::ByteSlice(state->Data(), state->Size())),
                  Result::Ok);
        std::vector<float> other(cfg.vocab_size);
        for (auto [c, to] : {std::pair{ctx.Get(), &logits}, std::pair{copy.Get(), &other}}) {
          EXPECT_EQ(c->EvalTokens(Int32Slice(kText.data() + 10, 6)), Result::Ok);
          EXPECT_EQ(c->GetLogits(MutableFloatSlice(to->data(), to->size())), Result::Ok);
        }
        EXPECT_TRUE(logits == other);
        if (type == DataType::F32) exact = logits;
        double worst = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) worst = std::max(worst, std::fabs(double{logits[i]} - exact[i]));
        EXPECT_TRUE(worst < (type == DataType::F16 ? 1e-3 : 2e-2));
        // The type of the values is not used if there are none.
        p.v_cache_type = DataType::F32;
        auto mixed = sdk::CreateContextEx(m.model.Get(), p);
        EXPECT_EQ(xpcom::QueryInterface<IKvCacheExt>(mixed.Get())->GetKvCacheStats(&stats), Result::Ok);
        EXPECT_EQ(stats.v_cache_type, joint ? DataType::F32 : type);
      }
    }
    // Values that are much longer than the keys, with a result that is known from the F32 cache.
    cfg.latent_k_dim = 32;
    cfg.latent_v_dim = 320;
    Model long_values(BackendKind::Cpu, cfg);
    std::vector<float> exact(cfg.vocab_size), logits(cfg.vocab_size);
    for (DataType type : {DataType::F32, DataType::F16, DataType::Q8_0}) {
      ContextExParams p{};
      p.max_seq_len = 32;
      p.v_cache_type = type;
      auto ctx = sdk::CreateContextEx(long_values.model.Get(), p);
      EXPECT_EQ(ctx->EvalTokens(Int32Slice(kText.data(), kText.size())), Result::Ok);
      EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
      if (type == DataType::F32) exact = logits;
      double worst = 0.0;
      for (size_t i = 0; i < logits.size(); ++i) worst = std::max(worst, std::fabs(double{logits[i]} - exact[i]));
      EXPECT_TRUE(worst < (type == DataType::F16 ? 1e-3 : 2e-2));
    }
    // Keys of 32 values, but values of 20.
    cfg.latent_k_dim = 32;
    cfg.latent_v_dim = 20;
    Model m(BackendKind::Cpu, cfg);
    ContextExParams p{};
    p.max_seq_len = 32;
    p.k_cache_type = DataType::Q8_0;
    EXPECT_TRUE(sdk::CreateContextEx(m.model.Get(), p) != nullptr);
    p.v_cache_type = DataType::Q8_0;
    EXPECT_TRUE(sdk::CreateContextEx(m.model.Get(), p) == nullptr);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(BadFilesOfOtherArchitecturesAreRefused) {
  {
    const auto load = [](const llm::SyntheticLlamaConfig& cfg) { return Model(BackendKind::Cpu, cfg).result; };
    // The same file with another name for one of the tensors.
    const auto load_without = [](const llm::SyntheticLlamaConfig& cfg, const std::string& name) {
      Model good(BackendKind::Cpu, cfg);
      EXPECT_EQ(good.result, Result::Ok);
      const auto at = std::search(good.gguf.begin(), good.gguf.end(), name.begin(), name.end());
      EXPECT_TRUE(at != good.gguf.end());
      *at = 'x';
      Result hr = Result::Ok;
      auto model = sdk::LoadModelFromMemory(good.rt.Get(), good.dev.Get(),
                                            xpcom::ByteSlice(good.gguf.data(), good.gguf.size()), {}, &hr);
      return hr;
    };
    llm::SyntheticLlamaConfig cfg = SmallModel("starcoder2", 2);
    for (const char* name : {"blk.0.attn_norm.bias", "blk.1.ffn_norm.bias", "blk.0.attn_q.bias", "blk.1.attn_output.bias",
                             "blk.0.ffn_up.bias", "blk.1.ffn_down.bias", "output_norm.bias"}) {
      EXPECT_EQ(load_without(cfg, name), Result::ErrNotFound);
    }
    cfg = SmallModel("falcon", 2);
    cfg.second_attention_norm = true;
    EXPECT_EQ(load_without(cfg, "blk.1.attn_norm_2.bias"), Result::ErrNotFound);

    cfg = SmallModel("phi3", 2);
    cfg.short_rope_factors = cfg.long_rope_factors = std::vector<float>(6, 1.0f);
    EXPECT_EQ(load_without(cfg, "rope_factors_long.weight"), Result::ErrInvalidArg);
    EXPECT_EQ(load_without(cfg, "rope_factors_short.weight"), Result::ErrInvalidArg);
    cfg.long_rope_factors.pop_back();
    EXPECT_EQ(load(cfg), Result::ErrInvalidArg);
    cfg = SmallModel("phi3", 2);
    cfg.rope_scaling_type = "longrope";  // without the factors
    EXPECT_EQ(load(cfg), Result::ErrNotImplemented);

    cfg = SmallModel("gptneox", 2);
    for (const char* kind : {"gelu", "gelu_new", "silu"}) {
      cfg.hidden_activation = kind;
      EXPECT_EQ(load(cfg), Result::Ok);
    }
    cfg.hidden_activation = "relu";
    EXPECT_EQ(load(cfg), Result::ErrNotImplemented);

    EXPECT_EQ(load(SmallModel("cohere2", 2)), Result::ErrInvalidArg);  // no window

    // Weights of a type that lite-npu does not know, such as i2_s, are not the same as a broken file.
    {
      const std::string name = "blk.0.attn_q.weight";
      std::vector<uint8_t> gguf = llm::BuildSyntheticLlamaGguf(SmallModel("bitnet", 1));
      const auto at = std::search(gguf.begin(), gguf.end(), name.begin(), name.end());
      const auto type = at + static_cast<std::ptrdiff_t>(name.size() + sizeof(uint32_t) + 2u * sizeof(uint64_t));
      ASSERT_TRUE(at != gguf.end() && *type == 0u);  // F32
      *type = 36;
      auto rt = sdk::AcquireRuntime();
      auto dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
      Result hr = Result::Ok;
      EXPECT_TRUE(sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr) == nullptr);
      EXPECT_EQ(hr, Result::ErrNotImplemented);
      gguf.resize(gguf.size() / 4u);
      *type = 0;
      EXPECT_TRUE(sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr) == nullptr);
      EXPECT_EQ(hr, Result::ErrInvalidArg);
    }

    cfg = SmallModel("bitnet", 2);
    for (const char* name : {"blk.0.attn_sub_norm.weight", "blk.1.ffn_sub_norm.weight"}) {
      EXPECT_EQ(load_without(cfg, name), Result::ErrNotFound);
    }
    for (const char* arch : {"modern-bert", "jina-bert-v2"}) {
      cfg = SmallModel(arch, 2);
      cfg.head_dim = 0;
      cfg.n_kv_heads = cfg.n_heads;
      cfg.causal = false;
      EXPECT_EQ(load(cfg), Result::Ok);
      cfg.hidden_activation = "relu2";  // jina-bert-v2 files do not name one, so it is ignored there
      EXPECT_EQ(load(cfg), cfg.architecture == "modern-bert" ? Result::ErrNotImplemented : Result::Ok);
      cfg.hidden_activation.clear();
      const bool modern = cfg.architecture == "modern-bert";
      for (const char* name : {"token_embd_norm.weight", modern ? "output_norm.weight" : "blk.0.attn_output_norm.weight",
                               modern ? "blk.1.attn_norm.weight" : "blk.1.layer_output_norm.weight", "blk.0.ffn_up.weight",
                               "blk.1.ffn_down.weight", "blk.0.attn_output.weight"}) {
        EXPECT_EQ(load_without(cfg, name), Result::ErrNotFound);
      }
    }

    cfg = SmallModel("gpt-oss", 2);
    cfg.sliding_window = 4;
    cfg.n_experts = 4;
    cfg.n_experts_used = 2;
    for (const char* name : {"blk.0.attn_sinks.weight", "blk.1.post_attention_norm.weight", "blk.0.ffn_gate_inp.weight",
                             "blk.1.ffn_gate_inp.bias", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                             "blk.1.ffn_down_exps.weight", "blk.0.ffn_gate_exps.bias", "blk.1.ffn_up_exps.bias",
                             "blk.1.ffn_down_exps.bias"}) {
      EXPECT_EQ(load_without(cfg, name), Result::ErrNotFound);
    }
    cfg.rope_scaling_type = "yarn";
    cfg.window_rope_freq_base = 300.0f;
    cfg.rope_scaling_factor = 4.0f;
    EXPECT_EQ(load(cfg), Result::ErrNotImplemented);
    cfg = SmallModel("olmoe", 2);
    EXPECT_EQ(load(cfg), Result::ErrInvalidArg);  // no experts
    cfg.n_experts = 4;
    EXPECT_EQ(load(cfg), Result::ErrInvalidArg);  // 0 of 4
    cfg.n_experts_used = 5;
    EXPECT_EQ(load(cfg), Result::ErrInvalidArg);
    cfg.n_experts_used = 4;
    EXPECT_EQ(load(cfg), Result::Ok);
    EXPECT_EQ(load_without(cfg, "blk.1.attn_q_norm.weight"), Result::ErrNotFound);
    EXPECT_EQ(load_without(cfg, "blk.0.attn_k_norm.weight"), Result::ErrNotFound);
    cfg.architecture = "phi3";  // the library knows no such model
    EXPECT_EQ(load(cfg), Result::ErrNotImplemented);

    cfg = LatentModel();
    cfg.q_rank = 10;
    for (const char* name : {"blk.0.attn_q_a_norm.weight", "blk.1.attn_q_b.weight", "blk.0.attn_kv_a_mqa.weight",
                             "blk.2.attn_kv_a_norm.weight", "blk.0.attn_k_b.weight", "blk.1.attn_v_b.weight",
                             "blk.2.attn_output.weight", "blk.0.ffn_gate.weight", "blk.1.ffn_up_shexp.weight",
                             "blk.2.ffn_gate_shexp.weight", "blk.1.ffn_down_shexp.weight"}) {
      EXPECT_EQ(load_without(cfg, name), Result::ErrNotFound);
    }
    const auto load_changed = [&](auto&& change) {
      llm::SyntheticLlamaConfig changed = LatentModel();
      change(changed);
      return load(changed);
    };
    using Config = llm::SyntheticLlamaConfig;
    EXPECT_EQ(load_changed([](Config& c) { c.rope_dims = 0; }), Result::ErrInvalidArg);
    EXPECT_EQ(load_changed([](Config& c) { c.n_extra_layers = 3; }), Result::ErrInvalidArg);
    EXPECT_EQ(load_changed([](Config& c) { c.n_extra_layers = 2; }), Result::Ok);
    EXPECT_EQ(load_changed([](Config& c) { c.expert_gating = 3; }), Result::ErrNotImplemented);
    EXPECT_EQ(load_changed([](Config& c) { c.rope_scaling_type = "linear", c.rope_scaling_factor = 2.0f; }),
              Result::ErrNotImplemented);
    // Files whose metadata does not fit to the matrices.
    Model latent(BackendKind::Cpu, LatentModel());
    for (const std::string key : {"attention.kv_lora_rank", "attention.key_length_mla", "attention.value_length_mla",
                                  "rope.dimension_count", "attention.head_count"}) {
      for (const uint8_t value : {uint8_t{0}, uint8_t{2}, uint8_t{60}}) {
        std::vector<uint8_t> gguf = latent.gguf;
        const auto place = std::search(gguf.begin(), gguf.end(), key.begin(), key.end());
        ASSERT_TRUE(place != gguf.end());
        *(place + static_cast<std::ptrdiff_t>(key.size() + 4u)) = value;
        Result hr = Result::Ok;
        auto model = sdk::LoadModelFromMemory(latent.rt.Get(), latent.dev.Get(),
                                              xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr);
        EXPECT_TRUE(model == nullptr && (hr == Result::ErrInvalidArg || hr == Result::ErrNotFound));
      }
    }

    // Another number of experts than the matrices have.
    cfg = SmallModel("llama", 1);
    cfg.n_experts = 4;
    cfg.n_experts_used = 2;
    Model good(BackendKind::Cpu, cfg);
    const std::string key = "llama.expert_count";
    const auto at = std::search(good.gguf.begin(), good.gguf.end(), key.begin(), key.end());
    ASSERT_TRUE(at != good.gguf.end());
    for (const uint8_t count : {uint8_t{3}, uint8_t{5}}) {
      *(at + static_cast<std::ptrdiff_t>(key.size() + 4u)) = count;
      Result hr = Result::Ok;
      auto model = sdk::LoadModelFromMemory(good.rt.Get(), good.dev.Get(),
                                            xpcom::ByteSlice(good.gguf.data(), good.gguf.size()), {}, &hr);
      EXPECT_EQ(hr, Result::ErrInvalidArg);
    }
    // Matrices for fewer experts than the router has. In the file, the number of dimensions and two sizes follow the name.
    for (const std::string name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
      std::vector<uint8_t> gguf = Model(BackendKind::Cpu, cfg).gguf;
      const auto found = std::search(gguf.begin(), gguf.end(), name.begin(), name.end());
      ASSERT_TRUE(found != gguf.end());
      uint8_t& count = *(found + static_cast<std::ptrdiff_t>(name.size() + 4u + 16u));
      ASSERT_TRUE(count == 4u);
      count = 3;
      Result hr = Result::Ok;
      auto model = sdk::LoadModelFromMemory(good.rt.Get(), good.dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr);
      EXPECT_EQ(hr, Result::ErrInvalidArg);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

// The keys in a saved state were turned with one of the two lists of factors.
TEST_CASE(StatesOfLongAndShortContextsAreNotMixed) {
  {
    llm::SyntheticLlamaConfig cfg = SmallModel("phi3", 1);
    cfg.short_rope_factors = std::vector<float>(6, 1.0f);
    cfg.long_rope_factors = std::vector<float>(6, 2.0f);
    cfg.original_context_length = 32;
    Model m(BackendKind::Cpu, cfg);
    const auto make = [&](uint32_t size) {
      ContextExParams p{};
      p.max_seq_len = size;
      auto ctx = sdk::CreateContextEx(m.model.Get(), p);
      EXPECT_EQ(ctx->EvalTokens(Int32Slice(kText.data(), 4)), Result::Ok);
      return xpcom::QueryInterface<IKvCacheExt>(ctx.Get());
    };
    auto small = make(32), large = make(33);
    xpcom::ComPtr<xpcom::IBuffer> state;
    EXPECT_EQ(small->SaveState(state.Put()), Result::Ok);
    const xpcom::ByteSlice bytes(state->Data(), state->Size());
    EXPECT_EQ(make(16)->LoadState(bytes), Result::Ok);
    EXPECT_EQ(large->LoadState(bytes), Result::ErrInvalidArg);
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

      const double pi = 3.14159265358979;
      const std::pair<UnaryOp, std::function<double(double)>> functions[] = {
          {UnaryOp::SiLU, [](double t) { return t / (1.0 + std::exp(-t)); }},
          {UnaryOp::Gelu, [pi](double t) { return 0.5 * t * (1.0 + std::tanh(std::sqrt(2.0 / pi) * (t + 0.044715 * t * t * t))); }},
          {UnaryOp::GeluErf, [](double t) { return 0.5 * t * (1.0 + std::erf(t / std::sqrt(2.0))); }},
          {UnaryOp::Tanh, [](double t) { return std::tanh(t); }},
          {UnaryOp::Sigmoid, [](double t) { return 1.0 / (1.0 + std::exp(-t)); }},
          {UnaryOp::QuickGelu, [](double t) { return t / (1.0 + std::exp(-1.702 * t)); }},
      };
      for (const auto& function : functions) {
        Vector values;
        for (float value : v) values.push_back(function.second(double{value}));
        const UnaryOp op = function.first;
        EXPECT_TRUE(worst(values, [&](IComputeGraph* graph, ITensor** out) {
          return xpcom::QueryInterface<IUnaryGraphExt>(graph)->Unary(op, tv.Get(), out);
        }) < 1e-6);
      }

      xpcom::ComPtr<IComputeGraph> graph;
      EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
      auto ext = xpcom::QueryInterface<IDecoderGraphExt>(graph.Get());
      xpcom::ComPtr<ITensor> out;
      auto unary = xpcom::QueryInterface<IUnaryGraphExt>(graph.Get());
      EXPECT_EQ(unary->Unary(static_cast<UnaryOp>(99), tv.Get(), out.Put()), Result::ErrNotImplemented);
      EXPECT_EQ(unary->Unary(UnaryOp::GeluErf, nullptr, out.Put()), Result::ErrInvalidPointer);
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

TEST_CASE(ExpertGraphOperationsFollowTheirFormulas) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      Model m(backend, SmallModel("llama", 1));
      const auto make = [&](TensorDesc desc, const void* data) {
        xpcom::ComPtr<IDeviceBuffer> buffer;
        xpcom::ComPtr<ITensor> tensor;
        const auto size = static_cast<size_t>(desc.ByteSize());
        EXPECT_EQ(m.dev->AllocateBuffer(size, 0u, buffer.Put()), Result::Ok);
        EXPECT_EQ(m.dev->CreateTensor(desc, buffer.Get(), tensor.Put()), Result::Ok);
        EXPECT_EQ(tensor->WriteData(xpcom::ByteSlice(static_cast<const uint8_t*>(data), size)), Result::Ok);
        return tensor;
      };
      const auto read = [](ITensor* tensor, void* to, size_t size) {
        EXPECT_EQ(tensor->ReadData(xpcom::MutableByteSlice(static_cast<uint8_t*>(to), size)), Result::Ok);
      };
      // Two tokens and four experts. The second token has a tie, which the first of the experts wins.
      const float scores[] = {0.0f, 2.0f, -1.0f, 1.0f, 3.0f, 0.5f, 3.0f, 3.0f};
      auto ts = make(TensorDesc::Make2D(DataType::F32, 4, 2), scores);
      const auto select = [&](SelectExpertsParams p, std::vector<int32_t>& ids, std::vector<float>& weights) {
        xpcom::ComPtr<IComputeGraph> graph;
        xpcom::ComPtr<ITensor> out_ids, out_weights;
        EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
        auto ext = xpcom::QueryInterface<IExpertGraphExt>(graph.Get());
        EXPECT_EQ(ext->SelectExperts(ts.Get(), &p, out_ids.Put(), out_weights.Put()), Result::Ok);
        EXPECT_EQ(graph->Compile(), Result::Ok);
        EXPECT_EQ(graph->Compute(), Result::Ok);
        ids.resize(4);
        weights.resize(4);
        read(out_ids.Get(), ids.data(), 16);
        read(out_weights.Get(), weights.data(), 16);
      };
      const auto expect_weights = [&](SelectExpertsParams p, const Vector& expected) {
        std::vector<int32_t> ids;
        std::vector<float> weights;
        select(p, ids, weights);
        EXPECT_TRUE(ids == (std::vector<int32_t>{1, 3, 0, 2}));
        for (size_t i = 0; i < 4u; ++i) EXPECT_TRUE(std::fabs(weights[i] - expected[i]) < 1e-6);
      };
      const double all0 = 1.0 + std::exp(2.0) + std::exp(-1.0) + std::exp(1.0);
      const double all1 = 3.0 * std::exp(3.0) + std::exp(0.5);
      const double chosen0 = std::exp(2.0) + std::exp(1.0);
      const auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
      SelectExpertsParams p{};
      p.n_selected = 2;
      expect_weights(p, {std::exp(2.0) / all0, std::exp(1.0) / all0, std::exp(3.0) / all1, std::exp(3.0) / all1});
      p.normalize = 1;
      p.scale = 2.0f;
      expect_weights(p, {2.0 * std::exp(2.0) / chosen0, 2.0 * std::exp(1.0) / chosen0, 1.0, 1.0});
      p.struct_size = offsetof(SelectExpertsParams, scale);
      expect_weights(p, {std::exp(2.0) / chosen0, std::exp(1.0) / chosen0, 0.5, 0.5});
      p.struct_size = sizeof(p);
      p.normalize = 0;
      p.scale = 1.0f;
      p.gating = ExpertGating::SelectedSoftmax;
      expect_weights(p, {std::exp(2.0) / chosen0, std::exp(1.0) / chosen0, 0.5, 0.5});
      p.gating = ExpertGating::Sigmoid;
      expect_weights(p, {sigmoid(2.0), sigmoid(1.0), sigmoid(3.0), sigmoid(3.0)});

      // Matrices [2, 3, 4], with one input for each token, or one for each of its experts.
      std::vector<float> matrices(24), inputs = {1.0f, -2.0f, 0.5f, 3.0f, -1.0f, 4.0f, 2.0f, 0.25f};
      for (size_t i = 0; i < matrices.size(); ++i) matrices[i] = static_cast<float>(i * i % 17u) - 8.0f;
      const int32_t chosen[] = {3, 0, 3, 2};
      const float weights[] = {0.5f, 2.0f, -1.0f, 0.25f};
      auto tm = make(TensorDesc::Make3D(DataType::F32, 2, 3, 4), matrices.data());
      auto ti = make(TensorDesc::Make2D(DataType::I32, 2, 2), chosen);
      auto tw = make(TensorDesc::Make2D(DataType::F32, 2, 2), weights);
      for (uint32_t per_token : {1u, 2u}) {
        auto tx = make(TensorDesc::Make3D(DataType::F32, 2, per_token, 2), inputs.data());
        xpcom::ComPtr<IComputeGraph> graph;
        xpcom::ComPtr<ITensor> product, sum, limited;
        EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
        auto ext = xpcom::QueryInterface<IExpertGraphExt>(graph.Get());
        EXPECT_EQ(ext->MulMatId(tm.Get(), tx.Get(), ti.Get(), product.Put()), Result::Ok);
        EXPECT_EQ(ext->SumExperts(product.Get(), tw.Get(), sum.Put()), Result::Ok);
        EXPECT_EQ(ext->Clamp(product.Get(), -3.0f, 5.0f, limited.Put()), Result::Ok);
        EXPECT_EQ(graph->Compile(), Result::Ok);
        EXPECT_EQ(graph->Compute(), Result::Ok);
        std::vector<float> got(12), sums(6), clamped(12), expected_sums(6);
        read(product.Get(), got.data(), 48);
        read(sum.Get(), sums.data(), 24);
        read(limited.Get(), clamped.data(), 48);
        for (size_t job = 0; job < 4u; ++job) {
          const float* x = inputs.data() + 2u * (per_token == 1u ? job / 2u : job);
          for (size_t r = 0; r < 3u; ++r) {
            const float* row = matrices.data() + 6u * static_cast<size_t>(chosen[job]) + 2u * r;
            const float value = row[0] * x[0] + row[1] * x[1];
            EXPECT_EQ(got[job * 3u + r], value);
            EXPECT_EQ(clamped[job * 3u + r], std::clamp(value, -3.0f, 5.0f));
            expected_sums[job / 2u * 3u + r] += value * weights[job];
          }
        }
        EXPECT_TRUE(sums == expected_sums);
      }

      xpcom::ComPtr<IComputeGraph> graph;
      EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
      auto ext = xpcom::QueryInterface<IExpertGraphExt>(graph.Get());
      xpcom::ComPtr<ITensor> a, b;
      p = {};
      EXPECT_EQ(ext->SelectExperts(ts.Get(), &p, a.Put(), b.Put()), Result::ErrInvalidArg);  // none
      p.n_selected = 5;
      EXPECT_EQ(ext->SelectExperts(ts.Get(), &p, a.Put(), b.Put()), Result::ErrInvalidArg);
      p.n_selected = 2;
      p.gating = static_cast<ExpertGating>(9);
      EXPECT_EQ(ext->SelectExperts(ts.Get(), &p, a.Put(), b.Put()), Result::ErrNotImplemented);
      p = {};
      p.struct_size = 0;
      EXPECT_EQ(ext->SelectExperts(ts.Get(), &p, a.Put(), b.Put()), Result::ErrInvalidArg);
      EXPECT_EQ(ext->SelectExperts(ts.Get(), nullptr, a.Put(), b.Put()), Result::ErrInvalidPointer);
      auto tx = make(TensorDesc::Make3D(DataType::F32, 2, 1, 2), inputs.data());
      auto narrow = make(TensorDesc::Make3D(DataType::F32, 1, 1, 2), inputs.data());
      EXPECT_EQ(ext->MulMatId(tm.Get(), narrow.Get(), ti.Get(), a.Put()), Result::ErrInvalidArg);
      EXPECT_EQ(ext->MulMatId(tm.Get(), tx.Get(), nullptr, a.Put()), Result::ErrInvalidPointer);
      EXPECT_EQ(ext->SumExperts(tx.Get(), tw.Get(), a.Put()), Result::ErrInvalidArg);
      EXPECT_EQ(ext->Clamp(tx.Get(), 1.0f, -1.0f, a.Put()), Result::ErrInvalidArg);
      // An expert that does not exist.
      const int32_t bad[] = {3, 0, 4, 2};
      auto tb = make(TensorDesc::Make2D(DataType::I32, 2, 2), bad);
      EXPECT_EQ(ext->MulMatId(tm.Get(), tx.Get(), tb.Get(), a.Put()), Result::Ok);
      EXPECT_EQ(graph->Compile(), Result::Ok);
      EXPECT_TRUE(xpcom::Failed(graph->Compute()));
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(RowGraphOperationsFollowTheirFormulas) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      Model m(backend, SmallModel("llama", 1));
      const auto make = [&](TensorDesc desc, const std::vector<float>& data) {
        xpcom::ComPtr<IDeviceBuffer> buffer;
        xpcom::ComPtr<ITensor> tensor;
        const auto size = static_cast<size_t>(desc.ByteSize());
        EXPECT_EQ(m.dev->AllocateBuffer(size, 0u, buffer.Put()), Result::Ok);
        EXPECT_EQ(m.dev->CreateTensor(desc, buffer.Get(), tensor.Put()), Result::Ok);
        EXPECT_EQ(tensor->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(data.data()), size)), Result::Ok);
        return tensor;
      };
      const auto numbers = [](size_t n, float first) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = first + static_cast<float>(i);
        return v;
      };
      const auto run = [&](size_t n, auto&& build) {
        xpcom::ComPtr<IComputeGraph> graph;
        xpcom::ComPtr<ITensor> out;
        std::vector<float> values(n);
        EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
        EXPECT_EQ(build(graph.Get(), out.Put()), Result::Ok);
        EXPECT_EQ(graph->Compile(), Result::Ok);
        EXPECT_EQ(graph->Compute(), Result::Ok);
        EXPECT_EQ(out->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(values.data()), n * sizeof(float))), Result::Ok);
        return values;
      };
      auto a = make(TensorDesc::Make3D(DataType::F32, 5, 2, 3), numbers(30, 0.0f));
      auto b = make(TensorDesc::Make3D(DataType::F32, 2, 2, 3), numbers(12, 100.0f));
      const auto part = run(12, [&](IComputeGraph* g, ITensor** out) {
        return xpcom::QueryInterface<IRowGraphExt>(g)->SliceRows(a.Get(), 3, 2, out);
      });
      const auto joined = run(42, [&](IComputeGraph* g, ITensor** out) {
        return xpcom::QueryInterface<IRowGraphExt>(g)->JoinRows(a.Get(), b.Get(), out);
      });
      for (size_t r = 0; r < 6u; ++r) {
        for (size_t i = 0; i < 2u; ++i) EXPECT_EQ(part[r * 2u + i], static_cast<float>(r * 5u + 3u + i));
        for (size_t i = 0; i < 7u; ++i) {
          EXPECT_EQ(joined[r * 7u + i], i < 5u ? static_cast<float>(r * 5u + i) : static_cast<float>(100u + r * 2u + i - 5u));
        }
      }
      xpcom::ComPtr<IComputeGraph> graph;
      xpcom::ComPtr<ITensor> out;
      EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
      auto ext = xpcom::QueryInterface<IRowGraphExt>(graph.Get());
      auto other = make(TensorDesc::Make3D(DataType::F32, 2, 3, 2), numbers(12, 0.0f));
      EXPECT_EQ(ext->SliceRows(a.Get(), 4, 2, out.Put()), Result::ErrInvalidArg);
      EXPECT_EQ(ext->SliceRows(a.Get(), 0xFFFFFFFFu, 2, out.Put()), Result::ErrInvalidArg);
      EXPECT_EQ(ext->SliceRows(a.Get(), 0, 0, out.Put()), Result::ErrInvalidArg);
      EXPECT_EQ(ext->SliceRows(nullptr, 0, 1, out.Put()), Result::ErrInvalidPointer);
      EXPECT_EQ(ext->JoinRows(a.Get(), other.Get(), out.Put()), Result::ErrInvalidArg);
      EXPECT_EQ(ext->JoinRows(a.Get(), nullptr, out.Put()), Result::ErrInvalidPointer);

      // Attention with values of three numbers for keys of two. Equal scores, so the result is the mean of the values.
      auto q = make(TensorDesc::Make3D(DataType::F32, 2, 1, 1), {0.0f, 0.0f});
      auto k = make(TensorDesc::Make3D(DataType::F32, 2, 1, 2), {1.0f, 2.0f, 3.0f, 4.0f});
      auto v = make(TensorDesc::Make3D(DataType::F32, 3, 1, 2), {1.0f, 2.0f, 3.0f, 5.0f, 8.0f, 13.0f});
      const auto mean = run(3, [&](IComputeGraph* g, ITensor** result) {
        FlashAttnParams p{};
        p.start_pos = 1;
        p.kv_len = 2;
        p.causal = 1;
        return g->FlashAttention(q.Get(), k.Get(), v.Get(), p, result);
      });
      EXPECT_TRUE(mean == (std::vector<float>{3.0f, 5.0f, 8.0f}));

      // Six experts in three groups. The logistic function of the scores is 0.9, 0.1, 0.6, 0.6, 0.7 and 0.4.
      const auto logit = [](double p) { return static_cast<float>(std::log(p / (1.0 - p))); };
      auto scores = make(TensorDesc::Make2D(DataType::F32, 6, 1), {logit(0.9), logit(0.1), logit(0.6), logit(0.6), logit(0.7), logit(0.4)});
      auto bias = make(TensorDesc::Make1D(DataType::F32, 6), {0.0f, 0.0f, 0.0f, 0.0f, -0.25f, 0.4f});
      SelectExpertsParams p{};
      p.n_selected = 2;
      p.gating = ExpertGating::Sigmoid;
      const auto select = [&](std::vector<int32_t> expected_ids, const Vector& expected) {
        xpcom::ComPtr<IComputeGraph> g;
        xpcom::ComPtr<ITensor> ids, weights;
        EXPECT_EQ(m.dev->CreateGraph(g.Put()), Result::Ok);
        EXPECT_EQ(xpcom::QueryInterface<IExpertGraphExt>(g.Get())->SelectExperts(scores.Get(), &p, ids.Put(), weights.Put()), Result::Ok);
        EXPECT_EQ(g->Compile(), Result::Ok);
        EXPECT_EQ(g->Compute(), Result::Ok);
        std::vector<int32_t> got(2);
        std::vector<float> w(2);
        EXPECT_EQ(ids->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(got.data()), 8)), Result::Ok);
        EXPECT_EQ(weights->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(w.data()), 8)), Result::Ok);
        EXPECT_TRUE(got == expected_ids);
        for (size_t i = 0; i < 2u; ++i) EXPECT_TRUE(std::fabs(w[i] - expected[i]) < 1e-6);
      };
      select({0, 4}, {0.9, 0.7});
      p.bias = bias.Get();  // which makes them 0.9, 0.1, 0.6, 0.6, 0.45 and 0.8, but the weights stay
      select({0, 5}, {0.9, 0.4});
      p.n_groups = 3;  // their two best experts have 1.0, 1.2 and 1.25 together
      p.n_groups_used = 1;
      select({5, 4}, {0.4, 0.7});
      p.n_groups_used = 2;
      select({5, 2}, {0.4, 0.6});
      p.gating = ExpertGating::Softmax;  // of 9, 1/9, 1.5, 1.5, 7/3 and 2/3, so 15.111 in total
      p.bias = nullptr;
      p.n_groups_used = 1;
      select({0, 1}, {9.0 / (136.0 / 9.0), 1.0 / 136.0});
      p.gating = ExpertGating::Sigmoid;
      p.bias = bias.Get();
      p.struct_size = offsetof(SelectExpertsParams, n_groups);  // as an older application
      select({0, 4}, {0.9, 0.7});
      p.struct_size = sizeof(p);

      // The best expert after the bias has a much lower score than the other one.
      scores = make(TensorDesc::Make2D(DataType::F32, 2, 1), {0.0f, 200.0f});
      bias = make(TensorDesc::Make1D(DataType::F32, 2), {2.0f, 0.0f});
      p = {};
      p.n_selected = 2;
      p.bias = bias.Get();
      select({0, 1}, {0.0, 1.0});
      scores = make(TensorDesc::Make2D(DataType::F32, 6, 1), std::vector<float>(6, 0.0f));

      auto experts = xpcom::QueryInterface<IExpertGraphExt>(graph.Get());
      xpcom::ComPtr<ITensor> ids, weights;
      const auto refused = [&](uint32_t groups, uint32_t used, uint32_t selected, ITensor* added) {
        p.n_groups = groups;
        p.n_groups_used = used;
        p.n_selected = selected;
        p.bias = added;
        return experts->SelectExperts(scores.Get(), &p, ids.Put(), weights.Put()) == Result::ErrInvalidArg;
      };
      EXPECT_TRUE(refused(4, 1, 1, nullptr));  // 6 experts are not 4 groups
      EXPECT_TRUE(refused(3, 0, 1, nullptr));
      EXPECT_TRUE(refused(3, 4, 1, nullptr));
      EXPECT_TRUE(refused(3, 1, 3, nullptr));  // a group has only 2
      EXPECT_TRUE(refused(0, 0, 2, b.Get()));  // 12 values
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

int main() { return litenpu_test::RunAll("test_architectures"); }
