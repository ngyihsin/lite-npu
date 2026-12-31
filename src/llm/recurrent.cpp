#include "llm/recurrent.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>

#include "core/quant.hpp"

namespace litenpu::llm {

namespace {

using Tensor = xpcom::ComPtr<ITensor>;

xpcom::Result View(INpuDevice* device, ITensor* tensor, const TensorDesc& desc, Tensor& out) {
  xpcom::ComPtr<IDeviceBuffer> buffer;
  XPCOM_TRY(tensor->GetBuffer(buffer.Put()));
  Tensor view;  // out can be what tensor points to
  XPCOM_TRY(device->CreateTensor(desc, buffer.Get(), view.Put()));
  out = std::move(view);
  return xpcom::Result::Ok;
}

xpcom::Result UploadFloats(INpuDevice* device, const std::vector<float>& values, const TensorDesc& desc, Tensor& out) {
  const size_t size = values.size() * sizeof(float);
  xpcom::ComPtr<IDeviceBuffer> buffer;
  XPCOM_TRY(device->AllocateBuffer(size, kBufferWeights, buffer.Put()));
  XPCOM_TRY(device->CreateTensor(desc, buffer.Get(), out.Put()));
  return out->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(values.data()), size));
}

class Loader {
 public:
  Loader(const GgufFile& gguf, INpuDevice* device, const UploadFn& upload)
      : gguf_(gguf), device_(device), upload_(upload) {}

  xpcom::Result Matrix(const std::string& name, uint64_t in, uint64_t out, Tensor& dst) const {
    const GgufTensorInfo* t = nullptr;
    XPCOM_TRY(Find(name, in, out, t));
    return upload_(*t, dst);
  }

  // For small tensors that are used value by value. They become F32.
  xpcom::Result Values(const std::string& name, uint64_t n0, uint64_t n1, std::vector<float>& out) const {
    const GgufTensorInfo* t = nullptr;
    XPCOM_TRY(Find(name, n0, n1, t));
    if (t->dtype != DataType::F32 && t->dtype != DataType::F16 && t->dtype != DataType::BF16) {
      return xpcom::Result::ErrNotImplemented;
    }
    out.resize(static_cast<size_t>(n0 * n1));
    core::DequantizeRowToF32(t->dtype, t->data_ptr, out.data(), out.size());
    return xpcom::Result::Ok;
  }

  xpcom::Result Vector(const std::string& name, uint64_t n, Tensor& dst) const {
    std::vector<float> values;
    XPCOM_TRY(Values(name, n, 1, values));
    return UploadFloats(device_, values, TensorDesc::Make1D(DataType::F32, n), dst);
  }

  xpcom::Result Table(const std::string& name, uint64_t n0, uint64_t n1, Tensor& dst) const {
    std::vector<float> values;
    XPCOM_TRY(Values(name, n0, n1, values));
    return UploadFloats(device_, values, TensorDesc::Make2D(DataType::F32, n0, n1), dst);
  }

  INpuDevice* Device() const noexcept { return device_; }

  // The size of the output of a matrix that is in the file.
  uint64_t Rows(const std::string& name) const {
    const GgufTensorInfo* t = gguf_.FindTensor(name);
    return t != nullptr ? t->ne[1] : 0u;
  }

 private:
  // Some files have more dimensions, with one value each. Only the order of the values matters.
  xpcom::Result Find(const std::string& name, uint64_t n0, uint64_t n1, const GgufTensorInfo*& out) const {
    out = gguf_.FindTensor(name);
    if (out == nullptr) return xpcom::Result::ErrNotFound;
    const bool fits = out->ne[0] == n0 && ((out->ne[1] == n1 && out->ne[2] == 1u && out->ne[3] == 1u) ||
                                           (out->ne[1] == 1u && out->ne[2] == 1u && out->ne[3] == n1));
    return fits ? xpcom::Result::Ok : xpcom::Result::ErrInvalidArg;
  }

  const GgufFile& gguf_;
  INpuDevice* device_;
  const UploadFn& upload_;
};

xpcom::Result LoadMambaLayer(const Loader& load, const std::string& p, const RecurrentModel& m, RecurrentLayer& layer) {
  const uint64_t n_embd = m.n_embd, inner = m.inner, d_state = m.d_state;
  const bool second = m.kind == Recurrence::Mamba2;
  const uint64_t n_heads = second ? m.step_rank : inner;
  const uint64_t vectors = uint64_t{2} * m.n_groups * d_state;  // b and c
  const uint64_t conv = second ? inner + vectors : inner;
  XPCOM_TRY(load.Vector(p + "attn_norm.weight", n_embd, layer.norm));
  XPCOM_TRY(load.Matrix(p + "ssm_in.weight", n_embd, inner + conv + (second ? n_heads : 0u), layer.in));
  XPCOM_TRY(load.Table(p + "ssm_conv1d.weight", m.n_kernel, conv, layer.conv));
  XPCOM_TRY(load.Vector(p + "ssm_conv1d.bias", conv, layer.conv_bias));
  if (!second) {
    XPCOM_TRY(load.Matrix(p + "ssm_x.weight", inner, m.step_rank + vectors, layer.project));
    XPCOM_TRY(load.Matrix(p + "ssm_dt.weight", m.step_rank, inner, layer.step));
  }
  XPCOM_TRY(load.Vector(p + "ssm_dt.bias", n_heads, layer.step_bias));
  XPCOM_TRY(load.Table(p + "ssm_a", second ? 1u : d_state, n_heads, layer.decay));
  if (second) {
    XPCOM_TRY(load.Table(p + "ssm_norm.weight", inner / m.n_groups, m.n_groups, layer.group_norm));
    XPCOM_TRY(View(load.Device(), layer.group_norm.Get(), TensorDesc::Make1D(DataType::F32, inner), layer.group_norm));
    std::vector<float> of_heads, of_values;  // the file has one value for each head
    XPCOM_TRY(load.Values(p + "ssm_d", 1, n_heads, of_heads));
    for (float v : of_heads) of_values.insert(of_values.end(), static_cast<size_t>(inner / n_heads), v);
    XPCOM_TRY(UploadFloats(load.Device(), of_values, TensorDesc::Make1D(DataType::F32, inner), layer.skip));
  } else {
    XPCOM_TRY(load.Vector(p + "ssm_d", inner, layer.skip));
  }
  return load.Matrix(p + "ssm_out.weight", inner, n_embd, layer.out);
}

xpcom::Result LoadRwkvLayer(const Loader& load, const std::string& p, bool first, const RecurrentModel& m,
                            RecurrentLayer& layer) {
  const uint64_t n = m.n_embd;
  XPCOM_TRY(load.Vector(p + "attn_norm.weight", n, layer.norm));
  XPCOM_TRY(load.Vector(p + "attn_norm.bias", n, layer.norm_bias));
  XPCOM_TRY(load.Vector(p + "attn_norm_2.weight", n, layer.norm_2));
  XPCOM_TRY(load.Vector(p + "attn_norm_2.bias", n, layer.norm_2_bias));

  std::vector<float> lerps;
  XPCOM_TRY(load.Values(p + "time_mix_lerp_fused.weight", n, std::size(layer.lerp), lerps));
  for (size_t i = 0; i < std::size(layer.lerp); ++i) {
    const auto at = lerps.begin() + static_cast<std::ptrdiff_t>(i * n);
    XPCOM_TRY(UploadFloats(load.Device(), std::vector<float>(at, at + static_cast<std::ptrdiff_t>(n)),
                           TensorDesc::Make1D(DataType::F32, n), layer.lerp[i]));
  }
  // Two matrices with a small vector between them.
  const auto load_pair = [&](const std::string& name, Tensor& down, Tensor& up) {
    const uint64_t rank = load.Rows(p + name + "1.weight");
    XPCOM_TRY(load.Matrix(p + name + "1.weight", n, rank, down));
    return load.Matrix(p + name + "2.weight", rank, n, up);
  };
  XPCOM_TRY(load.Vector(p + "time_mix_w0.weight", n, layer.w0));
  XPCOM_TRY(load_pair("time_mix_w", layer.w1, layer.w2));
  XPCOM_TRY(load.Vector(p + "time_mix_a0.weight", n, layer.a0));
  XPCOM_TRY(load_pair("time_mix_a", layer.a1, layer.a2));
  if (!first) {
    XPCOM_TRY(load.Vector(p + "time_mix_v0.weight", n, layer.v0));
    XPCOM_TRY(load_pair("time_mix_v", layer.v1, layer.v2));
  }
  XPCOM_TRY(load_pair("time_mix_g", layer.g1, layer.g2));
  XPCOM_TRY(load.Vector(p + "time_mix_k_k.weight", n, layer.k_k));
  XPCOM_TRY(load.Vector(p + "time_mix_k_a.weight", n, layer.k_a));
  XPCOM_TRY(load.Vector(p + "time_mix_r_k.weight", n, layer.r_k));
  XPCOM_TRY(View(load.Device(), layer.r_k.Get(), TensorDesc::Make2D(DataType::F32, m.head_size, n / m.head_size),
                 layer.r_k));
  XPCOM_TRY(load.Matrix(p + "time_mix_receptance.weight", n, n, layer.receptance));
  XPCOM_TRY(load.Matrix(p + "time_mix_key.weight", n, n, layer.key));
  XPCOM_TRY(load.Matrix(p + "time_mix_value.weight", n, n, layer.value));
  XPCOM_TRY(load.Matrix(p + "time_mix_output.weight", n, n, layer.output));
  XPCOM_TRY(load.Vector(p + "time_mix_ln.weight", n, layer.head_norm));
  XPCOM_TRY(load.Vector(p + "time_mix_ln.bias", n, layer.head_norm_bias));

  const uint64_t n_ff = load.Rows(p + "channel_mix_key.weight");
  XPCOM_TRY(load.Vector(p + "channel_mix_lerp_k.weight", n, layer.channel_lerp));
  XPCOM_TRY(load.Matrix(p + "channel_mix_key.weight", n, n_ff, layer.channel_key));
  return load.Matrix(p + "channel_mix_value.weight", n_ff, n, layer.channel_value);
}

// The operations of a graph, each with a new tensor for the result.
class Builder {
 public:
  Builder(IComputeGraph* graph, INpuDevice* device, const RecurrentModel& model, ITensor* runs, uint32_t n_tokens)
      : graph_(graph), device_(device), m_(model), runs_(runs), n_tokens_(n_tokens),
        unary_(xpcom::QueryInterface<IUnaryGraphExt>(graph)), rows_(xpcom::QueryInterface<IRowGraphExt>(graph)),
        recurrent_(xpcom::QueryInterface<IRecurrentGraphExt>(graph)),
        encoder_(xpcom::QueryInterface<IEncoderGraphExt>(graph)) {}

  bool CanRun() const noexcept { return unary_ && rows_ && recurrent_ && encoder_; }

  xpcom::Result MambaLayer(const RecurrentLayer& layer, const std::vector<Tensor>& states, Tensor& h) const {
    const bool second = m_.kind == Recurrence::Mamba2;
    const uint32_t inner = m_.inner, d_state = m_.d_state;
    const uint32_t vectors = m_.n_groups * d_state, conv = second ? inner + 2u * vectors : inner;
    Tensor normed, all, gate, x, step, b, c;
    XPCOM_TRY(RmsNorm(h, layer.norm, normed));
    XPCOM_TRY(graph_->MulMat(layer.in.Get(), normed.Get(), all.Put()));
    // The gate comes first in Mamba 2, and last in Mamba.
    XPCOM_TRY(rows_->SliceRows(all.Get(), second ? 0u : inner, inner, gate.Put()));
    XPCOM_TRY(rows_->SliceRows(all.Get(), second ? inner : 0u, conv, x.Put()));

    Tensor mixed, active;
    XPCOM_TRY(Conv(x, layer.conv, states[0], mixed));
    XPCOM_TRY(Add(mixed, layer.conv_bias, mixed));
    XPCOM_TRY(graph_->SiLU(mixed.Get(), active.Put()));
    if (second) {
      XPCOM_TRY(rows_->SliceRows(active.Get(), 0, inner, x.Put()));
      XPCOM_TRY(rows_->SliceRows(active.Get(), inner, vectors, b.Put()));
      XPCOM_TRY(rows_->SliceRows(active.Get(), inner + vectors, vectors, c.Put()));
      const TensorDesc grouped = TensorDesc::Make3D(DataType::F32, d_state, m_.n_groups, n_tokens_);
      XPCOM_TRY(View(device_, b.Get(), grouped, b));
      XPCOM_TRY(View(device_, c.Get(), grouped, c));
      XPCOM_TRY(rows_->SliceRows(all.Get(), inner + conv, m_.step_rank, step.Put()));
    } else {
      Tensor projected, small;
      x = active;
      XPCOM_TRY(graph_->MulMat(layer.project.Get(), x.Get(), projected.Put()));
      XPCOM_TRY(rows_->SliceRows(projected.Get(), 0, m_.step_rank, small.Put()));
      XPCOM_TRY(rows_->SliceRows(projected.Get(), m_.step_rank, d_state, b.Put()));
      XPCOM_TRY(rows_->SliceRows(projected.Get(), m_.step_rank + d_state, d_state, c.Put()));
      if (m_.projection_norms) {
        for (Tensor* t : {&small, &b, &c}) {
          Tensor scaled;
          XPCOM_TRY(graph_->RmsNorm(t->Get(), m_.norm_eps, scaled.Put()));
          *t = std::move(scaled);
        }
      }
      XPCOM_TRY(graph_->MulMat(layer.step.Get(), small.Get(), step.Put()));
    }
    XPCOM_TRY(Add(step, layer.step_bias, step));

    Tensor scanned, skipped, y, result;
    SequenceStateParams state = StateIn(states[1]);
    XPCOM_TRY(recurrent_->SelectiveScan(x.Get(), step.Get(), layer.decay.Get(), b.Get(), c.Get(), &state, scanned.Put()));
    XPCOM_TRY(Mul(x, layer.skip, skipped));
    XPCOM_TRY(Add(scanned, skipped, scanned));
    XPCOM_TRY(graph_->SwiGlu(gate.Get(), scanned.Get(), y.Put()));
    if (layer.group_norm) {
      Tensor groups, scaled;
      const uint32_t size = inner / m_.n_groups;
      XPCOM_TRY(View(device_, y.Get(), TensorDesc::Make3D(DataType::F32, size, m_.n_groups, n_tokens_), groups));
      XPCOM_TRY(graph_->RmsNorm(groups.Get(), m_.norm_eps, scaled.Put()));
      XPCOM_TRY(View(device_, scaled.Get(), TensorDesc::Make2D(DataType::F32, inner, n_tokens_), y));
      XPCOM_TRY(Mul(y, layer.group_norm, y));
    }
    XPCOM_TRY(graph_->MulMat(layer.out.Get(), y.Get(), result.Put()));
    return Add(h, result, h);
  }

  // first_value is what the first layer has as the value. The other layers mix it with their own.
  xpcom::Result RwkvLayer(const RecurrentLayer& layer, const std::vector<Tensor>& states, Tensor& first_value,
                          Tensor& h) const {
    Tensor x, change, mixed;
    XPCOM_TRY(LayerNorm(h, layer.norm, layer.norm_bias, x));
    XPCOM_TRY(ChangeFromPrevious(x, states[0], change));
    XPCOM_TRY(TimeMix(layer, x, change, states[1], first_value, mixed));
    XPCOM_TRY(Add(h, mixed, h));

    Tensor k, positive, square, result;
    XPCOM_TRY(LayerNorm(h, layer.norm_2, layer.norm_2_bias, x));
    XPCOM_TRY(ChangeFromPrevious(x, states[2], change));
    XPCOM_TRY(Lerp(x, change, layer.channel_lerp, mixed));
    XPCOM_TRY(graph_->MulMat(layer.channel_key.Get(), mixed.Get(), k.Put()));
    XPCOM_TRY(unary_->Unary(UnaryOp::Relu, k.Get(), positive.Put()));
    XPCOM_TRY(Mul(positive, positive, square));
    XPCOM_TRY(graph_->MulMat(layer.channel_value.Get(), square.Get(), result.Put()));
    return Add(h, result, h);
  }

  xpcom::Result LayerNorm(const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out) const {
    return LayerNorm(x, weight, bias, m_.norm_eps, out);
  }

 private:
  xpcom::Result TimeMix(const RecurrentLayer& layer, const Tensor& x, const Tensor& change, const Tensor& states,
                        Tensor& first_value, Tensor& out) const {
    const uint32_t size = m_.head_size, n_heads = m_.n_embd / size;
    const TensorDesc heads = TensorDesc::Make3D(DataType::F32, size, n_heads, n_tokens_);
    const TensorDesc flat = TensorDesc::Make2D(DataType::F32, m_.n_embd, n_tokens_);
    Tensor in[6];  // for r, w, k, v, a and g
    for (size_t i = 0; i < std::size(in); ++i) XPCOM_TRY(Lerp(x, change, layer.lerp[i], in[i]));

    Tensor r, w, k, v, a, g, small, bent;
    XPCOM_TRY(graph_->MulMat(layer.receptance.Get(), in[0].Get(), r.Put()));
    XPCOM_TRY(graph_->MulMat(layer.key.Get(), in[2].Get(), k.Put()));
    XPCOM_TRY(graph_->MulMat(layer.value.Get(), in[3].Get(), v.Put()));

    // w = exp(-exp(-0.5) * sigmoid(w2 * tanh(w1 * x) + w0))
    XPCOM_TRY(graph_->MulMat(layer.w1.Get(), in[1].Get(), small.Put()));
    XPCOM_TRY(unary_->Unary(UnaryOp::Tanh, small.Get(), bent.Put()));
    XPCOM_TRY(graph_->MulMat(layer.w2.Get(), bent.Get(), w.Put()));
    XPCOM_TRY(Add(w, layer.w0, w));
    XPCOM_TRY(Unary(UnaryOp::Sigmoid, w, w));
    XPCOM_TRY(Scale(w, -0.606531f, w));
    XPCOM_TRY(Unary(UnaryOp::Exp, w, w));

    XPCOM_TRY(MulPair(layer.a1, layer.a2, in[4], a));
    XPCOM_TRY(Add(a, layer.a0, a));
    XPCOM_TRY(Unary(UnaryOp::Sigmoid, a, a));

    XPCOM_TRY(graph_->MulMat(layer.g1.Get(), in[5].Get(), small.Put()));
    XPCOM_TRY(unary_->Unary(UnaryOp::Sigmoid, small.Get(), bent.Put()));
    XPCOM_TRY(graph_->MulMat(layer.g2.Get(), bent.Get(), g.Put()));

    if (!first_value) {
      first_value = v;
    } else {
      Tensor share, difference;
      XPCOM_TRY(MulPair(layer.v1, layer.v2, in[3], share));
      XPCOM_TRY(Add(share, layer.v0, share));
      XPCOM_TRY(Unary(UnaryOp::Sigmoid, share, share));
      XPCOM_TRY(Subtract(first_value, v, difference));
      XPCOM_TRY(Mul(difference, share, difference));
      XPCOM_TRY(Add(v, difference, v));
    }

    // The keys of each head with length 1. The square root of n is what the RMS norm has as the length.
    Tensor unit, scaled_k, part;
    XPCOM_TRY(Mul(k, layer.k_k, scaled_k));
    XPCOM_TRY(View(device_, scaled_k.Get(), heads, scaled_k));
    XPCOM_TRY(graph_->RmsNorm(scaled_k.Get(), 1e-24f, unit.Put()));
    XPCOM_TRY(Scale(unit, 1.0f / std::sqrt(static_cast<float>(size)), unit));
    // k = k + (a - 1) * k_a * k
    XPCOM_TRY(Mul(k, layer.k_a, scaled_k));
    XPCOM_TRY(Mul(a, scaled_k, part));
    XPCOM_TRY(Subtract(part, scaled_k, part));
    XPCOM_TRY(Add(k, part, k));

    for (Tensor* t : {&r, &w, &k, &v, &a}) XPCOM_TRY(View(device_, t->Get(), heads, *t));
    Tensor minus_unit, b, scanned;
    XPCOM_TRY(Scale(unit, -1.0f, minus_unit));
    XPCOM_TRY(Mul(unit, a, b));
    SequenceStateParams state = StateIn(states);
    XPCOM_TRY(recurrent_->Rwkv7Scan(r.Get(), w.Get(), k.Get(), v.Get(), minus_unit.Get(), b.Get(), &state, scanned.Put()));

    // The norm over each head has one weight and one bias for each value.
    Tensor normed, products, sums;
    XPCOM_TRY(encoder_->LayerNorm(scanned.Get(), 64e-5f, normed.Put()));
    XPCOM_TRY(View(device_, normed.Get(), flat, normed));
    XPCOM_TRY(Mul(normed, layer.head_norm, normed));
    XPCOM_TRY(Add(normed, layer.head_norm_bias, normed));
    XPCOM_TRY(Mul(k, r, products));
    XPCOM_TRY(Mul(products, layer.r_k, products));
    XPCOM_TRY(recurrent_->SumRows(products.Get(), sums.Put()));
    XPCOM_TRY(Mul(v, sums, products));
    XPCOM_TRY(View(device_, products.Get(), flat, products));
    XPCOM_TRY(Add(normed, products, normed));
    XPCOM_TRY(Mul(normed, g, normed));
    return graph_->MulMat(layer.output.Get(), normed.Get(), out.Put());
  }

  // In all of these, out can be one of the inputs.
  xpcom::Result Add(const Tensor& a, const Tensor& b, Tensor& out) const {
    Tensor t;
    XPCOM_TRY(graph_->Add(a.Get(), b.Get(), t.Put()));
    return Set(t, out);
  }
  xpcom::Result Mul(const Tensor& a, const Tensor& b, Tensor& out) const {
    Tensor t;
    XPCOM_TRY(graph_->Mul(a.Get(), b.Get(), t.Put()));
    return Set(t, out);
  }
  xpcom::Result Scale(const Tensor& x, float factor, Tensor& out) const {
    Tensor t;
    XPCOM_TRY(graph_->Scale(x.Get(), factor, t.Put()));
    return Set(t, out);
  }
  xpcom::Result Unary(UnaryOp op, const Tensor& x, Tensor& out) const {
    Tensor t;
    XPCOM_TRY(unary_->Unary(op, x.Get(), t.Put()));
    return Set(t, out);
  }
  xpcom::Result Subtract(const Tensor& a, const Tensor& b, Tensor& out) const {
    Tensor minus_b;
    XPCOM_TRY(graph_->Scale(b.Get(), -1.0f, minus_b.Put()));
    return Add(a, minus_b, out);
  }
  static xpcom::Result Set(Tensor& from, Tensor& to) {
    to = std::move(from);
    return xpcom::Result::Ok;
  }

  xpcom::Result RmsNorm(const Tensor& x, const Tensor& weight, Tensor& out) const {
    Tensor t;
    XPCOM_TRY(graph_->RmsNorm(x.Get(), m_.norm_eps, t.Put()));
    return Mul(t, weight, out);
  }
  xpcom::Result LayerNorm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& out) const {
    Tensor t;
    XPCOM_TRY(encoder_->LayerNorm(x.Get(), eps, t.Put()));
    XPCOM_TRY(Mul(t, weight, t));
    return Add(t, bias, out);
  }
  xpcom::Result MulPair(const Tensor& down, const Tensor& up, const Tensor& x, Tensor& out) const {
    Tensor small;
    XPCOM_TRY(graph_->MulMat(down.Get(), x.Get(), small.Put()));
    return graph_->MulMat(up.Get(), small.Get(), out.Put());
  }

  SequenceStateParams StateIn(const Tensor& states) const noexcept {
    SequenceStateParams p{};
    p.states = states.Get();
    p.runs = runs_;
    return p;
  }
  xpcom::Result Conv(const Tensor& x, const Tensor& kernel, const Tensor& states, Tensor& out) const {
    SequenceStateParams state = StateIn(states);
    return recurrent_->CausalConv(x.Get(), kernel.Get(), &state, out.Put());
  }
  // The previous token of the sequence minus this one.
  xpcom::Result ChangeFromPrevious(const Tensor& x, const Tensor& states, Tensor& out) const {
    Tensor previous;
    XPCOM_TRY(Conv(x, m_.shift, states, previous));
    return Subtract(previous, x, out);
  }
  xpcom::Result Lerp(const Tensor& x, const Tensor& change, const Tensor& share, Tensor& out) const {
    Tensor part;
    XPCOM_TRY(Mul(change, share, part));
    return Add(part, x, out);
  }

  IComputeGraph* graph_;
  INpuDevice* device_;
  const RecurrentModel& m_;
  ITensor* runs_;
  uint32_t n_tokens_;
  xpcom::ComPtr<IUnaryGraphExt> unary_;
  xpcom::ComPtr<IRowGraphExt> rows_;
  xpcom::ComPtr<IRecurrentGraphExt> recurrent_;
  xpcom::ComPtr<IEncoderGraphExt> encoder_;
};

}  // namespace

std::vector<uint64_t> RecurrentModel::StateSizes() const {
  if (kind == Recurrence::Rwkv7) return {n_embd, uint64_t{n_embd} * head_size, n_embd};
  const uint64_t conv = kind == Recurrence::Mamba2 ? inner + uint64_t{2} * n_groups * d_state : inner;
  return {conv * (n_kernel - 1u), uint64_t{inner} * d_state};
}

xpcom::Result LoadRecurrentLayers(const GgufFile& gguf,
                                  const std::string& arch,
                                  INpuDevice* device,
                                  const UploadFn& upload,
                                  RecurrentModel& m) {
  constexpr uint32_t kMax = 1u << 20u;  // so that no sum or product of two overflows
  const auto size_of = [&](const char* key, uint32_t otherwise = 0u) {
    const auto* v = gguf.FindMeta(arch + key);
    const uint32_t size = v != nullptr ? v->AsU32() : otherwise;
    return size <= kMax ? size : 0u;
  };
  const Loader load(gguf, device, upload);
  if (m.n_embd == 0u || m.n_embd > kMax) return xpcom::Result::ErrInvalidArg;
  if (m.kind == Recurrence::Rwkv7) {
    m.head_size = size_of(".wkv.head_size");
    if (m.head_size == 0u || m.n_embd % m.head_size != 0u) return xpcom::Result::ErrInvalidArg;
    if (size_of(".token_shift_count", 2u) != 2u) return xpcom::Result::ErrNotImplemented;
    XPCOM_TRY(load.Vector("token_embd_norm.weight", m.n_embd, m.embd_norm));
    XPCOM_TRY(load.Vector("token_embd_norm.bias", m.n_embd, m.embd_norm_bias));
    std::vector<float> shift;
    for (uint32_t i = 0; i < m.n_embd; ++i) shift.insert(shift.end(), {1.0f, 0.0f});
    XPCOM_TRY(UploadFloats(device, shift, TensorDesc::Make2D(DataType::F32, 2, m.n_embd), m.shift));
  } else {
    const bool second = m.kind == Recurrence::Mamba2;
    m.n_kernel = size_of(".ssm.conv_kernel");
    m.inner = size_of(".ssm.inner_size");
    m.d_state = size_of(".ssm.state_size");
    m.step_rank = size_of(".ssm.time_step_rank");
    m.n_groups = second ? size_of(".ssm.group_count") : 1u;
    if (const auto* v = gguf.FindMeta(arch + ".ssm.dt_b_c_rms")) m.projection_norms = !second && v->AsBool(false);
    if (m.n_kernel < 2u || m.inner == 0u || m.d_state == 0u || m.step_rank == 0u || m.n_groups == 0u ||
        uint64_t{m.n_groups} * m.d_state > kMax) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (second && (m.inner % m.step_rank != 0u || m.inner % m.n_groups != 0u || m.step_rank % m.n_groups != 0u)) {
      return xpcom::Result::ErrInvalidArg;
    }
  }
  for (size_t l = 0; l < m.layers.size(); ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    XPCOM_TRY(m.kind == Recurrence::Rwkv7 ? LoadRwkvLayer(load, p, l == 0u, m, m.layers[l])
                                          : LoadMambaLayer(load, p, m, m.layers[l]));
  }
  return xpcom::Result::Ok;
}

xpcom::Result SequenceStates::Allocate(INpuDevice* device,
                                       const RecurrentModel& model,
                                       size_t n_sequences,
                                       size_t n_rows) {
  rows_.assign(n_sequences, -1);
  n_rows_ = n_rows;
  row_bytes_ = 0;
  layers_.assign(model.layers.size(), {});
  const std::vector<uint64_t> sizes = model.StateSizes();
  for (std::vector<Tensor>& layer : layers_) {
    for (uint64_t size : sizes) {
      const TensorDesc desc = TensorDesc::Make2D(DataType::F32, size, n_rows);
      xpcom::ComPtr<IDeviceBuffer> buffer;
      layer.emplace_back();
      XPCOM_TRY(device->AllocateBuffer(static_cast<size_t>(desc.ByteSize()), kBufferZeroCopyRpcMem, buffer.Put()));
      XPCOM_TRY(device->CreateTensor(desc, buffer.Get(), layer.back().Put()));
      row_bytes_ += size * sizeof(float);
    }
  }
  return xpcom::Result::Ok;
}

int32_t SequenceStates::FindFree(const Rows& others) const noexcept {
  for (int32_t row = 0; row < static_cast<int32_t>(n_rows_); ++row) {
    if (std::find(rows_.begin(), rows_.end(), row) == rows_.end() &&
        std::find(others.begin(), others.end(), row) == others.end()) {
      return row;
    }
  }
  return -1;
}

uint64_t SequenceStates::ByteSize() const noexcept { return row_bytes_ * n_rows_; }

xpcom::Result SequenceStates::ForEach(INpuDevice* device,
                                      int32_t row,
                                      const std::function<xpcom::Result(ITensor*, size_t)>& fn) const {
  for (const std::vector<Tensor>& layer : layers_) {
    for (const Tensor& states : layer) {
      TensorDesc d{};
      XPCOM_TRY(states->GetDesc(&d));
      TensorDesc one = TensorDesc::Make1D(DataType::F32, d.ne[0]);
      one.byte_offset = d.byte_offset + static_cast<uint64_t>(row) * d.nb[1];
      Tensor view;
      XPCOM_TRY(View(device, states.Get(), one, view));
      XPCOM_TRY(fn(view.Get(), static_cast<size_t>(one.ByteSize())));
    }
  }
  return xpcom::Result::Ok;
}

xpcom::Result BuildRecurrentLayers(IComputeGraph* graph,
                                   INpuDevice* device,
                                   const RecurrentModel& model,
                                   const SequenceStates& states,
                                   ITensor* runs,
                                   uint32_t n_tokens,
                                   Tensor& hidden) {
  const Builder build(graph, device, model, runs, n_tokens);
  if (!build.CanRun()) return xpcom::Result::ErrNotImplemented;
  Tensor first_value;
  if (model.embd_norm) XPCOM_TRY(build.LayerNorm(hidden, model.embd_norm, model.embd_norm_bias, hidden));
  for (size_t l = 0; l < model.layers.size(); ++l) {
    XPCOM_TRY(model.kind == Recurrence::Rwkv7
                  ? build.RwkvLayer(model.layers[l], states.Get(l), first_value, hidden)
                  : build.MambaLayer(model.layers[l], states.Get(l), hidden));
  }
  return xpcom::Result::Ok;
}

}  // namespace litenpu::llm
