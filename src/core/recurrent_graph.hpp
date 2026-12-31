#pragma once

#include <algorithm>
#include <cstring>

#include "core/recurrent_kernels.hpp"
#include "litenpu.hpp"

namespace litenpu::core {

// The methods of IRecurrentGraphExt, for both backends. Graph has CreateNodeTensor and RecordOp.

inline xpcom::Result ReadStateParams(const SequenceStateParams* params, SequenceStateParams& out, TensorDesc& states,
                                     TensorDesc& runs) {
  XPCOM_ENSURE_ARG_POINTER(params);
  if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
  std::memcpy(&out, params, std::min<size_t>(params->struct_size, sizeof(out)));
  if (out.states == nullptr || out.runs == nullptr) return xpcom::Result::ErrInvalidArg;
  XPCOM_TRY(out.states->GetDesc(&states));
  return out.runs->GetDesc(&runs);
}

template <typename Graph>
xpcom::Result AddCausalConv(Graph& graph, ITensor* x, ITensor* kernel, const SequenceStateParams* state, ITensor** out) {
  for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(kernel), static_cast<const void*>(out)}) {
    XPCOM_ENSURE_ARG_POINTER(p);
  }
  SequenceStateParams s{};
  TensorDesc sd{}, rd{}, xd{}, kd{};
  XPCOM_TRY(ReadStateParams(state, s, sd, rd));
  XPCOM_TRY(x->GetDesc(&xd));
  XPCOM_TRY(kernel->GetDesc(&kd));
  if (!IsCausalConv(xd, kd, sd, rd)) return xpcom::Result::ErrInvalidArg;
  XPCOM_TRY(graph.CreateNodeTensor(TensorDesc::Make2D(DataType::F32, xd.ne[0], xd.ne[1]), out));
  graph.RecordOp(HTP_OP_CAUSAL_CONV, {x, kernel, s.runs}, {*out, s.states}, {});
  return xpcom::Result::Ok;
}

template <typename Graph>
xpcom::Result AddSelectiveScan(Graph& graph, ITensor* x, ITensor* step, ITensor* a, ITensor* b, ITensor* c,
                               const SequenceStateParams* state, ITensor** out) {
  XPCOM_ENSURE_ARG_POINTER(out);
  ITensor* inputs[] = {x, step, a, b, c};
  TensorDesc d[5];
  for (size_t i = 0; i < 5; ++i) {
    XPCOM_ENSURE_ARG_POINTER(inputs[i]);
    XPCOM_TRY(inputs[i]->GetDesc(&d[i]));
  }
  SequenceStateParams s{};
  TensorDesc sd{}, rd{};
  XPCOM_TRY(ReadStateParams(state, s, sd, rd));
  if (!IsSelectiveScan(d[0], d[1], d[2], d[3], d[4], sd, rd)) return xpcom::Result::ErrInvalidArg;
  XPCOM_TRY(graph.CreateNodeTensor(TensorDesc::Make2D(DataType::F32, d[0].ne[0], d[0].ne[1]), out));
  graph.RecordOp(HTP_OP_SELECTIVE_SCAN, {x, step, a, b, c, s.runs}, {*out, s.states}, {});
  return xpcom::Result::Ok;
}

template <typename Graph>
xpcom::Result AddRwkv7Scan(Graph& graph, ITensor* r, ITensor* w, ITensor* k, ITensor* v, ITensor* a, ITensor* b,
                           const SequenceStateParams* state, ITensor** out) {
  XPCOM_ENSURE_ARG_POINTER(out);
  ITensor* inputs[] = {r, w, k, v, a, b};
  TensorDesc d[6];
  for (size_t i = 0; i < 6; ++i) {
    XPCOM_ENSURE_ARG_POINTER(inputs[i]);
    XPCOM_TRY(inputs[i]->GetDesc(&d[i]));
  }
  SequenceStateParams s{};
  TensorDesc sd{}, rd{};
  XPCOM_TRY(ReadStateParams(state, s, sd, rd));
  const uint64_t size = d[0].ne[0], n_heads = d[0].ne[1], n_tokens = d[0].ne[2];
  if (!IsRwkv7Scan(d[0], d[1], d[2], d[3], sd, rd) || !IsShape(d[4], DataType::F32, size, n_heads, n_tokens) ||
      !IsShape(d[5], DataType::F32, size, n_heads, n_tokens)) {
    return xpcom::Result::ErrInvalidArg;
  }
  // An operation has at most six inputs.
  xpcom::ComPtr<ITensor> ab;
  XPCOM_TRY(graph.CreateNodeTensor(TensorDesc::Make3D(DataType::F32, 2u * size, n_heads, n_tokens), ab.Put()));
  XPCOM_TRY(graph.CreateNodeTensor(TensorDesc::Make3D(DataType::F32, size, n_heads, n_tokens), out));
  graph.RecordOp(HTP_OP_JOIN_ROWS, {a, b}, {ab.Get()}, {});
  graph.RecordOp(HTP_OP_RWKV7_SCAN, {r, w, k, v, ab.Get(), s.runs}, {*out, s.states}, {});
  return xpcom::Result::Ok;
}

template <typename Graph>
xpcom::Result AddSumRows(Graph& graph, ITensor* x, ITensor** out) {
  XPCOM_ENSURE_ARG_POINTER(x);
  XPCOM_ENSURE_ARG_POINTER(out);
  TensorDesc xd{};
  XPCOM_TRY(x->GetDesc(&xd));
  if (xd.dtype != DataType::F32) return xpcom::Result::ErrInvalidArg;
  XPCOM_TRY(graph.CreateNodeTensor(TensorDesc::Make(DataType::F32, xd.rank, 1u, xd.ne[1], xd.ne[2], xd.ne[3]), out));
  graph.RecordOp(HTP_OP_SUM_ROWS, {x}, {*out}, {});
  return xpcom::Result::Ok;
}

}  // namespace litenpu::core
