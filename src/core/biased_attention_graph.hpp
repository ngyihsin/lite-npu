#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/cpu_kernels.hpp"
#include "core/recurrent_kernels.hpp"
#include "litenpu.hpp"

namespace litenpu::core {

// True if attention can read rows of row_dim values of this type.
inline bool IsCacheType(DataType type, uint64_t row_dim) noexcept {
  return type != DataType::I32 && DataTypeBlockBytes(type) != 0u && row_dim != 0u &&
         row_dim % DataTypeBlockSize(type) == 0u;
}

// The method of IBiasedAttentionExt, for both backends. Graph has CreateNodeTensor and RecordOp.
template <typename Graph>
xpcom::Result AddFlashAttentionAlibi(Graph& graph, ITensor* q, ITensor* k_cache, ITensor* v_cache, ITensor* runs,
                                     ITensor* rows, ITensor* positions, const AlibiParams* params, ITensor** out) {
  XPCOM_ENSURE_ARG_POINTER(params);
  XPCOM_ENSURE_ARG_POINTER(out);
  ITensor* inputs[] = {q, k_cache, v_cache, runs, rows, positions};
  TensorDesc d[6];
  for (size_t i = 0; i < 6; ++i) {
    XPCOM_ENSURE_ARG_POINTER(inputs[i]);
    XPCOM_TRY(inputs[i]->GetDesc(&d[i]));
  }
  if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
  AlibiParams p{};
  std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
  const TensorDesc &qd = d[0], &kd = d[1], &vd = d[2];
  const uint64_t n_tokens = qd.ne[2], n_rows = kd.ne[2];
  if (n_tokens == 0u || !(p.max_bias >= 0.0f) || std::isinf(p.max_bias) || !std::isfinite(p.scale) || p.scale < 0.0f ||
      !IsShape(qd, DataType::F32, qd.ne[0], qd.ne[1], n_tokens) || kd.ne[0] != qd.ne[0] || kd.ne[1] == 0u ||
      qd.ne[1] == 0u || qd.ne[1] % kd.ne[1] != 0u || !IsCacheType(kd.dtype, kd.ne[0]) || !IsCacheType(vd.dtype, vd.ne[0]) ||
      vd.ne[1] != kd.ne[1] || vd.ne[2] != n_rows || kd.ne[3] != 1u || vd.ne[3] != 1u ||
      !IsShape(d[3], DataType::I32, 2u, d[3].ne[1]) || !IsShape(d[4], DataType::I32, 4u, n_tokens) ||
      !IsShape(d[5], DataType::I32, n_rows, 1u)) {
    return xpcom::Result::ErrInvalidArg;
  }
  XPCOM_TRY(graph.CreateNodeTensor(TensorDesc::Make3D(DataType::F32, vd.ne[0], qd.ne[1], n_tokens), out));
  graph.RecordOp(HTP_OP_FLASH_ATTN_ALIBI, {q, k_cache, v_cache, runs, rows, positions}, {*out},
                 {PackFloatParam(p.scale), PackFloatParam(p.max_bias)});
  return xpcom::Result::Ok;
}

}  // namespace litenpu::core
