#include "core/cpu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "core/quant.hpp"

namespace litenpu::core {

int32_t PackFloatParam(float v) noexcept {
  int32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

float UnpackFloatParam(int32_t bits) noexcept {
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

namespace {

inline size_t ElementCount(const KernelTensorView& t) noexcept {
  return static_cast<size_t>(t.ne[0]) * static_cast<size_t>(t.ne[1]) *
         static_cast<size_t>(t.ne[2]) * static_cast<size_t>(t.ne[3]);
}

inline const uint8_t* BytePtr(const KernelTensorView& t) noexcept {
  return static_cast<const uint8_t*>(t.data);
}

inline uint8_t* MutBytePtr(const KernelTensorView& t) noexcept {
  return static_cast<uint8_t*>(t.data);
}

inline float ReadElemF32(const KernelTensorView& t,
                         uint32_t i0,
                         uint32_t i1,
                         uint32_t i2,
                         uint32_t i3) noexcept {
  const uint8_t* p = BytePtr(t) + static_cast<size_t>(i3) * t.nb[3] +
                     static_cast<size_t>(i2) * t.nb[2] +
                     static_cast<size_t>(i1) * t.nb[1];
  if (t.dtype == DataType::F32) {
    return reinterpret_cast<const float*>(p)[i0];
  }
  if (t.dtype == DataType::F16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t*>(p)[i0]);
  }
  if (t.dtype == DataType::BF16) {
    return Bf16ToFp32(reinterpret_cast<const uint16_t*>(p)[i0]);
  }
  return 0.0f;
}

inline void WriteElemF32(const KernelTensorView& t,
                         uint32_t i0,
                         uint32_t i1,
                         uint32_t i2,
                         uint32_t i3,
                         float val) noexcept {
  uint8_t* p = MutBytePtr(t) + static_cast<size_t>(i3) * t.nb[3] +
               static_cast<size_t>(i2) * t.nb[2] +
               static_cast<size_t>(i1) * t.nb[1];
  if (t.dtype == DataType::F32) {
    reinterpret_cast<float*>(p)[i0] = val;
  } else if (t.dtype == DataType::F16) {
    reinterpret_cast<uint16_t*>(p)[i0] = Fp32ToFp16(val);
  } else if (t.dtype == DataType::BF16) {
    reinterpret_cast<uint16_t*>(p)[i0] = Fp32ToBf16(val);
  }
}

HtpStatus ExecBinary(const KernelTensorView& a,
                     const KernelTensorView& b,
                     const KernelTensorView& out,
                     bool is_mul) noexcept {
  if (a.data == nullptr || b.data == nullptr || out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  if (out.dtype != DataType::F32) {
    return HTP_STATUS_NO_SUPPORT;
  }
  for (uint32_t i3 = 0; i3 < out.ne[3]; ++i3) {
    const uint32_t a3 = i3 % a.ne[3];
    const uint32_t b3 = i3 % b.ne[3];
    for (uint32_t i2 = 0; i2 < out.ne[2]; ++i2) {
      const uint32_t a2 = i2 % a.ne[2];
      const uint32_t b2 = i2 % b.ne[2];
      for (uint32_t i1 = 0; i1 < out.ne[1]; ++i1) {
        const uint32_t a1 = i1 % a.ne[1];
        const uint32_t b1 = i1 % b.ne[1];
        for (uint32_t i0 = 0; i0 < out.ne[0]; ++i0) {
          const float va = ReadElemF32(a, i0 % a.ne[0], a1, a2, a3);
          const float vb = ReadElemF32(b, i0 % b.ne[0], b1, b2, b3);
          WriteElemF32(out, i0, i1, i2, i3, is_mul ? (va * vb) : (va + vb));
        }
      }
    }
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecScale(const KernelTensorView& a,
                    float factor,
                    const KernelTensorView& out) noexcept {
  if (a.data == nullptr || out.data == nullptr || a.dtype != DataType::F32 ||
      out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = ElementCount(out);
  const auto* pa = static_cast<const float*>(a.data);
  auto* po = static_cast<float*>(out.data);
  for (size_t i = 0; i < n; ++i) {
    po[i] = pa[i] * factor;
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecCopy(const KernelTensorView& src, const KernelTensorView& dst) noexcept {
  if (src.data == nullptr || dst.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = ElementCount(dst);
  if (src.dtype == dst.dtype) {
    const uint64_t ne[4] = {dst.ne[0], dst.ne[1], dst.ne[2], dst.ne[3]};
    std::memcpy(dst.data, src.data, static_cast<size_t>(ComputeTensorBytes(dst.dtype, ne)));
    return HTP_STATUS_OK;
  }
  if (dst.dtype == DataType::F32) {
    DequantizeRowToF32(src.dtype, src.data, static_cast<float*>(dst.data), n);
    return HTP_STATUS_OK;
  }
  if (src.dtype == DataType::F32) {
    return QuantizeRowFromF32(dst.dtype, static_cast<const float*>(src.data), dst.data, n)
               ? HTP_STATUS_OK
               : HTP_STATUS_NO_SUPPORT;
  }
  return HTP_STATUS_NO_SUPPORT;
}

HtpStatus ExecGetRows(const KernelTensorView& w,
                      const KernelTensorView& indices,
                      const KernelTensorView& out) noexcept {
  if (w.data == nullptr || indices.data == nullptr || out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  if (indices.dtype != DataType::I32 || out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t k = w.ne[0];
  const uint32_t n_vocab = w.ne[1];
  const uint32_t n_tok = indices.ne[0];
  if (out.ne[0] != k || out.ne[1] != n_tok) {
    return HTP_STATUS_INVAL_PARAMS;
  }

  const auto* idx_ptr = static_cast<const int32_t*>(indices.data);
  for (uint32_t t = 0; t < n_tok; ++t) {
    const int32_t row = idx_ptr[t];
    if (row < 0 || static_cast<uint32_t>(row) >= n_vocab) {
      return HTP_STATUS_INVAL_PARAMS;
    }
    const uint8_t* src_row = BytePtr(w) + static_cast<size_t>(row) * w.nb[1];
    auto* dst_row = reinterpret_cast<float*>(MutBytePtr(out) + static_cast<size_t>(t) * out.nb[1]);
    DequantizeRowToF32(w.dtype, src_row, dst_row, k);
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecSetRows(const KernelTensorView& dst_cache,
                      const KernelTensorView& src_rows,
                      int32_t start_row) noexcept {
  if (dst_cache.data == nullptr || src_rows.data == nullptr || start_row < 0) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t k = src_rows.ne[0];
  if (dst_cache.ne[0] != k) {
    return HTP_STATUS_INVAL_PARAMS;
  }

  // Decide whether start_row indexes axis 2 (KV cache [head_dim, n_kv_heads, max_seq_len, 1])
  // or axis 1 (2D table [K, max_rows, 1, 1]).
  const bool index_axis2 =
      (dst_cache.ne[2] > 1) && (dst_cache.ne[1] == src_rows.ne[1]);

  if (index_axis2) {
    const uint32_t n_heads = src_rows.ne[1];
    const uint32_t n_tok = src_rows.ne[2];
    if (static_cast<uint32_t>(start_row) + n_tok > dst_cache.ne[2]) {
      return HTP_STATUS_INVAL_PARAMS;
    }
    for (uint32_t t = 0; t < n_tok; ++t) {
      for (uint32_t h = 0; h < n_heads; ++h) {
        const uint8_t* s = BytePtr(src_rows) + static_cast<size_t>(t) * src_rows.nb[2] +
                           static_cast<size_t>(h) * src_rows.nb[1];
        uint8_t* d = MutBytePtr(dst_cache) +
                     static_cast<size_t>(static_cast<uint32_t>(start_row) + t) * dst_cache.nb[2] +
                     static_cast<size_t>(h) * dst_cache.nb[1];
        if (dst_cache.dtype == src_rows.dtype) {
          std::memcpy(d, s, dst_cache.nb[1]);
        } else if (src_rows.dtype == DataType::F32 && dst_cache.dtype == DataType::F16) {
          QuantizeF32ToF16(reinterpret_cast<const float*>(s), reinterpret_cast<uint16_t*>(d), k);
        } else if (src_rows.dtype == DataType::F16 && dst_cache.dtype == DataType::F32) {
          DequantizeRowToF32(DataType::F16, s, reinterpret_cast<float*>(d), k);
        } else {
          return HTP_STATUS_NO_SUPPORT;
        }
      }
    }
    return HTP_STATUS_OK;
  }

  const uint32_t n_rows = src_rows.ne[1];
  if (static_cast<uint32_t>(start_row) + n_rows > dst_cache.ne[1]) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  for (uint32_t r = 0; r < n_rows; ++r) {
    const uint8_t* s = BytePtr(src_rows) + static_cast<size_t>(r) * src_rows.nb[1];
    uint8_t* d = MutBytePtr(dst_cache) +
                 static_cast<size_t>(static_cast<uint32_t>(start_row) + r) * dst_cache.nb[1];
    if (dst_cache.dtype == src_rows.dtype) {
      std::memcpy(d, s, dst_cache.nb[1]);
    } else if (src_rows.dtype == DataType::F32 && dst_cache.dtype == DataType::F16) {
      QuantizeF32ToF16(reinterpret_cast<const float*>(s), reinterpret_cast<uint16_t*>(d), k);
    } else if (src_rows.dtype == DataType::F16 && dst_cache.dtype == DataType::F32) {
      DequantizeRowToF32(DataType::F16, s, reinterpret_cast<float*>(d), k);
    } else {
      return HTP_STATUS_NO_SUPPORT;
    }
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecRmsNorm(const KernelTensorView& x,
                      const KernelTensorView* gamma,
                      float eps,
                      const KernelTensorView& out) noexcept {
  if (x.data == nullptr || out.data == nullptr || x.dtype != DataType::F32 ||
      out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t cols = x.ne[0];
  const uint32_t rows = x.ne[1] * x.ne[2] * x.ne[3];
  if (cols == 0) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);

  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = px + static_cast<size_t>(r) * cols;
    float* yr = po + static_cast<size_t>(r) * cols;
    double ss = 0.0;
    for (uint32_t c = 0; c < cols; ++c) {
      const double v = static_cast<double>(xr[c]);
      ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(cols)) + eps);
    if (gamma != nullptr) {
      for (uint32_t c = 0; c < cols; ++c) {
        const float g = ReadElemF32(*gamma, c % gamma->ne[0], 0, 0, 0);
        yr[c] = xr[c] * inv_rms * g;
      }
    } else {
      for (uint32_t c = 0; c < cols; ++c) {
        yr[c] = xr[c] * inv_rms;
      }
    }
  }
  return HTP_STATUS_OK;
}

inline float SiLUFunc(float v) noexcept {
  return v / (1.0f + std::exp(-v));
}

HtpStatus ExecSiLU(const KernelTensorView& x, const KernelTensorView& out) noexcept {
  if (x.data == nullptr || out.data == nullptr || x.dtype != DataType::F32 ||
      out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = ElementCount(out);
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);
  for (size_t i = 0; i < n; ++i) {
    po[i] = SiLUFunc(px[i]);
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecSwiGlu(const KernelTensorView& gate,
                     const KernelTensorView& up,
                     const KernelTensorView& out) noexcept {
  if (gate.data == nullptr || up.data == nullptr || out.data == nullptr ||
      gate.dtype != DataType::F32 || up.dtype != DataType::F32 ||
      out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = ElementCount(out);
  const auto* pg = static_cast<const float*>(gate.data);
  const auto* pu = static_cast<const float*>(up.data);
  auto* po = static_cast<float*>(out.data);
  for (size_t i = 0; i < n; ++i) {
    po[i] = SiLUFunc(pg[i]) * pu[i];
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecMulMat(const KernelTensorView& w,
                     const KernelTensorView& x,
                     const KernelTensorView& out) noexcept {
  if (w.data == nullptr || x.data == nullptr || out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  if (x.dtype != DataType::F32 || out.dtype != DataType::F32) {
    return HTP_STATUS_NO_SUPPORT;
  }
  const uint32_t k = w.ne[0];
  const uint32_t n = w.ne[1];
  const uint32_t m = x.ne[1] * x.ne[2] * x.ne[3];
  if (x.ne[0] != k || out.ne[0] != n || out.ne[1] * out.ne[2] * out.ne[3] != m) {
    return HTP_STATUS_INVAL_PARAMS;
  }

  for (uint32_t row_m = 0; row_m < m; ++row_m) {
    const auto* x_row = reinterpret_cast<const float*>(BytePtr(x)) +
                        static_cast<size_t>(row_m) * k;
    auto* y_row = reinterpret_cast<float*>(MutBytePtr(out)) +
                  static_cast<size_t>(row_m) * n;
    for (uint32_t row_n = 0; row_n < n; ++row_n) {
      const uint8_t* w_row = BytePtr(w) + static_cast<size_t>(row_n) * w.nb[1];
      y_row[row_n] = VecDotToF32(w.dtype, w_row, x_row, k);
    }
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecRoPE(const KernelTensorView& x,
                   const KernelTensorView* freq_factors,
                   int32_t start_pos,
                   float freq_base,
                   float freq_scale,
                   uint32_t n_dims_raw,
                   uint32_t mode,
                   const KernelTensorView& out) noexcept {
  if (x.data == nullptr || out.data == nullptr || x.dtype != DataType::F32 ||
      out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t head_dim = x.ne[0];
  const uint32_t n_heads = x.ne[1];
  const uint32_t n_tok = x.ne[2];
  const bool is_neox = (mode != 0u) || ((n_dims_raw & kRopeFlagNeox) != 0u);
  uint32_t n_dims = n_dims_raw & ~kRopeFlagNeox;
  if (n_dims == 0 || n_dims > head_dim) {
    n_dims = head_dim;
  }
  if (freq_factors != nullptr) {
    if (freq_factors->data == nullptr || freq_factors->ne[0] < (n_dims / 2u)) {
      return HTP_STATUS_INVAL_PARAMS;
    }
    if (freq_factors->dtype != DataType::F32 && freq_factors->dtype != DataType::F16 &&
        freq_factors->dtype != DataType::BF16) {
      return HTP_STATUS_NO_SUPPORT;
    }
  }
  if (freq_base <= 0.0f) {
    freq_base = 10000.0f;
  }
  if (freq_scale == 0.0f) {
    freq_scale = 1.0f;
  }

  for (uint32_t t = 0; t < n_tok; ++t) {
    const float pos = static_cast<float>(start_pos + static_cast<int32_t>(t)) * freq_scale;
    for (uint32_t h = 0; h < n_heads; ++h) {
      const auto* src = reinterpret_cast<const float*>(
          BytePtr(x) + static_cast<size_t>(t) * x.nb[2] + static_cast<size_t>(h) * x.nb[1]);
      auto* dst = reinterpret_cast<float*>(
          MutBytePtr(out) + static_cast<size_t>(t) * out.nb[2] +
          static_cast<size_t>(h) * out.nb[1]);
      if (is_neox) {
        const uint32_t half = n_dims / 2u;
        for (uint32_t i = 0; i < half; ++i) {
          float freq =
              std::pow(freq_base, -static_cast<float>(2u * i) / static_cast<float>(n_dims));
          if (freq_factors != nullptr) {
            const float f = ReadElemF32(*freq_factors, i, 0, 0, 0);
            if (f != 0.0f) {
              freq /= f;
            }
          }
          const float theta = pos * freq;
          const float c = std::cos(theta);
          const float s = std::sin(theta);
          const float x0 = src[i];
          const float x1 = src[i + half];
          dst[i] = x0 * c - x1 * s;
          dst[i + half] = x0 * s + x1 * c;
        }
        if ((n_dims & 1u) != 0u) {
          dst[n_dims - 1u] = src[n_dims - 1u];
        }
      } else {
        for (uint32_t i = 0; i + 1 < n_dims; i += 2) {
          float freq =
              std::pow(freq_base, -static_cast<float>(i) / static_cast<float>(n_dims));
          if (freq_factors != nullptr) {
            const float f = ReadElemF32(*freq_factors, i / 2u, 0, 0, 0);
            if (f != 0.0f) {
              freq /= f;
            }
          }
          const float theta = pos * freq;
          const float c = std::cos(theta);
          const float s = std::sin(theta);
          const float x0 = src[i];
          const float x1 = src[i + 1];
          dst[i] = x0 * c - x1 * s;
          dst[i + 1] = x0 * s + x1 * c;
        }
      }
      for (uint32_t i = n_dims; i < head_dim; ++i) {
        dst[i] = src[i];
      }
    }
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecSoftmax(const KernelTensorView& x, const KernelTensorView& out) noexcept {
  if (x.data == nullptr || out.data == nullptr || x.dtype != DataType::F32 ||
      out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t cols = x.ne[0];
  const uint32_t rows = x.ne[1] * x.ne[2] * x.ne[3];
  if (cols == 0) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);

  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = px + static_cast<size_t>(r) * cols;
    float* yr = po + static_cast<size_t>(r) * cols;
    float max_v = xr[0];
    for (uint32_t c = 1; c < cols; ++c) {
      max_v = std::max(max_v, xr[c]);
    }
    double sum = 0.0;
    for (uint32_t c = 0; c < cols; ++c) {
      const float e = std::exp(xr[c] - max_v);
      yr[c] = e;
      sum += static_cast<double>(e);
    }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      yr[c] *= inv;
    }
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecFlashAttention(const KernelTensorView& q,
                             const KernelTensorView& k_cache,
                             const KernelTensorView& v_cache,
                             int32_t start_pos,
                             int32_t kv_len,
                             float scale,
                             uint32_t causal,
                             const KernelTensorView& out) noexcept {
  if (q.data == nullptr || k_cache.data == nullptr || v_cache.data == nullptr ||
      out.data == nullptr || q.dtype != DataType::F32 || out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t head_dim = q.ne[0];
  const uint32_t n_heads = q.ne[1];
  const uint32_t n_tok = q.ne[2];
  const uint32_t n_kv_heads = k_cache.ne[1];
  if (head_dim == 0 || n_heads == 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0 ||
      k_cache.ne[0] != head_dim || v_cache.ne[0] != head_dim ||
      v_cache.ne[1] != n_kv_heads) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  if (kv_len <= 0) {
    kv_len = static_cast<int32_t>(k_cache.ne[2]);
  }
  if (static_cast<uint32_t>(kv_len) > k_cache.ne[2] ||
      static_cast<uint32_t>(kv_len) > v_cache.ne[2]) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  if (scale <= 0.0f) {
    scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  }

  const uint32_t gqa_group = n_heads / n_kv_heads;
  std::vector<float> acc(head_dim);

  for (uint32_t m = 0; m < n_tok; ++m) {
    const int32_t q_pos = start_pos + static_cast<int32_t>(m);
    const int32_t max_t =
        (causal != 0) ? std::min(kv_len, q_pos + 1) : kv_len;

    for (uint32_t h = 0; h < n_heads; ++h) {
      const uint32_t kv_h = h / gqa_group;
      const auto* q_vec = reinterpret_cast<const float*>(
          BytePtr(q) + static_cast<size_t>(m) * q.nb[2] + static_cast<size_t>(h) * q.nb[1]);
      auto* out_vec = reinterpret_cast<float*>(
          MutBytePtr(out) + static_cast<size_t>(m) * out.nb[2] +
          static_cast<size_t>(h) * out.nb[1]);

      if (max_t <= 0) {
        std::memset(out_vec, 0, head_dim * sizeof(float));
        continue;
      }

      // Online softmax accumulation (FlashAttention-style single pass).
      float row_max = -std::numeric_limits<float>::infinity();
      float row_sum = 0.0f;
      std::fill(acc.begin(), acc.end(), 0.0f);

      for (int32_t t = 0; t < max_t; ++t) {
        double dot = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(q_vec[d]) *
                 static_cast<double>(ReadElemF32(k_cache, d, kv_h, static_cast<uint32_t>(t), 0));
        }
        const float score = static_cast<float>(dot) * scale;
        const float new_max = std::max(row_max, score);
        const float alpha = (row_sum == 0.0f) ? 0.0f : std::exp(row_max - new_max);
        const float p = std::exp(score - new_max);
        row_sum = row_sum * alpha + p;
        row_max = new_max;
        for (uint32_t d = 0; d < head_dim; ++d) {
          const float v_val = ReadElemF32(v_cache, d, kv_h, static_cast<uint32_t>(t), 0);
          acc[d] = acc[d] * alpha + p * v_val;
        }
      }

      const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
      for (uint32_t d = 0; d < head_dim; ++d) {
        out_vec[d] = acc[d] * inv_sum;
      }
    }
  }
  return HTP_STATUS_OK;
}

}  // namespace

HtpStatus ExecuteHtpOp(const HtpOpDesc& op,
                       const KernelTensorView* srcs,
                       uint32_t n_srcs,
                       const KernelTensorView* dsts,
                       uint32_t n_dsts) noexcept {
  switch (static_cast<HtpOpCode>(op.opcode)) {
    case HTP_OP_NOP:
      return HTP_STATUS_OK;
    case HTP_OP_ADD:
      if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecBinary(srcs[0], srcs[1], dsts[0], false);
    case HTP_OP_MUL:
      if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecBinary(srcs[0], srcs[1], dsts[0], true);
    case HTP_OP_SCALE:
      if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecScale(srcs[0], UnpackFloatParam(op.params[0]), dsts[0]);
    case HTP_OP_CPY:
      if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecCopy(srcs[0], dsts[0]);
    case HTP_OP_GET_ROWS:
      if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecGetRows(srcs[0], srcs[1], dsts[0]);
    case HTP_OP_SET_ROWS:
      if (n_srcs < 2) return HTP_STATUS_INVAL_PARAMS;
      return ExecSetRows(srcs[0], srcs[1], op.params[0]);
    case HTP_OP_RMS_NORM:
      if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecRmsNorm(srcs[0], nullptr, UnpackFloatParam(op.params[0]), dsts[0]);
    case HTP_OP_RMS_NORM_MUL:
      if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecRmsNorm(srcs[0], &srcs[1], UnpackFloatParam(op.params[0]), dsts[0]);
    case HTP_OP_UNARY_SILU:
      if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecSiLU(srcs[0], dsts[0]);
    case HTP_OP_GLU_SWIGLU:
      if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecSwiGlu(srcs[0], srcs[1], dsts[0]);
    case HTP_OP_MUL_MAT:
      if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecMulMat(srcs[0], srcs[1], dsts[0]);
    case HTP_OP_ROPE:
      if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecRoPE(srcs[0],
                      (n_srcs >= 2) ? &srcs[1] : nullptr,
                      op.params[0],
                      UnpackFloatParam(op.params[1]),
                      UnpackFloatParam(op.params[2]),
                      static_cast<uint32_t>(op.params[3]),
                      static_cast<uint32_t>(op.params[4]),
                      dsts[0]);
    case HTP_OP_SOFTMAX:
      if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecSoftmax(srcs[0], dsts[0]);
    case HTP_OP_FLASH_ATTN:
      if (n_srcs < 3 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
      return ExecFlashAttention(srcs[0],
                                srcs[1],
                                srcs[2],
                                op.params[0],
                                op.params[1],
                                UnpackFloatParam(op.params[2]),
                                static_cast<uint32_t>(op.params[3]),
                                dsts[0]);
    default:
      return HTP_STATUS_NO_SUPPORT;
  }
}

}  // namespace litenpu::core
