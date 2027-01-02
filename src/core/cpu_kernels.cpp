#include "core/cpu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "core/quant.hpp"
#include "core/recurrent_kernels.hpp"
#include "core/thread_pool.hpp"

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

// Smallest piece of work worth handing to another thread. Waking a worker costs microseconds when it
// is still polling and tens of microseconds when it is asleep.
constexpr double kMinChunkNs = 5000.0;

// Rough single-thread cost of one multiply-add in VecDotToF32 or, about half that, VecDotInt8.
inline double DotNsPerElem(bool int8_act = false) noexcept {
  static const double kNs = (std::strcmp(ActiveSimdBackendName(), "Scalar") == 0) ? 1.0 : 0.1;
  return int8_act ? kNs * 0.5 : kNs;
}

// Items per chunk needed to reach kMinChunkNs when one item costs about ns_per_item.
inline size_t MinChunkItems(double ns_per_item) noexcept {
  return static_cast<size_t>(kMinChunkNs / std::max(ns_per_item, 1e-3)) + 1u;
}

inline bool IsContiguousF32(const KernelTensorView& t) noexcept {
  if (t.dtype != DataType::F32) return false;
  const uint64_t s1 = static_cast<uint64_t>(t.ne[0]) * sizeof(float);
  const uint64_t s2 = s1 * t.ne[1];
  const uint64_t s3 = s2 * t.ne[2];
  return (t.ne[1] <= 1 || t.nb[1] == s1) &&
         (t.ne[2] <= 1 || t.nb[2] == s2) &&
         (t.ne[3] <= 1 || t.nb[3] == s3);
}

inline bool SameShape(const KernelTensorView& a, const KernelTensorView& b) noexcept {
  return a.ne[0] == b.ne[0] && a.ne[1] == b.ne[1] && a.ne[2] == b.ne[2] && a.ne[3] == b.ne[3];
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

// Calls copy(row) for each row of a tensor with rows of n values.
template <typename Copy>
void ForEachRow(const KernelTensorView& t, ThreadPool* pool, Copy&& copy) {
  const size_t rows = ElementCount(t) / std::max(t.ne[0], 1u);
  ParallelFor(pool, rows, MinChunkItems(0.1 * t.ne[0]), [&](size_t begin, size_t end) {
    for (size_t r = begin; r < end; ++r) copy(r);
  });
}

HtpStatus ExecBinary(const KernelTensorView& a,
                     const KernelTensorView& b,
                     const KernelTensorView& out,
                     bool is_mul,
                     ThreadPool* pool) {
  if (a.data == nullptr || b.data == nullptr || out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  if (out.dtype != DataType::F32) {
    return HTP_STATUS_NO_SUPPORT;
  }
  if (IsContiguousF32(a) && IsContiguousF32(b) && IsContiguousF32(out) &&
      SameShape(a, out) && SameShape(b, out)) {
    const size_t n = ElementCount(out);
    const auto* pa = static_cast<const float*>(a.data);
    const auto* pb = static_cast<const float*>(b.data);
    auto* po = static_cast<float*>(out.data);
    ParallelFor(pool, n, MinChunkItems(0.2), [&](size_t begin, size_t end) {
      if (is_mul) {
        for (size_t i = begin; i < end; ++i) po[i] = pa[i] * pb[i];
      } else {
        for (size_t i = begin; i < end; ++i) po[i] = pa[i] + pb[i];
      }
    });
    return HTP_STATUS_OK;
  }
  // Fast broadcast path: whole rows of F32 values, such as biases and the weights of norms.
  // One factor for each row.
  if (is_mul && IsContiguousF32(a) && IsContiguousF32(out) && SameShape(a, out) && IsContiguousF32(b) && b.ne[0] == 1u &&
      b.ne[1] == out.ne[1] && b.ne[2] == out.ne[2] && b.ne[3] == out.ne[3]) {
    const size_t cols = out.ne[0];
    const auto* pa = static_cast<const float*>(a.data);
    const auto* factors = static_cast<const float*>(b.data);
    auto* po = static_cast<float*>(out.data);
    ForEachRow(out, pool, [&](size_t r) {
      for (size_t c = 0; c < cols; ++c) po[r * cols + c] = pa[r * cols + c] * factors[r];
    });
    return HTP_STATUS_OK;
  }
  if (IsContiguousF32(a) && IsContiguousF32(out) && SameShape(a, out) &&
      IsContiguousF32(b) && b.ne[0] == out.ne[0]) {
    const uint32_t cols = out.ne[0];
    const uint32_t rows = out.ne[1] * out.ne[2] * out.ne[3];
    const auto* pa = static_cast<const float*>(a.data);
    const auto* b_rows = static_cast<const float*>(b.data);
    auto* po = static_cast<float*>(out.data);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t b1 = r % out.ne[1] % b.ne[1];
      const uint32_t b2 = r / out.ne[1] % out.ne[2] % b.ne[2];
      const uint32_t b3 = r / out.ne[1] / out.ne[2] % b.ne[3];
      const float* pb = b_rows + ((size_t{b3} * b.ne[2] + b2) * b.ne[1] + b1) * cols;
      const float* ar = pa + static_cast<size_t>(r) * cols;
      float* orow = po + static_cast<size_t>(r) * cols;
      if (is_mul) {
        for (uint32_t c = 0; c < cols; ++c) orow[c] = ar[c] * pb[c];
      } else {
        for (uint32_t c = 0; c < cols; ++c) orow[c] = ar[c] + pb[c];
      }
    }
    return HTP_STATUS_OK;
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
                    const KernelTensorView& out) {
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

HtpStatus ExecCopy(const KernelTensorView& src, const KernelTensorView& dst) {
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
                      const KernelTensorView& out) {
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
                      int32_t start_row) {
  if (dst_cache.data == nullptr || src_rows.data == nullptr || start_row < 0) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t k = src_rows.ne[0];
  if (dst_cache.ne[0] != k) {
    return HTP_STATUS_INVAL_PARAMS;
  }

  const DataType from = src_rows.dtype;
  const DataType to = dst_cache.dtype;
  if (DataTypeBlockBytes(from) == 0u || DataTypeBlockBytes(to) == 0u) {  // not a DataType value
    return HTP_STATUS_NO_SUPPORT;
  }
  if (from != to && ((from != DataType::F32 && to != DataType::F32) || from == DataType::I32 || to == DataType::I32)) {
    return HTP_STATUS_NO_SUPPORT;
  }
  if (k % DataTypeBlockSize(to) != 0u || k % DataTypeBlockSize(from) != 0u) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  // False for types that can be read but not written, such as Q2_K.
  const auto store_row = [&](const uint8_t* s, uint8_t* d) {
    if (from == to) {
      std::memcpy(d, s, ComputeRowBytes(to, k));
    } else if (from == DataType::F32) {
      return QuantizeRowFromF32(to, reinterpret_cast<const float*>(s), d, k);
    } else {
      DequantizeRowToF32(from, s, reinterpret_cast<float*>(d), k);
    }
    return true;
  };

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
        if (!store_row(s, d)) return HTP_STATUS_NO_SUPPORT;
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
    if (!store_row(s, d)) return HTP_STATUS_NO_SUPPORT;
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecRmsNorm(const KernelTensorView& x,
                      const KernelTensorView* gamma,
                      float eps,
                      const KernelTensorView& out,
                      ThreadPool* pool) {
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
  const bool fast_gamma_f32 =
      (gamma != nullptr && gamma->dtype == DataType::F32 && gamma->ne[0] == cols);
  const float* gamma_f32 = fast_gamma_f32 ? static_cast<const float*>(gamma->data) : nullptr;

  const size_t min_rows = MinChunkItems(static_cast<double>(cols));
  ParallelFor(pool, rows, min_rows, [&](size_t r_begin, size_t r_end) {
    for (size_t r = r_begin; r < r_end; ++r) {
      const float* xr = px + r * cols;
      float* yr = po + r * cols;
      double ss = 0.0;
      for (uint32_t c = 0; c < cols; ++c) {
        const double v = static_cast<double>(xr[c]);
        ss += v * v;
      }
      const float inv_rms =
          1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(cols)) + eps);
      if (fast_gamma_f32) {
        for (uint32_t c = 0; c < cols; ++c) {
          yr[c] = xr[c] * inv_rms * gamma_f32[c];
        }
      } else if (gamma != nullptr) {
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
  });
  return HTP_STATUS_OK;
}

inline float SiLUFunc(float v) noexcept {
  return v / (1.0f + std::exp(-v));
}

HtpStatus ExecSiLU(const KernelTensorView& x, const KernelTensorView& out) {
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

// (x - mean) / sqrt(variance + eps) for each row.
HtpStatus ExecLayerNorm(const KernelTensorView& x, float eps, const KernelTensorView& out, ThreadPool* pool) {
  if (!IsContiguousF32(x) || !IsContiguousF32(out) || !SameShape(x, out) || x.data == nullptr ||
      out.data == nullptr || x.ne[0] == 0u || !(eps >= 0.0f)) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t cols = x.ne[0];
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, ElementCount(x) / cols, MinChunkItems(static_cast<double>(cols)), [&](size_t begin, size_t end) {
    for (size_t r = begin; r < end; ++r) {
      const float* xr = px + r * cols;
      float* yr = po + r * cols;
      double sum = 0.0;
      for (uint32_t c = 0; c < cols; ++c) sum += double{xr[c]};
      const double mean = sum / cols;
      double squares = 0.0;
      for (uint32_t c = 0; c < cols; ++c) squares += (xr[c] - mean) * (xr[c] - mean);
      const double root = std::sqrt(squares / cols + double{eps});
      const double scale = root > 0.0 ? 1.0 / root : 0.0;
      for (uint32_t c = 0; c < cols; ++c) yr[c] = static_cast<float>((xr[c] - mean) * scale);
    }
  });
  return HTP_STATUS_OK;
}

HtpStatus ExecTanh(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool) {
  if (!IsContiguousF32(x) || !IsContiguousF32(out) || !SameShape(x, out) || x.data == nullptr ||
      out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, ElementCount(out), MinChunkItems(5.0), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) po[i] = std::tanh(px[i]);
  });
  return HTP_STATUS_OK;
}

// The approximation with tanh, which is what llama.cpp uses for BERT.
HtpStatus ExecGelu(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool) {
  if (!IsContiguousF32(x) || !IsContiguousF32(out) || !SameShape(x, out) || x.data == nullptr ||
      out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, ElementCount(out), MinChunkItems(5.0), [&](size_t begin, size_t end) {
    constexpr float kRootOf2OverPi = 0.79788456f;
    for (size_t i = begin; i < end; ++i) {
      const float v = px[i];
      po[i] = 0.5f * v * (1.0f + std::tanh(kRootOf2OverPi * v * (1.0f + 0.044715f * v * v)));
    }
  });
  return HTP_STATUS_OK;
}

HtpStatus ExecGeluErf(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool) {
  if (!IsContiguousF32(x) || !IsContiguousF32(out) || !SameShape(x, out) || x.data == nullptr ||
      out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, ElementCount(out), MinChunkItems(5.0), [&](size_t begin, size_t end) {
    constexpr float kRootOfHalf = 0.70710678f;
    for (size_t i = begin; i < end; ++i) po[i] = 0.5f * px[i] * (1.0f + std::erf(kRootOfHalf * px[i]));
  });
  return HTP_STATUS_OK;
}

template <typename Function>
HtpStatus ExecElementwise(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool, Function function) {
  if (!IsContiguousF32(x) || !IsContiguousF32(out) || !SameShape(x, out) || x.data == nullptr ||
      out.data == nullptr) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* px = static_cast<const float*>(x.data);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, ElementCount(out), MinChunkItems(5.0), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) po[i] = function(px[i]);
  });
  return HTP_STATUS_OK;
}

HtpStatus ExecSigmoid(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool) {
  return ExecElementwise(x, out, pool, [](float v) { return 1.0f / (1.0f + std::exp(-v)); });
}

HtpStatus ExecQuickGelu(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool) {
  return ExecElementwise(x, out, pool, [](float v) { return v / (1.0f + std::exp(-1.702f * v)); });
}

HtpStatus ExecClamp(
    const KernelTensorView& x, float lowest, float highest, const KernelTensorView& out, ThreadPool* pool) {
  if (!(lowest <= highest)) return HTP_STATUS_INVAL_PARAMS;
  return ExecElementwise(x, out, pool, [=](float v) { return std::min(std::max(v, lowest), highest); });
}

HtpStatus ExecSwiGlu(const KernelTensorView& gate,
                     const KernelTensorView& up,
                     const KernelTensorView& out,
                     ThreadPool* pool) {
  if (gate.data == nullptr || up.data == nullptr || out.data == nullptr ||
      gate.dtype != DataType::F32 || up.dtype != DataType::F32 ||
      out.dtype != DataType::F32) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = ElementCount(out);
  if (ElementCount(gate) < n || ElementCount(up) < n) return HTP_STATUS_INVAL_PARAMS;
  const auto* pg = static_cast<const float*>(gate.data);
  const auto* pu = static_cast<const float*>(up.data);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, n, MinChunkItems(4.0), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      po[i] = SiLUFunc(pg[i]) * pu[i];
    }
  });
  return HTP_STATUS_OK;
}

// MulMat handles prompt tokens in tiles of this many.
constexpr size_t kTile = kInt8PanelRows;
// With fewer tokens than this in a tile, one at a time is faster than a panel. Measured with AVX2, where 3 tokens gain
// little for some formats; not measured on ARM64.
constexpr size_t kMinPanelTokens = 3;
// A panel for 4 tokens takes about 0.7 times as long as one for 8.
constexpr size_t PanelRows(size_t tokens) noexcept {
  return tokens <= kInt8HalfPanelRows ? kInt8HalfPanelRows : kInt8PanelRows;
}

HtpStatus ExecMulMat(const KernelTensorView& w,
                     const KernelTensorView& x,
                     const KernelTensorView& out,
                     ThreadPool* pool) {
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
  if (n == 0 || m == 0) {
    return HTP_STATUS_OK;
  }

  const uint8_t* w_base = BytePtr(w);
  const size_t w_stride = w.nb[1];
  const auto* x_base = reinterpret_cast<const float*>(BytePtr(x));
  auto* y_base = reinterpret_cast<float*>(MutBytePtr(out));

  // Tokens are handled in tiles of up to 8, so that a weight row is only read, and in int8 panels only unpacked, once
  // for all of them.
  const size_t tiles = (m + kTile - 1u) / kTile;
  const auto tile_tokens = [&](size_t t) noexcept { return std::min<size_t>(m - t * kTile, kTile); };

  // Round each activation row to int8 once, then use integer dot products for every weight row.
  const bool int8_act = UseInt8Activations(w.dtype, k);
  const size_t x_blocks = k / kQuantBlockSize;
  const size_t tile_scales = x_blocks * kTile;
  // Generating needs one row at a time, so keep usual row sizes on the stack instead of allocating.
  constexpr size_t kStackElems = 8192;
  int8_t stack_qs[kStackElems];
  float stack_scales[kStackElems / kQuantBlockSize];
  float stack_sums[kStackElems / kQuantBlockSize];
  std::vector<int8_t> heap_qs;
  std::vector<float> heap_scales;
  std::vector<float> heap_sums;
  int8_t* act_qs = stack_qs;
  float* act_scales = stack_scales;
  float* act_sums = stack_sums;
  if (int8_act && (m >= kMinPanelTokens || static_cast<size_t>(m) * k > kStackElems)) {
    constexpr size_t kAlign = 64;  // the panel kernels are about 10% slower when loads cross cache lines
    heap_qs.resize(tiles * kTile * k + kAlign);
    heap_scales.resize(tiles * tile_scales);
    heap_sums.resize(tiles * tile_scales * 3u);  // sums, then half sums
    act_qs = heap_qs.data() + (kAlign - reinterpret_cast<uintptr_t>(heap_qs.data()) % kAlign) % kAlign;
    act_scales = heap_scales.data();
    act_sums = heap_sums.data();
  }
  const auto round_row = [&](size_t row_m, int8_t* qs, float* scales, float* sums) noexcept {
    QuantizeInt8Row(x_base + row_m * k, k, qs, scales, sums);
    return Int8Row{qs, scales, sums};
  };
  if (int8_act) {
    const double round_ns = DotNsPerElem() * static_cast<double>(k) * static_cast<double>(std::min<size_t>(m, kTile));
    ParallelFor(pool, tiles, MinChunkItems(round_ns), [&](size_t t_begin, size_t t_end) {
      std::vector<int8_t> qs;
      std::vector<float> scales;
      std::vector<float> sums;
      for (size_t t = t_begin; t < t_end; ++t) {
        const size_t tokens = tile_tokens(t);
        int8_t* tile_qs = act_qs + t * kTile * k;
        float* tile_scale = act_scales + t * tile_scales;
        float* tile_sum = act_sums + t * tile_scales * 3u;
        if (tokens < kMinPanelTokens) {
          for (size_t i = 0; i < tokens; ++i) {
            round_row(t * kTile + i, tile_qs + i * k, tile_scale + i * x_blocks, tile_sum + i * x_blocks);
          }
          continue;
        }
        qs.resize(kTile * k);
        scales.resize(tile_scales);
        sums.resize(tile_scales);
        Int8Row rows[kTile];
        for (size_t i = 0; i < tokens; ++i) {
          rows[i] = round_row(t * kTile + i, qs.data() + i * k, scales.data() + i * x_blocks, sums.data() + i * x_blocks);
        }
        PackInt8Panel(rows, tokens, k, tile_qs, tile_scale, tile_sum, tile_sum + tile_scales, PanelRows(tokens));
      }
    });
  }

  // One weight row with every token of tile t.
  const auto dot_tile = [&](size_t row_n, size_t t) noexcept {
    const uint8_t* w_row = w_base + row_n * w_stride;
    const size_t tokens = tile_tokens(t);
    float* y = y_base + t * kTile * n + row_n;
    const int8_t* tile_qs = act_qs + t * kTile * k;
    const float* tile_scale = act_scales + t * tile_scales;
    const float* tile_sum = act_sums + t * tile_scales * 3u;
    if (int8_act && tokens >= kMinPanelTokens) {
      float dots[kTile];
      VecDotInt8Panel(w.dtype, w_row, {tile_qs, tile_scale, tile_sum, tile_sum + tile_scales, PanelRows(tokens)}, k, dots);
      for (size_t i = 0; i < tokens; ++i) y[i * n] = dots[i];
      return;
    }
    for (size_t i = 0; i < tokens; ++i) {
      y[i * n] = int8_act ? VecDotInt8(w.dtype, w_row,
                                       {tile_qs + i * k, tile_scale + i * x_blocks, tile_sum + i * x_blocks}, k)
                          : VecDotToF32(w.dtype, w_row, x_base + (t * kTile + i) * k, k);
    }
  };

  const double token_ns = DotNsPerElem(int8_act) * static_cast<double>(k) *
                          (int8_act && m >= kMinPanelTokens ? 0.35 : 1.0);
  const size_t min_n_chunk = MinChunkItems(token_ns * static_cast<double>(m));
  if (m == 1u) {
    ParallelFor(pool, n, min_n_chunk, [&](size_t n_begin, size_t n_end) {
      for (size_t row_n = n_begin; row_n < n_end; ++row_n) {
        const uint8_t* w_row = w_base + row_n * w_stride;
        y_base[row_n] = int8_act ? VecDotInt8(w.dtype, w_row, {act_qs, act_scales, act_sums}, k)
                                 : VecDotToF32(w.dtype, w_row, x_base, k);
      }
    });
  } else if (n >= min_n_chunk * 2u || tiles == 1u) {
    ParallelFor(pool, n, min_n_chunk, [&](size_t n_begin, size_t n_end) {
      for (size_t t = 0; t < tiles; ++t) {
        for (size_t row_n = n_begin; row_n < n_end; ++row_n) dot_tile(row_n, t);
      }
    });
  } else {
    // Few weight rows and many tokens: divide the tokens instead.
    const double tile_ns = token_ns * static_cast<double>(n) * static_cast<double>(kTile);
    ParallelFor(pool, tiles, MinChunkItems(tile_ns), [&](size_t t_begin, size_t t_end) {
      for (size_t t = t_begin; t < t_end; ++t) {
        for (size_t row_n = 0; row_n < n; ++row_n) dot_tile(row_n, t);
      }
    });
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecSelectExperts(const KernelTensorView& scores,
                            ExpertGating gating,
                            bool normalize,
                            float scale,
                            uint32_t n_groups,
                            uint32_t n_groups_used,
                            const KernelTensorView* bias,  // or null
                            const KernelTensorView& ids,
                            const KernelTensorView& weights) {
  const uint32_t n_experts = scores.ne[0];
  const uint32_t n_selected = ids.ne[0];
  const uint32_t n_tokens = scores.ne[1];
  if (!IsContiguousF32(scores) || !IsContiguousF32(weights) || !SameShape(ids, weights) || scores.data == nullptr ||
      ids.data == nullptr || weights.data == nullptr || ids.dtype != DataType::I32 || n_selected == 0u ||
      n_selected > n_experts || ids.ne[1] != n_tokens || ElementCount(ids) != size_t{n_selected} * n_tokens ||
      ElementCount(scores) != size_t{n_experts} * n_tokens ||
      (bias != nullptr && (bias->data == nullptr || !IsContiguousF32(*bias) || ElementCount(*bias) != n_experts))) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const bool grouped = n_groups > 1u;
  const uint32_t per_group = grouped ? n_experts / n_groups : n_experts;
  if (grouped && (n_experts % n_groups != 0u || n_groups_used == 0u || n_groups_used > n_groups ||
                  n_selected > n_groups_used * per_group)) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  constexpr float kLowest = -std::numeric_limits<float>::infinity();
  std::vector<float> rank(n_experts);
  std::vector<std::pair<float, uint32_t>> groups(grouped ? n_groups : 0u);
  std::vector<int32_t> order(n_experts);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    const float* score = static_cast<const float*>(scores.data) + size_t{t} * n_experts;
    int32_t* id = static_cast<int32_t*>(ids.data) + size_t{t} * n_selected;
    float* weight = static_cast<float*>(weights.data) + size_t{t} * n_selected;
    std::copy_n(score, n_experts, rank.begin());
    // All kinds of gating keep the order. So the results are only needed if something is added to them.
    if (bias != nullptr || grouped) {
      if (gating == ExpertGating::Sigmoid) {
        for (float& r : rank) r = 1.0f / (1.0f + std::exp(-r));
      } else if (gating == ExpertGating::Softmax) {
        const float highest = *std::max_element(rank.begin(), rank.end());
        double sum = 0.0;
        for (float& r : rank) sum += double{r = std::exp(r - highest)};
        for (float& r : rank) r = static_cast<float>(r / sum);
      }
      for (uint32_t i = 0; bias != nullptr && i < n_experts; ++i) rank[i] += static_cast<const float*>(bias->data)[i];
    }
    for (float& r : rank) {
      if (std::isnan(r)) r = kLowest;
    }
    if (grouped) {
      for (uint32_t g = 0; g < n_groups; ++g) {
        const float* of_group = rank.data() + size_t{g} * per_group;
        float best = of_group[0], second = per_group > 1u ? kLowest : 0.0f;
        for (uint32_t i = 1; i < per_group; ++i) {
          second = std::max(second, std::min(best, of_group[i]));
          best = std::max(best, of_group[i]);
        }
        groups[g] = {-(best + second), g};
      }
      std::sort(groups.begin(), groups.end());
      for (uint32_t i = n_groups_used; i < n_groups; ++i) {
        std::fill_n(rank.begin() + static_cast<std::ptrdiff_t>(size_t{groups[i].second} * per_group), per_group, kLowest);
      }
    }
    const auto key = [&](int32_t i) { return rank[static_cast<size_t>(i)]; };
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + n_selected, order.end(), [&](int32_t a, int32_t b) {
      return key(a) != key(b) ? key(a) > key(b) : a < b;
    });
    std::copy_n(order.begin(), n_selected, id);
    if (gating == ExpertGating::Sigmoid) {
      for (uint32_t i = 0; i < n_selected; ++i) weight[i] = 1.0f / (1.0f + std::exp(-score[id[i]]));
    } else {
      const uint32_t n_summed = gating == ExpertGating::Softmax ? n_experts : n_selected;
      float highest = score[id[0]];
      for (uint32_t i = 1; i < n_summed; ++i) highest = std::max(highest, score[order[i]]);
      double sum = 0.0;
      for (uint32_t i = 0; i < n_summed; ++i) {
        sum += double{std::exp(score[order[i]] - highest)};
      }
      for (uint32_t i = 0; i < n_selected; ++i) weight[i] = static_cast<float>(std::exp(score[id[i]] - highest) / sum);
    }
    float factor = scale;
    if (normalize) {
      constexpr float kSmallestSum = 6.103515625e-5f;  // as in llama.cpp
      factor /= std::max(std::accumulate(weight, weight + n_selected, 0.0f), kSmallestSum);
    }
    for (uint32_t i = 0; i < n_selected; ++i) weight[i] *= factor;
  }
  return HTP_STATUS_OK;
}

// Collects the tokens of each expert, so that they are multiplied together as in ExecMulMat.
HtpStatus ExecMulMatId(const KernelTensorView& w,
                       const KernelTensorView& x,
                       const KernelTensorView& ids,
                       const KernelTensorView& out,
                       ThreadPool* pool) {
  const uint32_t n_in = w.ne[0];
  const uint32_t n_out = w.ne[1];
  const uint32_t n_experts = w.ne[2];
  const uint32_t n_selected = ids.ne[0];
  const uint32_t n_tokens = ids.ne[1];
  const size_t n_jobs = size_t{n_selected} * n_tokens;
  if (w.data == nullptr || x.data == nullptr || ids.data == nullptr || out.data == nullptr || !IsContiguousF32(x) ||
      !IsContiguousF32(out) || ids.dtype != DataType::I32 || x.ne[0] != n_in || out.ne[0] != n_out ||
      (x.ne[1] != 1u && x.ne[1] != n_selected) || x.ne[2] != n_tokens || out.ne[1] != n_selected ||
      out.ne[2] != n_tokens || ElementCount(ids) != n_jobs || w.ne[3] != 1u || x.ne[3] != 1u || out.ne[3] != 1u) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* id = static_cast<const int32_t*>(ids.data);
  // starts[e] is where the jobs of expert e start in the list of all jobs.
  std::vector<size_t> starts(size_t{n_experts} + 1u);
  for (size_t j = 0; j < n_jobs; ++j) {
    if (id[j] < 0 || static_cast<uint32_t>(id[j]) >= n_experts) return HTP_STATUS_INVAL_PARAMS;
    ++starts[static_cast<size_t>(id[j]) + 1u];
  }
  std::partial_sum(starts.begin(), starts.end(), starts.begin());
  std::vector<size_t> jobs(n_jobs);
  std::vector<size_t> next(starts.begin(), starts.end() - 1);
  for (size_t j = 0; j < n_jobs; ++j) jobs[next[static_cast<size_t>(id[j])]++] = j;

  const auto* x_base = static_cast<const float*>(x.data);
  auto* out_base = static_cast<float*>(out.data);
  const auto input_of = [&](size_t job) { return x_base + (x.ne[1] == 1u ? job / n_selected : job) * n_in; };
  std::vector<float> inputs;
  std::vector<float> outputs;
  for (uint32_t e = 0; e < n_experts; ++e) {
    const size_t* first = jobs.data() + starts[e];
    const size_t count = starts[e + 1u] - starts[e];
    if (count == 0u) continue;
    KernelTensorView matrix = w;
    matrix.data = MutBytePtr(w) + size_t{e} * w.nb[2];
    matrix.ne[2] = 1u;
    KernelTensorView in{};
    in.ne[0] = n_in;
    in.ne[1] = static_cast<uint32_t>(count);
    KernelTensorView result = in;
    result.ne[0] = n_out;
    if (count == 1u) {
      in.data = const_cast<float*>(input_of(first[0]));
      result.data = out_base + first[0] * n_out;
    } else {
      inputs.resize(count * n_in);
      outputs.resize(count * n_out);
      for (size_t i = 0; i < count; ++i) std::copy_n(input_of(first[i]), n_in, inputs.data() + i * n_in);
      in.data = inputs.data();
      result.data = outputs.data();
    }
    const HtpStatus status = ExecMulMat(matrix, in, result, pool);
    if (status != HTP_STATUS_OK) return status;
    if (count == 1u) continue;
    for (size_t i = 0; i < count; ++i) std::copy_n(outputs.data() + i * n_out, n_out, out_base + first[i] * n_out);
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecSumExperts(const KernelTensorView& x,
                         const KernelTensorView& weights,
                         const KernelTensorView& out,
                         ThreadPool* pool) {
  const size_t n = x.ne[0];
  const size_t n_selected = x.ne[1];
  const size_t n_tokens = x.ne[2];
  if (!IsContiguousF32(x) || !IsContiguousF32(weights) || !IsContiguousF32(out) || x.data == nullptr ||
      weights.data == nullptr || out.data == nullptr || x.ne[3] != 1u || weights.ne[0] != n_selected ||
      weights.ne[1] != n_tokens || ElementCount(weights) != n_selected * n_tokens || out.ne[0] != n ||
      out.ne[1] != n_tokens || ElementCount(out) != n * n_tokens) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* px = static_cast<const float*>(x.data);
  const auto* pw = static_cast<const float*>(weights.data);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, n_tokens, MinChunkItems(0.2 * static_cast<double>(n * n_selected)), [&](size_t begin, size_t end) {
    for (size_t t = begin; t < end; ++t) {
      float* sum = po + t * n;
      std::fill_n(sum, n, 0.0f);
      for (size_t i = 0; i < n_selected; ++i) {
        const float weight = pw[t * n_selected + i];
        const float* expert = px + (t * n_selected + i) * n;
        for (size_t c = 0; c < n; ++c) sum[c] += weight * expert[c];
      }
    }
  });
  return HTP_STATUS_OK;
}

bool SameRows(const KernelTensorView& a, const KernelTensorView& b) {
  return a.ne[1] == b.ne[1] && a.ne[2] == b.ne[2] && a.ne[3] == b.ne[3];
}

HtpStatus ExecSliceRows(const KernelTensorView& x, int32_t first, const KernelTensorView& out, ThreadPool* pool) {
  if (!IsContiguousF32(x) || !IsContiguousF32(out) || x.data == nullptr || out.data == nullptr || !SameRows(x, out) ||
      first < 0 || uint64_t{static_cast<uint32_t>(first)} + out.ne[0] > x.ne[0]) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const float* from = static_cast<const float*>(x.data) + first;
  auto* to = static_cast<float*>(out.data);
  ForEachRow(out, pool, [&](size_t r) { std::copy_n(from + r * x.ne[0], out.ne[0], to + r * out.ne[0]); });
  return HTP_STATUS_OK;
}

HtpStatus ExecJoinRows(
    const KernelTensorView& a, const KernelTensorView& b, const KernelTensorView& out, ThreadPool* pool) {
  if (!IsContiguousF32(a) || !IsContiguousF32(b) || !IsContiguousF32(out) || a.data == nullptr || b.data == nullptr ||
      out.data == nullptr || !SameRows(a, b) || !SameRows(a, out) || uint64_t{a.ne[0]} + b.ne[0] != out.ne[0]) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* pa = static_cast<const float*>(a.data);
  const auto* pb = static_cast<const float*>(b.data);
  auto* to = static_cast<float*>(out.data);
  ForEachRow(out, pool, [&](size_t r) {
    std::copy_n(pa + r * a.ne[0], a.ne[0], to + r * out.ne[0]);
    std::copy_n(pb + r * b.ne[0], b.ne[0], to + r * out.ne[0] + a.ne[0]);
  });
  return HTP_STATUS_OK;
}

HtpStatus ExecRoPE(const KernelTensorView& x,
                   const KernelTensorView* freq_factors,
                   int32_t start_pos,
                   const KernelTensorView* positions,  // one per token, instead of start_pos
                   float freq_base,
                   float freq_scale,
                   uint32_t n_dims_raw,
                   uint32_t mode,
                   const KernelTensorView& out) {
  if (x.data == nullptr || out.data == nullptr || x.dtype != DataType::F32 ||
      out.dtype != DataType::F32 || x.ne[3] != 1u || !SameShape(x, out)) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const uint32_t head_dim = x.ne[0];
  const uint32_t n_heads = x.ne[1];
  const uint32_t n_tok = x.ne[2];
  if (positions != nullptr &&
      (positions->data == nullptr || positions->dtype != DataType::I32 || positions->ne[0] != n_tok)) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const bool is_neox = (mode != 0u) || ((n_dims_raw & kRopeFlagNeox) != 0u);
  uint32_t n_dims = n_dims_raw & ~kRopeFlagNeox;
  if (n_dims == 0 || n_dims > head_dim) {
    n_dims = head_dim;
  }
  const uint32_t half = n_dims / 2u;
  if (freq_factors != nullptr) {
    if (freq_factors->data == nullptr || freq_factors->ne[0] < half) {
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

  // Precompute base inverse frequencies once per RoPE invocation instead of per token/head.
  float freq_stack[256];
  std::vector<float> freq_heap;
  float* freqs = freq_stack;
  if (half > 256u) {
    freq_heap.resize(half);
    freqs = freq_heap.data();
  }
  for (uint32_t i = 0; i < half; ++i) {
    float freq = std::pow(freq_base, -static_cast<float>(2u * i) / static_cast<float>(n_dims));
    if (freq_factors != nullptr) {
      const float f = ReadElemF32(*freq_factors, i, 0, 0, 0);
      if (f != 0.0f) {
        freq /= f;
      }
    }
    freqs[i] = freq;
  }

  float cos_stack[256];
  float sin_stack[256];
  std::vector<float> cos_heap;
  std::vector<float> sin_heap;
  float* cos_tab = cos_stack;
  float* sin_tab = sin_stack;
  if (half > 256u) {
    cos_heap.resize(half);
    sin_heap.resize(half);
    cos_tab = cos_heap.data();
    sin_tab = sin_heap.data();
  }

  for (uint32_t t = 0; t < n_tok; ++t) {
    const int32_t position =
        positions != nullptr ? static_cast<const int32_t*>(positions->data)[t] : start_pos + static_cast<int32_t>(t);
    const float pos = static_cast<float>(position) * freq_scale;
    for (uint32_t i = 0; i < half; ++i) {
      const float theta = pos * freqs[i];
      cos_tab[i] = std::cos(theta);
      sin_tab[i] = std::sin(theta);
    }

    for (uint32_t h = 0; h < n_heads; ++h) {
      const auto* src = reinterpret_cast<const float*>(
          BytePtr(x) + static_cast<size_t>(t) * x.nb[2] + static_cast<size_t>(h) * x.nb[1]);
      auto* dst = reinterpret_cast<float*>(
          MutBytePtr(out) + static_cast<size_t>(t) * out.nb[2] +
          static_cast<size_t>(h) * out.nb[1]);
      if (is_neox) {
        for (uint32_t i = 0; i < half; ++i) {
          const float c = cos_tab[i];
          const float s = sin_tab[i];
          const float x0 = src[i];
          const float x1 = src[i + half];
          dst[i] = x0 * c - x1 * s;
          dst[i + half] = x0 * s + x1 * c;
        }
      } else {
        for (uint32_t i = 0; i < half; ++i) {
          const float c = cos_tab[i];
          const float s = sin_tab[i];
          const float x0 = src[2u * i];
          const float x1 = src[2u * i + 1u];
          dst[2u * i] = x0 * c - x1 * s;
          dst[2u * i + 1u] = x0 * s + x1 * c;
        }
      }
      for (uint32_t i = 2u * half; i < head_dim; ++i) {  // also the last one of an odd number of dimensions
        dst[i] = src[i];
      }
    }
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecSoftmax(const KernelTensorView& x, const KernelTensorView& out) {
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

// Checks the tensors of an attention operation. False if they do not fit together.
bool AttentionFits(const KernelTensorView& q,
                   const KernelTensorView& k_cache,
                   const KernelTensorView& v_cache,
                   const KernelTensorView& out) {
  if (q.data == nullptr || k_cache.data == nullptr || v_cache.data == nullptr || out.data == nullptr ||
      q.dtype != DataType::F32 || out.dtype != DataType::F32) {
    return false;
  }
  const uint32_t head_dim = q.ne[0];
  const uint32_t n_heads = q.ne[1];
  const uint32_t n_kv_heads = k_cache.ne[1];
  return head_dim != 0 && n_heads != 0 && n_kv_heads != 0 && (n_heads % n_kv_heads) == 0 &&
         k_cache.ne[0] == head_dim && v_cache.ne[0] != 0u && v_cache.ne[0] == out.ne[0] && out.ne[1] == n_heads &&
         out.ne[2] == q.ne[2] && v_cache.ne[1] == n_kv_heads && q.ne[3] == 1u && k_cache.ne[3] == 1u &&
         v_cache.ne[3] == 1u && out.ne[3] == 1u &&
         DataTypeBlockBytes(k_cache.dtype) != 0u && DataTypeBlockBytes(v_cache.dtype) != 0u &&
         head_dim % DataTypeBlockSize(k_cache.dtype) == 0u && v_cache.ne[0] % DataTypeBlockSize(v_cache.dtype) == 0u &&
         k_cache.dtype != DataType::I32 && v_cache.dtype != DataType::I32;
}

// The scores that take part in the softmax of each head, if there are any.
bool SinksFit(const KernelTensorView* sinks, const KernelTensorView& q) {
  return sinks == nullptr || (sinks->data != nullptr && IsContiguousF32(*sinks) && ElementCount(*sinks) == q.ne[1]);
}

// No bias for the scores in Attend.
struct NoBias {};

// Attention for all tokens and heads. for_each_range(token, visit) calls visit(begin, end) for the cache rows that the
// token sees, in the order in which they are added up. seen is about how many these are. bias(token, head, row) is added
// to the score of a row.
template <typename ForEachRange, typename Bias>
void Attend(const KernelTensorView& q,
            const KernelTensorView& k_cache,
            const KernelTensorView& v_cache,
            float scale,
            float soft_cap,  // 0 = none
            const KernelTensorView* sinks,
            double seen,
            const KernelTensorView& out,
            ThreadPool* pool,
            ForEachRange&& for_each_range,
            Bias&& bias) {
  const uint32_t head_dim = q.ne[0];
  const uint32_t value_dim = v_cache.ne[0];
  const uint32_t n_heads = q.ne[1];
  const uint32_t n_tok = q.ne[2];
  if (scale <= 0.0f) {
    scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  }
  const uint32_t gqa_group = n_heads / k_cache.ne[1];
  const size_t total_jobs = static_cast<size_t>(n_tok) * n_heads;
  // Each visited row takes one dot product, one scaled add and two exp() calls.
  const double entry_ns = 15.0 + 3.0 * DotNsPerElem() * head_dim;
  const size_t min_jobs = MinChunkItems(entry_ns * std::max(seen, 1.0));

  ParallelFor(pool, total_jobs, min_jobs, [&](size_t job_begin, size_t job_end) {
    float acc_stack[256];
    std::vector<float> acc_heap;
    float* acc = acc_stack;
    if (value_dim > 256u) {
      acc_heap.resize(value_dim);
      acc = acc_heap.data();
    }

    for (size_t job = job_begin; job < job_end; ++job) {
      const uint32_t m = static_cast<uint32_t>(job / n_heads);
      const uint32_t h = static_cast<uint32_t>(job % n_heads);
      const uint32_t kv_h = h / gqa_group;
      const auto* q_vec = reinterpret_cast<const float*>(
          BytePtr(q) + static_cast<size_t>(m) * q.nb[2] + static_cast<size_t>(h) * q.nb[1]);
      auto* out_vec = reinterpret_cast<float*>(
          MutBytePtr(out) + static_cast<size_t>(m) * out.nb[2] +
          static_cast<size_t>(h) * out.nb[1]);

      // Online softmax accumulation (FlashAttention-style single pass).
      float row_max = -std::numeric_limits<float>::infinity();
      float row_sum = 0.0f;
      std::memset(acc, 0, value_dim * sizeof(float));

      const uint8_t* k_head_base = BytePtr(k_cache) + static_cast<size_t>(kv_h) * k_cache.nb[1];
      const uint8_t* v_head_base = BytePtr(v_cache) + static_cast<size_t>(kv_h) * v_cache.nb[1];
      for_each_range(m, [&](int64_t begin, int64_t end) {
        for (int64_t t = begin; t < end; ++t) {
          const uint8_t* k_vec = k_head_base + static_cast<size_t>(t) * k_cache.nb[2];
          const uint8_t* v_vec = v_head_base + static_cast<size_t>(t) * v_cache.nb[2];
          float score = VecDotToF32(k_cache.dtype, k_vec, q_vec, head_dim) * scale;
          if (soft_cap > 0.0f) score = soft_cap * std::tanh(score / soft_cap);
          if constexpr (!std::is_same_v<std::decay_t<Bias>, NoBias>) score += bias(m, h, t);
          const float new_max = std::max(row_max, score);
          const float alpha = (row_sum == 0.0f) ? 0.0f : std::exp(row_max - new_max);
          const float p = std::exp(score - new_max);
          row_sum = row_sum * alpha + p;
          row_max = new_max;
          if (v_cache.dtype == DataType::F32) {
            const auto* v_f32 = reinterpret_cast<const float*>(v_vec);
            for (uint32_t d = 0; d < value_dim; ++d) {
              acc[d] = acc[d] * alpha + p * v_f32[d];
            }
          } else {
            VecScaleAdd(v_cache.dtype, v_vec, p, alpha, acc, value_dim);
          }
        }
      });

      float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
      if (sinks != nullptr && row_sum > 0.0f) {
        const float sink = static_cast<const float*>(sinks->data)[h];
        const float new_max = std::max(row_max, sink);
        const float alpha = std::exp(row_max - new_max);
        inv_sum = alpha / (row_sum * alpha + std::exp(sink - new_max));
      }
      for (uint32_t d = 0; d < value_dim; ++d) {
        out_vec[d] = acc[d] * inv_sum;
      }
    }
  });
}

HtpStatus ExecFlashAttention(const KernelTensorView& q,
                             const KernelTensorView& k_cache,
                             const KernelTensorView& v_cache,
                             int32_t start_pos,
                             int32_t kv_len,
                             float scale,
                             uint32_t causal,
                             int32_t window,  // positions seen, counting the query's own; 0 = all
                             float soft_cap,
                             const KernelTensorView* sinks,
                             const KernelTensorView& out,
                             ThreadPool* pool) {
  if (!AttentionFits(q, k_cache, v_cache, out) || !SinksFit(sinks, q) || window < 0) return HTP_STATUS_INVAL_PARAMS;
  if (kv_len <= 0) {
    kv_len = static_cast<int32_t>(k_cache.ne[2]);
  }
  if (static_cast<uint32_t>(kv_len) > k_cache.ne[2] ||
      static_cast<uint32_t>(kv_len) > v_cache.ne[2]) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const double seen = window > 0 ? std::min(kv_len, window) : kv_len;
  Attend(q, k_cache, v_cache, scale, soft_cap, sinks, seen, out, pool, [&](uint32_t m, auto&& visit) {
    const int64_t q_pos = int64_t{start_pos} + m;  // 64 bits, so that no start_pos or window overflows
    const int64_t end = (causal != 0) ? std::min<int64_t>(kv_len, q_pos + 1) : kv_len;
    visit((window > 0) ? std::max<int64_t>(0, q_pos - window + 1) : 0, end);
  }, NoBias{});
  return HTP_STATUS_OK;
}

// Like ExecFlashAttention, but the rows that a token sees can be anywhere in the cache. runs is a list of
// {first cache row, count}, and rows has for each token {first run, rows to skip from there, rows to read after them}.
// With positions, rows also has the position of each token, and scores fall with the distance as max_bias says.
HtpStatus ExecFlashAttentionRuns(const KernelTensorView& q,
                                 const KernelTensorView& k_cache,
                                 const KernelTensorView& v_cache,
                                 const KernelTensorView& runs,
                                 const KernelTensorView& rows,
                                 float scale,
                                 float soft_cap,
                                 const KernelTensorView* sinks,
                                 const KernelTensorView* positions,
                                 float max_bias,
                                 const KernelTensorView& out,
                                 ThreadPool* pool) {
  const uint32_t n_tok = q.ne[2];
  const uint32_t stride = positions != nullptr ? 4u : 3u;
  if (!AttentionFits(q, k_cache, v_cache, out) || !SinksFit(sinks, q) || runs.data == nullptr || rows.data == nullptr ||
      runs.dtype != DataType::I32 || rows.dtype != DataType::I32 || runs.ne[0] != 2u || rows.ne[0] != stride ||
      runs.nb[1] != 2u * sizeof(int32_t) || rows.nb[1] != stride * sizeof(int32_t) || rows.ne[1] != n_tok) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const auto* run_list = static_cast<const int32_t*>(runs.data);
  const auto* row_list = static_cast<const int32_t*>(rows.data);
  const uint32_t n_runs = runs.ne[1];
  const int64_t n_cells = std::min(k_cache.ne[2], v_cache.ne[2]);
  if (positions != nullptr && (positions->data == nullptr || positions->dtype != DataType::I32 ||
                               positions->ne[0] < n_cells || !(max_bias >= 0.0f) || std::isinf(max_bias))) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  // after[i] is how many rows the runs from i on have.
  std::vector<int64_t> after(size_t{n_runs} + 1u);
  for (uint32_t i = n_runs; i-- > 0u;) {
    const int64_t first = run_list[2u * i];
    const int64_t count = run_list[2u * i + 1u];
    if (first < 0 || count < 0 || first + count > n_cells) return HTP_STATUS_INVAL_PARAMS;
    after[i] = after[i + 1u] + count;
  }
  double seen = 0.0;
  for (uint32_t m = 0; m < n_tok; ++m) {
    const int32_t* row = row_list + size_t{stride} * m;
    if (row[0] < 0 || static_cast<uint32_t>(row[0]) > n_runs || row[1] < 0 || row[2] < 0 ||
        int64_t{row[1]} + row[2] > after[static_cast<size_t>(row[0])]) {
      return HTP_STATUS_INVAL_PARAMS;
    }
    seen += row[2];
  }
  const auto ranges = [&](uint32_t m, auto&& visit) {
    const int32_t* row = row_list + size_t{stride} * m;
    int64_t skip = row[1];
    int64_t left = row[2];
    for (const int32_t* run = run_list + 2 * row[0]; left > 0; run += 2) {
      const int64_t count = std::min<int64_t>(run[1] - skip, left);
      if (count > 0) {
        visit(run[0] + skip, run[0] + skip + count);
        left -= count;
      }
      skip = std::max<int64_t>(0, skip - run[1]);
    }
  };
  seen /= std::max(n_tok, 1u);
  if (positions == nullptr) {
    Attend(q, k_cache, v_cache, scale, soft_cap, sinks, seen, out, pool, ranges, NoBias{});
    return HTP_STATUS_OK;
  }
  const uint32_t n_heads = q.ne[1];
  uint32_t power = 1;
  while (power <= n_heads / 2u) power *= 2u;
  std::vector<float> slopes(n_heads);
  for (uint32_t h = 0; h < n_heads && max_bias > 0.0f; ++h) {
    const float step = h < power ? static_cast<float>(h + 1u) : static_cast<float>(h - power) + 0.5f;
    slopes[h] = std::exp2(-max_bias * step / static_cast<float>(power));
  }
  const auto* cell_positions = static_cast<const int32_t*>(positions->data);
  Attend(q, k_cache, v_cache, scale, soft_cap, sinks, seen, out, pool, ranges, [&](uint32_t m, uint32_t h, int64_t t) {
    const int64_t distance = int64_t{row_list[size_t{stride} * m + 3u]} - cell_positions[t];
    return -slopes[h] * static_cast<float>(std::abs(distance));
  });
  return HTP_STATUS_OK;
}

}  // namespace

HtpStatus ExecuteHtpOp(const HtpOpDesc& op,
                       const KernelTensorView* srcs,
                       uint32_t n_srcs,
                       const KernelTensorView* dsts,
                       uint32_t n_dsts,
                       ThreadPool* pool) noexcept {
  try {
    switch (static_cast<HtpOpCode>(op.opcode)) {
      case HTP_OP_NOP:
        return HTP_STATUS_OK;
      case HTP_OP_ADD:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecBinary(srcs[0], srcs[1], dsts[0], false, pool);
      case HTP_OP_MUL:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecBinary(srcs[0], srcs[1], dsts[0], true, pool);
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
        return ExecRmsNorm(srcs[0], nullptr, UnpackFloatParam(op.params[0]), dsts[0], pool);
      case HTP_OP_RMS_NORM_MUL:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecRmsNorm(srcs[0], &srcs[1], UnpackFloatParam(op.params[0]), dsts[0], pool);
      case HTP_OP_UNARY_SILU:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecSiLU(srcs[0], dsts[0]);
      case HTP_OP_LAYER_NORM:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecLayerNorm(srcs[0], UnpackFloatParam(op.params[0]), dsts[0], pool);
      case HTP_OP_UNARY_GELU:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecGelu(srcs[0], dsts[0], pool);
      case HTP_OP_UNARY_TANH:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecTanh(srcs[0], dsts[0], pool);
      case HTP_OP_UNARY_GELU_ERF:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecGeluErf(srcs[0], dsts[0], pool);
      case HTP_OP_UNARY_SIGMOID:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecSigmoid(srcs[0], dsts[0], pool);
      case HTP_OP_UNARY_QUICK_GELU:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecQuickGelu(srcs[0], dsts[0], pool);
      case HTP_OP_UNARY_RELU:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecElementwise(srcs[0], dsts[0], pool, [](float v) { return v > 0.0f ? v : 0.0f; });
      case HTP_OP_UNARY_EXP:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecElementwise(srcs[0], dsts[0], pool, [](float v) { return std::exp(v); });
      case HTP_OP_SUM_ROWS:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecSumRows(srcs[0], dsts[0], pool);
      case HTP_OP_CAUSAL_CONV:
        if (n_srcs < 3 || n_dsts < 2) return HTP_STATUS_INVAL_PARAMS;
        return ExecCausalConv(srcs[0], srcs[1], srcs[2], dsts[0], dsts[1], pool);
      case HTP_OP_SELECTIVE_SCAN:
        if (n_srcs < 6 || n_dsts < 2) return HTP_STATUS_INVAL_PARAMS;
        return ExecSelectiveScan(srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], srcs[5], dsts[0], dsts[1], pool);
      case HTP_OP_RWKV7_SCAN:
        if (n_srcs < 6 || n_dsts < 2) return HTP_STATUS_INVAL_PARAMS;
        return ExecRwkv7Scan(srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], srcs[5], dsts[0], dsts[1], pool);
      case HTP_OP_CLAMP:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecClamp(srcs[0], UnpackFloatParam(op.params[0]), UnpackFloatParam(op.params[1]), dsts[0], pool);
      case HTP_OP_SELECT_EXPERTS:
        if (n_srcs < 1 || n_dsts < 2) return HTP_STATUS_INVAL_PARAMS;
        return ExecSelectExperts(srcs[0], static_cast<ExpertGating>(op.params[0]), op.params[1] != 0,
                                 UnpackFloatParam(op.params[2]), static_cast<uint32_t>(op.params[3]),
                                 static_cast<uint32_t>(op.params[4]), n_srcs >= 2 ? &srcs[1] : nullptr, dsts[0],
                                 dsts[1]);
      case HTP_OP_MUL_MAT_ID:
        if (n_srcs < 3 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecMulMatId(srcs[0], srcs[1], srcs[2], dsts[0], pool);
      case HTP_OP_SLICE_ROWS:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecSliceRows(srcs[0], op.params[0], dsts[0], pool);
      case HTP_OP_JOIN_ROWS:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecJoinRows(srcs[0], srcs[1], dsts[0], pool);
      case HTP_OP_SUM_EXPERTS:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecSumExperts(srcs[0], srcs[1], dsts[0], pool);
      case HTP_OP_GLU_SWIGLU:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecSwiGlu(srcs[0], srcs[1], dsts[0], pool);
      case HTP_OP_MUL_MAT:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecMulMat(srcs[0], srcs[1], dsts[0], pool);
      case HTP_OP_ROPE:
        if (n_srcs < 1 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecRoPE(srcs[0],
                        (n_srcs >= 2) ? &srcs[1] : nullptr,
                        op.params[0],
                        nullptr,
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
                                  op.params[4],
                                  UnpackFloatParam(op.params[5]),
                                  n_srcs >= 4 ? &srcs[3] : nullptr,
                                  dsts[0],
                                  pool);
      case HTP_OP_FLASH_ATTN_RUNS:
        if (n_srcs < 5 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecFlashAttentionRuns(srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], UnpackFloatParam(op.params[0]),
                                      UnpackFloatParam(op.params[1]), n_srcs >= 6 ? &srcs[5] : nullptr, nullptr, 0.0f, dsts[0],
                                      pool);
      case HTP_OP_FLASH_ATTN_ALIBI:
        if (n_srcs < 6 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecFlashAttentionRuns(srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], UnpackFloatParam(op.params[0]), 0.0f,
                                      nullptr, &srcs[5], UnpackFloatParam(op.params[1]), dsts[0], pool);
      case HTP_OP_ROPE_POS:
        if (n_srcs < 2 || n_dsts < 1) return HTP_STATUS_INVAL_PARAMS;
        return ExecRoPE(srcs[0],
                        (n_srcs >= 3) ? &srcs[2] : nullptr,
                        0,
                        &srcs[1],
                        UnpackFloatParam(op.params[1]),
                        UnpackFloatParam(op.params[2]),
                        static_cast<uint32_t>(op.params[3]),
                        static_cast<uint32_t>(op.params[4]),
                        dsts[0]);
      default:
        return HTP_STATUS_NO_SUPPORT;
    }
  } catch (...) {
    return HTP_STATUS_INTERNAL_ERR;
  }
}

}  // namespace litenpu::core
