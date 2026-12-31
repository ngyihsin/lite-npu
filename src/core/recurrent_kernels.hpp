#pragma once

#include <cstdint>

#include "core/cpu_kernels.hpp"

// The layers of models that keep a state for each sequence. litenpu.xpidl describes them, at IRecurrentGraphExt.
namespace litenpu::core {

// The shapes, for TensorDesc when a graph is built and for KernelTensorView when it runs.

template <typename Tensor>
bool IsShape(const Tensor& t, DataType dtype, uint64_t n0, uint64_t n1, uint64_t n2 = 1) noexcept {
  return t.dtype == dtype && t.ne[0] == n0 && t.ne[1] == n1 && t.ne[2] == n2 && t.ne[3] == 1u;
}

template <typename Tensor>
bool AreStates(const Tensor& states, const Tensor& runs, uint64_t state_size) noexcept {
  return state_size > 0u && states.ne[1] > 0u && runs.ne[1] > 0u && IsShape(states, DataType::F32, state_size, states.ne[1]) &&
         IsShape(runs, DataType::I32, 3u, runs.ne[1]);
}

template <typename Tensor>
bool IsCausalConv(const Tensor& x, const Tensor& kernel, const Tensor& states, const Tensor& runs) noexcept {
  const uint64_t n = x.ne[0];
  const bool readable = kernel.dtype == DataType::F32 || kernel.dtype == DataType::F16 || kernel.dtype == DataType::BF16;
  return readable && kernel.ne[0] >= 2u && IsShape(kernel, kernel.dtype, kernel.ne[0], n) &&
         IsShape(x, DataType::F32, n, x.ne[1]) && AreStates(states, runs, n * (kernel.ne[0] - 1u));
}

template <typename Tensor>
bool IsSelectiveScan(const Tensor& x, const Tensor& step, const Tensor& a, const Tensor& b, const Tensor& c,
                     const Tensor& states, const Tensor& runs) noexcept {
  const uint64_t n = x.ne[0], n_tokens = x.ne[1], n_heads = step.ne[0], d_state = b.ne[0];
  const uint64_t n_groups = b.ne[2] == n_tokens ? b.ne[1] : 1u;
  const bool one_group = n_groups == 1u && IsShape(b, DataType::F32, d_state, n_tokens) &&
                         IsShape(c, DataType::F32, d_state, n_tokens);
  const bool grouped = IsShape(b, DataType::F32, d_state, n_groups, n_tokens) &&
                       IsShape(c, DataType::F32, d_state, n_groups, n_tokens);
  return n_heads > 0u && n_groups > 0u && n % n_heads == 0u && n_heads % n_groups == 0u && (one_group || grouped) &&
         IsShape(x, DataType::F32, n, n_tokens) && IsShape(step, DataType::F32, n_heads, n_tokens) &&
         (a.ne[0] == 1u || a.ne[0] == d_state) && IsShape(a, DataType::F32, a.ne[0], n_heads) &&
         AreStates(states, runs, d_state * n);
}

// inputs are r, w, k and v. a and b can also be one tensor, with rows that are twice as long.
template <typename Tensor>
bool IsRwkv7Scan(const Tensor& r, const Tensor& w, const Tensor& k, const Tensor& v, const Tensor& states,
                 const Tensor& runs) noexcept {
  const uint64_t size = r.ne[0], n_heads = r.ne[1], n_tokens = r.ne[2];
  const auto fits = [&](const Tensor& t) { return IsShape(t, DataType::F32, size, n_heads, n_tokens); };
  return fits(r) && fits(w) && fits(k) && fits(v) && AreStates(states, runs, size * size * n_heads);
}

HtpStatus ExecCausalConv(const KernelTensorView& x, const KernelTensorView& kernel, const KernelTensorView& runs,
                         const KernelTensorView& out, const KernelTensorView& states, ThreadPool* pool);
HtpStatus ExecSelectiveScan(const KernelTensorView& x, const KernelTensorView& step, const KernelTensorView& a,
                            const KernelTensorView& b, const KernelTensorView& c, const KernelTensorView& runs,
                            const KernelTensorView& out, const KernelTensorView& states, ThreadPool* pool);
HtpStatus ExecRwkv7Scan(const KernelTensorView& r, const KernelTensorView& w, const KernelTensorView& k,
                        const KernelTensorView& v, const KernelTensorView& ab, const KernelTensorView& runs,
                        const KernelTensorView& out, const KernelTensorView& states, ThreadPool* pool);
HtpStatus ExecSumRows(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool);

}  // namespace litenpu::core
