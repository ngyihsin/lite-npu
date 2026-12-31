#include "core/recurrent_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "core/quant.hpp"
#include "core/thread_pool.hpp"

namespace litenpu::core {

namespace {

constexpr double kMinChunkNs = 5000.0;  // as in cpu_kernels.cpp

size_t MinChunkItems(double ns_per_item) noexcept {
  return static_cast<size_t>(kMinChunkNs / std::max(ns_per_item, 1e-3)) + 1u;
}

// Whether the data is there, with rows that follow each other.
bool IsDense(const KernelTensorView& t) noexcept {
  if (t.data == nullptr) return false;
  uint64_t stride = ComputeRowBytes(t.dtype, t.ne[0]);
  for (int i = 1; i < 4; ++i) {
    if (t.ne[i] > 1u && t.nb[i] != stride) return false;
    stride *= t.ne[i];
  }
  return true;
}

template <typename... Tensors>
bool AreDense(const Tensors&... tensors) noexcept {
  return (IsDense(tensors) && ...);
}

const float* Floats(const KernelTensorView& t) noexcept { return static_cast<const float*>(t.data); }

struct SequenceRun {
  size_t first;  // token
  size_t count;
  const float* before;  // null = zeros
  float* after;
};

// Also checks the runs, so that the kernels can work on them in any order.
bool ReadRuns(const KernelTensorView& runs, const KernelTensorView& states, size_t n_tokens, std::vector<SequenceRun>& out) {
  const auto* values = static_cast<const int32_t*>(runs.data);
  const size_t n_rows = states.ne[1], row_size = states.ne[0];
  auto* rows = static_cast<float*>(states.data);
  std::vector<int64_t> writer(n_rows, -1);
  size_t first = 0;
  for (size_t i = 0; i < runs.ne[1]; ++i) {
    const int32_t count = values[3 * i], read = values[3 * i + 1], write = values[3 * i + 2];
    if (count < 0 || static_cast<size_t>(count) > n_tokens - first || read < -1 || write < 0 ||
        (read >= 0 && static_cast<size_t>(read) >= n_rows) || static_cast<size_t>(write) >= n_rows ||
        writer[static_cast<size_t>(write)] >= 0) {
      return false;
    }
    writer[static_cast<size_t>(write)] = static_cast<int64_t>(i);
    out.push_back({first, static_cast<size_t>(count), read < 0 ? nullptr : rows + static_cast<size_t>(read) * row_size,
                   rows + static_cast<size_t>(write) * row_size});
    first += static_cast<size_t>(count);
  }
  for (size_t i = 0; i < runs.ne[1]; ++i) {
    const int32_t read = values[3 * i + 1];
    if (read < 0) continue;
    const int64_t by = writer[static_cast<size_t>(read)];
    if (by >= 0 && by != static_cast<int64_t>(i)) return false;
  }
  return first == n_tokens;
}

// Starts a part of the state after a run with the one before it.
void CopyState(const SequenceRun& run, size_t begin, size_t end) noexcept {
  if (run.before == nullptr) {
    std::fill(run.after + begin, run.after + end, 0.0f);
  } else if (run.before != run.after) {
    std::copy(run.before + begin, run.before + end, run.after + begin);
  }
}

// e^x without a branch, so that compilers can use SIMD for loops with it. The relative error is below 3e-7. Results
// below 1e-38 or above 1e38 are cut off there.
inline float FastExp(float x) noexcept {
  x = std::min(std::max(x, -87.0f), 88.0f);
  constexpr float kRound = 12582912.0f;  // 1.5 * 2^23: the sum has the rounded number in its lowest bits
  const float shifted = x * 1.44269504f + kRound;
  uint32_t bits = 0;
  std::memcpy(&bits, &shifted, sizeof(bits));
  const float n = shifted - kRound;
  const float r = (x - n * 0.693145752f) - n * 1.42860677e-6f;
  float p = 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const uint32_t scale_bits = (bits + 127u) << 23u;
  float scale = 0.0f;
  std::memcpy(&scale, &scale_bits, sizeof(scale));
  return p * scale;
}

float Softplus(float x) noexcept { return x > 20.0f ? x : std::log1p(std::exp(x)); }

constexpr size_t kLanes = 8;

float Sum(const float (&lanes)[kLanes]) noexcept {
  float sum = 0.0f;
  for (float lane : lanes) sum += lane;
  return sum;
}

// Heads are independent. A thread works on a few of them at a time, so that their states stay in the cache.
template <typename Fn>
void ForHeads(ThreadPool* pool, size_t n_heads, size_t state_size, double ns_per_head, Fn&& fn) {
  const size_t block = std::max<size_t>(4096u / std::max<size_t>(state_size, 1u), 1u);
  ParallelFor(pool, n_heads, MinChunkItems(ns_per_head), [&](size_t begin, size_t end) {
    for (size_t h = begin; h < end; h += block) fn(h, std::min(h + block, end));
  });
}

}  // namespace

HtpStatus ExecCausalConv(const KernelTensorView& x, const KernelTensorView& kernel, const KernelTensorView& runs,
                         const KernelTensorView& out, const KernelTensorView& states, ThreadPool* pool) {
  if (!IsCausalConv(x, kernel, states, runs) || !AreDense(x, kernel, runs, out, states) ||
      !IsShape(out, DataType::F32, x.ne[0], x.ne[1])) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = x.ne[0], n_tokens = x.ne[1], n_kernel = kernel.ne[0], n_old = n_kernel - 1u;
  std::vector<SequenceRun> list;
  if (!ReadRuns(runs, states, n_tokens, list)) return HTP_STATUS_INVAL_PARAMS;

  // One row for each place in the kernel, as with the tokens.
  std::vector<float> taps(n * n_kernel), values(n * n_kernel);
  DequantizeRowToF32(kernel.dtype, kernel.data, values.data(), values.size());
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n_kernel; ++j) taps[j * n + i] = values[i * n_kernel + j];
  }
  const float* px = Floats(x);
  auto* po = static_cast<float*>(out.data);
  // The token n_old places before token t of a run, which can be in its state. Null = zeros.
  const auto token = [&](const SequenceRun& run, size_t t) -> const float* {
    if (t >= n_old) return px + (run.first + t - n_old) * n;
    return run.before == nullptr ? nullptr : run.before + t * n;
  };
  ParallelFor(pool, n_tokens, MinChunkItems(0.3 * static_cast<double>(n * n_kernel)), [&](size_t begin, size_t end) {
    for (const SequenceRun& run : list) {
      for (size_t t = std::max(begin, run.first); t < std::min(end, run.first + run.count); ++t) {
        float* to = po + t * n;
        std::fill_n(to, n, 0.0f);
        for (size_t j = 0; j < n_kernel; ++j) {
          const float* from = token(run, t - run.first + j);
          const float* tap = taps.data() + j * n;
          for (size_t i = 0; i < n && from != nullptr; ++i) to[i] += tap[i] * from[i];
        }
      }
    }
  });
  for (const SequenceRun& run : list) {
    // Only copies towards the start, so this also works if both states are the same.
    for (size_t j = 0; j < n_old; ++j) {
      const float* from = token(run, run.count + j);
      float* to = run.after + j * n;
      if (from == nullptr) {
        std::fill_n(to, n, 0.0f);
      } else if (from != to) {
        std::copy_n(from, n, to);
      }
    }
  }
  return HTP_STATUS_OK;
}

HtpStatus ExecSelectiveScan(const KernelTensorView& x, const KernelTensorView& step, const KernelTensorView& a,
                            const KernelTensorView& b, const KernelTensorView& c, const KernelTensorView& runs,
                            const KernelTensorView& out, const KernelTensorView& states, ThreadPool* pool) {
  if (!IsSelectiveScan(x, step, a, b, c, states, runs) || !AreDense(x, step, a, b, c, runs, out, states) ||
      !IsShape(out, DataType::F32, x.ne[0], x.ne[1])) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = x.ne[0], n_tokens = x.ne[1], n_heads = step.ne[0], d_state = b.ne[0];
  const size_t head_size = n / n_heads, head_state = head_size * d_state;
  const size_t n_groups = b.ne[2] == n_tokens ? b.ne[1] : 1u;
  const size_t group_size = n_heads / n_groups;
  const bool one_keep = a.ne[0] == 1u;
  std::vector<SequenceRun> list;
  if (!ReadRuns(runs, states, n_tokens, list)) return HTP_STATUS_INVAL_PARAMS;

  const float *px = Floats(x), *ps = Floats(step), *pa = Floats(a), *pb = Floats(b), *pc = Floats(c);
  auto* po = static_cast<float*>(out.data);
  const double ns_per_value = one_keep ? 0.4 : 1.5;
  ForHeads(pool, n_heads, head_state, ns_per_value * static_cast<double>(head_state * n_tokens) + 20.0,
           [&](size_t begin, size_t end) {
    std::vector<float> keep(one_keep ? 1u : d_state);
    for (const SequenceRun& run : list) {
      CopyState(run, begin * head_state, end * head_state);
      for (size_t t = run.first; t < run.first + run.count; ++t) {
        for (size_t h = begin; h < end; ++h) {
          const size_t vectors = (t * n_groups + h / group_size) * d_state;
          const float d = Softplus(ps[t * n_heads + h]);
          const float* decay = pa + h * keep.size();
          for (size_t j = 0; j < keep.size(); ++j) keep[j] = FastExp(d * decay[j]);
          for (size_t i = 0; i < head_size; ++i) {
            const size_t at = h * head_size + i;
            po[t * n + at] = VecUpdateState(run.after + at * d_state, keep.data(), one_keep, pb + vectors,
                                            d * px[t * n + at], pc + vectors, d_state);
          }
        }
      }
    }
  });
  return HTP_STATUS_OK;
}

HtpStatus ExecRwkv7Scan(const KernelTensorView& r, const KernelTensorView& w, const KernelTensorView& k,
                        const KernelTensorView& v, const KernelTensorView& ab, const KernelTensorView& runs,
                        const KernelTensorView& out, const KernelTensorView& states, ThreadPool* pool) {
  const size_t size = r.ne[0], n_heads = r.ne[1], n_tokens = r.ne[2];
  if (!IsRwkv7Scan(r, w, k, v, states, runs) || !IsShape(ab, DataType::F32, uint64_t{2} * size, n_heads, n_tokens) ||
      !IsShape(out, DataType::F32, size, n_heads, n_tokens) || !AreDense(r, w, k, v, ab, runs, out, states)) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  std::vector<SequenceRun> list;
  if (!ReadRuns(runs, states, n_tokens, list)) return HTP_STATUS_INVAL_PARAMS;

  const float *pr = Floats(r), *pw = Floats(w), *pk = Floats(k), *pv = Floats(v), *pab = Floats(ab);
  auto* po = static_cast<float*>(out.data);
  const size_t head_state = size * size;
  ForHeads(pool, n_heads, head_state, 0.6 * static_cast<double>(head_state * n_tokens), [&](size_t begin, size_t end) {
    std::vector<float> add(size);
    for (const SequenceRun& run : list) {
      CopyState(run, begin * head_state, end * head_state);
      for (size_t t = run.first; t < run.first + run.count; ++t) {
        for (size_t h = begin; h < end; ++h) {
          const size_t at = (t * n_heads + h) * size;
          const float *key = pk + at, *pa = pab + 2u * at, *pb = pa + size;
          for (size_t i = 0; i < size; ++i) {
            float* state = run.after + h * head_state + i * size;
            const float m = VecDotToF32(DataType::F32, pa, state, size), value = pv[at + i];
            for (size_t j = 0; j < size; ++j) add[j] = value * key[j] + m * pb[j];
            po[at + i] = VecUpdateState(state, pw + at, false, add.data(), 1.0f, pr + at, size);
          }
        }
      }
    }
  });
  return HTP_STATUS_OK;
}

HtpStatus ExecSumRows(const KernelTensorView& x, const KernelTensorView& out, ThreadPool* pool) {
  if (x.dtype != DataType::F32 || out.dtype != DataType::F32 || !AreDense(x, out) || out.ne[0] != 1u ||
      !std::equal(x.ne + 1, x.ne + 4, out.ne + 1)) {
    return HTP_STATUS_INVAL_PARAMS;
  }
  const size_t n = x.ne[0], rows = size_t{x.ne[1]} * x.ne[2] * x.ne[3];
  const float* px = Floats(x);
  auto* po = static_cast<float*>(out.data);
  ParallelFor(pool, rows, MinChunkItems(0.3 * static_cast<double>(n)), [&](size_t begin, size_t end) {
    for (size_t r = begin; r < end; ++r) {
      float lanes[kLanes] = {};
      for (size_t i = 0; i < n; ++i) lanes[i % kLanes] += px[r * n + i];
      po[r] = Sum(lanes);
    }
  });
  return HTP_STATUS_OK;
}

}  // namespace litenpu::core
