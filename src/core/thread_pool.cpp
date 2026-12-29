#include "core/thread_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace litenpu::core {

namespace {

thread_local const ThreadPool* t_active_pool = nullptr;

std::atomic<ThreadPool::ThreadStartHook> g_thread_start_hook{nullptr};

// A model step is a long run of short ops, so the next dispatch usually arrives within a few
// microseconds. Polling this long avoids a sleep/wake round trip (tens of microseconds) per op.
constexpr std::chrono::microseconds kSpinTime{50};

inline void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
  __asm__ __volatile__("yield");
#else
  std::this_thread::yield();
#endif
}

template <typename Ready>
inline void SpinUntil(Ready&& ready) noexcept {
  const auto deadline = std::chrono::steady_clock::now() + kSpinTime;
  do {
    for (int i = 0; i < 32; ++i) {
      if (ready()) return;
      CpuRelax();
    }
  } while (std::chrono::steady_clock::now() < deadline);
}

inline void ComputeChunkRange(size_t total,
                              size_t n_chunks,
                              size_t chunk_idx,
                              size_t& out_begin,
                              size_t& out_end) noexcept {
  const size_t base = total / n_chunks;
  const size_t rem = total % n_chunks;
  out_begin = chunk_idx * base + std::min(chunk_idx, rem);
  out_end = out_begin + base + (chunk_idx < rem ? 1u : 0u);
}

}  // namespace

uint32_t ThreadPool::ResolveThreadCount(uint32_t requested) noexcept {
  if (requested > 0u) {
    return std::min<uint32_t>(requested, 64u);
  }
#if defined(_MSC_VER)
  char* env = nullptr;
  size_t env_len = 0;
  if (_dupenv_s(&env, &env_len, "LITENPU_THREADS") == 0 && env != nullptr) {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(env, &end, 10);
    const bool valid = (end != env && parsed >= 1ul && parsed <= 64ul);
    std::free(env);
    if (valid) {
      return static_cast<uint32_t>(parsed);
    }
  }
#else
  if (const char* env = std::getenv("LITENPU_THREADS"); env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(env, &end, 10);
    if (end != env && parsed >= 1ul && parsed <= 64ul) {
      return static_cast<uint32_t>(parsed);
    }
  }
#endif
  const unsigned int hw = std::thread::hardware_concurrency();
  if (hw == 0u) {
    return 1u;
  }
  return std::min<uint32_t>(static_cast<uint32_t>(hw), 64u);
}

ThreadPool::ThreadPool(uint32_t num_threads)
    : num_threads_(ResolveThreadCount(num_threads)) {}

ThreadPool::~ThreadPool() {
  std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
  StopWorkersLocked();
}

void ThreadPool::SetNumThreads(uint32_t num_threads) {
  const uint32_t resolved = ResolveThreadCount(num_threads);
  std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
  if (resolved == num_threads_.load(std::memory_order_relaxed)) {
    return;
  }
  StopWorkersLocked();
  num_threads_.store(resolved, std::memory_order_relaxed);
}

void ThreadPool::SetThreadStartHookForTesting(ThreadStartHook hook) noexcept {
  g_thread_start_hook.store(hook);
}

void ThreadPool::EnsureWorkersStartedLocked() noexcept {
  const uint32_t n = num_threads_.load(std::memory_order_relaxed);
  if (n <= 1u || !workers_.empty()) {
    return;
  }
  uint64_t init_gen = 0;
  {
    std::lock_guard<std::mutex> lk(work_mutex_);
    stop_ = false;
    init_gen = generation_;
  }
  // Spinning only helps when every thread can have its own core.
  spin_before_sleep_ = n <= std::thread::hardware_concurrency();
  try {
    workers_.reserve(n - 1u);
    for (uint32_t id = 1u; id < n; ++id) {
      if (const ThreadStartHook hook = g_thread_start_hook.load()) hook(id);
      workers_.emplace_back(&ThreadPool::WorkerLoop, this, id, init_gen);
    }
  } catch (...) {
    // Thread or memory limit reached. Workers 1..workers_.size() are running; the caller sizes the
    // dispatch from that count, so continue with fewer threads instead of failing the op.
  }
}

void ThreadPool::StopWorkersLocked() {
  if (workers_.empty()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lk(work_mutex_);
    stop_ = true;
  }
  work_cv_.notify_all();
  for (std::thread& t : workers_) {
    if (t.joinable()) {
      t.join();
    }
  }
  workers_.clear();
}

void ThreadPool::RecordException() noexcept {
  std::lock_guard<std::mutex> lk(work_mutex_);
  if (!first_exception_) first_exception_ = std::current_exception();
}

void ThreadPool::WorkerLoop(uint32_t worker_id, uint64_t initial_gen) {
  const ThreadPool* prev_pool = t_active_pool;
  t_active_pool = this;
  uint64_t seen_gen = initial_gen;

  while (true) {
    ParallelForFn fn = nullptr;
    void* ctx = nullptr;
    size_t begin = 0;
    size_t end = 0;
    bool has_work = false;

    if (spin_before_sleep_) {
      SpinUntil([&]() { return stop_.load() || generation_.load() != seen_gen; });
    }
    {
      std::unique_lock<std::mutex> lk(work_mutex_);
      work_cv_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
      if (stop_) {
        break;
      }
      seen_gen = generation_;
      if (static_cast<size_t>(worker_id) < task_chunks_) {
        fn = task_fn_;
        ctx = task_ctx_;
        ComputeChunkRange(task_total_, task_chunks_, worker_id, begin, end);
        has_work = true;
      }
    }

    if (has_work) {
      try {
        fn(ctx, begin, end);
      } catch (...) {
        RecordException();
      }
      std::lock_guard<std::mutex> lk(work_mutex_);
      --pending_workers_;
      if (pending_workers_ == 0u) {
        done_cv_.notify_one();
      }
    }
  }

  t_active_pool = prev_pool;
}

void ThreadPool::ParallelForRaw(size_t total,
                                size_t min_chunk,
                                ParallelForFn fn,
                                void* ctx) {
  if (total == 0u || fn == nullptr) return;
  const size_t safe_min_chunk = std::max<size_t>(min_chunk, 1u);

  // Prevent nested deadlock if called re-entrantly from either a worker or chunk 0 on the caller.
  if (t_active_pool == this) {
    fn(ctx, 0u, total);
    return;
  }

  std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
  const uint32_t n = num_threads_.load(std::memory_order_relaxed);
  if (n <= 1u || total < safe_min_chunk * 2u) {
    fn(ctx, 0u, total);
    return;
  }

  const size_t max_chunks = (total + safe_min_chunk - 1u) / safe_min_chunk;
  if (max_chunks > 1u) {
    EnsureWorkersStartedLocked();
  }
  // Count the workers that really exist: fewer than NumThreads() - 1 if some failed to start.
  const size_t n_chunks = std::min<size_t>(workers_.size() + 1u, max_chunks);
  if (n_chunks <= 1u) {
    fn(ctx, 0u, total);
    return;
  }

  {
    std::lock_guard<std::mutex> lk(work_mutex_);
    task_fn_ = fn;
    task_ctx_ = ctx;
    task_total_ = total;
    task_chunks_ = n_chunks;
    pending_workers_ = n_chunks - 1u;
    first_exception_ = nullptr;
    ++generation_;
  }
  work_cv_.notify_all();

  size_t begin0 = 0;
  size_t end0 = 0;
  ComputeChunkRange(total, n_chunks, 0u, begin0, end0);
  struct ActivePoolGuard {
    const ThreadPool* prev;
    explicit ActivePoolGuard(const ThreadPool* cur) noexcept : prev(t_active_pool) {
      t_active_pool = cur;
    }
    ~ActivePoolGuard() noexcept { t_active_pool = prev; }
  };
  {
    ActivePoolGuard guard(this);
    try {
      fn(ctx, begin0, end0);
    } catch (...) {
      RecordException();
    }
  }

  // Workers use ctx, which lives on the caller's stack: always wait before returning or throwing.
  if (spin_before_sleep_) {
    SpinUntil([&]() { return pending_workers_.load() == 0u; });
  }
  std::exception_ptr error;
  {
    std::unique_lock<std::mutex> lk(work_mutex_);
    done_cv_.wait(lk, [&]() { return pending_workers_ == 0u; });
    error = std::exchange(first_exception_, nullptr);
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

}  // namespace litenpu::core
