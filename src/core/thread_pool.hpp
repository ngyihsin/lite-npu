#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace litenpu::core {

// Lightweight, reusable worker thread pool owned by each backend device/simulator instance.
// Lazily spawns worker threads on the first multi-threaded dispatch and joins them deterministically
// in ~ThreadPool() so dynamic backend plugins unload cleanly without static-destructor deadlocks.
//
// If the OS refuses to start some (or all) workers, dispatches run on the threads that did start,
// down to the calling thread alone. An exception thrown by any chunk is rethrown on the calling
// thread after every chunk has finished, so the callable never outlives the dispatch.
class ThreadPool {
 public:
  // num_threads == 0 uses LITENPU_THREADS env var if valid, else hardware_concurrency().
  explicit ThreadPool(uint32_t num_threads = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  static uint32_t ResolveThreadCount(uint32_t requested) noexcept;

  uint32_t NumThreads() const noexcept {
    return num_threads_.load(std::memory_order_relaxed);
  }

  // Changes the configured thread count (restarts workers lazily on next parallel dispatch).
  void SetNumThreads(uint32_t num_threads);

  // Called before each worker thread is started; may throw to simulate thread creation failure.
  // Pass nullptr to remove it. Tests only.
  using ThreadStartHook = void (*)(uint32_t worker_id);
  static void SetThreadStartHookForTesting(ThreadStartHook hook) noexcept;

  using ParallelForFn = void (*)(void* ctx, size_t begin, size_t end);

  // Splits [0, total) across up to NumThreads() threads (calling thread executes chunk 0).
  // If total < min_chunk * 2 or NumThreads() <= 1, executes inline with zero synchronization.
  void ParallelForRaw(size_t total, size_t min_chunk, ParallelForFn fn, void* ctx);

  template <typename Fn>
  void ParallelFor(size_t total, size_t min_chunk, Fn&& fn) {
    if (total == 0) return;
    if (NumThreads() <= 1u || total < min_chunk * 2u) {
      fn(0u, total);
      return;
    }
    using DecayedFn = std::remove_reference_t<Fn>;
    auto trampoline = [](void* ctx, size_t b, size_t e) {
      (*static_cast<DecayedFn*>(ctx))(b, e);
    };
    ParallelForRaw(total, min_chunk, trampoline, &fn);
  }

 private:
  void EnsureWorkersStartedLocked() noexcept;
  void StopWorkersLocked();
  void WorkerLoop(uint32_t worker_id, uint64_t initial_gen);
  void RecordException() noexcept;

  std::atomic<uint32_t> num_threads_{1u};

  std::mutex dispatch_mutex_;
  std::mutex work_mutex_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;

  // stop_, generation_ and pending_workers_ are written under work_mutex_. They are atomic so that
  // waiting threads can poll them briefly before sleeping on a condition variable.
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> generation_{0};
  bool spin_before_sleep_ = false;
  ParallelForFn task_fn_ = nullptr;
  void* task_ctx_ = nullptr;
  size_t task_total_ = 0;
  size_t task_chunks_ = 0;
  std::atomic<size_t> pending_workers_{0};
  std::exception_ptr first_exception_;

  std::vector<std::thread> workers_;
};

// Convenience helper that executes inline when pool == nullptr.
template <typename Fn>
inline void ParallelFor(ThreadPool* pool, size_t total, size_t min_chunk, Fn&& fn) {
  if (total == 0) return;
  if (pool == nullptr) {
    fn(0u, total);
    return;
  }
  pool->ParallelFor(total, min_chunk, std::forward<Fn>(fn));
}

}  // namespace litenpu::core
