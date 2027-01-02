// Generates several replies at once, with one context.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "litenpu/sdk.hpp"
#include "server/text_stream.hpp"

namespace litenpu::server {

enum class FinishReason { None, Stop, Length, Error };

struct ReplyStats {
  uint32_t prompt_tokens = 0;
  uint32_t cached_tokens = 0;  // of them, those that were still in the cache
  uint32_t generated_tokens = 0;
  double prompt_ms = 0.0;
  double generation_ms = 0.0;
};

// A token of a reply.
struct TokenInfo {
  int32_t id = 0;
  float logprob = 0.0f;                        // before the samplers; only if asked for
  std::vector<std::pair<int32_t, float>> top;  // the most likely tokens, with theirs
};

// A part of a reply.
struct ReplyEvent {
  size_t choice = 0;
  std::string text;
  std::vector<TokenInfo> tokens;  // only if asked for, and then all of them without delay, while text may be held back
  FinishReason finish = FinishReason::None;  // otherwise this is the last event of the choice, and has the stats
  ReplyStats stats;
  // For FinishReason::Error, which ends all choices.
  const char* error = "";
  const char* detail = "";
};

// Brings the replies of one request from the scheduler to the thread that sends them.
class ReplyChannel {
 public:
  void Push(ReplyEvent event) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      events_.push_back(std::move(event));
    }
    ready_.notify_one();
  }
  // Ends the request with an error. The texts must be literals, so that this also works without free memory.
  void Abort(const char* error, const char* detail = "") noexcept;

  // False if nothing came in this time. Events before an error are still delivered.
  bool WaitFor(ReplyEvent& out, std::chrono::milliseconds time);

  // Tells the scheduler that nobody wants the rest.
  void Cancel() noexcept;
  bool IsCancelled() const noexcept;

 private:
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<ReplyEvent> events_;
  const char* error_ = nullptr;
  const char* detail_ = "";
  bool cancelled_ = false;
};

// A text to continue.
struct Job {
  std::vector<int32_t> prompt;  // not empty, only valid tokens, and not longer than Scheduler::SlotTokens
  uint32_t max_tokens = std::numeric_limits<uint32_t>::max();
  std::vector<std::string> stops;
  bool reuse_cache = true;
  xpcom::ComPtr<ISampler> sampler;  // has accepted the prompt already
  xpcom::ComPtr<ISampler> grammar;  // limits the reply; can be null
  bool with_tokens = false;         // events tell the tokens
  int top_logprobs = -1;            // with their probabilities, and those of as many others; < 0 = without
  size_t choice = 0;
  std::shared_ptr<ReplyChannel> channel;
};

struct SchedulerOptions {
  uint32_t slots = 4;            // how many replies can be generated at once
  uint32_t slot_tokens = 4096;   // how long each text can get, with its reply
  uint32_t batch_tokens = 512;   // most tokens to evaluate at once
  size_t max_waiting = 64;       // jobs that wait for a slot
  DataType k_cache_type = DataType::F16;
  DataType v_cache_type = DataType::F16;
  bool small_window_cache = false;
};

// One thread owns the context. In each step it evaluates one token for every running reply, and fills the rest of the
// batch with parts of waiting prompts. Each slot has its own sequence and an equal part of the cache, so replies can't
// take room from each other. The text of a finished job stays in the cache until its slot is used again.
class Scheduler {
 public:
  // Null and the reason if the model can't be used.
  static std::unique_ptr<Scheduler> Create(IModel* model, const SchedulerOptions& options, std::string& error);
  ~Scheduler() { Stop(); }
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  enum class SubmitResult { Ok, Full, Stopped };
  // Takes all of the jobs or none.
  SubmitResult Submit(std::vector<Job> jobs);

  // Submit would not take a job now. This is cheap, so ask before the work of reading a request.
  bool IsFull();

  // Ends all jobs with an error. Submit does not take others after that.
  void Stop() noexcept;

  uint32_t SlotTokens() const noexcept { return options_.slot_tokens; }
  // The most jobs that can be submitted at once.
  size_t Capacity() const noexcept { return options_.max_waiting + options_.slots; }

 private:
  using Clock = std::chrono::steady_clock;

  struct Slot {
    bool active = false;
    Job job;
    TextStream text;
    std::vector<int32_t> cached;  // what the sequence has
    bool generating = false;      // the whole prompt is evaluated, and next is the token to evaluate
    int32_t next = 0;
    uint32_t generated = 0;
    int64_t output = -1;    // the index of its logits in the batch
    size_t added = 0;       // tokens in the batch
    uint64_t order = 0;     // of the start of the last job
    uint32_t reused = 0;
    Clock::time_point started, first_token;
  };

  Scheduler(const SchedulerOptions& options) : options_(options), slots_(options.slots) {}
  xpcom::Result Init(IModel* model, std::string& error);

  void Run() noexcept;
  void DropUnwanted();  // needs the lock
  void Start(Job job);
  void Step();
  void AddToBatch(size_t seq, int32_t token, bool output);
  void SampleToken(Slot& slot);
  xpcom::Result PickToken(Slot& slot, TokenInfo& out);
  xpcom::Result ApplySampler(Slot& slot, TokenCandidates& c, int32_t& out_id);
  void AddLogprobs(TokenInfo& token, int n_top);
  void Finish(Slot& slot, ReplyEvent event, FinishReason reason);  // event has the last part
  void Release(Slot& slot) noexcept;
  void Fail(const char* error, const char* detail) noexcept;  // ends all running jobs

  const SchedulerOptions options_;
  xpcom::ComPtr<IModel> model_;
  xpcom::ComPtr<IInferenceContext> context_;
  xpcom::ComPtr<IBatchEvalExt> eval_;
  std::vector<uint32_t> token_flags_;

  // Only used by the thread.
  std::vector<Slot> slots_;
  sdk::Batch batch_;
  std::vector<float> logits_;
  std::vector<TokenCandidate> candidates_;
  uint64_t order_ = 0;

  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Job> waiting_;
  size_t active_ = 0;  // slots in use
  bool stopping_ = false;
  std::thread thread_;
};

}  // namespace litenpu::server
