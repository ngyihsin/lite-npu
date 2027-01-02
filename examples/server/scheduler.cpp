#include "server/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <new>

namespace litenpu::server {

void ReplyChannel::Abort(const char* error, const char* detail) noexcept {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (error_ == nullptr) {
      error_ = error;
      detail_ = detail;
    }
  }
  ready_.notify_one();
}

bool ReplyChannel::WaitFor(ReplyEvent& out, std::chrono::milliseconds time) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!ready_.wait_for(lock, time, [&] { return !events_.empty() || error_ != nullptr; })) return false;
  if (!events_.empty()) {
    out = std::move(events_.front());
    events_.pop_front();
    return true;
  }
  out = ReplyEvent{};
  out.finish = FinishReason::Error;
  out.error = error_;
  out.detail = detail_;
  return true;
}

void ReplyChannel::Cancel() noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  cancelled_ = true;
}

bool ReplyChannel::IsCancelled() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return cancelled_;
}

std::unique_ptr<Scheduler> Scheduler::Create(IModel* model, const SchedulerOptions& options, std::string& error) {
  std::unique_ptr<Scheduler> scheduler;
  if (options.slots == 0u || options.slots > 1024u || options.slot_tokens < 2u || options.batch_tokens == 0u ||
      uint64_t{options.slots} * options.slot_tokens > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    error = "the number of slots, their size or the batch size is out of range";
    return scheduler;
  }
  scheduler.reset(new Scheduler(options));
  const xpcom::Result hr = scheduler->Init(model, error);
  if (xpcom::Failed(hr)) {
    if (error.empty()) error = xpcom::ResultToString(hr);
    scheduler.reset();
    return scheduler;
  }
  scheduler->thread_ = std::thread([s = scheduler.get()] { s->Run(); });
  return scheduler;
}

xpcom::Result Scheduler::Init(IModel* model, std::string& error) {
  XPCOM_ENSURE_ARG_POINTER(model);
  model_ = xpcom::ComPtr<IModel>(model);
  ContextExParams params{};
  params.max_seq_len = options_.slots * options_.slot_tokens;
  params.max_sequences = options_.slots;
  params.max_sequence_tokens = options_.slot_tokens;
  params.k_cache_type = options_.k_cache_type;
  params.v_cache_type = options_.v_cache_type;
  params.small_window_cache = options_.small_window_cache ? 1u : 0u;
  params.enable_profiling = 0;
  xpcom::Result hr = xpcom::Result::Ok;
  context_ = sdk::CreateContextEx(model, params, &hr);
  if (hr == xpcom::Result::ErrInvalidArg) error = "the model can't use this cache type";
  if (hr == xpcom::Result::ErrOutOfMemory) error = "not enough memory for the cache; use a smaller --ctx-size";
  XPCOM_TRY(hr);
  eval_ = xpcom::QueryInterface<IBatchEvalExt>(context_.Get(), &hr);
  XPCOM_TRY(hr);

  ModelInfo info{};
  XPCOM_TRY(model->GetModelInfo(&info));
  auto vocabulary = xpcom::QueryInterface<IVocabularyExt>(model, &hr);
  XPCOM_TRY(hr);
  token_flags_.resize(info.vocab_size);
  for (uint32_t id = 0; id < info.vocab_size; ++id) {
    // The model can have more logits than there are tokens.
    if (xpcom::Failed(vocabulary->GetTokenFlags(static_cast<int32_t>(id), &token_flags_[id]))) {
      token_flags_[id] = kTokenHidden;
    }
  }
  logits_.resize(info.vocab_size);
  candidates_.resize(info.vocab_size);

  // This finds models that can't generate text, and makes the first request faster.
  batch_.Add(0, 0, true);
  BatchDesc warm_up = batch_.Get();
  hr = eval_->EvalBatch(&warm_up);
  if (hr == xpcom::Result::ErrNotImplemented) error = "the model does not generate text";
  XPCOM_TRY(hr);
  return eval_->SeqRemove(0, -1, -1);
}

void Scheduler::DropUnwanted() {
  // Those that are not wanted any more must not keep others out.
  waiting_.erase(std::remove_if(waiting_.begin(), waiting_.end(), [](const Job& j) { return j.channel->IsCancelled(); }),
                 waiting_.end());
}

bool Scheduler::IsFull() {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (active_ + waiting_.size() < Capacity()) return false;
  DropUnwanted();
  return active_ + waiting_.size() >= Capacity();
}

Scheduler::SubmitResult Scheduler::Submit(std::vector<Job> jobs) {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) return SubmitResult::Stopped;
    DropUnwanted();
    if (active_ + waiting_.size() + jobs.size() > Capacity()) return SubmitResult::Full;
    const size_t before = waiting_.size();
    try {
      for (Job& job : jobs) waiting_.push_back(std::move(job));
    } catch (...) {
      waiting_.resize(before);
      throw;
    }
  }
  wake_.notify_one();
  return SubmitResult::Ok;
}

void Scheduler::Stop() noexcept {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_one();
  if (thread_.joinable()) thread_.join();
}

void Scheduler::Run() noexcept {
  for (;;) {
    try {
      for (;;) {
        Job job;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          wake_.wait(lock, [&] { return stopping_ || !waiting_.empty() || active_ > 0u; });
          if (stopping_ || waiting_.empty() || active_ == slots_.size()) break;
          job = std::move(waiting_.front());
          waiting_.pop_front();
          if (job.channel->IsCancelled()) continue;
          ++active_;
        }
        Start(std::move(job));
      }
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) break;
      }
      Step();
    } catch (const std::bad_alloc&) {
      Fail("the server is out of memory", "");
    } catch (...) {
      Fail("internal error", "");
    }
  }
  Fail("the server is stopping", "");
  const std::lock_guard<std::mutex> lock(mutex_);
  for (Job& job : waiting_) job.channel->Abort("the server is stopping");
  waiting_.clear();
}

void Scheduler::Start(Job job) {
  // The slot with the longest common start, or else the one that was not used for the longest time. At least one token
  // has to be evaluated, to have logits.
  size_t best = slots_.size();
  size_t best_common = 0;
  for (size_t i = 0; i < slots_.size(); ++i) {
    const Slot& s = slots_[i];
    if (s.active) continue;
    const size_t limit = job.reuse_cache ? std::min(s.cached.size(), job.prompt.size() - 1u) : 0u;
    size_t common = 0;
    while (common < limit && s.cached[common] == job.prompt[common]) ++common;
    if (best == slots_.size() || common > best_common || (common == best_common && s.order < slots_[best].order)) {
      best = i;
      best_common = common;
    }
  }
  Slot& slot = slots_[best];
  slot.active = true;  // first, so that the slot is released whatever fails
  slot.job = std::move(job);
  slot.order = ++order_;
  slot.generating = false;
  slot.generated = 0;
  slot.started = slot.first_token = Clock::now();
  slot.text = TextStream(std::move(slot.job.stops));

  const auto seq = static_cast<int32_t>(best);
  if (best_common < slot.cached.size()) {
    // Some models can't go back to any place in their text. Then it is evaluated again.
    if (best_common == 0u || xpcom::Failed(eval_->SeqRemove(seq, static_cast<int32_t>(best_common), -1))) {
      best_common = 0;
      const xpcom::Result hr = eval_->SeqRemove(seq, -1, -1);
      if (xpcom::Failed(hr)) {
        slot.job.channel->Abort("cannot clear the cache", xpcom::ResultToString(hr));
        Release(slot);
        return;
      }
    }
    slot.cached.resize(best_common);
  }
  slot.reused = static_cast<uint32_t>(best_common);
}

void Scheduler::AddToBatch(size_t seq, int32_t token, bool output) {
  const uint32_t index = batch_.Add(token, static_cast<int32_t>(seq), output);
  ++slots_[seq].added;
  if (output) slots_[seq].output = index;
}

void Scheduler::Step() {
  batch_.Clear();
  for (size_t i = 0; i < slots_.size(); ++i) {
    Slot& s = slots_[i];
    s.added = 0;
    s.output = -1;
    if (s.active && s.job.channel->IsCancelled()) Release(s);
    if (s.active && s.generating) AddToBatch(i, s.next, true);
  }
  // Older prompts go first. There is always room for a part of one.
  std::vector<size_t> prompts;
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].active && !slots_[i].generating) prompts.push_back(i);
  }
  std::sort(prompts.begin(), prompts.end(), [&](size_t a, size_t b) { return slots_[a].order < slots_[b].order; });
  const size_t limit = std::max<size_t>(options_.batch_tokens, batch_.Size() + 1u);
  for (const size_t i : prompts) {
    const std::vector<int32_t>& prompt = slots_[i].job.prompt;
    for (size_t k = slots_[i].cached.size(); k < prompt.size() && batch_.Size() < limit; ++k) {
      AddToBatch(i, prompt[k], k + 1u == prompt.size());
    }
  }
  if (batch_.Size() == 0u) return;

  for (Slot& s : slots_) s.cached.reserve(s.cached.size() + s.added);  // so that nothing fails after the evaluation
  BatchDesc desc = batch_.Get();
  const xpcom::Result hr = eval_->EvalBatch(&desc);
  for (Slot& s : slots_) {
    if (s.added == 0u) continue;
    if (xpcom::Failed(hr)) {  // the cache is as before
      s.job.channel->Abort("the evaluation failed", xpcom::ResultToString(hr));
      Release(s);
    } else if (s.generating) {
      s.cached.push_back(s.next);
    } else {
      const auto first = s.job.prompt.begin() + static_cast<std::ptrdiff_t>(s.cached.size());
      s.cached.insert(s.cached.end(), first, first + static_cast<std::ptrdiff_t>(s.added));
    }
  }
  if (xpcom::Failed(hr)) return;
  for (Slot& s : slots_) {
    if (s.active && s.output >= 0) SampleToken(s);
  }
}

xpcom::Result Scheduler::ApplySampler(Slot& slot, TokenCandidates& c, int32_t& out_id) {
  XPCOM_TRY(slot.job.sampler->Apply(&c));
  if (c.selected < 0 || static_cast<size_t>(c.selected) >= c.size) return xpcom::Result::ErrNotFound;
  out_id = c.data[c.selected].id;
  return out_id < 0 || static_cast<size_t>(out_id) >= token_flags_.size() ? xpcom::Result::ErrOutOfRange : xpcom::Result::Ok;
}

xpcom::Result Scheduler::PickToken(Slot& slot, TokenInfo& out) {
  XPCOM_TRY(eval_->GetBatchLogits(static_cast<uint32_t>(slot.output), MutableFloatSlice(logits_.data(), logits_.size())));
  const auto all = [&] {
    for (size_t i = 0; i < logits_.size(); ++i) candidates_[i] = {static_cast<int32_t>(i), logits_[i], 0.0f};
    TokenCandidates c{};
    c.data = candidates_.data();
    c.size = candidates_.size();
    return c;
  };
  TokenCandidates c = all();
  XPCOM_TRY(ApplySampler(slot, c, out.id));
  if (ISampler* grammar = slot.job.grammar.Get()) {
    // As in GenerateEx: a grammar is slow for a whole vocabulary, so first it only checks the token that was picked.
    static constexpr float kNever = -std::numeric_limits<float>::infinity();
    TokenCandidate picked{out.id, 0.0f, 0.0f};
    TokenCandidates one{};
    one.data = &picked;
    one.size = 1;
    XPCOM_TRY(grammar->Apply(&one));
    if (one.size == 0u || !(picked.logit > kNever)) {
      c = all();
      XPCOM_TRY(grammar->Apply(&c));
      c.size = static_cast<size_t>(std::remove_if(c.data, c.data + c.size, [](const TokenCandidate& t) { return !(t.logit > kNever); }) -
                                   c.data);
      if (c.size == 0u) return xpcom::Result::ErrNotFound;
      XPCOM_TRY(ApplySampler(slot, c, out.id));
    }
    XPCOM_TRY(grammar->Accept(out.id));
  }
  if (slot.job.top_logprobs >= 0) AddLogprobs(out, slot.job.top_logprobs);
  return slot.job.sampler->Accept(out.id);
}

void Scheduler::AddLogprobs(TokenInfo& token, int n_top) {
  const float highest = *std::max_element(logits_.begin(), logits_.end());
  double sum = 0.0;
  for (const float logit : logits_) sum += std::exp(static_cast<double>(logit - highest));
  const auto logprob = [&](size_t id) {
    return static_cast<float>(static_cast<double>(logits_[id] - highest) - std::log(sum));
  };
  token.logprob = logprob(static_cast<size_t>(token.id));
  for (size_t i = 0; i < logits_.size(); ++i) candidates_[i] = {static_cast<int32_t>(i), logits_[i], 0.0f};
  const auto n = static_cast<std::ptrdiff_t>(std::min(static_cast<size_t>(n_top), candidates_.size()));
  std::partial_sort(candidates_.begin(), candidates_.begin() + n, candidates_.end(),
                    [](const TokenCandidate& a, const TokenCandidate& b) { return a.logit > b.logit; });
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    const int32_t id = candidates_[static_cast<size_t>(i)].id;
    token.top.emplace_back(id, logprob(static_cast<size_t>(id)));
  }
}

void Scheduler::SampleToken(Slot& slot) {
  if (!slot.generating) slot.first_token = Clock::now();
  ReplyEvent event;
  event.choice = slot.job.choice;
  if (slot.job.max_tokens == 0u) return Finish(slot, std::move(event), FinishReason::Length);
  TokenInfo token;
  const xpcom::Result hr = PickToken(slot, token);
  if (xpcom::Failed(hr)) {  // the others can go on
    slot.job.channel->Abort("cannot choose a token", xpcom::ResultToString(hr));
    return Release(slot);
  }
  const int32_t id = token.id;
  const uint32_t flags = token_flags_[static_cast<size_t>(id)];
  if ((flags & kTokenEndsReply) != 0u) return Finish(slot, std::move(event), FinishReason::Stop);
  ++slot.generated;
  if ((flags & kTokenHidden) == 0u) {
    xpcom::ComPtr<xpcom::IBuffer> piece;
    if (xpcom::Succeeded(model_->TokenToPiece(id, piece.Put()))) event.text = slot.text.Append(piece->ToString());
  }
  if (slot.job.with_tokens) event.tokens.push_back(std::move(token));
  if (slot.text.Stopped()) return Finish(slot, std::move(event), FinishReason::Stop);
  // The last token can be picked without room to evaluate it.
  if (slot.generated >= slot.job.max_tokens || slot.cached.size() >= options_.slot_tokens) {
    return Finish(slot, std::move(event), FinishReason::Length);
  }
  slot.next = id;
  slot.generating = true;
  if (!event.text.empty() || !event.tokens.empty()) slot.job.channel->Push(std::move(event));
}

void Scheduler::Finish(Slot& slot, ReplyEvent event, FinishReason reason) {
  event.text += slot.text.Finish();
  event.finish = reason;
  event.stats.prompt_tokens = static_cast<uint32_t>(slot.job.prompt.size());
  event.stats.cached_tokens = slot.reused;
  event.stats.generated_tokens = slot.generated;
  const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
  event.stats.prompt_ms = ms(slot.first_token - slot.started);
  event.stats.generation_ms = ms(Clock::now() - slot.first_token);
  slot.job.channel->Push(std::move(event));
  Release(slot);
}

void Scheduler::Release(Slot& slot) noexcept {
  slot.active = false;
  slot.generating = false;
  slot.job = Job{};
  const std::lock_guard<std::mutex> lock(mutex_);
  --active_;
}

void Scheduler::Fail(const char* error, const char* detail) noexcept {
  for (Slot& s : slots_) {
    if (!s.active) continue;
    s.job.channel->Abort(error, detail);
    Release(s);
  }
}

}  // namespace litenpu::server
