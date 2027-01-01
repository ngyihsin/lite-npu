#include "llm/drafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

#include "xpcom/implements.hpp"

namespace litenpu::llm {

namespace {

template <typename Callable>
xpcom::Result Guard(Callable&& run) noexcept {
  try {
    return run();
  } catch (const std::bad_alloc&) {
    return xpcom::Result::ErrOutOfMemory;
  } catch (...) {
    return xpcom::Result::ErrFailure;
  }
}

// Fields that the caller does not know keep their defaults.
template <typename Struct>
bool ReadStruct(const Struct* in, Struct& out) noexcept {
  if (in->struct_size < sizeof(uint32_t)) return false;
  std::memcpy(&out, in, std::min<size_t>(in->struct_size, sizeof(out)));
  return true;
}

bool ReadRequest(const DraftRequest* in, DraftRequest& out) noexcept {
  return ReadStruct(in, out) && (out.tokens.data != nullptr || out.tokens.length == 0u) &&
         (out.out_tokens.data != nullptr || out.out_tokens.length == 0u);
}

class ModelDrafter final : public xpcom::Implements<ModelDrafter, IDrafter, IModelDrafterInternal> {
 public:
  ModelDrafter(IInferenceContext* context, IBatchEvalExt* batch, const DraftTraits& traits, uint32_t target_vocab_size,
               float p_min)
      : context_(context), batch_(batch), traits_(traits), target_vocab_size_(target_vocab_size), p_min_(p_min),
        cached_(traits.max_sequences), logits_(traits.vocab_size) {}

  XPCOM_METHOD_IMPL(xpcom::Result) Draft(DraftRequest* request, uint32_t* out_count) override {
    XPCOM_ENSURE_ARG_POINTER(request);
    XPCOM_ENSURE_ARG_POINTER(out_count);
    *out_count = 0;
    return Guard([&] {
      DraftRequest r{};
      if (!ReadRequest(request, r) || r.seq_id < 0 || static_cast<size_t>(r.seq_id) >= cached_.size()) {
        return xpcom::Result::ErrInvalidArg;
      }
      if (r.tokens.Empty()) return CutTo(r.seq_id, 0);
      const int32_t* end = r.tokens.data + r.tokens.length;
      if (r.out_tokens.Empty() || r.tokens.length > traits_.max_seq_len ||
          std::any_of(r.tokens.data, end, [&](int32_t id) { return !IsToken(id); })) {
        return xpcom::Result::Ok;
      }

      // Only what differs from the last time is new. At least one token, for the logits.
      const std::vector<int32_t>& cached = Cached(r.seq_id);
      const size_t limit = std::min(cached.size(), r.tokens.length - 1u);
      const size_t common = static_cast<size_t>(
          std::mismatch(cached.begin(), cached.begin() + static_cast<std::ptrdiff_t>(limit), r.tokens.data).first -
          cached.begin());
      XPCOM_TRY(CutTo(r.seq_id, common));

      Int32Slice next(r.tokens.data + cached.size(), r.tokens.length - cached.size());
      for (uint32_t n = 0; n < r.out_tokens.length; ++n) {
        const xpcom::Result hr = Eval(r.seq_id, next);
        if (hr == xpcom::Result::ErrOutOfRange) break;  // the context is full
        XPCOM_TRY(hr);
        const auto best = std::max_element(logits_.begin(), logits_.end());
        const auto id = static_cast<int32_t>(best - logits_.begin());
        if (id == traits_.eos_token_id || traits_.tokenizer->IsEndOfGeneration(id)) break;
        if (static_cast<uint32_t>(id) >= target_vocab_size_) break;
        if (p_min_ > 0.0f && !(Probability(*best) >= p_min_)) break;
        r.out_tokens.data[n] = id;
        *out_count = n + 1u;
        next = Int32Slice(&r.out_tokens.data[n], 1);
      }
      return xpcom::Result::Ok;
    });
  }

  XPCOM_METHOD_IMPL(bool) UsesContext(xpcom::ISupports* context) const override {
    const auto identity = [](auto* object) { return xpcom::QueryInterface<xpcom::ISupports>(object); };
    return identity(context).Get() == identity(context_.Get()).Get();
  }

 private:
  bool IsToken(int32_t id) const noexcept { return id >= 0 && static_cast<uint32_t>(id) < traits_.vocab_size; }
  std::vector<int32_t>& Cached(int32_t seq) noexcept { return cached_[static_cast<size_t>(seq)]; }

  // Keeps the first n tokens of a sequence, or none if the context can't go back that far.
  xpcom::Result CutTo(int32_t seq, size_t n) {
    std::vector<int32_t>& cached = Cached(seq);
    if (n == cached.size()) return xpcom::Result::Ok;
    if (n > 0u) {
      const xpcom::Result hr = batch_->SeqRemove(seq, static_cast<int32_t>(n), -1);
      if (hr == xpcom::Result::Ok) cached.resize(n);
      if (hr != xpcom::Result::ErrNotImplemented) return hr;
    }
    XPCOM_TRY(batch_->SeqRemove(seq, -1, -1));
    cached.clear();
    return xpcom::Result::Ok;
  }

  // Nothing changes if this fails.
  xpcom::Result Eval(int32_t seq, Int32Slice tokens) {
    std::vector<int32_t>& cached = Cached(seq);
    cached.reserve(cached.size() + tokens.length);
    const std::vector<int32_t> seqs(tokens.length, seq);
    BatchDesc batch{};
    batch.n_tokens = static_cast<uint32_t>(tokens.length);
    batch.token_ids = tokens.data;
    batch.seq_ids = seqs.data();
    XPCOM_TRY(batch_->EvalBatch(&batch));
    cached.insert(cached.end(), tokens.data, tokens.data + tokens.length);
    return batch_->GetBatchLogits(batch.n_tokens - 1u, MutableFloatSlice(logits_.data(), logits_.size()));
  }

  float Probability(float logit) const noexcept {
    double sum = 0.0;
    for (const float other : logits_) sum += std::exp(static_cast<double>(other) - logit);
    return static_cast<float>(1.0 / sum);
  }

  xpcom::ComPtr<IInferenceContext> context_;
  xpcom::ComPtr<IBatchEvalExt> batch_;
  DraftTraits traits_;
  uint32_t target_vocab_size_;  // the draft model can have more tokens
  float p_min_;
  std::vector<std::vector<int32_t>> cached_;  // what each sequence of the context has
  std::vector<float> logits_;
};

class LookupDrafter final : public xpcom::Implements<LookupDrafter, IDrafter> {
 public:
  LookupDrafter(uint32_t ngram_min, uint32_t ngram_max) noexcept : min_(ngram_min), max_(ngram_max) {}

  XPCOM_METHOD_IMPL(xpcom::Result) Draft(DraftRequest* request, uint32_t* out_count) override {
    XPCOM_ENSURE_ARG_POINTER(request);
    XPCOM_ENSURE_ARG_POINTER(out_count);
    *out_count = 0;
    DraftRequest r{};
    if (!ReadRequest(request, r)) return xpcom::Result::ErrInvalidArg;
    const int32_t* text = r.tokens.data;
    const size_t n = r.tokens.length;
    // The longest match, and the last one of these.
    size_t best_end = 0, best_length = 0;
    for (size_t end = n > 0u ? n - 1u : 0u; end > 0u && best_length < max_; --end) {
      size_t length = 0;
      while (length < max_ && length < end && text[end - 1u - length] == text[n - 1u - length]) ++length;
      if (length > best_length) {
        best_length = length;
        best_end = end;
      }
    }
    if (best_length < min_) return xpcom::Result::Ok;
    const size_t count = std::min(r.out_tokens.length, n - best_end);
    if (count > 0u) std::copy_n(text + best_end, count, r.out_tokens.data);
    *out_count = static_cast<uint32_t>(count);
    return xpcom::Result::Ok;
  }

 private:
  size_t min_;
  size_t max_;
};

// Each token that both models have must have the same text. The larger vocabulary may have more at the end.
bool VocabulariesFit(const DraftTraits& a, const DraftTraits& b) {
  if (a.eos_token_id != b.eos_token_id || a.tokenizer->BosId() != b.tokenizer->BosId()) return false;
  const size_t n = std::min(a.tokenizer->VocabSize(), b.tokenizer->VocabSize());
  for (size_t i = 0; i < n; ++i) {
    const auto id = static_cast<int32_t>(i);
    if (a.tokenizer->TokenToPiece(id, true) != b.tokenizer->TokenToPiece(id, true) ||
        a.tokenizer->IsControlToken(id) != b.tokenizer->IsControlToken(id)) {
      return false;
    }
  }
  return n > 0u;
}

}  // namespace

xpcom::Result CreateModelDrafter(const DraftTraits& target,
                                 IInferenceContext* draft_context,
                                 const ModelDrafterParams* params,
                                 IDrafter** out_drafter) noexcept {
  XPCOM_ENSURE_ARG_POINTER(out_drafter);
  *out_drafter = nullptr;
  XPCOM_ENSURE_ARG_POINTER(draft_context);
  XPCOM_ENSURE_ARG_POINTER(params);
  return Guard([&] {
    ModelDrafterParams p{};
    if (!ReadStruct(params, p) || !(p.p_min >= 0.0f && p.p_min <= 1.0f)) return xpcom::Result::ErrInvalidArg;
    auto internal = xpcom::QueryInterface<IDraftTraitsInternal>(draft_context);
    auto batch = xpcom::QueryInterface<IBatchEvalExt>(draft_context);
    if (!internal || !batch) return xpcom::Result::ErrInvalidArg;  // not a context of this library
    DraftTraits draft{};
    internal->GetDraftTraits(&draft);
    if (!draft.can_go_back) return xpcom::Result::ErrNotImplemented;
    if (!VocabulariesFit(target, draft)) return xpcom::Result::ErrInvalidArg;
    auto drafter = xpcom::MakeCom<ModelDrafter>(draft_context, batch.Get(), draft, target.vocab_size, p.p_min);
    XPCOM_TRY(draft_context->ResetKvCache());
    return drafter->QueryInterface(xpcom::InterfaceId<IDrafter>(), reinterpret_cast<void**>(out_drafter));
  });
}

xpcom::Result CreateLookupDrafter(const LookupDrafterParams* params, IDrafter** out_drafter) noexcept {
  XPCOM_ENSURE_ARG_POINTER(out_drafter);
  *out_drafter = nullptr;
  XPCOM_ENSURE_ARG_POINTER(params);
  return Guard([&] {
    LookupDrafterParams p{};
    if (!ReadStruct(params, p) || p.ngram_min == 0u || p.ngram_max < p.ngram_min) return xpcom::Result::ErrInvalidArg;
    return xpcom::MakeCom<LookupDrafter>(p.ngram_min, p.ngram_max)
        ->QueryInterface(xpcom::InterfaceId<IDrafter>(), reinterpret_cast<void**>(out_drafter));
  });
}

}  // namespace litenpu::llm
