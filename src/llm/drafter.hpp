#pragma once

#include <cstdint>

#include "litenpu.hpp"
#include "llm/tokenizer.hpp"

namespace litenpu::llm {

// What a drafter has to know about the model of a context, or about the target.
struct DraftTraits {
  const GgufTokenizer* tokenizer = nullptr;  // as long as the context or the model exists
  uint32_t vocab_size = 0;
  int32_t eos_token_id = -1;
  bool can_go_back = false;  // false for encoders and recurrent models
  // Only of contexts.
  uint32_t max_seq_len = 0;
  uint32_t max_sequences = 0;
};

// Not part of the ABI: only for objects of this library. The contexts have it.
struct IDraftTraitsInternal : public xpcom::ISupports {
  XPCOM_DECLARE_INTERFACE(IDraftTraitsInternal, xpcom::ISupports, "4b0f6a52-6d0e-4b0c-9a55-3f6f0b2f7c11")
  XPCOM_METHOD(void) GetDraftTraits(DraftTraits* out_traits) const = 0;
};

// Not part of the ABI either. The drafters with a model have it.
struct IModelDrafterInternal : public xpcom::ISupports {
  XPCOM_DECLARE_INTERFACE(IModelDrafterInternal, xpcom::ISupports, "d2a7c9be-17f4-4e8e-8f0d-5d1c7e1b9a42")
  XPCOM_METHOD(bool) UsesContext(xpcom::ISupports* context) const = 0;
};

// See IDrafterFactoryExt.
xpcom::Result CreateModelDrafter(const DraftTraits& target,
                                 IInferenceContext* draft_context,
                                 const ModelDrafterParams* params,
                                 IDrafter** out_drafter) noexcept;
xpcom::Result CreateLookupDrafter(const LookupDrafterParams* params, IDrafter** out_drafter) noexcept;

// How many tokens to draft next. Goes up if all drafted tokens were right, and down slowly otherwise. It does not look at
// the time, so that a run can be repeated.
class DraftLength {
 public:
  DraftLength(uint32_t min, uint32_t max, bool adaptive) noexcept
      : min_(min > 0u ? min : 1u), max_(max), adaptive_(adaptive), now_(max) {}

  uint32_t Get() const noexcept { return now_; }

  void Update(uint32_t drafted, uint32_t accepted) noexcept {
    if (!adaptive_ || drafted == 0u) return;
    if (accepted < drafted) {
      if (now_ > min_) --now_;
    } else {
      now_ = max_ - now_ > 2u ? now_ + 2u : max_;
    }
  }

 private:
  uint32_t min_;
  uint32_t max_;
  bool adaptive_;
  uint32_t now_;
};

}  // namespace litenpu::llm
