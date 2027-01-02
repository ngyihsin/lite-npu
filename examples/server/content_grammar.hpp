// A grammar for the answer of a model that may reason first.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "litenpu/sdk.hpp"

namespace litenpu::server {

// Passes tokens on to the grammar from the start of the answer. Before that, the model can write its reasoning, and also
// what its format has around the parts of a reply. IChatReplyParser decides what belongs to the answer, by looking where
// one more piece of text would go.
class ContentGrammar final : public xpcom::Implements<ContentGrammar, ISampler> {
 public:
  ContentGrammar(IModel* model, xpcom::ComPtr<IVocabularyExt> vocabulary, xpcom::ComPtr<ISampler> grammar,
                 std::string template_source, ChatReasoningFormat reasoning_format, const std::vector<int32_t>& prompt,
                 std::vector<int32_t> probe, std::vector<int32_t> role)
      : model_(model),
        vocabulary_(std::move(vocabulary)),
        grammar_(std::move(grammar)),
        template_source_(std::move(template_source)),
        reasoning_format_(reasoning_format),
        prompt_(prompt.end() - static_cast<std::ptrdiff_t>(std::min<size_t>(prompt.size(), 256u)), prompt.end()),
        probe_(std::move(probe)),
        role_(std::move(role)),
        in_answer_at_start_(IsAnswerAfter(-1, probe_)),
        in_answer_(in_answer_at_start_) {}

  XPCOM_METHOD_IMPL(xpcom::Result) Apply(TokenCandidates* c) override {
    XPCOM_ENSURE_ARG_POINTER(c);
    if (started_) return grammar_->Apply(c);
    if (!in_answer_) return xpcom::Result::Ok;
    if (c->size != 1u) return grammar_->Apply(c);  // then no reasoning can begin any more
    const TokenCandidate one = c->data[0];
    XPCOM_TRY(grammar_->Apply(c));
    if (c->size == 1u && c->data[0].logit > -std::numeric_limits<float>::infinity()) return xpcom::Result::Ok;
    try {
      if (Leaves(one.id)) {
        c->data[0] = one;
        c->size = 1;
      }
    } catch (...) {
      return xpcom::Result::ErrOutOfMemory;
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Accept(int32_t token_id) override {
    if (started_) return grammar_->Accept(token_id);
    try {
      if (in_answer_) {
        if (xpcom::Succeeded(grammar_->Accept(token_id))) {
          started_ = true;
          return xpcom::Result::Ok;
        }
        if (!Leaves(token_id)) return xpcom::Result::ErrInvalidArg;
      }
      reply_.push_back(token_id);
      // Looking is slow after much text, and this only changes with a marker such as </think> or [/THINK].
      xpcom::ComPtr<xpcom::IBuffer> piece;
      XPCOM_TRY(model_->TokenToPiece(token_id, piece.Put()));
      if (piece->ToString().find_first_of(">]") != std::string::npos) in_answer_ = IsAnswerAfter(-1, probe_);
    } catch (...) {
      return xpcom::Result::ErrOutOfMemory;
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Reset() override {
    reply_.clear();
    started_ = false;
    in_answer_ = in_answer_at_start_;
    return grammar_->Reset();
  }

 private:
  // The answer is not where the next text would go after this token.
  bool Leaves(int32_t token) {
    uint32_t flags = 0;
    if (xpcom::Failed(vocabulary_->GetTokenFlags(token, &flags)) || (flags & kTokenEndsReply) != 0u) return false;
    if (!IsAnswerAfter(token, probe_)) return true;
    // gpt-oss begins each header with <|start|>assistant. After <|start|>, only the role is not text.
    return IsAnswerAfter(-1, role_) && !IsAnswerAfter(token, role_);
  }

  // Would text go to the answer after the reply so far, and one more token if it is not negative?
  bool IsAnswerAfter(int32_t token, const std::vector<int32_t>& text) {
    ChatReplyParams params{};
    params.template_source = template_source_;
    params.reasoning_format = reasoning_format_;
    params.prompt_tokens = Int32Slice(prompt_.data(), prompt_.size());
    auto parser = sdk::CreateReplyParser(model_.Get(), params);
    if (!parser) return true;
    std::vector<int32_t> tokens = reply_;
    if (token >= 0) tokens.push_back(token);
    tokens.insert(tokens.end(), text.begin(), text.end());
    // Not what Finish adds: a header that is not complete would be text then.
    xpcom::ComPtr<xpcom::IBuffer> delta;
    if (xpcom::Failed(parser->AddTokens(Int32Slice(tokens.data(), tokens.size()), delta.Put()))) return true;
    return delta && !sdk::GetJsonString(delta->ToString(), "content").empty();
  }

  const xpcom::ComPtr<IModel> model_;
  const xpcom::ComPtr<IVocabularyExt> vocabulary_;
  const xpcom::ComPtr<ISampler> grammar_;
  const std::string template_source_;
  const ChatReasoningFormat reasoning_format_;
  const std::vector<int32_t> prompt_;  // its end
  const std::vector<int32_t> probe_;   // a piece of text
  const std::vector<int32_t> role_;    // "assistant"
  std::vector<int32_t> reply_;         // before the answer
  const bool in_answer_at_start_;
  bool in_answer_;
  bool started_ = false;  // the grammar has accepted a token
};

}  // namespace litenpu::server
