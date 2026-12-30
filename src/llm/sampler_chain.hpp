#pragma once

#include <functional>
#include <memory>

#include "litenpu.hpp"
#include "llm/grammar.hpp"
#include "llm/tokenizer.hpp"

namespace litenpu::llm {

xpcom::Result CreateSamplerChain(ISamplerChain** out_chain) noexcept;

// See ISamplerFactoryExt::CreateSampler. grammar_vocab is only called for a grammar.
xpcom::Result CreateSampler(const GgufTokenizer& tokenizer,
                            size_t vocab_size,
                            const std::function<std::shared_ptr<const GrammarVocab>()>& grammar_vocab,
                            const SamplerParams* params,
                            ISampler** out_sampler,
                            xpcom::IBuffer** out_error) noexcept;

}  // namespace litenpu::llm
