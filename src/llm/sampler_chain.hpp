#pragma once

#include <functional>
#include <memory>
#include <string>

#include "litenpu.hpp"
#include "llm/grammar.hpp"
#include "llm/tokenizer.hpp"

namespace litenpu::llm {

xpcom::Result CreateSamplerChain(ISamplerChain** out_chain) noexcept;

// Makes the grammar in GBNF for SamplerParams::tool_calls. Returns what is wrong, or nothing.
using ToolGrammarMaker = std::function<std::string(const SamplerParams& params, std::string& out_gbnf)>;

// See ISamplerFactoryExt::CreateSampler. The two functions are only called for a grammar.
xpcom::Result CreateSampler(const GgufTokenizer& tokenizer,
                            size_t vocab_size,
                            const std::function<std::shared_ptr<const GrammarVocab>()>& grammar_vocab,
                            const ToolGrammarMaker& make_tool_grammar,
                            const SamplerParams* params,
                            ISampler** out_sampler,
                            xpcom::IBuffer** out_error) noexcept;

}  // namespace litenpu::llm
