#pragma once

#include "litenpu.hpp"
#include "llm/tokenizer.hpp"

namespace litenpu::llm {

xpcom::Result CreateSamplerChain(ISamplerChain** out_chain) noexcept;

// See ISamplerFactoryExt::CreateSampler.
xpcom::Result CreateSampler(const GgufTokenizer& tokenizer,
                            size_t vocab_size,
                            const SamplerParams* params,
                            ISampler** out_sampler,
                            xpcom::IBuffer** out_error) noexcept;

}  // namespace litenpu::llm
