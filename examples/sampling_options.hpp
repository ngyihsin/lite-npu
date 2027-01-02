// The sampling options that litenpu_cli and litenpu_server share.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "litenpu/sdk.hpp"

namespace litenpu::tools {

struct SamplingOptions {
  SamplerParams params{};
  std::vector<std::string> dry_breakers = {"\n", ":", "\"", "*"};
  std::vector<TokenBias> logit_bias;
  std::string grammar;
  std::string json_schema;
  bool ignore_schema_keywords = false;
  uint32_t mirostat = 0;  // 1 or 2 = instead of the samplers in order
  std::vector<SamplerKind> order = {
      SamplerKind::Penalties, SamplerKind::Dry,  SamplerKind::TopNSigma,
      SamplerKind::TopK,      SamplerKind::TypicalP, SamplerKind::TopP,
      SamplerKind::MinP,      SamplerKind::Xtc,  SamplerKind::Temperature};

  SamplingOptions() {
    params.temperature = 0.0f;
    params.min_p = 0.0f;
  }
};

// Reads names such as "top_k;temperature".
inline bool ParseSamplerOrder(const std::string& text, std::vector<SamplerKind>& out) {
  out.clear();
  for (size_t begin = 0; begin <= text.size();) {
    const size_t end = std::min(text.find(';', begin), text.size());
    std::string name = text.substr(begin, end - begin);
    for (char& c : name) c = c == '-' ? '_' : c;
    begin = end + 1u;
    bool found = false;
    for (const auto& [known, kind] :
         {std::pair{"penalties", SamplerKind::Penalties}, std::pair{"dry", SamplerKind::Dry},
          std::pair{"top_n_sigma", SamplerKind::TopNSigma}, std::pair{"top_k", SamplerKind::TopK},
          std::pair{"typ_p", SamplerKind::TypicalP}, std::pair{"typical_p", SamplerKind::TypicalP},
          std::pair{"top_p", SamplerKind::TopP}, std::pair{"min_p", SamplerKind::MinP},
          std::pair{"xtc", SamplerKind::Xtc}, std::pair{"temperature", SamplerKind::Temperature}}) {
      if (name == known) {
        out.push_back(kind);
        found = true;
      }
    }
    if (!found) return false;
  }
  return true;
}

// Puts the samplers together in the same way as llama.cpp. Null and the reason if an option is wrong.
inline xpcom::ComPtr<ISamplerChain> MakeSampler(IModel* model, const SamplingOptions& options, std::string& error) {
  const std::vector<xpcom::StringView> breakers(options.dry_breakers.begin(), options.dry_breakers.end());
  std::vector<SamplerParams> samplers;
  const auto add = [&](SamplerKind kind) {
    SamplerParams p = options.params;
    p.kind = kind;
    p.dry_breakers = {breakers.data(), breakers.size()};
    p.logit_bias = {options.logit_bias.data(), options.logit_bias.size()};
    if (options.mirostat != 0u) p.dynatemp_range = 0.0f;
    samplers.push_back(p);
  };
  add(SamplerKind::LogitBias);
  if (options.mirostat != 0u) {
    add(SamplerKind::Temperature);
    add(options.mirostat == 1u ? SamplerKind::Mirostat : SamplerKind::MirostatV2);
  } else {
    for (const SamplerKind kind : options.order) add(kind);
    const bool greedy = !options.order.empty() && options.order.back() == SamplerKind::Temperature &&
                        options.params.temperature <= 0.0f && options.params.dynatemp_range <= 0.0f;
    add(greedy ? SamplerKind::Greedy : SamplerKind::Distribution);
  }
  xpcom::Result hr = xpcom::Result::Ok;
  auto chain = sdk::CreateSamplerChain(model, samplers, &hr, &error);
  if (!chain && error.empty()) error = xpcom::ResultToString(hr);
  return chain;
}

}  // namespace litenpu::tools
