#include "llm/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <unordered_map>

namespace litenpu::llm {

namespace {

std::vector<float> ApplyPenalties(std::vector<float> logits,
                                  const std::vector<int32_t>& history,
                                  const SamplerConfig& cfg) {
  std::unordered_map<int32_t, uint32_t> counts;
  const size_t n = std::min<size_t>(history.size(), cfg.repeat_last_n);
  for (size_t i = history.size() - n; i < history.size(); ++i) ++counts[history[i]];
  for (const auto& [token, count] : counts) {
    if (token < 0 || static_cast<size_t>(token) >= logits.size()) continue;
    float& l = logits[static_cast<size_t>(token)];
    l = (l > 0.0f) ? l / cfg.repeat_penalty : l * cfg.repeat_penalty;
    l -= static_cast<float>(count) * cfg.frequency_penalty + cfg.presence_penalty;
  }
  return logits;
}

int32_t Sample(const std::vector<float>& logits, const SamplerConfig& cfg, std::mt19937_64& rng) {
  if (cfg.temperature <= 0.0f || cfg.top_k == 1u) {
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  }

  std::vector<size_t> order(logits.size());
  std::iota(order.begin(), order.end(), size_t{0});
  size_t keep = (cfg.top_k > 0u) ? std::min<size_t>(cfg.top_k, order.size()) : order.size();
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                    [&](size_t a, size_t b) { return logits[a] > logits[b]; });

  const double max_logit = static_cast<double>(logits[order[0]]);
  // Relative to the most likely token, whose weight is 1.
  const auto weight = [&](size_t i, double temperature) {
    return std::exp((static_cast<double>(logits[order[i]]) - max_logit) / temperature);
  };
  const double temperature = static_cast<double>(cfg.temperature);
  const double filter_temperature = cfg.temperature_last ? 1.0 : temperature;

  if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
    double total = 0.0;
    for (size_t i = 0; i < keep; ++i) total += weight(i, filter_temperature);
    double cumulative = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      cumulative += weight(i, filter_temperature) / total;
      if (cumulative >= static_cast<double>(cfg.top_p)) {
        keep = i + 1u;
        break;
      }
    }
  }
  if (cfg.min_p > 0.0f) {
    size_t i = 1;
    while (i < keep && weight(i, filter_temperature) >= static_cast<double>(cfg.min_p)) ++i;
    keep = i;
  }

  std::vector<double> weights(keep);
  for (size_t i = 0; i < keep; ++i) weights[i] = weight(i, temperature);
  std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
  return static_cast<int32_t>(order[dist(rng)]);
}

}  // namespace

int32_t SampleToken(const std::vector<float>& logits,
                    const std::vector<int32_t>& history,
                    const SamplerConfig& cfg,
                    std::mt19937_64& rng) {
  const bool penalize = cfg.repeat_last_n > 0u && (cfg.repeat_penalty != 1.0f || cfg.frequency_penalty != 0.0f ||
                                                   cfg.presence_penalty != 0.0f);
  return penalize ? Sample(ApplyPenalties(logits, history, cfg), cfg, rng) : Sample(logits, cfg, rng);
}

std::string StopMatcher::Append(std::string_view piece) {
  if (stopped_) return {};
  held_.append(piece);

  size_t match = std::string::npos;
  for (const std::string& stop : stops_) match = std::min(match, held_.find(stop));
  if (match != std::string::npos) {
    stopped_ = true;
    std::string text = held_.substr(0, match);
    held_.clear();
    return text;
  }

  // Keep the longest ending that is the start of a stop string.
  size_t hold = 0;
  for (const std::string& stop : stops_) {
    for (size_t n = std::min(stop.size() - 1u, held_.size()); n > hold; --n) {
      if (held_.compare(held_.size() - n, n, stop, 0, n) == 0) hold = n;
    }
  }
  std::string text = held_.substr(0, held_.size() - hold);
  held_.erase(0, text.size());
  return text;
}

std::string StopMatcher::Finish() {
  std::string text;
  text.swap(held_);
  return text;
}

}  // namespace litenpu::llm
