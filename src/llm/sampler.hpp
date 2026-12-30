#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace litenpu::llm {

struct SamplerConfig {
  float temperature = 0.0f;  // <= 0 = pick the most likely token
  uint32_t top_k = 0;        // 0 = off
  float top_p = 1.0f;        // <= 0 or >= 1 = off
  float min_p = 0.0f;        // <= 0 = off
  float repeat_penalty = 1.0f;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  uint32_t repeat_last_n = 0;
  // True filters on the model's own probabilities and applies the temperature last, like llama.cpp.
  // False applies it first, as IInferenceContext::SampleNextToken always has.
  bool temperature_last = true;
};

// Picks the next token. `history` holds the tokens so far; penalties look at its last repeat_last_n.
int32_t SampleToken(const std::vector<float>& logits,
                    const std::vector<int32_t>& history,
                    const SamplerConfig& cfg,
                    std::mt19937_64& rng);

// Finds stop strings in streamed text, including ones that span several pieces. Text that may still turn
// into a stop string is held back until that is decided.
class StopMatcher {
 public:
  explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

  // Adds a piece and returns the text that is now safe to show. After a match, returns the text before the
  // stop string, and Stopped() is true.
  std::string Append(std::string_view piece);

  // Returns the text still held back, once generation has ended without a match.
  std::string Finish();

  bool Stopped() const noexcept { return stopped_; }

 private:
  std::vector<std::string> stops_;
  std::string held_;
  bool stopped_ = false;
};

}  // namespace litenpu::llm
