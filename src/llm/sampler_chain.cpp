#include "llm/sampler_chain.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llm/json_schema.hpp"
#include "xpcom/implements.hpp"

// These samplers give the same results as those of llama.cpp (src/llama-sampler.cpp), so they compute in float where it
// does. They differ where llama.cpp's results depend on the platform or are not numbers.

namespace litenpu::llm {

namespace {

using xpcom::Result;

constexpr float kInfinity = std::numeric_limits<float>::infinity();

// Equal logits are ordered by ID, so that the result does not depend on the standard library.
bool IsMoreLikely(const TokenCandidate& a, const TokenCandidate& b) {
  return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

// Puts the n most likely candidates of [begin, end) first, in order.
void SortTop(TokenCandidate* begin, TokenCandidate* end, size_t n) {
  const size_t size = static_cast<size_t>(end - begin);
  if (n >= size) {
    std::sort(begin, end, IsMoreLikely);
  } else if (n <= 128u) {
    std::partial_sort(begin, begin + n, end, IsMoreLikely);
  } else {
    std::nth_element(begin, begin + n, end, IsMoreLikely);
    std::sort(begin, begin + n, IsMoreLikely);
  }
}

void Sort(TokenCandidates& c) {
  if (c.sorted == 0u) SortTop(c.data, c.data + c.size, c.size);
  c.sorted = 1u;
}

void KeepTop(TokenCandidates& c, size_t n) {
  if (n >= c.size) return Sort(c);
  if (c.sorted == 0u) SortTop(c.data, c.data + c.size, n);
  c.sorted = 1u;
  c.size = n;
}

// There must be a candidate.
float MaxLogit(const TokenCandidates& c) {
  float max = c.data[0].logit;
  if (c.sorted == 0u) {
    for (size_t i = 1; i < c.size; ++i) max = std::max(max, c.data[i].logit);
  }
  return max;
}

// Relative to the most likely token. Also right if the highest logit is infinite.
float Weight(float logit, float max) { return logit == max ? 1.0f : std::exp(logit - max); }

void Softmax(TokenCandidates& c) {
  const float max = MaxLogit(c);
  float sum = 0.0f;
  for (size_t i = 0; i < c.size; ++i) {
    c.data[i].p = Weight(c.data[i].logit, max);
    sum += c.data[i].p;
  }
  for (size_t i = 0; i < c.size; ++i) c.data[i].p /= sum;
}

float Entropy(const TokenCandidates& c) {
  float entropy = 0.0f;
  for (size_t i = 0; i < c.size; ++i) {
    if (c.data[i].p > 0.0f) entropy -= c.data[i].p * std::log(c.data[i].p);
  }
  return entropy;
}

// The standard's distributions may differ between libraries. These draw like those of GCC.
double DrawDouble(std::mt19937& rng) {
  const double low = static_cast<double>(rng());
  const double high = static_cast<double>(rng());
  const double x = (low + high * 4294967296.0) / 18446744073709551616.0;
  return std::min(x, std::nextafter(1.0, 0.0));
}

float DrawFloat(std::mt19937& rng) {
  return std::min(static_cast<float>(rng()) / 4294967296.0f, std::nextafter(1.0f, 0.0f));
}

// Selects by p, which must add up to about 1.
void SelectByProbability(TokenCandidates& c, std::mt19937& rng) {
  c.selected = 0;
  if (c.size == 1u) return;  // GCC draws no number then
  double sum = 0.0;
  for (size_t i = 0; i < c.size; ++i) sum += static_cast<double>(c.data[i].p);
  const double target = DrawDouble(rng);
  double so_far = 0.0;
  for (size_t i = 0; i < c.size; ++i) {
    if (!(c.data[i].p > 0.0f)) continue;
    c.selected = static_cast<int32_t>(i);
    so_far += static_cast<double>(c.data[i].p) / sum;
    if (so_far >= target) break;
  }
}

// Whether there is a token that is not banned.
bool CanSelect(const TokenCandidates& c) { return c.size > 0u && MaxLogit(c) > -kInfinity; }

class Sampler {
 public:
  virtual ~Sampler() = default;
  // c.selected is -1, and no logit is NaN.
  virtual Result Apply(TokenCandidates& c) = 0;
  virtual Result Accept(int32_t) { return Result::Ok; }
  virtual void Reset() {}
};

// The last accepted tokens.
class History {
 public:
  explicit History(size_t limit) : limit_(limit) {}
  void Add(int32_t token) {
    if (limit_ == 0u) return;
    if (tokens_.size() / 2u >= limit_) {
      tokens_.erase(tokens_.begin(), tokens_.end() - static_cast<std::ptrdiff_t>(limit_));
    }
    tokens_.push_back(token);
  }
  void Clear() { tokens_.clear(); }
  size_t Size() const { return std::min(tokens_.size(), limit_); }
  int32_t FromEnd(size_t i) const { return tokens_[tokens_.size() - 1u - i]; }

 private:
  size_t limit_;
  std::vector<int32_t> tokens_;
};

class PenaltiesSampler final : public Sampler {
 public:
  explicit PenaltiesSampler(const SamplerParams& p)
      : repeat_(p.repeat_penalty), frequency_(p.frequency_penalty), presence_(p.presence_penalty),
        history_(repeat_ == 1.0f && frequency_ == 0.0f && presence_ == 0.0f ? 0u : p.repeat_last_n) {}

  Result Apply(TokenCandidates& c) override {
    if (history_.Size() == 0u) return Result::Ok;
    counts_.clear();
    for (size_t i = 0; i < history_.Size(); ++i) ++counts_[history_.FromEnd(i)];
    for (size_t i = 0; i < c.size; ++i) {
      const auto it = counts_.find(c.data[i].id);
      if (it == counts_.end()) continue;
      float& logit = c.data[i].logit;
      logit = logit <= 0.0f ? logit * repeat_ : logit / repeat_;
      logit -= static_cast<float>(it->second) * frequency_ + presence_;
    }
    c.sorted = 0u;
    return Result::Ok;
  }
  Result Accept(int32_t token) override {
    history_.Add(token);
    return Result::Ok;
  }
  void Reset() override { history_.Clear(); }

 private:
  float repeat_;
  float frequency_;
  float presence_;
  History history_;
  std::unordered_map<int32_t, uint32_t> counts_;
};

constexpr size_t kMaxTriggers = 64;
constexpr size_t kMaxTriggerBytes = 1024;
constexpr size_t kMaxBreakers = 64;
constexpr size_t kMaxBreakerBytes = 40;
constexpr size_t kMaxBreakerTokens = 20;  // after the first

// "Don't repeat yourself": if the last tokens occurred before, lowers the token that followed them then. The longer the
// repeated sequence, the more.
class DrySampler final : public Sampler {
 public:
  DrySampler(const SamplerParams& p, const GgufTokenizer& tokenizer, const std::vector<std::string>& breakers)
      : multiplier_(p.dry_multiplier), base_(p.dry_base), allowed_(p.dry_allowed_length),
        history_(p.dry_multiplier == 0.0f ? 0u : p.dry_last_n) {
    if (multiplier_ == 0.0f || breakers.empty()) return;
    for (size_t i = 0; i < tokenizer.VocabSize(); ++i) {
      const int32_t id = static_cast<int32_t>(i);
      const std::string word = tokenizer.Decode(&id, 1);
      for (const std::string& breaker : breakers) AddBreaker(tokenizer, breaker, id, word);
    }
  }

  Result Apply(TokenCandidates& c) override {
    const size_t n = history_.Size();
    if (n <= allowed_) return Result::Ok;
    const size_t limit = DistanceToBreaker(n);
    if (limit < allowed_) return Result::Ok;

    // The Z algorithm, from the end backwards: length[k] is how many tokens before the last k equal the last ones.
    length_.assign(n, 0u);
    size_t begin = 0;
    size_t end = 0;  // the furthest match found so far is [begin, end)
    for (size_t k = 1; k < n; ++k) {
      size_t same = k < end ? std::min(length_[k - begin], end - k) : 0u;
      while (same + k < n && history_.FromEnd(same) == history_.FromEnd(same + k)) ++same;
      length_[k] = same;
      if (k + same > end) {
        begin = k;
        end = k + same;
      }
    }

    longest_.clear();
    for (size_t k = 1; k < n; ++k) {
      const size_t length = std::min(length_[k], limit);
      if (length < allowed_) continue;
      size_t& longest = longest_[history_.FromEnd(k - 1u)];
      longest = std::max(longest, length);
    }

    // Keeps the power below the largest float.
    const float max_exponent = base_ > 1.000001f ? std::floor(88.7228391f / std::log(base_)) : 0.0f;
    for (size_t i = 0; i < c.size; ++i) {
      const auto it = longest_.find(c.data[i].id);
      if (it == longest_.end() || single_token_breakers_.count(it->first) != 0u) continue;
      float exponent = static_cast<float>(it->second - allowed_);
      if (max_exponent > 0.0f) exponent = std::min(exponent, max_exponent);
      c.data[i].logit -= multiplier_ * std::pow(base_, exponent);
    }
    c.sorted = 0u;
    return Result::Ok;
  }
  Result Accept(int32_t token) override {
    history_.Add(token);
    return Result::Ok;
  }
  void Reset() override { history_.Clear(); }

 private:
  // Finds out whether the breaker can start in this token, and which tokens then have to follow.
  void AddBreaker(const GgufTokenizer& tokenizer, const std::string& breaker, int32_t id, const std::string& word) {
    if (word.find(breaker) != std::string::npos) {
      single_token_breakers_.insert(id);
      breakers_[id].push_back({});
      return;
    }
    for (size_t at = word.find(breaker[0]); at != std::string::npos; at = word.find(breaker[0], at + 1u)) {
      const size_t length = word.size() - at;
      if (length >= breaker.size() || breaker.compare(0, length, word, at, length) != 0) continue;
      auto [it, is_new] = tails_.try_emplace(breaker.substr(length));
      if (is_new) {
        it->second = tokenizer.Encode(it->first, false);
        if (it->second.size() > kMaxBreakerTokens) it->second.resize(kMaxBreakerTokens);
      }
      std::vector<std::vector<int32_t>>& known = breakers_[id];
      if (std::find(known.begin(), known.end(), it->second) == known.end()) known.push_back(it->second);
    }
  }

  // How many tokens there are after the last breaker, at most n.
  size_t DistanceToBreaker(size_t n) const {
    for (size_t i = 0; i < n; ++i) {
      const auto it = breakers_.find(history_.FromEnd(i));
      if (it == breakers_.end()) continue;
      bool found = false;
      size_t longest = 0;
      for (const std::vector<int32_t>& tail : it->second) {
        if (tail.size() > i || (found && tail.size() <= longest)) continue;
        size_t same = 0;
        while (same < tail.size() && tail[same] == history_.FromEnd(i - same - 1u)) ++same;
        if (same < tail.size()) continue;
        found = true;
        longest = tail.size();
      }
      if (found) return i - longest;
    }
    return n;
  }

  float multiplier_;
  float base_;
  size_t allowed_;
  History history_;
  std::unordered_map<int32_t, std::vector<std::vector<int32_t>>> breakers_;  // the tokens that follow the first one
  std::unordered_set<int32_t> single_token_breakers_;
  std::unordered_map<std::string, std::vector<int32_t>> tails_;
  std::vector<size_t> length_;
  std::unordered_map<int32_t, size_t> longest_;
};

class TopNSigmaSampler final : public Sampler {
 public:
  explicit TopNSigmaSampler(const SamplerParams& p) : n_(p.top_n_sigma) {}
  Result Apply(TokenCandidates& c) override {
    if (n_ <= 0.0f || c.size <= 1u) return Result::Ok;
    float sum = 0.0f;
    size_t count = 0;
    for (size_t i = 0; i < c.size; ++i) {
      if (c.data[i].logit == -kInfinity) continue;
      sum += c.data[i].logit;
      ++count;
    }
    if (count == 0u) return Result::Ok;
    const float mean = sum / static_cast<float>(count);
    float squares = 0.0f;
    for (size_t i = 0; i < c.size; ++i) {
      if (c.data[i].logit == -kInfinity) continue;
      const double d = static_cast<double>(c.data[i].logit - mean);
      squares = static_cast<float>(static_cast<double>(squares) + d * d);
    }
    const float lowest = MaxLogit(c) - n_ * std::sqrt(squares / static_cast<float>(count));
    for (size_t i = 0; i < c.size; ++i) {
      if (c.data[i].logit < lowest) c.data[i].logit = -kInfinity;
    }
    return Result::Ok;
  }

 private:
  float n_;
};

class TopKSampler final : public Sampler {
 public:
  explicit TopKSampler(const SamplerParams& p) : k_(p.top_k) {}
  Result Apply(TokenCandidates& c) override {
    if (k_ > 0u) KeepTop(c, k_);
    return Result::Ok;
  }

 private:
  size_t k_;
};

class TypicalSampler final : public Sampler {
 public:
  explicit TypicalSampler(const SamplerParams& p) : p_(p.typical_p), min_keep_(p.min_keep) {}
  Result Apply(TokenCandidates& c) override {
    if (p_ <= 0.0f || p_ >= 1.0f || c.size == 0u) return Result::Ok;
    Sort(c);
    Softmax(c);
    const float entropy = Entropy(c);
    // How far the surprise of each token is from the average.
    std::vector<std::pair<float, size_t>> order(c.size);
    for (size_t i = 0; i < c.size; ++i) {
      const float p = c.data[i].p;
      order[i] = {p > 0.0f ? std::fabs(-std::log(p) - entropy) : kInfinity, i};
    }
    std::sort(order.begin(), order.end());
    std::vector<TokenCandidate> kept;
    float sum = 0.0f;
    for (const auto& [distance, i] : order) {
      kept.push_back(c.data[i]);
      sum += c.data[i].p;
      if (sum > p_ && kept.size() >= min_keep_) break;
    }
    std::copy(kept.begin(), kept.end(), c.data);
    c.size = kept.size();
    c.sorted = 0u;
    return Result::Ok;
  }

 private:
  float p_;
  size_t min_keep_;
};

class TopPSampler final : public Sampler {
 public:
  explicit TopPSampler(const SamplerParams& p) : p_(p.top_p), min_keep_(p.min_keep) {}
  Result Apply(TokenCandidates& c) override {
    if (p_ <= 0.0f || p_ >= 1.0f || c.size == 0u) return Result::Ok;
    Softmax(c);
    // Few tokens are usually enough, so do not sort all of them at once.
    size_t in_order = c.sorted != 0u ? c.size : std::min<size_t>(c.size, 256);
    if (c.sorted == 0u) SortTop(c.data, c.data + c.size, in_order);
    float sum = 0.0f;
    size_t keep = 0;
    while (keep < c.size) {
      if (keep == in_order) {
        SortTop(c.data + in_order, c.data + c.size, c.size - in_order);
        in_order = c.size;
      }
      sum += c.data[keep++].p;
      if (sum >= p_ && keep >= min_keep_) break;
    }
    c.size = keep;
    c.sorted = 1u;
    return Result::Ok;
  }

 private:
  float p_;
  size_t min_keep_;
};

class MinPSampler final : public Sampler {
 public:
  explicit MinPSampler(const SamplerParams& p) : p_(p.min_p), min_keep_(p.min_keep) {}
  Result Apply(TokenCandidates& c) override {
    if (p_ <= 0.0f || c.size == 0u) return Result::Ok;
    const float max = MaxLogit(c);
    const float lowest = std::min(max, max + std::log(p_));  // the most likely token always stays
    const auto is_likely = [&](const TokenCandidate& t) { return t.logit >= lowest; };
    const size_t likely = static_cast<size_t>(std::count_if(c.data, c.data + c.size, is_likely));
    if (likely < min_keep_ || c.sorted != 0u) {
      KeepTop(c, std::max(likely, min_keep_));
    } else {
      (void)std::remove_if(c.data, c.data + c.size, [&](const TokenCandidate& t) { return !is_likely(t); });
      c.size = likely;
    }
    return Result::Ok;
  }

 private:
  float p_;
  size_t min_keep_;
};

class XtcSampler final : public Sampler {
 public:
  explicit XtcSampler(const SamplerParams& p)
      : probability_(p.xtc_probability), threshold_(p.xtc_threshold), min_keep_(p.min_keep), seed_(p.seed), rng_(seed_) {}
  Result Apply(TokenCandidates& c) override {
    if (probability_ <= 0.0f || threshold_ > 0.5f || c.size < 2u) return Result::Ok;
    if (DrawFloat(rng_) > probability_) return Result::Ok;
    Sort(c);
    Softmax(c);
    size_t likely = 0;
    while (likely < c.size && c.data[likely].p >= threshold_) ++likely;
    if (likely < 2u || c.size - (likely - 1u) < min_keep_) return Result::Ok;
    std::copy(c.data + likely - 1u, c.data + c.size, c.data);
    c.size -= likely - 1u;
    return Result::Ok;
  }
  void Reset() override { rng_.seed(seed_); }

 private:
  float probability_;
  float threshold_;
  size_t min_keep_;
  uint32_t seed_;
  std::mt19937 rng_;
};

class TemperatureSampler final : public Sampler {
 public:
  explicit TemperatureSampler(const SamplerParams& p)
      : temperature_(p.temperature), range_(p.dynatemp_range), exponent_(p.dynatemp_exponent) {}
  Result Apply(TokenCandidates& c) override {
    if (c.size == 0u) return Result::Ok;
    float temperature = temperature_;
    if (range_ > 0.0f) {
      if (c.size == 1u) return Result::Ok;
      Sort(c);
      Softmax(c);
      const float max_entropy = -std::log(1.0f / static_cast<float>(c.size));
      const float lowest = std::max(0.0f, temperature_ - range_);
      temperature = lowest + (temperature_ + range_ - lowest) * std::pow(Entropy(c) / max_entropy, exponent_);
    }
    if (!(temperature > 0.0f)) {
      const size_t best = static_cast<size_t>(std::min_element(c.data, c.data + c.size, IsMoreLikely) - c.data);
      for (size_t i = 0; i < c.size; ++i) {
        if (i != best) c.data[i].logit = -kInfinity;
      }
      return Result::Ok;
    }
    for (size_t i = 0; i < c.size; ++i) c.data[i].logit /= temperature;
    return Result::Ok;
  }

 private:
  float temperature_;
  float range_;
  float exponent_;
};

class LogitBiasSampler final : public Sampler {
 public:
  explicit LogitBiasSampler(const SamplerParams& p) {
    for (size_t i = 0; i < p.logit_bias.length; ++i) bias_[p.logit_bias.data[i].token_id] += p.logit_bias.data[i].bias;
  }
  Result Apply(TokenCandidates& c) override {
    if (bias_.empty()) return Result::Ok;
    for (size_t i = 0; i < c.size; ++i) {
      const auto it = bias_.find(c.data[i].id);
      if (it != bias_.end()) c.data[i].logit += it->second;
    }
    c.sorted = 0u;
    return Result::Ok;
  }

 private:
  std::unordered_map<int32_t, float> bias_;
};

class GreedySampler final : public Sampler {
 public:
  Result Apply(TokenCandidates& c) override {
    if (!CanSelect(c)) return Result::ErrNotFound;
    c.selected = static_cast<int32_t>(std::min_element(c.data, c.data + c.size, IsMoreLikely) - c.data);
    return Result::Ok;
  }
};

class DistributionSampler final : public Sampler {
 public:
  explicit DistributionSampler(const SamplerParams& p) : seed_(p.seed), rng_(seed_) {}
  Result Apply(TokenCandidates& c) override {
    if (!CanSelect(c)) return Result::ErrNotFound;
    const float max = MaxLogit(c);
    double sum = 0.0;
    for (size_t i = 0; i < c.size; ++i) {
      c.data[i].p = Weight(c.data[i].logit, max);
      sum += static_cast<double>(c.data[i].p);
    }
    const double target = sum * DrawDouble(rng_);
    double so_far = 0.0;
    bool found = false;
    for (size_t i = 0; i < c.size; ++i) {
      if (!found && c.data[i].p > 0.0f) {
        c.selected = static_cast<int32_t>(i);
        so_far += static_cast<double>(c.data[i].p);
        found = so_far >= target;
      }
      c.data[i].p = static_cast<float>(static_cast<double>(c.data[i].p) / sum);
    }
    return Result::Ok;
  }
  void Reset() override { rng_.seed(seed_); }

 private:
  uint32_t seed_;
  std::mt19937 rng_;
};

class MirostatSampler final : public Sampler {
 public:
  MirostatSampler(const SamplerParams& p, size_t vocab_size)
      : v2_(p.kind == SamplerKind::MirostatV2), tau_(p.mirostat_tau), eta_(p.mirostat_eta), mu_(2.0f * tau_),
        vocab_size_(static_cast<float>(vocab_size)), seed_(p.seed), rng_(seed_) {}
  Result Apply(TokenCandidates& c) override {
    if (!CanSelect(c)) return Result::ErrNotFound;
    Sort(c);
    Softmax(c);
    size_t keep = 0;
    if (v2_) {
      while (keep < c.size && !(-std::log2(c.data[keep].p) > mu_)) ++keep;
    } else {
      keep = EstimateK(c);
    }
    c.size = std::max<size_t>(keep, 1u);
    Softmax(c);
    SelectByProbability(c, rng_);
    mu_ -= eta_ * (-std::log2(c.data[c.selected].p) - tau_);
    return Result::Ok;
  }
  void Reset() override {
    mu_ = 2.0f * tau_;
    rng_.seed(seed_);
  }

 private:
  // From the slope of the probabilities of the most likely tokens.
  size_t EstimateK(const TokenCandidates& c) const {
    float tb = 0.0f;
    float tt = 0.0f;
    for (size_t i = 0; i < 99u && i + 1u < c.size; ++i) {
      const float t = std::log(static_cast<float>(i + 2u) / static_cast<float>(i + 1u));
      tb += t * std::log(c.data[i].p / c.data[i + 1u].p);
      tt += t * t;
    }
    const float s = tb / tt;
    const float epsilon = s - 1.0f;
    const float k = std::pow((epsilon * std::pow(2.0f, mu_)) / (1.0f - std::pow(vocab_size_, -epsilon)), 1.0f / s);
    if (!(k >= 1.0f)) return 1u;  // also if it is not a number
    return k < static_cast<float>(c.size) ? static_cast<size_t>(k) : c.size;
  }

  bool v2_;
  float tau_;
  float eta_;
  float mu_;  // the highest surprise allowed
  float vocab_size_;
  uint32_t seed_;
  std::mt19937 rng_;
};

// Bans the tokens that a grammar does not allow. With triggers, it waits for one of them first.
class GrammarSampler final : public Sampler {
 public:
  GrammarSampler(GrammarMatcher matcher,
                 std::shared_ptr<const GrammarVocab> vocab,
                 std::vector<std::string> trigger_words,
                 std::unordered_set<int32_t> trigger_tokens)
      : matcher_(std::move(matcher)),
        vocab_(std::move(vocab)),
        trigger_words_(std::move(trigger_words)),
        trigger_tokens_(std::move(trigger_tokens)),
        waiting_(!trigger_words_.empty() || !trigger_tokens_.empty()) {
    if (trigger_words_.empty()) return;
    for (const std::string& word : trigger_words_) longest_word_ = std::max(longest_word_, word.size());
    may_complete_word_.assign(vocab_->Size(), 0u);
    for (const GrammarVocab::Entry& entry : vocab_->Sorted()) {
      const std::string_view text = vocab_->Text(entry.id);
      for (const std::string& word : trigger_words_) {
        bool completes = text.find(word) != std::string_view::npos;
        for (size_t n = 1; !completes && n < word.size() && n <= text.size(); ++n) {
          completes = text.compare(0, n, word, word.size() - n, n) == 0;
        }
        if (completes) may_complete_word_[static_cast<size_t>(entry.id)] = 1u;
      }
    }
  }

  Result Apply(TokenCandidates& c) override {
    // Looking up a few tokens is faster than testing all.
    const bool all = !waiting_ && c.size > 32u;
    if (all) matcher_.FindAllowed(allowed_);
    for (size_t i = 0; i < c.size; ++i) {
      TokenCandidate& t = c.data[i];
      if (t.logit == -kInfinity) continue;
      const bool exists = t.id >= 0 && static_cast<size_t>(t.id) < vocab_->Size();
      if (exists && (all ? allowed_[static_cast<size_t>(t.id)] != 0u : Allows(t.id))) continue;
      t.logit = -kInfinity;
      c.sorted = 0u;
    }
    return Result::Ok;
  }

  Result Accept(int32_t token) override {
    if (!waiting_) return matcher_.Accept(token) ? Result::Ok : Result::ErrInvalidArg;
    if (const auto next = Trigger(token)) {
      if (!next->Fits()) return Result::ErrInvalidArg;
      matcher_.Set(*next);
      waiting_ = false;
      recent_.clear();
      return Result::Ok;
    }
    // Remember what the start of a trigger word can be in.
    if (vocab_->IsControl(token)) recent_.clear();
    const std::string_view text = vocab_->Text(token);
    if (text.empty() || longest_word_ == 0u) return Result::Ok;
    recent_.push_back(token);
    size_t length = 0;
    size_t first = recent_.size();
    while (first > 0u && length + 1u < longest_word_) length += vocab_->Text(recent_[--first]).size();
    recent_.erase(recent_.begin(), recent_.begin() + static_cast<std::ptrdiff_t>(first));
    return Result::Ok;
  }

  void Reset() override {
    matcher_.Reset();
    waiting_ = !trigger_words_.empty() || !trigger_tokens_.empty();
    recent_.clear();
  }

 private:
  bool Allows(int32_t token) {
    if (!waiting_) return matcher_.Allows(token);
    const auto next = Trigger(token);
    return !next || next->Fits();
  }

  // The state of the grammar if this token is or completes a trigger, which may be one that does not fit.
  std::optional<GrammarMatcher::State> Trigger(int32_t token) {
    if (trigger_tokens_.count(token) != 0u) return matcher_.Next(matcher_.Current(), token, vocab_->Text(token));
    if (longest_word_ == 0u || may_complete_word_[static_cast<size_t>(token)] == 0u) return std::nullopt;
    std::string text;
    for (int32_t t : recent_) text += vocab_->Text(t);
    text += vocab_->Text(token);
    size_t start = std::string::npos;
    for (const std::string& word : trigger_words_) start = std::min(start, text.find(word));
    if (start == std::string::npos) return std::nullopt;

    // The grammar starts with the trigger, maybe in the middle of a token.
    GrammarMatcher::State state = matcher_.Current();
    size_t begin = 0;
    for (size_t i = 0; i <= recent_.size(); ++i) {
      const int32_t t = i < recent_.size() ? recent_[i] : token;
      const std::string_view part = vocab_->Text(t);
      const size_t end = begin + part.size();
      if (end > start) state = matcher_.Next(state, t, part.substr(start > begin ? start - begin : 0u));
      begin = end;
    }
    return state;
  }

  GrammarMatcher matcher_;
  std::shared_ptr<const GrammarVocab> vocab_;
  std::vector<std::string> trigger_words_;
  std::unordered_set<int32_t> trigger_tokens_;
  bool waiting_;
  size_t longest_word_ = 0;
  std::vector<uint8_t> may_complete_word_;
  std::vector<int32_t> recent_;  // the last tokens while waiting
  std::vector<uint8_t> allowed_;
};

bool IsValid(const TokenCandidates* c) {
  return c->struct_size >= sizeof(TokenCandidates) && (c->data != nullptr || c->size == 0u) &&
         c->size <= static_cast<size_t>(std::numeric_limits<int32_t>::max());
}

class SamplerImpl final : public xpcom::Implements<SamplerImpl, ISampler> {
 public:
  SamplerImpl(std::unique_ptr<Sampler> sampler, size_t vocab_size)
      : sampler_(std::move(sampler)), vocab_size_(vocab_size) {}

  XPCOM_METHOD_IMPL(Result) Apply(TokenCandidates* candidates) override {
    XPCOM_ENSURE_ARG_POINTER(candidates);
    if (!IsValid(candidates)) return Result::ErrInvalidArg;
    candidates->selected = -1;
    for (size_t i = 0; i < candidates->size; ++i) {
      if (std::isnan(candidates->data[i].logit)) {  // could not be sorted
        candidates->data[i].logit = -kInfinity;
        candidates->sorted = 0u;
      }
    }
    return Try([&] { return sampler_->Apply(*candidates); });
  }
  XPCOM_METHOD_IMPL(Result) Accept(int32_t token_id) override {
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_size_) return Result::ErrInvalidArg;
    return Try([&] { return sampler_->Accept(token_id); });
  }
  XPCOM_METHOD_IMPL(Result) Reset() override {
    return Try([&] {
      sampler_->Reset();
      return Result::Ok;
    });
  }

 private:
  template <typename F>
  static Result Try(F&& f) noexcept {
    try {
      return f();
    } catch (const std::bad_alloc&) {
      return Result::ErrOutOfMemory;
    } catch (...) {
      return Result::ErrFailure;
    }
  }

  std::unique_ptr<Sampler> sampler_;
  size_t vocab_size_;
};

class SamplerChainImpl final : public xpcom::Implements<SamplerChainImpl, ISamplerChain> {
 public:
  XPCOM_METHOD_IMPL(Result) Apply(TokenCandidates* candidates) override {
    XPCOM_ENSURE_ARG_POINTER(candidates);
    if (!IsValid(candidates)) return Result::ErrInvalidArg;
    candidates->selected = -1;
    for (const auto& sampler : samplers_) {
      XPCOM_TRY(sampler->Apply(candidates));
      if (candidates->selected >= 0) break;
    }
    return Result::Ok;
  }
  XPCOM_METHOD_IMPL(Result) Accept(int32_t token_id) override {
    for (const auto& sampler : samplers_) XPCOM_TRY(sampler->Accept(token_id));
    return Result::Ok;
  }
  XPCOM_METHOD_IMPL(Result) Reset() override {
    for (const auto& sampler : samplers_) XPCOM_TRY(sampler->Reset());
    return Result::Ok;
  }
  XPCOM_METHOD_IMPL(Result) Add(ISampler* sampler) override {
    XPCOM_ENSURE_ARG_POINTER(sampler);
    // Otherwise a chain could contain itself.
    if (xpcom::QueryInterface<ISamplerChain>(sampler)) return Result::ErrInvalidArg;
    try {
      samplers_.emplace_back(sampler);
      return Result::Ok;
    } catch (...) {
      return Result::ErrOutOfMemory;
    }
  }
  XPCOM_METHOD_IMPL(Result) GetSamplerCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = static_cast<uint32_t>(samplers_.size());
    return Result::Ok;
  }
  XPCOM_METHOD_IMPL(Result) GetSamplerAt(uint32_t index, ISampler** out_sampler) const override {
    XPCOM_ENSURE_ARG_POINTER(out_sampler);
    *out_sampler = nullptr;
    if (index >= samplers_.size()) return Result::ErrOutOfRange;
    *out_sampler = samplers_[index].Get();
    (*out_sampler)->AddRef();
    return Result::Ok;
  }

 private:
  std::vector<xpcom::ComPtr<ISampler>> samplers_;
};

// Returns what is wrong, or nothing.
std::string FindError(const SamplerParams& p, size_t vocab_size) {
  for (const auto& [name, value] :
       {std::pair{"top_p", p.top_p}, std::pair{"min_p", p.min_p}, std::pair{"temperature", p.temperature},
        std::pair{"dynatemp_range", p.dynatemp_range}, std::pair{"dynatemp_exponent", p.dynatemp_exponent},
        std::pair{"repeat_penalty", p.repeat_penalty}, std::pair{"frequency_penalty", p.frequency_penalty},
        std::pair{"presence_penalty", p.presence_penalty}, std::pair{"typical_p", p.typical_p},
        std::pair{"xtc_probability", p.xtc_probability}, std::pair{"xtc_threshold", p.xtc_threshold},
        std::pair{"top_n_sigma", p.top_n_sigma}, std::pair{"dry_multiplier", p.dry_multiplier},
        std::pair{"dry_base", p.dry_base}, std::pair{"mirostat_tau", p.mirostat_tau},
        std::pair{"mirostat_eta", p.mirostat_eta}}) {
    if (!std::isfinite(value)) return std::string(name) + " is not a finite number";
  }
  if (p.dynatemp_exponent < 0.0f) return "dynatemp_exponent must not be negative";
  if (p.repeat_penalty <= 0.0f) return "repeat_penalty must be more than 0";
  if (p.dry_multiplier < 0.0f) return "dry_multiplier must not be negative";
  if (p.dry_base < 1.0f) return "dry_base must be at least 1";
  if (p.dry_breakers.data == nullptr && p.dry_breakers.length != 0u) return "dry_breakers has no data";
  if (p.dry_breakers.length > kMaxBreakers) return "more than " + std::to_string(kMaxBreakers) + " dry_breakers";
  for (size_t i = 0; i < p.dry_breakers.length; ++i) {
    const size_t length = p.dry_breakers.data[i].length;
    if (length == 0u) return "one of the dry_breakers is empty";
    if (length > kMaxBreakerBytes) {
      return "one of the dry_breakers is longer than " + std::to_string(kMaxBreakerBytes) + " bytes";
    }
  }
  if (p.logit_bias.data == nullptr && p.logit_bias.length != 0u) return "logit_bias has no data";
  for (size_t i = 0; i < p.logit_bias.length; ++i) {
    const TokenBias& b = p.logit_bias.data[i];
    if (b.token_id < 0 || static_cast<size_t>(b.token_id) >= vocab_size) {
      return "logit_bias: there is no token " + std::to_string(b.token_id);
    }
    if (std::isnan(b.bias) || b.bias == kInfinity) return "logit_bias: a bias must be a number or minus infinity";
  }
  if (p.grammar.data == nullptr && p.grammar.length != 0u) return "grammar has no data";
  if (p.tool_choice > ToolChoice::Required) return "tool_choice is not known";
  if (p.json_schema.data == nullptr && p.json_schema.length != 0u) return "json_schema has no data";
  if (p.grammar_trigger_words.data == nullptr && p.grammar_trigger_words.length != 0u) {
    return "grammar_trigger_words has no data";
  }
  if (p.grammar_trigger_words.length > kMaxTriggers) {
    return "more than " + std::to_string(kMaxTriggers) + " grammar_trigger_words";
  }
  for (size_t i = 0; i < p.grammar_trigger_words.length; ++i) {
    const size_t length = p.grammar_trigger_words.data[i].length;
    if (length == 0u) return "one of the grammar_trigger_words is empty";
    if (length > kMaxTriggerBytes) {
      return "one of the grammar_trigger_words is longer than " + std::to_string(kMaxTriggerBytes) + " bytes";
    }
  }
  if (p.grammar_trigger_tokens.data == nullptr && p.grammar_trigger_tokens.length != 0u) {
    return "grammar_trigger_tokens has no data";
  }
  for (size_t i = 0; i < p.grammar_trigger_tokens.length; ++i) {
    const int32_t id = p.grammar_trigger_tokens.data[i];
    if (id < 0 || static_cast<size_t>(id) >= vocab_size) {
      return "grammar_trigger_tokens: there is no token " + std::to_string(id);
    }
  }
  return {};
}

std::unique_ptr<Sampler> MakeGrammar(const SamplerParams& p,
                                     const GgufTokenizer& tokenizer,
                                     std::shared_ptr<const GrammarVocab> vocab,
                                     const ToolGrammarMaker& make_tool_grammar,
                                     std::string& out_error) {
  const auto view = [](xpcom::StringView s) {
    return s.length != 0u ? std::string_view(s.data, s.length) : std::string_view();
  };
  std::string source;
  if (p.tool_calls != nullptr) {
    if (p.grammar.length != 0u || p.json_schema.length != 0u) {
      out_error = "tool_calls cannot be used together with grammar or json_schema";
    } else if (p.grammar_trigger_words.length != 0u || p.grammar_trigger_tokens.length != 0u) {
      out_error = "tool_calls cannot be used together with triggers";
    } else {
      out_error = make_tool_grammar(p, source);
      if (!out_error.empty()) out_error = "tool_calls: " + out_error;
    }
    if (!out_error.empty()) return nullptr;
  } else if (p.json_schema.length != 0u) {
    if (p.grammar.length != 0u) {
      out_error = "only one of grammar and json_schema can be used";
      return nullptr;
    }
    out_error = JsonSchemaToGbnf(view(p.json_schema), p.ignore_unsupported_schema_keywords != 0u, source);
    if (!out_error.empty()) {
      out_error = "json_schema: " + out_error;
      return nullptr;
    }
  }
  Grammar grammar;
  out_error = grammar.Parse(!source.empty() ? std::string_view(source) : view(p.grammar), tokenizer);
  if (!out_error.empty()) {
    out_error = "grammar: " + out_error;
    return nullptr;
  }
  GrammarMatcher matcher(std::move(grammar), vocab);
  if (!matcher.IsUsable()) {
    out_error = "grammar: there are too many ways to start";
    return nullptr;
  }
  std::vector<std::string> words;
  std::unordered_set<int32_t> tokens(p.grammar_trigger_tokens.data,
                                     p.grammar_trigger_tokens.data + p.grammar_trigger_tokens.length);
  for (size_t i = 0; i < p.grammar_trigger_words.length; ++i) {
    std::string word = p.grammar_trigger_words.data[i].ToString();
    // The name of a control token never occurs in the text.
    const int32_t id = tokenizer.FindToken(word);
    if (id >= 0 && tokenizer.IsControlToken(id)) {
      tokens.insert(id);
    } else {
      words.push_back(std::move(word));
    }
  }
  return std::make_unique<GrammarSampler>(std::move(matcher), std::move(vocab), std::move(words), std::move(tokens));
}

std::unique_ptr<Sampler> MakeSampler(const SamplerParams& p, const GgufTokenizer& tokenizer, size_t vocab_size) {
  switch (p.kind) {
    case SamplerKind::None:
    case SamplerKind::Grammar: break;
    case SamplerKind::Penalties: return std::make_unique<PenaltiesSampler>(p);
    case SamplerKind::Dry: {
      std::vector<std::string> breakers;
      for (size_t i = 0; i < p.dry_breakers.length; ++i) breakers.push_back(p.dry_breakers.data[i].ToString());
      return std::make_unique<DrySampler>(p, tokenizer, breakers);
    }
    case SamplerKind::TopNSigma: return std::make_unique<TopNSigmaSampler>(p);
    case SamplerKind::TopK: return std::make_unique<TopKSampler>(p);
    case SamplerKind::TypicalP: return std::make_unique<TypicalSampler>(p);
    case SamplerKind::TopP: return std::make_unique<TopPSampler>(p);
    case SamplerKind::MinP: return std::make_unique<MinPSampler>(p);
    case SamplerKind::Xtc: return std::make_unique<XtcSampler>(p);
    case SamplerKind::Temperature: return std::make_unique<TemperatureSampler>(p);
    case SamplerKind::LogitBias: return std::make_unique<LogitBiasSampler>(p);
    case SamplerKind::Greedy: return std::make_unique<GreedySampler>();
    case SamplerKind::Distribution: return std::make_unique<DistributionSampler>(p);
    case SamplerKind::Mirostat:
    case SamplerKind::MirostatV2: return std::make_unique<MirostatSampler>(p, vocab_size);
  }
  return nullptr;
}

}  // namespace

Result CreateSamplerChain(ISamplerChain** out_chain) noexcept {
  XPCOM_ENSURE_ARG_POINTER(out_chain);
  *out_chain = nullptr;
  try {
    return xpcom::MakeCom<SamplerChainImpl>()->QueryInterface(xpcom::InterfaceId<ISamplerChain>(),
                                                              reinterpret_cast<void**>(out_chain));
  } catch (...) {
    return Result::ErrOutOfMemory;
  }
}

Result CreateSampler(const GgufTokenizer& tokenizer,
                     size_t vocab_size,
                     const std::function<std::shared_ptr<const GrammarVocab>()>& grammar_vocab,
                     const ToolGrammarMaker& make_tool_grammar,
                     const SamplerParams* params,
                     ISampler** out_sampler,
                     xpcom::IBuffer** out_error) noexcept {
  if (out_error != nullptr) *out_error = nullptr;
  XPCOM_ENSURE_ARG_POINTER(out_sampler);
  *out_sampler = nullptr;
  XPCOM_ENSURE_ARG_POINTER(params);
  try {
    std::string error;
    std::unique_ptr<Sampler> sampler;
    if (params->struct_size < sizeof(uint32_t)) {
      error = "struct_size is not set";
    } else {
      SamplerParams p{};
      std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
      error = FindError(p, vocab_size);
      if (error.empty()) {
        sampler = p.kind == SamplerKind::Grammar ? MakeGrammar(p, tokenizer, grammar_vocab(), make_tool_grammar, error)
                                                 : MakeSampler(p, tokenizer, vocab_size);
      }
      if (error.empty() && !sampler) error = "there is no sampler of this kind";
    }
    if (!sampler) {
      if (out_error != nullptr) (void)xpcom::CreateStringBuffer(error, out_error);
      return Result::ErrInvalidArg;
    }
    auto com = xpcom::MakeCom<SamplerImpl>(std::move(sampler), vocab_size);
    return com->QueryInterface(xpcom::InterfaceId<ISampler>(), reinterpret_cast<void**>(out_sampler));
  } catch (const std::bad_alloc&) {
    return Result::ErrOutOfMemory;
  } catch (...) {
    return Result::ErrFailure;
  }
}

}  // namespace litenpu::llm
