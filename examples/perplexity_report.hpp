// The statistics of litenpu_perplexity and its file of reference probabilities, which is that of llama-perplexity.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <string>
#include <utility>
#include <vector>

namespace litenpu::ppl {

// How well one token was predicted, and how much that differs from the reference.
struct Score {
  double nll = 0.0;  // minus the logarithm of the probability of the right token
  double nll_base = 0.0;
  double kld = 0.0;
  bool same_top = false;
};

// Of the logits of one prediction.
struct Softmax {
  float max = 0.0f;
  size_t top = 0;
  float log_sum = 0.0f;  // log(sum(exp(logit - max)))
};

inline Softmax FindSoftmax(const float* logits, size_t n) {
  Softmax s{logits[0], 0, 0.0f};
  for (size_t i = 1; i < n; ++i) {
    if (logits[i] > s.max) {
      s.max = logits[i];
      s.top = i;
    }
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += std::exp(logits[i] - s.max);
  s.log_sum = static_cast<float>(std::log(sum));
  return s;
}

// A row of the file: a scale and a minimum as two floats, then a value for each token, padded to an even number.
// log(p) = scale * value + minimum. Probabilities below the best one / e^16 are raised to that.
inline size_t RowValues(size_t n_vocab) { return 2u * ((n_vocab + 1u) / 2u) + 4u; }

inline void EncodeRow(const float* logits, size_t n_vocab, const Softmax& softmax, uint16_t* out) {
  float min_logit = *std::min_element(logits, logits + n_vocab);
  min_logit = std::max(min_logit, softmax.max - 16.0f);
  const float head[2] = {(softmax.max - min_logit) / 65535.0f, min_logit - softmax.max - softmax.log_sum};
  std::memcpy(out, head, sizeof(head));
  std::fill(out + 4, out + RowValues(n_vocab), uint16_t{0});
  if (!(head[0] > 0.0f)) return;  // all tokens are equally likely
  const float inverse = 1.0f / head[0];
  for (size_t i = 0; i < n_vocab; ++i) {
    if (logits[i] > min_logit) {
      out[4u + i] = static_cast<uint16_t>(std::min(std::lrint(inverse * (logits[i] - min_logit)), 65535L));
    }
  }
}

inline bool IsValidRow(const uint16_t* row) {
  float head[2];
  std::memcpy(head, row, sizeof(head));
  // The most likely token has the value 65535, and no probability is above 1.
  return std::isfinite(head[0]) && head[0] >= 0.0f && std::isfinite(head[1]) && head[0] * 65535.0f + head[1] < 0.01f;
}

inline Score ScoreToken(const float* logits, const Softmax& softmax, size_t token) {
  Score s;
  s.nll = double{softmax.max} + softmax.log_sum - logits[token];
  return s;
}

// Also compares with a row of the reference file.
inline Score CompareToken(const float* logits, size_t n_vocab, const Softmax& softmax, size_t token, const uint16_t* row) {
  Score s = ScoreToken(logits, softmax, token);
  float head[2];
  std::memcpy(head, row, sizeof(head));
  const uint16_t* values = row + 4;
  s.nll_base = -(double{head[0]} * values[token] + head[1]);
  const float log_total = softmax.max + softmax.log_sum;
  size_t top = 0;
  for (size_t i = 0; i < n_vocab; ++i) {
    if (values[i] > values[top]) top = i;
    const float log_p = head[0] * static_cast<float>(values[i]) + head[1];
    if (log_p > -16.0f) s.kld += std::exp(log_p) * (log_p - logits[i] + log_total);
  }
  s.same_top = top == softmax.top;
  return s;
}

// A mean with its standard error, which is 0 for so few values that it says nothing.
struct Estimate {
  double mean = 0.0;
  double error = 0.0;
};

// The statistics that llama-perplexity shows, from the sums of all scores so far.
class Totals {
 public:
  void Add(const Score& s, bool compared) {
    ++count_;
    nll_.Add(s.nll);
    if (!compared) return;
    const double p_diff = std::exp(-s.nll) - std::exp(-s.nll_base);
    nll_base_.Add(s.nll_base);
    nll_product_ += s.nll * s.nll_base;
    kld_.Add(s.kld);
    p_diff_.Add(p_diff);
    p_diff_squared_.Add(p_diff * p_diff);
    same_top_ += s.same_top ? 1u : 0u;
    kld_values_.push_back(s.kld);
    p_diff_values_.push_back(p_diff);
  }

  size_t Count() const { return count_; }
  Estimate Perplexity() const { return Exp(nll_.Get(count_)); }
  Estimate BasePerplexity() const { return Exp(nll_base_.Get(count_)); }
  // ln(perplexity / that of the reference)
  Estimate LogRatio() const {
    const Estimate a = nll_.Get(count_), b = nll_base_.Get(count_);
    const auto n = static_cast<double>(count_);
    const double covariance = count_ > 10u ? (nll_product_ / n - a.mean * b.mean) / (n - 1.0) : 0.0;
    return {a.mean - b.mean, std::sqrt(std::max(0.0, a.error * a.error + b.error * b.error - 2.0 * covariance))};
  }
  Estimate Divergence() const { return kld_.Get(count_); }
  // The change of the probability of the right token
  Estimate ProbabilityChange() const { return p_diff_.Get(count_); }
  Estimate RmsProbabilityChange() const {
    const Estimate e = p_diff_squared_.Get(count_);
    const double rms = std::sqrt(e.mean);
    return {rms, rms > 0.0 ? 0.5 / rms * e.error : 0.0};
  }
  Estimate SameTop() const {
    if (count_ == 0u) return {};
    const double p = static_cast<double>(same_top_) / static_cast<double>(count_);
    return {p, count_ > 1u ? std::sqrt(p * (1.0 - p) / static_cast<double>(count_ - 1u)) : 0.0};
  }
  std::vector<double> SortedDivergences() const { return Sorted(kld_values_); }
  std::vector<double> SortedProbabilityChanges() const { return Sorted(p_diff_values_); }

 private:
  struct Sum {
    double sum = 0.0, squares = 0.0;
    void Add(double x) {
      sum += x;
      squares += x * x;
    }
    Estimate Get(size_t count) const {
      if (count == 0u) return {};
      const auto n = static_cast<double>(count);
      const double mean = sum / n, variance = squares / n - mean * mean;
      return {mean, variance > 0.0 && count > 10u ? std::sqrt(variance / (n - 1.0)) : 0.0};
    }
  };
  static Estimate Exp(const Estimate& e) { return {std::exp(e.mean), std::exp(e.mean) * e.error}; }
  static std::vector<double> Sorted(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v;
  }

  size_t count_ = 0, same_top_ = 0;
  Sum nll_, nll_base_, kld_, p_diff_, p_diff_squared_;
  double nll_product_ = 0.0;
  std::vector<double> kld_values_, p_diff_values_;
};

// The value below which a part of the sorted values is.
inline double Percentile(const std::vector<double>& sorted, double part) {
  if (sorted.empty()) return 0.0;
  const double at = std::clamp(part, 0.0, 1.0) * static_cast<double>(sorted.size() - 1u);
  const auto i = static_cast<size_t>(at);
  const double rest = at - static_cast<double>(i);
  return (1.0 - rest) * sorted[i] + rest * sorted[std::min(i + 1u, sorted.size() - 1u)];
}

// How many predictions of a chunk count: those of its second half, which have enough text before them.
inline size_t RowsOfChunk(uint32_t n_ctx) { return n_ctx - 1u - n_ctx / 2u; }

// The size of a whole reference file, or 0 if that is too much for 64 bits.
inline uint64_t ReferenceFileSize(uint32_t n_ctx, uint32_t n_vocab, uint32_t n_chunks) {
  const double about = (4.0 * n_ctx + 2.0 * static_cast<double>(RowsOfChunk(n_ctx)) * (n_vocab + 5.0)) * n_chunks;
  if (about > 1e18) return 0;
  return 20u + uint64_t{n_chunks} * (uint64_t{n_ctx} * 4u + uint64_t{RowsOfChunk(n_ctx)} * RowValues(n_vocab) * 2u);
}

struct Reference {
  uint32_t n_ctx = 0;
  uint32_t n_vocab = 0;
  uint32_t n_chunks = 0;
  std::vector<int32_t> tokens;  // n_ctx for each chunk
};

inline bool WriteReferenceHeader(std::ostream& out, const Reference& r) {
  const uint32_t sizes[3] = {r.n_ctx, r.n_vocab, r.n_chunks};
  out.write("_logits_", 8);
  out.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));
  out.write(reinterpret_cast<const char*>(r.tokens.data()), static_cast<std::streamsize>(r.tokens.size() * sizeof(int32_t)));
  return out.good();
}

// Reads all before the rows, and checks it against the size of the file and the model. An empty text means success.
inline std::string ReadReferenceHeader(std::istream& in, uint32_t n_vocab, Reference& out) {
  char magic[8] = {};
  uint32_t sizes[3] = {};
  in.seekg(0, std::ios::end);
  const std::streamoff end = in.tellg();
  in.seekg(0);
  in.read(magic, sizeof(magic));
  if (!in.good() || std::memcmp(magic, "_logits_", sizeof(magic)) != 0) return "it is not a file of reference probabilities";
  in.read(reinterpret_cast<char*>(sizes), sizeof(sizes));
  if (!in.good()) return "it is too short";
  out.n_ctx = sizes[0];
  out.n_vocab = sizes[1];
  out.n_chunks = sizes[2];
  if (out.n_vocab != n_vocab) {
    return "it is for a vocabulary of " + std::to_string(out.n_vocab) + " tokens, and the model has " + std::to_string(n_vocab);
  }
  if (out.n_ctx < 4u || out.n_ctx > INT32_MAX || out.n_chunks == 0u || out.n_chunks > INT32_MAX) return "its header is damaged";
  const uint64_t size = ReferenceFileSize(out.n_ctx, out.n_vocab, out.n_chunks);
  if (size == 0u || end < 0 || static_cast<uint64_t>(end) != size) {
    return "it should have " + std::to_string(size) + " bytes and has " + std::to_string(end) +
           ". Was the program that wrote it stopped?";
  }
  out.tokens.resize(size_t{out.n_ctx} * out.n_chunks);
  in.read(reinterpret_cast<char*>(out.tokens.data()), static_cast<std::streamsize>(out.tokens.size() * sizeof(int32_t)));
  if (!in.good()) return "it can not be read";
  for (int32_t token : out.tokens) {
    if (token < 0 || static_cast<uint32_t>(token) >= n_vocab) return "it has a token that does not exist";
  }
  return {};
}

}  // namespace litenpu::ppl
