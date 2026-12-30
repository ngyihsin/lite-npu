// Tests of the samplers behind ISamplerFactoryExt. The expected candidates and tokens come from llama.cpp's samplers
// with the same input.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using xpcom::Result;

namespace {

constexpr float kInfinity = std::numeric_limits<float>::infinity();
constexpr int32_t kFirstByte = 3;  // the token of byte 0

// The vocabulary is <unk>, <s>, </s> and one token per byte.
struct Session {
  xpcom::ComPtr<IRuntime> rt = sdk::AcquireRuntime();
  xpcom::ComPtr<INpuDevice> dev;
  xpcom::ComPtr<IModel> model;

  Session() {
    llm::SyntheticLlamaConfig cfg{};
    cfg.n_layers = 1;
    cfg.n_embd = 32;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.n_ff = 64;
    cfg.weight_type = DataType::F32;
    cfg.tokenizer_model = "llama";
    cfg.custom_vocab = {"<unk>", "<s>", "</s>"};
    cfg.custom_token_types = {2, 3, 3};
    for (int c = 0; c < 256; ++c) {
      char name[8];
      std::snprintf(name, sizeof(name), "<0x%02X>", c);
      cfg.custom_vocab.emplace_back(name);
      cfg.custom_token_types.push_back(6);
    }
    cfg.custom_scores.assign(cfg.custom_vocab.size(), -1.0f);
    cfg.add_space_prefix = false;
    dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
  }

  // The error, or "" if the sampler can be created.
  std::string ErrorOf(const SamplerParams& p) {
    Result hr = Result::Ok;
    std::string error;
    const auto chain = sdk::CreateSamplerChain(model.Get(), {p}, &hr, &error);
    EXPECT_EQ(chain == nullptr, hr == Result::ErrInvalidArg);
    EXPECT_EQ(chain == nullptr, !error.empty());
    return error;
  }
};

SamplerParams Params(SamplerKind kind) {
  SamplerParams p{};
  p.kind = kind;
  return p;
}

using Candidates = std::vector<TokenCandidate>;

const std::vector<float> kLogits = {1.5f, -0.5f, 3.0f, 0.25f, 2.75f, -2.0f, 1.0f, 0.0f, 2.0f, -1.0f};
const std::vector<int32_t> kHistory = {0, 1, 2, 2, 1, 2, 3, 0, 1, 2};

Candidates FromLogits(const std::vector<float>& logits) {
  Candidates list;
  for (float logit : logits) list.push_back({static_cast<int32_t>(list.size()), logit, 0.0f});
  return list;
}

// Returns the candidates that are left.
Candidates Apply(ISampler* sampler, Candidates list, int32_t* selected = nullptr, Result expected = Result::Ok) {
  TokenCandidates c{};
  c.data = list.data();
  c.size = list.size();
  EXPECT_EQ(sampler->Apply(&c), expected);
  if (selected != nullptr) *selected = c.selected;
  list.resize(c.size);
  return list;
}

bool Same(const Candidates& got, const Candidates& expected) {
  bool same = got.size() == expected.size();
  for (size_t i = 0; same && i < got.size(); ++i) {
    same = got[i].id == expected[i].id &&
           (got[i].logit == expected[i].logit || std::fabs(got[i].logit - expected[i].logit) < 1e-4f);
  }
  if (!same) {
    for (const TokenCandidate& t : got) std::fprintf(stderr, " {%d, %g}", t.id, static_cast<double>(t.logit));
    std::fprintf(stderr, "\n");
  }
  return same;
}

// A sampler of the application. Always selects the same place, and records what it is told.
class PickToken final : public xpcom::Implements<PickToken, ISampler> {
 public:
  XPCOM_METHOD_IMPL(Result) Apply(TokenCandidates* c) override {
    ++applied;
    c->selected = pick;
    return Result::Ok;
  }
  XPCOM_METHOD_IMPL(Result) Accept(int32_t token_id) override {
    accepted.push_back(token_id);
    return Result::Ok;
  }
  XPCOM_METHOD_IMPL(Result) Reset() override {
    accepted.clear();
    ++resets;
    return Result::Ok;
  }
  int32_t pick = 0;
  int applied = 0;
  int resets = 0;
  std::vector<int32_t> accepted;
};

}  // namespace

TEST_CASE(SamplersKeepAndChangeTheRightCandidates) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    const auto run = [&](const SamplerParams& p, const std::vector<int32_t>& history = {}) {
      auto chain = sdk::CreateSamplerChain(s.model.Get(), {p});
      if (!chain) return Candidates{};
      for (int32_t id : history) EXPECT_EQ(chain->Accept(id), Result::Ok);
      return Apply(chain.Get(), FromLogits(kLogits));
    };

    auto p = Params(SamplerKind::Penalties);
    p.repeat_penalty = 1.25f;
    p.frequency_penalty = 0.5f;
    p.presence_penalty = 0.25f;
    p.repeat_last_n = 5;
    EXPECT_TRUE(Same(run(p, kHistory), FromLogits({0.45f, -1.375f, 1.15f, -0.55f, 2.75f, -2.0f, 1.0f, 0.0f, 2.0f, -1.0f})));

    p = Params(SamplerKind::Dry);
    p.dry_multiplier = 0.5f;
    p.dry_base = 2.0f;
    p.dry_allowed_length = 1;
    p.dry_last_n = 10;
    EXPECT_TRUE(Same(run(p, kHistory), FromLogits({1.5f, -1.0f, 1.0f, -0.75f, 2.75f, -2.0f, 1.0f, 0.0f, 2.0f, -1.0f})));
    p.dry_last_n = 6;
    EXPECT_TRUE(Same(run(p, kHistory), FromLogits({1.5f, -0.5f, 3.0f, -0.75f, 2.75f, -2.0f, 1.0f, 0.0f, 2.0f, -1.0f})));

    p = Params(SamplerKind::TopNSigma);
    p.top_n_sigma = 1.0f;
    const float no = -kInfinity;
    EXPECT_TRUE(Same(run(p), FromLogits({1.5f, no, 3.0f, no, 2.75f, no, no, no, 2.0f, no})));

    p = Params(SamplerKind::TopK);
    p.top_k = 2;
    EXPECT_TRUE(Same(run(p), {{2, 3.0f}, {4, 2.75f}}));
    p.top_k = 0;
    EXPECT_TRUE(Same(run(p), FromLogits(kLogits)));

    p = Params(SamplerKind::TypicalP);
    p.typical_p = 0.45f;  // 8 and 4 have 0.43
    EXPECT_TRUE(Same(run(p), {{8, 2.0f}, {4, 2.75f}, {2, 3.0f}}));
    p.typical_p = 0.1f;
    p.min_keep = 4;
    EXPECT_TRUE(Same(run(p), {{8, 2.0f}, {4, 2.75f}, {2, 3.0f}, {0, 1.5f}}));

    p = Params(SamplerKind::TopP);
    p.top_p = 0.7f;
    EXPECT_TRUE(Same(run(p), {{2, 3.0f}, {4, 2.75f}, {8, 2.0f}}));
    p.top_p = 0.1f;
    p.min_keep = 4;
    EXPECT_TRUE(Same(run(p), {{2, 3.0f}, {4, 2.75f}, {8, 2.0f}, {0, 1.5f}}));

    p = Params(SamplerKind::MinP);
    p.min_p = 0.2f;
    EXPECT_TRUE(Same(run(p), {{0, 1.5f}, {2, 3.0f}, {4, 2.75f}, {8, 2.0f}}));
    p.min_keep = 6;
    EXPECT_TRUE(Same(run(p), {{2, 3.0f}, {4, 2.75f}, {8, 2.0f}, {0, 1.5f}, {6, 1.0f}, {3, 0.25f}}));

    p = Params(SamplerKind::Xtc);
    p.xtc_probability = 1.0f;
    p.xtc_threshold = 0.1f;  // 2, 4 and 8 are likely, and 8 stays
    const auto xtc = run(p);
    EXPECT_TRUE(xtc.size() == 8u && xtc[0].id == 8);
    p.xtc_threshold = 0.15f;
    EXPECT_TRUE(Same(run(p), {{4, 2.75f}, {8, 2.0f}, {0, 1.5f}, {6, 1.0f}, {3, 0.25f}, {7, 0.0f}, {1, -0.5f}, {9, -1.0f}, {5, -2.0f}}));
    p.min_keep = 10;
    EXPECT_EQ(run(p).size(), 10u);

    p = Params(SamplerKind::Temperature);
    p.temperature = 0.5f;
    EXPECT_TRUE(Same(run(p), FromLogits({3.0f, -1.0f, 6.0f, 0.5f, 5.5f, -4.0f, 2.0f, 0.0f, 4.0f, -2.0f})));
    p.temperature = 0.0f;
    EXPECT_TRUE(Same(run(p), FromLogits({no, no, 3.0f, no, no, no, no, no, no, no})));
    p.temperature = 1.0f;
    p.dynatemp_range = 0.5f;
    p.dynatemp_exponent = 2.0f;
    EXPECT_TRUE(Same(run(p), {{2, 3.01233f}, {4, 2.76131f}, {8, 2.00822f}, {0, 1.50617f}, {6, 1.00411f},
                              {3, 0.251028f}, {7, 0.0f}, {1, -0.502056f}, {9, -1.00411f}, {5, -2.00822f}}));

    p = Params(SamplerKind::LogitBias);
    const TokenBias bias[] = {{2, no}, {5, 3.0f}, {5, 1.5f}};
    p.logit_bias = {bias, 3};
    EXPECT_TRUE(Same(run(p), FromLogits({1.5f, -0.5f, no, 0.25f, 2.75f, 2.5f, 1.0f, 0.0f, 2.0f, -1.0f})));
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(RandomSamplersDrawTheSameTokensEverywhere) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    const auto draw = [&](ISampler* chain) {
      std::vector<int32_t> ids;
      for (int i = 0; i < 24; ++i) {
        int32_t selected = -1;
        const Candidates left = Apply(chain, FromLogits(kLogits), &selected);
        ids.push_back(selected >= 0 ? left[static_cast<size_t>(selected)].id : static_cast<int32_t>(left.size()));
      }
      return ids;
    };
    const std::vector<int32_t> dist = {2, 2, 8, 2, 2, 2, 1, 2, 0, 4, 8, 2, 2, 4, 4, 4, 2, 8, 2, 4, 2, 7, 2, 6};
    const std::vector<int32_t> mirostat = {2, 2, 8, 2, 2, 2, 2, 2, 2, 4, 8, 2, 2, 4, 4, 4, 2, 0, 2, 4, 2, 8, 2, 4};
    const std::vector<int32_t> xtc_sizes = {9,  9,  10, 9, 9, 10, 10, 9, 10, 9,  10, 9,
                                            10, 9, 9,  9, 9, 9,  9,  10, 10, 10, 10, 9};
    for (const auto& [kind, expected] : {std::pair{SamplerKind::Distribution, dist}, std::pair{SamplerKind::MirostatV2, mirostat},
                                         std::pair{SamplerKind::Xtc, xtc_sizes}}) {
      auto p = Params(kind);
      p.seed = 7;
      p.mirostat_tau = 1.5f;
      p.mirostat_eta = 0.3f;
      p.xtc_probability = 0.5f;
      p.xtc_threshold = 0.15f;
      auto chain = sdk::CreateSamplerChain(s.model.Get(), {p});
      ASSERT_TRUE(chain != nullptr);
      EXPECT_TRUE(draw(chain.Get()) == expected);
      EXPECT_TRUE(draw(chain.Get()) != expected);
      EXPECT_EQ(chain->Reset(), Result::Ok);
      EXPECT_TRUE(draw(chain.Get()) == expected);
    }

    // Mirostat draws no number if there is nothing to choose from. A reset also undoes what it learned.
    auto v2 = Params(SamplerKind::MirostatV2);
    v2.seed = 7;
    v2.mirostat_tau = 1.5f;
    v2.mirostat_eta = 0.0f;
    auto twice = sdk::CreateSamplerChain(s.model.Get(), {v2});
    ASSERT_TRUE(twice != nullptr);
    const std::vector<int32_t> fixed = draw(twice.Get());
    EXPECT_EQ(twice->Reset(), Result::Ok);
    (void)Apply(twice.Get(), FromLogits({1.0f}));
    EXPECT_TRUE(draw(twice.Get()) == fixed);
    v2.mirostat_eta = 3.0f;
    twice = sdk::CreateSamplerChain(s.model.Get(), {v2});
    ASSERT_TRUE(twice != nullptr);
    for (int i = 0; i < 8; ++i) (void)Apply(twice.Get(), FromLogits({3.0f, 3.0f}));  // surprising
    EXPECT_EQ(twice->Reset(), Result::Ok);
    const std::vector<int32_t> after_reset = draw(twice.Get());
    twice = sdk::CreateSamplerChain(s.model.Get(), {v2});
    ASSERT_TRUE(twice != nullptr);
    EXPECT_TRUE(draw(twice.Get()) == after_reset);

    // Version 1 of Mirostat estimates how many tokens to keep from the size of the vocabulary, so just check that it
    // reaches the target.
    auto p = Params(SamplerKind::Mirostat);
    p.mirostat_tau = 1.5f;
    auto chain = sdk::CreateSamplerChain(s.model.Get(), {p});
    ASSERT_TRUE(chain != nullptr);
    double surprise = 0.0;
    for (int i = 0; i < 500; ++i) {
      int32_t selected = -1;
      const Candidates left = Apply(chain.Get(), FromLogits(kLogits), &selected);
      ASSERT_TRUE(selected >= 0);
      surprise -= std::log2(static_cast<double>(left[static_cast<size_t>(selected)].p)) / 500.0;
    }
    EXPECT_TRUE(surprise > 1.3 && surprise < 1.7);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(DryStopsAtBreakers) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    // How much the "z" that would repeat "xyz" is lowered after "xyzxy".
    const auto lowered = [&](const std::vector<xpcom::StringView>& breakers) {
      auto p = Params(SamplerKind::Dry);
      p.dry_multiplier = 1.0f;
      p.dry_base = 2.0f;
      p.dry_allowed_length = 1;
      p.dry_breakers = {breakers.data(), breakers.size()};
      auto chain = sdk::CreateSamplerChain(s.model.Get(), {p});
      if (!chain) return -1.0f;
      for (char c : std::string("xyzxy")) EXPECT_EQ(chain->Accept(kFirstByte + c), Result::Ok);
      return -Apply(chain.Get(), {{kFirstByte + 'z', 0.0f}, {kFirstByte + 'a', 0.0f}})[0].logit;
    };
    EXPECT_EQ(lowered({}), 2.0f);           // "xy" is repeated
    EXPECT_EQ(lowered({"x"}), 1.0f);        // only "y" counts
    EXPECT_EQ(lowered({"y"}), 0.0f);        // nothing is left after the breaker
    EXPECT_EQ(lowered({"z"}), 0.0f);        // never lowers a breaker
    EXPECT_EQ(lowered({"zx"}), 1.0f);       // a breaker of two tokens
    EXPECT_EQ(lowered({"zy", "q"}), 2.0f);  // does not occur
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(SamplersSurviveUnusualLogits) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<std::vector<float>> inputs = {
        {}, {1.0f}, {-kInfinity}, {-kInfinity, -kInfinity}, {nan, 1.0f, nan}, {kInfinity, 1.0f, kInfinity, nan},
        {0.0f, 0.0f, 0.0f}, {3e38f, -3e38f, 3e38f}, {-kInfinity, 2.0f, -kInfinity}, std::vector<float>(300, 1.0f)};
    for (uint32_t kind = 1; kind <= static_cast<uint32_t>(SamplerKind::MirostatV2); ++kind) {
      for (const uint32_t min_keep : {0u, 3u, 1000u}) {
        auto p = Params(static_cast<SamplerKind>(kind));
        p.min_keep = min_keep;
        p.typical_p = 0.5f;
        p.xtc_probability = 1.0f;
        p.top_n_sigma = 1.0f;
        p.dynatemp_range = 0.8f;
        p.repeat_penalty = 1.1f;
        p.dry_multiplier = 1.0f;
        const TokenBias bias[] = {{1, 1.0f}};
        p.logit_bias = {bias, 1};
        auto chain = sdk::CreateSamplerChain(s.model.Get(), {p});
        ASSERT_TRUE(chain != nullptr);
        for (int32_t id : kHistory) (void)chain->Accept(id);
        for (const auto& logits : inputs) {
          bool possible = false;
          for (float l : logits) possible = possible || l > -kInfinity;
          const bool selects = p.kind >= SamplerKind::Greedy;
          int32_t selected = -1;
          const Candidates left = Apply(chain.Get(), FromLogits(logits), &selected,
                                        selects && !possible ? Result::ErrNotFound : Result::Ok);
          EXPECT_EQ(left.empty(), logits.empty());
          EXPECT_EQ(selected >= 0, selects && possible);
          if (selected < 0) continue;
          ASSERT_TRUE(static_cast<size_t>(selected) < left.size());
          EXPECT_TRUE(left[static_cast<size_t>(selected)].logit > -kInfinity);
        }
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(SamplerParametersAreChecked) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    EXPECT_EQ(s.ErrorOf(Params(SamplerKind::TopK)), "");
    EXPECT_EQ(s.ErrorOf(Params(SamplerKind::None)), "there is no sampler of this kind");
    EXPECT_EQ(s.ErrorOf(Params(static_cast<SamplerKind>(99))), "there is no sampler of this kind");

    auto p = Params(SamplerKind::TopP);
    p.top_p = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(s.ErrorOf(p), "top_p is not a finite number");
    p = Params(SamplerKind::Penalties);
    p.repeat_penalty = 0.0f;
    EXPECT_EQ(s.ErrorOf(p), "repeat_penalty must be more than 0");
    p = Params(SamplerKind::Temperature);
    p.dynatemp_exponent = -1.0f;
    EXPECT_EQ(s.ErrorOf(p), "dynatemp_exponent must not be negative");
    p = Params(SamplerKind::Dry);
    p.dry_base = 0.5f;
    EXPECT_EQ(s.ErrorOf(p), "dry_base must be at least 1");
    p = Params(SamplerKind::Dry);
    p.dry_multiplier = -1.0f;
    EXPECT_EQ(s.ErrorOf(p), "dry_multiplier must not be negative");
    p = Params(SamplerKind::Dry);
    const std::string long_text(41, 'x');
    const xpcom::StringView breakers[] = {"", long_text};
    p.dry_breakers = {breakers, 1};
    EXPECT_EQ(s.ErrorOf(p), "one of the dry_breakers is empty");
    p.dry_breakers = {breakers + 1, 1};
    EXPECT_EQ(s.ErrorOf(p), "one of the dry_breakers is longer than 40 bytes");
    p.dry_breakers = {nullptr, 1};
    EXPECT_EQ(s.ErrorOf(p), "dry_breakers has no data");
    const std::vector<xpcom::StringView> many(65, "x");
    p.dry_breakers = {many.data(), many.size()};
    EXPECT_EQ(s.ErrorOf(p), "more than 64 dry_breakers");
    p = Params(SamplerKind::LogitBias);
    const TokenBias bias[] = {{259, 1.0f}, {-1, 1.0f}, {5, kInfinity}};
    p.logit_bias = {bias, 1};
    EXPECT_EQ(s.ErrorOf(p), "logit_bias: there is no token 259");
    p.logit_bias = {bias + 1, 1};
    EXPECT_EQ(s.ErrorOf(p), "logit_bias: there is no token -1");
    p.logit_bias = {bias + 2, 1};
    EXPECT_EQ(s.ErrorOf(p), "logit_bias: a bias must be a number or minus infinity");
    p.logit_bias = {nullptr, 1};
    EXPECT_EQ(s.ErrorOf(p), "logit_bias has no data");

    auto factory = xpcom::QueryInterface<ISamplerFactoryExt>(s.model.Get());
    ASSERT_TRUE(factory != nullptr);
    xpcom::ComPtr<ISampler> sampler;
    p = Params(SamplerKind::TopK);
    EXPECT_EQ(factory->CreateSampler(nullptr, sampler.Put(), nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(factory->CreateSampler(&p, nullptr, nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(factory->CreateChain(nullptr), Result::ErrInvalidPointer);
    p.kind = SamplerKind::None;
    EXPECT_EQ(factory->CreateSampler(&p, sampler.Put(), nullptr), Result::ErrInvalidArg);
    p.kind = SamplerKind::TopK;
    p.struct_size = 0;
    EXPECT_EQ(factory->CreateSampler(&p, sampler.Put(), nullptr), Result::ErrInvalidArg);
    // Built against a shorter struct: the rest has its defaults.
    p.struct_size = static_cast<uint32_t>(offsetof(SamplerParams, repeat_penalty));
    p.repeat_penalty = -1.0f;
    p.top_k = 1;
    ASSERT_EQ(factory->CreateSampler(&p, sampler.Put(), nullptr), Result::Ok);
    EXPECT_EQ(Apply(sampler.Get(), FromLogits(kLogits)).size(), 1u);

    EXPECT_EQ(sampler->Accept(-1), Result::ErrInvalidArg);
    EXPECT_EQ(sampler->Accept(259), Result::ErrInvalidArg);
    EXPECT_EQ(sampler->Accept(258), Result::Ok);
    EXPECT_EQ(sampler->Apply(nullptr), Result::ErrInvalidPointer);
    TokenCandidates c{};
    c.size = 1;
    EXPECT_EQ(sampler->Apply(&c), Result::ErrInvalidArg);
    c.size = 0;
    EXPECT_EQ(sampler->Apply(&c), Result::Ok);
    c.struct_size = 4;
    EXPECT_EQ(sampler->Apply(&c), Result::ErrInvalidArg);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(ChainsRunSamplersInOrder) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    auto top_k = Params(SamplerKind::TopK);
    top_k.top_k = 1;
    const TokenBias bias[] = {{2, -kInfinity}};
    auto ban = Params(SamplerKind::LogitBias);
    ban.logit_bias = {bias, 1};
    const auto greedy = Params(SamplerKind::Greedy);

    int32_t selected = -1;
    auto chain = sdk::CreateSamplerChain(s.model.Get(), {ban, top_k, greedy});
    ASSERT_TRUE(chain != nullptr);
    EXPECT_EQ(Apply(chain.Get(), FromLogits(kLogits), &selected)[0].id, 4);
    EXPECT_EQ(selected, 0);
    chain = sdk::CreateSamplerChain(s.model.Get(), {top_k, ban, greedy});
    ASSERT_TRUE(chain != nullptr);
    (void)Apply(chain.Get(), FromLogits(kLogits), nullptr, Result::ErrNotFound);

    // Penalties change the order that an earlier sampler made.
    auto all = Params(SamplerKind::TopK);
    all.top_k = 10;
    auto penalties = Params(SamplerKind::Penalties);
    penalties.repeat_penalty = 2.0f;
    auto ordered = sdk::CreateSamplerChain(s.model.Get(), {all, penalties, top_k});
    ASSERT_TRUE(ordered != nullptr);
    EXPECT_EQ(ordered->Accept(2), Result::Ok);
    EXPECT_EQ(Apply(ordered.Get(), FromLogits(kLogits))[0].id, 4);

    uint32_t count = 0;
    EXPECT_EQ(chain->GetSamplerCount(&count), Result::Ok);
    EXPECT_EQ(count, 3u);
    xpcom::ComPtr<ISampler> first;
    EXPECT_EQ(chain->GetSamplerAt(3, first.Put()), Result::ErrOutOfRange);
    ASSERT_EQ(chain->GetSamplerAt(0, first.Put()), Result::Ok);
    chain.Reset();  // the sampler outlives it
    EXPECT_EQ(Apply(first.Get(), FromLogits(kLogits))[0].id, 2);

    // Stops at the first sampler that selects, but tells all about the token.
    chain = sdk::CreateSamplerChain(s.model.Get(), {});
    ASSERT_TRUE(chain != nullptr);
    auto a = xpcom::MakeCom<PickToken>();
    auto b = xpcom::MakeCom<PickToken>();
    a->pick = 3;
    EXPECT_EQ(chain->Add(a.Get()), Result::Ok);
    EXPECT_EQ(chain->Add(b.Get()), Result::Ok);
    (void)Apply(chain.Get(), FromLogits(kLogits), &selected);
    EXPECT_EQ(selected, 3);
    EXPECT_EQ(a->applied, 1);
    EXPECT_EQ(b->applied, 0);
    EXPECT_EQ(chain->Accept(3), Result::Ok);
    EXPECT_TRUE(b->accepted == std::vector<int32_t>{3});

    EXPECT_EQ(chain->Add(nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(chain->Add(chain.Get()), Result::ErrInvalidArg);
    EXPECT_TRUE(xpcom::QueryInterface<ISampler>(chain.Get()) != nullptr);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GenerateExUsesTheSampler) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    xpcom::ComPtr<IInferenceContext> ctx;
    ContextParams cp{};
    cp.max_seq_len = 64;
    ASSERT_EQ(s.model->CreateContext(cp, ctx.Put()), Result::Ok);
    const std::vector<int32_t> prompt = {1, 70, 71, 72};
    std::vector<int32_t> ids;
    const auto run = [&](GenerationExParams p) {
      ids.clear();
      p.max_new_tokens = 6;
      p.stop_token_id = 999999;
      std::string text;
      return sdk::GenerateExWithCallback(
          ctx.Get(), prompt, p,
          [&](int32_t id, xpcom::StringView) {
            ids.push_back(id);
            return true;
          },
          text);
    };

    // The same as the built-in options.
    ASSERT_EQ(run({}), Result::Ok);
    const std::vector<int32_t> greedy_ids = ids;
    ASSERT_EQ(ids.size(), 6u);
    auto chain = sdk::CreateSamplerChain(s.model.Get(), {Params(SamplerKind::Greedy)});
    ASSERT_TRUE(chain != nullptr);
    GenerationExParams p{};
    p.sampler = chain.Get();
    ASSERT_EQ(run(p), Result::Ok);
    EXPECT_TRUE(ids == greedy_ids);

    // Each call starts the random numbers again.
    chain = sdk::CreateSamplerChain(s.model.Get(), {Params(SamplerKind::Distribution)});
    ASSERT_TRUE(chain != nullptr);
    p.sampler = chain.Get();
    ASSERT_EQ(run(p), Result::Ok);
    const std::vector<int32_t> random_ids = ids;
    EXPECT_TRUE(random_ids != greedy_ids);
    ASSERT_EQ(run(p), Result::Ok);
    EXPECT_TRUE(ids == random_ids);

    // An application's sampler is reset, and gets the whole prompt although most of it is in the KV cache.
    auto own = xpcom::MakeCom<PickToken>();
    own->pick = 80;
    own->accepted = {5};
    p.sampler = own.Get();
    ASSERT_EQ(run(p), Result::Ok);
    EXPECT_TRUE(ids == std::vector<int32_t>(6, 80));
    EXPECT_EQ(own->resets, 1);
    EXPECT_TRUE(own->accepted == (std::vector<int32_t>{1, 70, 71, 72, 80, 80, 80, 80, 80, 80}));

    for (const int32_t bad : {-1, 259, 1 << 30}) {
      own->pick = bad;
      EXPECT_EQ(run(p), Result::ErrNotFound);
    }

    // A caller that does not know the field yet.
    p.struct_size = static_cast<uint32_t>(offsetof(GenerationExParams, sampler));
    ASSERT_EQ(run(p), Result::Ok);
    EXPECT_TRUE(ids == greedy_ids);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

int main() { return litenpu_test::RunAll("test_samplers"); }
