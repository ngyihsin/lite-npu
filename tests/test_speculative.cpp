// Speculative decoding (ISpeculativeExt): always the same result as GenerateEx, whatever the drafts are.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using xpcom::Result;

// While this is positive, each larger allocation of this thread counts it down, and the one that gets to 0 fails.
static thread_local int g_allocations_until_failure = 0;
void* operator new(size_t size) {
  if (size > 64u && g_allocations_until_failure > 0 && --g_allocations_until_failure == 0) throw std::bad_alloc();
  if (void* p = std::malloc(size != 0u ? size : 1u)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {

constexpr uint32_t kVocab = 259;
constexpr int32_t kFirstByte = 3;  // the token of byte 0

// The vocabulary is <unk>, <s>, </s> and one token per byte.
llm::SyntheticLlamaConfig ModelConfig() {
  llm::SyntheticLlamaConfig cfg{};
  cfg.n_layers = 2;
  cfg.n_embd = 64;
  cfg.n_heads = 2;  // of 32, for the quantized caches
  cfg.n_kv_heads = 2;
  cfg.n_ff = 64;
  cfg.tokenizer_model = "llama";
  cfg.custom_vocab = {"<unk>", "<s>", "</s>"};
  cfg.custom_token_types = {2, 3, 3};
  for (int c = 0; c < 256; ++c) {
    char name[8];
    std::snprintf(name, sizeof(name), "<0x%02X>", static_cast<unsigned>(c));
    cfg.custom_vocab.emplace_back(name);
    cfg.custom_token_types.push_back(6);
  }
  cfg.custom_scores.assign(cfg.custom_vocab.size(), -1.0f);
  cfg.add_space_prefix = false;
  return cfg;
}

llm::SyntheticLlamaConfig WindowConfig() {
  auto cfg = ModelConfig();
  cfg.architecture = "gemma3";
  cfg.sliding_window = 5;
  cfg.sliding_window_pattern = 2;
  return cfg;
}

struct Model {
  xpcom::ComPtr<IRuntime> rt = sdk::AcquireRuntime();
  xpcom::ComPtr<INpuDevice> dev;
  xpcom::ComPtr<IModel> model;
  xpcom::ComPtr<IDrafterFactoryExt> factory;

  explicit Model(const llm::SyntheticLlamaConfig& cfg, BackendKind backend = BackendKind::Cpu) {
    if (backend != BackendKind::Cpu) EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), Result::Ok);
    dev = sdk::CreateDevice(rt.Get(), backend);
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);
    factory = xpcom::QueryInterface<IDrafterFactoryExt>(model.Get());
    EXPECT_TRUE(factory != nullptr);
  }

  xpcom::ComPtr<IInferenceContext> Context(uint32_t len, uint32_t sequences = 1) const {
    ContextExParams p{};
    p.max_seq_len = len;
    p.max_sequences = sequences;
    return sdk::CreateContextEx(model.Get(), p);
  }
  xpcom::ComPtr<IDrafter> Lookup(uint32_t min = 2, uint32_t max = 4) const {
    LookupDrafterParams p{};
    p.ngram_min = min;
    p.ngram_max = max;
    xpcom::ComPtr<IDrafter> out;
    EXPECT_EQ(factory->CreateLookupDrafter(&p, out.Put()), Result::Ok);
    return out;
  }
  xpcom::ComPtr<IDrafter> WithModel(IInferenceContext* context, float p_min = 0.0f) const {
    ModelDrafterParams p{};
    p.p_min = p_min;
    xpcom::ComPtr<IDrafter> out;
    EXPECT_EQ(factory->CreateModelDrafter(context, &p, out.Put()), Result::Ok);
    return out;
  }
};

class Recorder final : public xpcom::Implements<Recorder, ITokenStreamCallback> {
 public:
  explicit Recorder(size_t limit = std::numeric_limits<size_t>::max()) : limit_(limit) {}
  std::vector<int32_t> ids;
  std::vector<std::string> pieces;

  XPCOM_METHOD_IMPL(bool) OnToken(int32_t token_id, xpcom::StringView piece) override {
    ids.push_back(token_id);
    pieces.push_back(piece.ToString());
    return ids.size() < limit_;
  }

 private:
  size_t limit_;
};

// Knows what comes next, and gets some of it wrong.
class TestDrafter final : public xpcom::Implements<TestDrafter, IDrafter> {
 public:
  TestDrafter(std::vector<int32_t> expected, const Recorder* so_far, int percent_wrong, uint32_t seed)
      : expected_(std::move(expected)), so_far_(so_far), percent_wrong_(percent_wrong), rng_(seed) {}
  size_t calls = 0;
  size_t longest = 0;
  size_t most = std::numeric_limits<size_t>::max();  // tokens in a draft
  size_t fail_at = std::numeric_limits<size_t>::max();
  Result error = Result::ErrFailure;
  int32_t bad_token = 0;
  uint32_t extra_count = 0;

  XPCOM_METHOD_IMPL(Result) Draft(DraftRequest* request, uint32_t* out_count) override {
    EXPECT_EQ(request->seq_id, 0);
    EXPECT_TRUE(!request->tokens.Empty() && !request->out_tokens.Empty());
    EXPECT_EQ(request->tokens.data[request->tokens.length - 1u], so_far_->ids.back());
    longest = std::max(longest, request->out_tokens.length);
    *out_count = 0;
    const size_t at = so_far_->ids.size();
    while (*out_count < std::min(most, request->out_tokens.length) && at + *out_count < expected_.size()) {
      const bool wrong = static_cast<int>(rng_() % 100u) < percent_wrong_;
      request->out_tokens.data[*out_count] = wrong ? static_cast<int32_t>(rng_() % kVocab) : expected_[at + *out_count];
      ++*out_count;
    }
    if (calls++ != fail_at) return Result::Ok;
    if (bad_token != 0) request->out_tokens.data[*out_count - 1u] = bad_token;
    *out_count += extra_count;
    return error;
  }

 private:
  std::vector<int32_t> expected_;
  const Recorder* so_far_;
  int percent_wrong_;
  std::mt19937 rng_;
};

// All that can be seen after a generation.
struct Outcome {
  Result hr = Result::Ok;
  std::string text;
  std::vector<int32_t> ids;
  std::vector<std::string> pieces;
  uint32_t generated = 0;
  uint32_t reused = 0;
  uint32_t position = 0;
  std::vector<float> logits;
  std::string state;
  SpeculativeStats stats{};
};

void ReadContext(IInferenceContext* ctx, Outcome& o) {
  EXPECT_EQ(xpcom::QueryInterface<IGenerationExt>(ctx)->GetReusedTokenCount(&o.reused), Result::Ok);
  EXPECT_EQ(ctx->GetCurrentPosition(&o.position), Result::Ok);
  o.logits.resize(kVocab);
  EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(o.logits.data(), o.logits.size())), Result::Ok);
  xpcom::ComPtr<xpcom::IBuffer> state;
  EXPECT_EQ(xpcom::QueryInterface<IKvCacheExt>(ctx)->SaveState(state.Put()), Result::Ok);
  if (state) o.state = state->AsStringView().ToString();
}

Outcome Run(IInferenceContext* ctx, const std::vector<int32_t>& prompt, GenerationExParams params, Recorder* recorder,
            SpeculativeParams* speculative = nullptr) {
  Outcome o;
  xpcom::ComPtr<xpcom::IBuffer> text;
  GenerationStats stats{};
  const Int32Slice tokens(prompt.data(), prompt.size());
  if (speculative == nullptr) {
    o.hr = xpcom::QueryInterface<IGenerationExt>(ctx)->GenerateEx(tokens, &params, recorder, text.Put(), &stats);
  } else {
    o.hr = xpcom::QueryInterface<ISpeculativeExt>(ctx)->GenerateSpeculative(tokens, &params, speculative, recorder,
                                                                            text.Put(), &stats, &o.stats);
  }
  if (text) o.text = text->AsStringView().ToString();
  o.ids = recorder->ids;
  o.pieces = recorder->pieces;
  o.generated = stats.generated_tokens;
  ReadContext(ctx, o);
  return o;
}

bool Same(const Outcome& a, const Outcome& b) {
  const std::pair<const char*, bool> parts[] = {
      {"result", a.hr == b.hr}, {"text", a.text == b.text}, {"tokens", a.ids == b.ids}, {"pieces", a.pieces == b.pieces},
      {"count", a.generated == b.generated}, {"reused", a.reused == b.reused}, {"position", a.position == b.position},
      {"logits", a.logits == b.logits}, {"state", a.state == b.state}};
  bool same = true;
  for (const auto& [name, equal] : parts) {
    if (!equal) std::cerr << "different " << name << "\n";
    same = same && equal;
  }
  return same;
}

std::vector<int32_t> Bytes(const std::string& text) {
  std::vector<int32_t> out{1};
  for (const char c : text) out.push_back(kFirstByte + static_cast<unsigned char>(c));
  return out;
}

xpcom::ComPtr<IDrafter> AsDrafter(const xpcom::ComPtr<TestDrafter>& d) {
  return xpcom::QueryInterface<IDrafter>(d.Get());
}

}  // namespace

TEST_CASE(AnyDraftGivesTheResultOfGenerateEx) {
  {
    uint64_t accepted = 0, rejected = 0, shifted = 0, stopped = 0, windows = 0, capped = 0;
    for (const BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      for (const bool windowed : {false, true}) {
        const Model m(windowed ? WindowConfig() : ModelConfig(), backend);
        for (uint32_t round = 0; round < 48; ++round) {
          std::mt19937 rng(round + (windowed ? 1000u : 0u));
          const auto below = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
          ContextExParams cp{};
          cp.max_seq_len = 40u + below(30);
          constexpr DataType kTypes[] = {DataType::F32, DataType::F16, DataType::Q8_0, DataType::Q4_0};
          cp.k_cache_type = cp.v_cache_type = kTypes[round % 4u];
          cp.small_window_cache = windowed && below(4) != 0u ? 1u : 0u;
          cp.max_ubatch_tokens = below(3) == 0u ? 512u : 1u + below(9);
          cp.max_sequences = below(6) == 0u ? 2u : 1u;
          auto plain = sdk::CreateContextEx(m.model.Get(), cp);
          auto fast = sdk::CreateContextEx(m.model.Get(), cp);
          ASSERT_TRUE(plain != nullptr && fast != nullptr);
          windows += cp.small_window_cache;

          std::vector<int32_t> prompt = Bytes("abcabc");
          for (int turn = 0; turn < 3; ++turn) {
            for (uint32_t i = below(6); i > 0u; --i) prompt.push_back(static_cast<int32_t>(kFirstByte + below(256)));
            GenerationExParams gp{};
            gp.max_new_tokens = below(5) == 0u ? below(4) : 1u + below(50);
            gp.temperature = below(2) == 0u ? 0.0f : 0.8f;
            gp.seed = round;
            gp.repeat_penalty = below(2) == 0u ? 1.0f : 1.3f;
            gp.presence_penalty = below(3) == 0u ? 0.5f : 0.0f;
            gp.context_shift = below(2);
            gp.context_keep = below(6);
            if (below(5) == 0u) gp.stop_token_id = static_cast<int32_t>(kFirstByte + below(256));
            const std::string stop(1, static_cast<char>('a' + below(26)));
            const xpcom::StringView stops[] = {stop};
            if (below(4) == 0u) gp.stop_strings = {stops, 1};
            const size_t cancel_at = below(5) == 0u ? 1u + below(20) : 1000u;

            auto all = xpcom::MakeCom<Recorder>();
            auto wanted = xpcom::MakeCom<Recorder>(cancel_at);
            auto got = xpcom::MakeCom<Recorder>(cancel_at);
            const Outcome expected = Run(plain.Get(), prompt, gp, wanted.Get());
            constexpr int kWrong[] = {0, 10, 40, 100};
            auto drafter = xpcom::MakeCom<TestDrafter>(expected.ids, got.Get(), kWrong[below(4)], round);
            const auto as_drafter = AsDrafter(drafter);
            SpeculativeParams sp{};
            sp.drafter = as_drafter.Get();
            sp.draft_max = 1u + below(9);
            sp.draft_min = below(3) == 0u ? below(sp.draft_max + 1u) : 0u;
            sp.adaptive = below(2);
            const Outcome outcome = Run(fast.Get(), prompt, gp, got.Get(), &sp);
            if (!Same(outcome, expected)) std::cerr << "round " << round << ", turn " << turn << "\n";
            EXPECT_TRUE(Same(outcome, expected));
            EXPECT_TRUE(drafter->longest <= sp.draft_max);
            if (cp.small_window_cache != 0u && xpcom::QueryInterface<IKvCacheExt>(fast.Get()) != nullptr) {
              const bool is_small = 2u * 5u * cp.max_sequences + cp.max_ubatch_tokens < cp.max_seq_len;
              if (is_small) {
                EXPECT_TRUE(drafter->longest <= (cp.max_sequences > 1u ? 0u : std::min(5u, cp.max_ubatch_tokens - 1u)));
                ++capped;
              }
            }
            accepted += outcome.stats.accepted_tokens;
            rejected += outcome.stats.drafted_tokens - outcome.stats.accepted_tokens;
            shifted += prompt.size() + expected.ids.size() > cp.max_seq_len ? 1u : 0u;
            stopped += expected.ids.size() < gp.max_new_tokens ? 1u : 0u;
            // The next turn continues the text, or a part of it.
            prompt.insert(prompt.end(), expected.ids.begin(), expected.ids.end());
            prompt.erase(std::remove(prompt.begin(), prompt.end(), -1), prompt.end());
            if (prompt.size() > 35u || below(4) == 0u) prompt.resize(std::min<size_t>(prompt.size(), 1u + below(35)));
          }
        }
      }
    }
    EXPECT_TRUE(accepted > 1000u && rejected > 1000u && shifted > 50u && stopped > 50u && windows > 20u && capped > 50u);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GrammarsAndSamplersOnlySeeAcceptedTokens) {
  {
    const Model m(ModelConfig());
    auto samplers = xpcom::QueryInterface<ISamplerFactoryExt>(m.model.Get());
    ASSERT_TRUE(samplers != nullptr);
    uint32_t accepted = 0, rejected = 0;
    const std::string gbnf = "root ::= ([a-c] [0-9] [x-z] \" \")+";
    for (uint32_t round = 0; round < 24; ++round) {
      const auto with_samplers = [&](auto&& run) {
        xpcom::ComPtr<ISampler> grammar;
        SamplerParams g{};
        g.kind = SamplerKind::Grammar;
        g.grammar = gbnf;
        EXPECT_EQ(samplers->CreateSampler(&g, grammar.Put(), nullptr), Result::Ok);
        std::vector<SamplerParams> list(2);
        list[0].kind = SamplerKind::Penalties;
        list[0].repeat_penalty = 1.5f;
        list[0].repeat_last_n = 20;
        list[1].kind = round % 2u == 0u ? SamplerKind::MirostatV2 : SamplerKind::Greedy;
        list[1].seed = round;
        auto chain = sdk::CreateSamplerChain(m.model.Get(), list);
        EXPECT_TRUE(chain != nullptr);
        GenerationExParams gp{};
        gp.max_new_tokens = 30;
        if (round % 3u != 1u) gp.grammar = grammar.Get();
        if (round % 3u != 2u) gp.sampler = chain.Get();
        return run(gp);
      };
      const auto prompt = Bytes("some text");
      auto plain = m.Context(64), fast = m.Context(64);
      auto wanted = xpcom::MakeCom<Recorder>(), got = xpcom::MakeCom<Recorder>();
      const Outcome expected =
          with_samplers([&](const GenerationExParams& gp) { return Run(plain.Get(), prompt, gp, wanted.Get()); });
      EXPECT_EQ(expected.hr, Result::Ok);
      auto drafter = xpcom::MakeCom<TestDrafter>(expected.ids, got.Get(), static_cast<int>(round % 4u) * 20, round);
      const auto as_drafter = AsDrafter(drafter);
      SpeculativeParams sp{};
      sp.drafter = as_drafter.Get();
      const Outcome outcome =
          with_samplers([&](const GenerationExParams& gp) { return Run(fast.Get(), prompt, gp, got.Get(), &sp); });
      EXPECT_TRUE(Same(outcome, expected));
      accepted += outcome.stats.accepted_tokens;
      rejected += outcome.stats.drafted_tokens - outcome.stats.accepted_tokens;
    }
    EXPECT_TRUE(accepted > 100u && rejected > 50u);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(PerfectDraftsNeedFewerEvaluations) {
  {
    const Model m(ModelConfig());
    const auto prompt = Bytes("hello");
    GenerationExParams gp{};
    gp.max_new_tokens = 25;
    gp.stop_token_id = 0;
    auto plain = m.Context(64), fast = m.Context(64);
    auto wanted = xpcom::MakeCom<Recorder>();
    const Outcome expected = Run(plain.Get(), prompt, gp, wanted.Get());
    ASSERT_TRUE(expected.ids.size() == 25u);
    const auto run = [&](int wrong, uint32_t adaptive, uint32_t draft_min = 0, size_t most = 100) {
      auto got = xpcom::MakeCom<Recorder>();
      auto drafter = xpcom::MakeCom<TestDrafter>(expected.ids, got.Get(), wrong, 1u);
      drafter->most = most;
      const auto as_drafter = AsDrafter(drafter);
      SpeculativeParams sp{};
      sp.drafter = as_drafter.Get();
      sp.adaptive = adaptive;
      sp.draft_min = draft_min;
      const Outcome o = Run(fast.Get(), prompt, gp, got.Get(), &sp);
      EXPECT_TRUE(o.ids == expected.ids);
      return o.stats;
    };
    // After the first token, 24 are left: 4 evaluations of 1 + 5. The last token needs no evaluation of its own.
    const SpeculativeStats perfect = run(0, 1);
    EXPECT_EQ(perfect.evaluations, 4u);
    EXPECT_EQ(perfect.drafts, 4u);
    EXPECT_EQ(perfect.drafted_tokens, 20u);
    EXPECT_EQ(perfect.accepted_tokens, perfect.drafted_tokens);
    // Drafts of 2 tokens are dropped if there should be 3.
    EXPECT_TRUE(run(0, 1, 2, 2).drafts > 0u);
    const SpeculativeStats too_short = run(0, 1, 3, 2);
    EXPECT_TRUE(too_short.drafts == 0u && too_short.drafted_tokens == 0u && too_short.evaluations == 24u);
    // Wrong drafts get shorter, but only if they may.
    const SpeculativeStats adaptive = run(100, 1), fixed = run(100, 0), at_least_4 = run(100, 1, 4);
    EXPECT_TRUE(adaptive.drafted_tokens < fixed.drafted_tokens / 2u);
    EXPECT_TRUE(at_least_4.drafted_tokens > adaptive.drafted_tokens && at_least_4.drafted_tokens < fixed.drafted_tokens);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(BadDraftersLeaveOnlyAcceptedTokens) {
  {
    const Model m(ModelConfig());
    const auto prompt = Bytes("hello");
    GenerationExParams gp{};
    gp.max_new_tokens = 25;
    gp.stop_token_id = 0;
    auto plain = m.Context(64);
    auto wanted = xpcom::MakeCom<Recorder>();
    const Outcome expected = Run(plain.Get(), prompt, gp, wanted.Get());
    struct Case {
      Result error;
      int32_t bad_token;
      uint32_t extra_count;
      Result wanted;
    };
    for (const Case& c : {Case{Result::ErrUnexpected, 0, 0, Result::ErrUnexpected},
                          Case{Result::Ok, -1, 0, Result::ErrInvalidArg},
                          Case{Result::Ok, static_cast<int32_t>(kVocab), 0, Result::ErrInvalidArg},
                          Case{Result::Ok, 0, 100, Result::ErrInvalidArg}}) {
      auto fast = m.Context(64);
      auto got = xpcom::MakeCom<Recorder>();
      auto drafter = xpcom::MakeCom<TestDrafter>(expected.ids, got.Get(), 30, 3u);
      drafter->fail_at = 2;
      drafter->error = c.error;
      drafter->bad_token = c.bad_token;
      drafter->extra_count = c.extra_count;
      const auto as_drafter = AsDrafter(drafter);
      SpeculativeParams sp{};
      sp.drafter = as_drafter.Get();
      const Outcome o = Run(fast.Get(), prompt, gp, got.Get(), &sp);
      EXPECT_EQ(o.hr, c.wanted);
      EXPECT_TRUE(o.stats.drafts == 2u && !o.ids.empty());
      // The last token was picked, but is not in the cache yet: as if only the others had been asked for, with it.
      GenerationExParams fewer = gp;
      fewer.max_new_tokens = static_cast<uint32_t>(o.ids.size());
      auto other = m.Context(64);
      auto recorder = xpcom::MakeCom<Recorder>();
      const Outcome e = Run(other.Get(), prompt, fewer, recorder.Get());
      EXPECT_TRUE(o.ids == e.ids && o.state == e.state && o.logits == e.logits);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(FailedAllocationsLeaveOnlyAcceptedTokens) {
  {
    const Model m(ModelConfig());
    const auto prompt = Bytes("hello");
    GenerationExParams gp{};
    gp.max_new_tokens = 12;
    gp.stop_token_id = 0;
    auto wanted = xpcom::MakeCom<Recorder>();
    const Outcome expected = Run(m.Context(32).Get(), prompt, gp, wanted.Get());
    ASSERT_TRUE(expected.ids.size() == 12u);
    // What a context has after the prompt and some of the tokens.
    std::vector<Outcome> after(expected.ids.size() + 1u);
    {
      auto ctx = m.Context(32);
      EXPECT_EQ(ctx->EvalTokens(Int32Slice(prompt.data(), prompt.size())), Result::Ok);
      for (size_t n = 0; n < after.size(); ++n) {
        if (n > 0u) EXPECT_EQ(ctx->EvalTokens(Int32Slice(&expected.ids[n - 1u], 1)), Result::Ok);
        ReadContext(ctx.Get(), after[n]);
      }
    }
    int failures = 0, later = 0;
    for (const int percent_wrong : {0, 20}) {
      for (int n = 1;; ++n) {
        auto ctx = m.Context(32);
        auto got = xpcom::MakeCom<Recorder>();
        got->ids.reserve(20);
        got->pieces.reserve(20);
        auto drafter = xpcom::MakeCom<TestDrafter>(expected.ids, got.Get(), percent_wrong, 5u);
        const auto as_drafter = AsDrafter(drafter);
        SpeculativeParams sp{};
        sp.drafter = as_drafter.Get();
        sp.draft_max = 4;
        auto ext = xpcom::QueryInterface<ISpeculativeExt>(ctx.Get());
        xpcom::ComPtr<xpcom::IBuffer> text;
        GenerationStats stats{};
        g_allocations_until_failure = n;
        const Result hr = ext->GenerateSpeculative(Int32Slice(prompt.data(), prompt.size()), &gp, &sp, got.Get(),
                                                   text.Put(), &stats, nullptr);
        const bool failed = g_allocations_until_failure == 0;
        g_allocations_until_failure = 0;
        if (!failed) {
          EXPECT_EQ(hr, Result::Ok);
          break;
        }
        ++failures;
        EXPECT_TRUE(xpcom::Failed(hr));
        if (got->ids.empty()) continue;
        ++later;
        Outcome o;
        ReadContext(ctx.Get(), o);
        // The last token that was picked may not be in the cache yet.
        const size_t in_cache = o.position - prompt.size();
        ASSERT_TRUE(o.position >= prompt.size() && in_cache + 1u >= got->ids.size() && in_cache <= got->ids.size());
        EXPECT_TRUE(o.logits == after[in_cache].logits && o.state == after[in_cache].state);
      }
    }
#if !defined(_WIN32)  // there, a DLL has its own operator new
    EXPECT_TRUE(failures > later && later > 100);
#endif
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(ShiftsThatFreeNothingDoNotTouchOtherSequences) {
  {
    const Model m(ModelConfig());
    const auto prompt = Bytes("abcdefghijklmnopqrstuvwxyz0123");
    uint32_t full = 0;
    for (int32_t shared = 2; shared <= 30; shared += 2) {
      for (const uint32_t keep : {0u, 3u, 9u}) {
        GenerationExParams gp{};
        gp.max_new_tokens = 25;
        gp.stop_token_id = 0;
        gp.context_shift = 1;
        gp.context_keep = keep;
        // Sequence 1 has the start of the text. Afterwards it goes on.
        const auto run = [&](Recorder* recorder, SpeculativeParams* sp, std::vector<float>& other) {
          auto ctx = m.Context(40, 2);
          auto batch = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
          EXPECT_EQ(ctx->EvalTokens(Int32Slice(prompt.data(), prompt.size())), Result::Ok);
          EXPECT_EQ(batch->SeqCopy(0, 1, 0, shared), Result::Ok);
          const Outcome o = Run(ctx.Get(), prompt, gp, recorder, sp);
          EXPECT_EQ(batch->SeqRemove(0, -1, -1), Result::Ok);
          sdk::Batch next;
          const uint32_t at = next.Add(kFirstByte + 'x', 1, true);
          BatchDesc desc = next.Get();
          EXPECT_EQ(batch->EvalBatch(&desc), Result::Ok);
          other.resize(kVocab);
          EXPECT_EQ(batch->GetBatchLogits(at, MutableFloatSlice(other.data(), other.size())), Result::Ok);
          return o;
        };
        std::vector<float> other_wanted, other_got;
        auto wanted = xpcom::MakeCom<Recorder>(), got = xpcom::MakeCom<Recorder>();
        const Outcome expected = run(wanted.Get(), nullptr, other_wanted);
        // It also drafts where GenerateEx stopped.
        std::vector<int32_t> drafts = expected.ids;
        drafts.resize(40, kFirstByte + 'x');
        auto drafter = xpcom::MakeCom<TestDrafter>(drafts, got.Get(), 20, 5u);
        const auto as_drafter = AsDrafter(drafter);
        SpeculativeParams sp{};
        sp.drafter = as_drafter.Get();
        EXPECT_TRUE(Same(run(got.Get(), &sp, other_got), expected));
        EXPECT_TRUE(other_got == other_wanted);
        full += expected.hr == Result::ErrOutOfRange ? 1u : 0u;
      }
    }
    EXPECT_TRUE(full > 0u);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(DraftModelsCanHaveMoreTokens) {
  {
    const Model m(ModelConfig());
    auto cfg = ModelConfig();
    for (int i = 0; i < 300; ++i) {
      cfg.custom_vocab.push_back("more" + std::to_string(i));
      cfg.custom_scores.push_back(-1.0f);
      cfg.custom_token_types.push_back(1);
    }
    const Model larger(cfg);
    auto draft_ctx = larger.Context(64);
    auto d = m.WithModel(draft_ctx.Get());
    uint32_t drafted = 0;
    for (char c = 'a'; c <= 'z'; ++c) {
      GenerationExParams gp{};
      gp.max_new_tokens = 12;
      gp.stop_token_id = 0;
      SpeculativeParams sp{};
      sp.drafter = d.Get();
      auto wanted = xpcom::MakeCom<Recorder>(), got = xpcom::MakeCom<Recorder>();
      const auto prompt = Bytes(std::string(3, c));
      const Outcome expected = Run(m.Context(64).Get(), prompt, gp, wanted.Get());
      EXPECT_EQ(expected.hr, Result::Ok);
      const Outcome o = Run(m.Context(64).Get(), prompt, gp, got.Get(), &sp);
      EXPECT_TRUE(Same(o, expected));
      drafted += o.stats.drafted_tokens;
    }
    EXPECT_TRUE(drafted > 0u);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(BadArgumentsChangeNothing) {
  {
    const Model m(ModelConfig());
    auto ctx = m.Context(64, 2);
    const auto prompt = Bytes("hello");
    GenerationExParams gp{};
    gp.max_new_tokens = 4;
    auto lookup = m.Lookup();
    auto recorder = xpcom::MakeCom<Recorder>();
    Outcome before = Run(ctx.Get(), prompt, gp, recorder.Get());
    (void)Run(ctx.Get(), prompt, gp, recorder.Get());
    ReadContext(ctx.Get(), before);
    const auto refused = [&](SpeculativeParams sp, Result wanted = Result::ErrInvalidArg) {
      auto none = xpcom::MakeCom<Recorder>();
      const Outcome o = Run(ctx.Get(), prompt, gp, none.Get(), &sp);
      EXPECT_EQ(o.hr, wanted);
      EXPECT_TRUE(o.ids.empty() && o.state == before.state && o.logits == before.logits && o.reused == before.reused);
    };
    SpeculativeParams ok{};
    ok.drafter = lookup.Get();
    auto sp = ok;
    sp.drafter = nullptr;
    refused(sp);
    sp = ok;
    sp.struct_size = offsetof(SpeculativeParams, drafter);
    refused(sp);
    sp = ok;
    sp.struct_size = 0;
    refused(sp);
    sp = ok;
    sp.draft_max = 0;
    refused(sp);
    sp = ok;
    sp.draft_min = 6;
    refused(sp);

    auto ext = xpcom::QueryInterface<ISpeculativeExt>(ctx.Get());
    xpcom::ComPtr<xpcom::IBuffer> text;
    GenerationStats stats{};
    const Int32Slice tokens(prompt.data(), prompt.size());
    EXPECT_EQ(ext->GenerateSpeculative(tokens, &gp, nullptr, nullptr, text.Put(), &stats, nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(ext->GenerateSpeculative(tokens, nullptr, &ok, nullptr, text.Put(), &stats, nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(ext->GenerateSpeculative(tokens, &gp, &ok, nullptr, text.Put(), &stats, nullptr), Result::Ok);
    // Callers with a shorter struct.
    SpeculativeStats s{};
    s.struct_size = offsetof(SpeculativeStats, accepted_tokens);
    s.accepted_tokens = 1234;
    EXPECT_EQ(ext->GenerateSpeculative(tokens, &gp, &ok, nullptr, text.Put(), &stats, &s), Result::Ok);
    EXPECT_TRUE(s.struct_size == offsetof(SpeculativeStats, accepted_tokens) && s.accepted_tokens == 1234u);
    s.struct_size = 0;
    EXPECT_EQ(ext->GenerateSpeculative(tokens, &gp, &ok, nullptr, text.Put(), &stats, &s), Result::ErrInvalidArg);

    // Drafters.
    xpcom::ComPtr<IDrafter> d;
    for (const auto& [min, max] : {std::pair<uint32_t, uint32_t>{0, 4}, {3, 2}, {0, 0}}) {
      LookupDrafterParams p{};
      p.ngram_min = min;
      p.ngram_max = max;
      EXPECT_EQ(m.factory->CreateLookupDrafter(&p, d.Put()), Result::ErrInvalidArg);
    }
    auto draft_ctx = m.Context(64, 2);
    for (const float p_min : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
      ModelDrafterParams p{};
      p.p_min = p_min;
      EXPECT_EQ(m.factory->CreateModelDrafter(draft_ctx.Get(), &p, d.Put()), Result::ErrInvalidArg);
    }
    ModelDrafterParams p{};
    EXPECT_EQ(m.factory->CreateModelDrafter(nullptr, &p, d.Put()), Result::ErrInvalidPointer);
    EXPECT_EQ(m.factory->CreateModelDrafter(draft_ctx.Get(), nullptr, d.Put()), Result::ErrInvalidPointer);
    EXPECT_TRUE(d == nullptr);

    // The drafter must not use the target's context. This clears it.
    auto own = m.WithModel(ctx.Get());
    ReadContext(ctx.Get(), before);
    sp = ok;
    sp.drafter = own.Get();
    refused(sp);

    // Vocabularies.
    const auto create = [&](const llm::SyntheticLlamaConfig& cfg) {
      const Model other(cfg);
      auto context = other.Context(64);
      return m.factory->CreateModelDrafter(context.Get(), &p, d.Put());
    };
    auto cfg = ModelConfig();
    EXPECT_EQ(create(cfg), Result::Ok);
    d.Reset();
    std::swap(cfg.custom_vocab[100], cfg.custom_vocab[101]);
    EXPECT_EQ(create(cfg), Result::ErrInvalidArg);
    cfg = ModelConfig();
    cfg.eos_token_id = 1;
    EXPECT_EQ(create(cfg), Result::ErrInvalidArg);
    cfg = ModelConfig();
    cfg.bos_token_id = 2;
    EXPECT_EQ(create(cfg), Result::ErrInvalidArg);
    cfg = ModelConfig();
    cfg.custom_vocab.emplace_back("more");
    cfg.custom_scores.push_back(-1.0f);
    cfg.custom_token_types.push_back(1);
    EXPECT_EQ(create(cfg), Result::Ok);
    d.Reset();
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(ModelsThatCannotGoBackAreRefused) {
  {
    const Model m(ModelConfig());
    for (const char* name : {"mamba", "bert"}) {
      auto cfg = ModelConfig();
      cfg.architecture = name;
      if (cfg.architecture == "mamba") {
        cfg.n_heads = cfg.n_kv_heads = 0;
      } else {
        cfg.tokenizer_model = "bert";
      }
      const Model other(cfg);
      auto context = other.Context(32);
      ASSERT_TRUE(context != nullptr);
      ModelDrafterParams p{};
      xpcom::ComPtr<IDrafter> d;
      EXPECT_EQ(m.factory->CreateModelDrafter(context.Get(), &p, d.Put()), Result::ErrNotImplemented);
      auto lookup = m.Lookup();
      SpeculativeParams sp{};
      sp.drafter = lookup.Get();
      GenerationExParams gp{};
      const auto prompt = Bytes("hello");
      xpcom::ComPtr<xpcom::IBuffer> text;
      GenerationStats stats{};
      EXPECT_EQ(xpcom::QueryInterface<ISpeculativeExt>(context.Get())
                    ->GenerateSpeculative(Int32Slice(prompt.data(), prompt.size()), &gp, &sp, nullptr, text.Put(), &stats,
                                          nullptr),
                Result::ErrNotImplemented);
      uint32_t position = 1;
      EXPECT_EQ(context->GetCurrentPosition(&position), Result::Ok);
      EXPECT_EQ(position, 0u);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(LookupFindsTheLongestAndLatestMatch) {
  {
    const Model m(ModelConfig());
    const auto draft = [&](IDrafter* d, const std::vector<int32_t>& text, size_t room) {
      std::vector<int32_t> out(room, -5);
      DraftRequest r{};
      r.seq_id = 7;  // takes any
      r.tokens = Int32Slice(text.data(), text.size());
      r.out_tokens = MutableInt32Slice(out.data(), out.size());
      uint32_t n = 99;
      EXPECT_EQ(d->Draft(&r, &n), Result::Ok);
      EXPECT_TRUE(n <= room);
      out.resize(n);
      return out;
    };
    using V = std::vector<int32_t>;
    auto d = m.Lookup(2, 3);
    EXPECT_TRUE(draft(d.Get(), {1, 2, 3, 4, 5, 1, 2}, 3) == (V{3, 4, 5}));
    EXPECT_TRUE(draft(d.Get(), {1, 2, 3, 4, 5, 1, 2}, 10) == (V{3, 4, 5, 1, 2}));  // no further than the text
    EXPECT_TRUE(draft(d.Get(), {1, 2, 3, 1, 2, 4, 1, 2}, 1) == (V{4}));             // the latest
    EXPECT_TRUE(draft(d.Get(), {9, 1, 2, 3, 8, 1, 2, 4, 9, 1, 2}, 1) == (V{3}));    // the longest
    EXPECT_TRUE(draft(d.Get(), {6, 9, 1, 2, 3, 7, 9, 1, 2, 4, 6, 9, 1, 2}, 1) == (V{4}));  // but no longer than 3
    EXPECT_TRUE(draft(d.Get(), {5, 2, 3, 2}, 3).empty());                            // only one token matches
    EXPECT_TRUE(draft(d.Get(), {7, 7, 7, 7}, 3) == (V{7}));
    EXPECT_TRUE(draft(d.Get(), {1, 2, 1, 2}, 0).empty());
    EXPECT_TRUE(draft(d.Get(), {1}, 3).empty());
    EXPECT_TRUE(draft(d.Get(), {}, 3).empty());
    EXPECT_TRUE(draft(m.Lookup(1, 1).Get(), {5, 2, 3, 2}, 3) == (V{3, 2}));
    DraftRequest bad{};
    uint32_t n = 0;
    bad.struct_size = 0;
    EXPECT_EQ(d->Draft(&bad, &n), Result::ErrInvalidArg);
    bad = {};
    bad.tokens = Int32Slice(nullptr, 3);
    EXPECT_EQ(d->Draft(&bad, &n), Result::ErrInvalidArg);
    EXPECT_EQ(d->Draft(nullptr, &n), Result::ErrInvalidPointer);

    // In a generation.
    auto plain = m.Context(128), fast = m.Context(128);
    GenerationExParams gp{};
    gp.max_new_tokens = 60;
    auto one = m.Lookup(1, 4);
    SpeculativeParams sp{};
    sp.drafter = one.Get();
    auto wanted = xpcom::MakeCom<Recorder>(), got = xpcom::MakeCom<Recorder>();
    const Outcome expected = Run(plain.Get(), Bytes("abcabcabc"), gp, wanted.Get());
    EXPECT_TRUE(Same(Run(fast.Get(), Bytes("abcabcabc"), gp, got.Get(), &sp), expected));
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(ModelDrafterFollowsItsModel) {
  {
    const Model target(ModelConfig());
    // The same model as the target is always right with greedy decoding.
    for (const bool same_model : {true, false}) {
      auto cfg = same_model ? ModelConfig() : WindowConfig();
      const Model other(cfg);
      ContextExParams cp{};
      cp.max_seq_len = 48;  // shorter than the target's, and than some texts
      cp.small_window_cache = 1;
      cp.max_ubatch_tokens = 4;
      auto draft_ctx = sdk::CreateContextEx(other.model.Get(), cp);
      auto d = target.WithModel(draft_ctx.Get());
      // Keys that were moved by a shift are not exactly those of a new text, so then the drafter can be wrong.
      const uint32_t length = same_model ? 200u : 80u;
      auto plain = target.Context(length), fast = target.Context(length);
      std::vector<int32_t> prompt = Bytes("abc");
      uint32_t accepted = 0, drafted = 0;
      for (int turn = 0; turn < 4; ++turn) {
        GenerationExParams gp{};
        gp.max_new_tokens = 30;
        gp.stop_token_id = 0;
        gp.context_shift = 1;
        SpeculativeParams sp{};
        sp.drafter = d.Get();
        auto wanted = xpcom::MakeCom<Recorder>(), got = xpcom::MakeCom<Recorder>();
        const Outcome expected = Run(plain.Get(), prompt, gp, wanted.Get());
        const Outcome o = Run(fast.Get(), prompt, gp, got.Get(), &sp);
        EXPECT_TRUE(Same(o, expected));
        accepted += o.stats.accepted_tokens;
        drafted += o.stats.drafted_tokens;
        prompt.insert(prompt.end(), expected.ids.begin(), expected.ids.end());
        if (turn == 2) prompt.resize(20);
      }
      EXPECT_TRUE(drafted > 0u);
      if (same_model) EXPECT_EQ(accepted, drafted);
    }

    // Each sequence is a text of its own, and gets what the model picks for it alone.
    auto two = target.Context(40, 2), alone = target.Context(40);
    auto d = target.WithModel(two.Get()), reference = target.WithModel(alone.Get());
    const auto draft = [&](IDrafter* drafter, int32_t seq, const std::vector<int32_t>& text, Result wanted = Result::Ok) {
      std::vector<int32_t> out(4);
      DraftRequest r{};
      r.seq_id = seq;
      r.tokens = Int32Slice(text.data(), text.size());
      r.out_tokens = MutableInt32Slice(out.data(), out.size());
      uint32_t n = 0;
      EXPECT_EQ(drafter->Draft(&r, &n), wanted);
      out.resize(n);
      return out;
    };
    const auto length = [&](int32_t seq) {
      uint32_t n = 0;
      EXPECT_EQ(xpcom::QueryInterface<IBatchEvalExt>(two.Get())->GetSeqLength(seq, &n), Result::Ok);
      return n;
    };
    // The model wants to end some texts at once, so take two that go on.
    std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> texts;
    for (char c = 'a'; c <= 'z' && texts.size() < 2u; ++c) {
      auto text = Bytes(std::string(7, c));
      auto next = draft(reference.Get(), 0, text);
      if (!next.empty()) texts.emplace_back(std::move(text), std::move(next));
    }
    ASSERT_TRUE(texts.size() == 2u);
    const auto& [a, first] = texts[0];
    const auto& [b, second] = texts[1];
    for (int i = 0; i < 2; ++i) {
      EXPECT_TRUE(draft(d.Get(), 0, a) == first);
      EXPECT_TRUE(draft(d.Get(), 1, b) == second);
    }
    (void)draft(d.Get(), 2, a, Result::ErrInvalidArg);
    (void)draft(d.Get(), -1, a, Result::ErrInvalidArg);
    // No room for a long text while the other one is there. That is no error, and a text that is over makes room.
    const auto long_text = Bytes(std::string(30, 'x'));
    EXPECT_TRUE(draft(d.Get(), 1, long_text).empty());
    EXPECT_TRUE(draft(d.Get(), 0, {}).empty());
    EXPECT_EQ(length(0), 0u);
    EXPECT_TRUE(draft(d.Get(), 1, long_text) == draft(reference.Get(), 0, long_text));
    EXPECT_TRUE(draft(d.Get(), 0, Bytes(std::string(60, 'x'))).empty());  // longer than the context
    EXPECT_TRUE(draft(d.Get(), 0, {1, static_cast<int32_t>(kVocab)}).empty());  // not in the vocabulary

    // A small window cache can't go back far. The drafter then reads the text again.
    const Model windowed(WindowConfig());
    ContextExParams cp{};
    cp.max_seq_len = 64;
    cp.small_window_cache = 1;
    cp.max_ubatch_tokens = 4;
    auto small = sdk::CreateContextEx(windowed.model.Get(), cp), fresh = windowed.Context(64);
    auto with_small = target.WithModel(small.Get()), with_fresh = target.WithModel(fresh.Get());
    const auto whole = Bytes("abcdefghijklmnopqrstuvwxyzabcdefghijkl");
    (void)draft(with_small.Get(), 0, whole);
    EXPECT_EQ(xpcom::QueryInterface<IBatchEvalExt>(small.Get())->SeqRemove(0, 10, -1), Result::ErrNotImplemented);
    for (const size_t n : {11u, 12u, 30u, 9u}) {
      const std::vector<int32_t> part(whole.begin(), whole.begin() + static_cast<std::ptrdiff_t>(n));
      EXPECT_TRUE(draft(with_small.Get(), 0, part) == draft(with_fresh.Get(), 0, part));
      (void)draft(with_small.Get(), 0, whole);
    }

    // p_min: no token of this model is that likely, and all are more likely than nothing.
    auto strict_ctx = target.Context(40), loose_ctx = target.Context(40);
    EXPECT_TRUE(draft(target.WithModel(strict_ctx.Get(), 1.0f).Get(), 0, a).empty());
    EXPECT_TRUE(draft(target.WithModel(loose_ctx.Get(), 1e-6f).Get(), 0, a) == first);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

int main() { return litenpu_test::RunAll("test_speculative"); }
