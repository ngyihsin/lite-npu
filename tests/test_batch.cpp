// Several sequences in one context (IBatchEvalExt), and the bookkeeping behind it.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "failing_device.hpp"
#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"
#include "llm/kv_cells.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using litenpu_test::FailingDevice;
using xpcom::Result;

namespace {

constexpr uint32_t kVocab = 64;

// More for a long run by hand.
int Rounds(int normal) {
  const char* factor = std::getenv("LITENPU_TEST_ROUNDS");
  return factor != nullptr ? normal * std::max(1, std::atoi(factor)) : normal;
}

struct Rng {
  std::mt19937 engine;
  explicit Rng(uint32_t seed) : engine(seed) {}
  int Below(int n) { return static_cast<int>(engine() % static_cast<uint32_t>(n)); }
};

struct Model {
  xpcom::ComPtr<IRuntime> rt = sdk::AcquireRuntime();
  xpcom::ComPtr<INpuDevice> dev;
  xpcom::ComPtr<IModel> model;

  explicit Model(BackendKind backend = BackendKind::Cpu, llm::SyntheticLlamaConfig cfg = {}) {
    if (backend != BackendKind::Cpu) EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), Result::Ok);
    dev = sdk::CreateDevice(rt.Get(), backend);
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    EXPECT_TRUE(model != nullptr);
  }
};

struct Context {
  xpcom::ComPtr<IInferenceContext> ctx;
  xpcom::ComPtr<IBatchEvalExt> batch;
  xpcom::ComPtr<IKvCacheExt> cache;

  Context(IModel* model,
          uint32_t len,
          uint32_t sequences,
          uint32_t chunk = 512,
          DataType kv = DataType::F32,
          bool small_window_cache = false) {
    ContextExParams p{};
    p.small_window_cache = small_window_cache ? 1u : 0u;
    p.max_seq_len = len;
    p.max_sequences = sequences;
    p.max_ubatch_tokens = chunk;
    p.k_cache_type = p.v_cache_type = kv;
    ctx = sdk::CreateContextEx(model, p);
    EXPECT_TRUE(ctx != nullptr);
    batch = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
    cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get());
    EXPECT_TRUE(batch != nullptr && cache != nullptr);
  }

  Result Eval(const sdk::Batch& b) const {
    BatchDesc d = b.Get();
    return batch->EvalBatch(&d);
  }
  Result EvalTokens(const std::vector<int32_t>& tokens) const {
    return ctx->EvalTokens(Int32Slice(tokens.data(), tokens.size()));
  }
  std::vector<float> Logits() const {
    std::vector<float> out(kVocab);
    EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(out.data(), out.size())), Result::Ok);
    return out;
  }
  std::vector<float> BatchLogits(uint32_t i) const {
    std::vector<float> out(kVocab);
    EXPECT_EQ(batch->GetBatchLogits(i, MutableFloatSlice(out.data(), out.size())), Result::Ok);
    return out;
  }
  uint32_t Length(int32_t seq) const {
    uint32_t n = 12345;
    EXPECT_EQ(batch->GetSeqLength(seq, &n), Result::Ok);
    return n;
  }
  uint32_t Used() const {
    KvCacheStats s{};
    EXPECT_EQ(cache->GetKvCacheStats(&s), Result::Ok);
    return s.used_cells;
  }
  uint64_t Bytes() const {
    KvCacheStats s{};
    EXPECT_EQ(cache->GetKvCacheStats(&s), Result::Ok);
    return s.allocated_bytes;
  }
};

// The logits after a text that has a context of its own.
std::vector<float> Alone(IModel* model, const std::vector<int32_t>& text, DataType kv = DataType::F32) {
  Context c(model, 128, 1, 0, kv);
  EXPECT_EQ(c.EvalTokens(text), Result::Ok);
  return c.Logits();
}

sdk::Batch Of(const std::vector<int32_t>& tokens, int32_t seq, bool logits = false) {
  sdk::Batch b;
  for (int32_t t : tokens) b.Add(t, seq, logits);
  return b;
}

std::vector<int32_t> RandomText(Rng& rng, int n) {
  std::vector<int32_t> text(static_cast<size_t>(n));
  for (int32_t& t : text) t = rng.Below(static_cast<int>(kVocab));
  return text;
}

}  // namespace

// Random operations against the obvious implementation, in which every sequence has its own list. What a cell contains
// is tracked too, since that is what must be right in the end.
TEST_CASE(KvCellsMatchSeparateLists) {
  using llm::KvCells;
  using Entry = std::pair<int32_t, int32_t>;  // position, token
  int shifts = 0, copies_made = 0, refused = 0, full = 0;
  for (int round = 0; round < Rounds(300); ++round) {
    Rng rng(static_cast<uint32_t>(round));
    const size_t n_cells = static_cast<size_t>(1 + rng.Below(24));
    const size_t n_seqs = static_cast<size_t>(1 + rng.Below(4));
    KvCells cells(n_cells, n_seqs);
    std::vector<Entry> content(n_cells);
    std::vector<std::vector<Entry>> expected(n_seqs);
    for (int step = 0; step < 60; ++step) {
      const size_t seq = static_cast<size_t>(rng.Below(static_cast<int>(n_seqs)));
      std::vector<Entry>& mine = expected[seq];
      const int begin = rng.Below(20) - 2;
      const int end = begin + rng.Below(12) - 1;
      const auto in_range = [&](const Entry& e) { return e.first >= begin && e.first < end; };
      switch (rng.Below(9)) {
        case 0:
          cells.Remove(seq, begin, end);
          mine.erase(std::remove_if(mine.begin(), mine.end(), in_range), mine.end());
          break;
        case 1:
        case 2: {
          const size_t to = static_cast<size_t>(rng.Below(static_cast<int>(n_seqs)));
          cells.Copy(seq, to, begin, end);
          if (to == seq) break;
          std::vector<Entry>& other = expected[to];
          other.erase(std::remove_if(other.begin(), other.end(), in_range), other.end());
          std::copy_if(mine.begin(), mine.end(), std::back_inserter(other), in_range);
          std::sort(other.begin(), other.end());
          break;
        }
        case 3:
          if (rng.Below(6) != 0) break;
          cells.Keep(seq);
          for (size_t i = 0; i < n_seqs; ++i) {
            if (i != seq) expected[i].clear();
          }
          break;
        case 4:
        case 5: {
          const int distance = rng.Below(13) - 6;
          std::vector<Entry> moved = mine;
          for (Entry& e : moved) {
            if (in_range(e)) e.first += distance;
          }
          bool valid = moved.empty() || moved[0].first >= 0;
          for (size_t i = 1; i < moved.size(); ++i) valid = valid && moved[i - 1u].first < moved[i].first;
          std::vector<KvCells::Move> moves;
          const size_t free_before = cells.FreeCount();
          const KvCells::ShiftResult result = cells.Shift(seq, begin, end, distance, moves);
          EXPECT_EQ(result == KvCells::ShiftResult::BadPosition, !valid);
          refused += !valid;
          if (result != KvCells::ShiftResult::Ok) {
            full += valid;
            EXPECT_TRUE(moves.empty() && cells.FreeCount() == free_before);
            break;
          }
          ++shifts;
          copies_made += cells.FreeCount() != free_before;
          for (const KvCells::Move& m : moves) {
            for (uint32_t i = 0; i < m.count; ++i) {
              content[m.to + i] = {content[m.from + i].first + distance, content[m.from + i].second};
            }
          }
          mine = moved;
          break;
        }
        default:
          for (int n = rng.Below(5); n > 0 && cells.FreeCount() > 0u; --n) {
            const int32_t position = cells.Get(seq).End() + (mine.empty() ? rng.Below(3) : 0);
            const int32_t token = rng.Below(1000);
            cells.Append(seq, token, position);
            content[cells.Get(seq).cells.back()] = {position, token};
            mine.emplace_back(position, token);
          }
      }
      std::vector<bool> used(n_cells);
      for (size_t s = 0; s < n_seqs; ++s) {
        const KvCells::Sequence& got = cells.Get(s);
        ASSERT_EQ(got.Size(), expected[s].size());
        std::vector<KvCells::Run> runs;
        cells.AppendRuns(s, got.Size(), runs);
        std::vector<uint32_t> from_runs;
        for (const KvCells::Run& run : runs) {
          for (uint32_t i = 0; i < run.count; ++i) from_runs.push_back(run.first + i);
        }
        EXPECT_TRUE(from_runs == got.cells);
        for (size_t i = 0; i < got.Size(); ++i) {
          const Entry e{got.positions[i], got.tokens[i]};
          ASSERT_TRUE(e == expected[s][i] && content[got.cells[i]] == e);
          used[got.cells[i]] = true;
        }
      }
      ASSERT_EQ(cells.FreeCount(), n_cells - static_cast<size_t>(std::count(used.begin(), used.end(), true)));
    }
  }
  // A full cache is no problem for a sequence that shares nothing.
  KvCells own(3, 1);
  for (int32_t i = 0; i < 3; ++i) own.Append(0, i, i + 2);
  std::vector<KvCells::Move> moves;
  EXPECT_TRUE(own.Shift(0, 0, 100, -2, moves) == KvCells::ShiftResult::Ok);
  EXPECT_EQ(moves.size(), 1u);
  EXPECT_EQ(own.Get(0).End(), 3);
  EXPECT_TRUE(shifts > 100 && copies_made > 20 && refused > 100 && full > 5);
}

// The promise of the interface: every token gets exactly the logits that it gets in a context of its own.
TEST_CASE(SequencesMatchContextsOfTheirOwn) {
  {
    int checked = 0;
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      for (const char* arch : {"llama", "llama with a window", "gemma2", "gemma3"}) {
        const uint32_t window = std::strcmp(arch, "llama") == 0 ? 0u : 5u;
        const bool gemma = arch[0] == 'g';
        llm::SyntheticLlamaConfig cfg{};
        cfg.n_embd = 128;  // heads of 32, for the quantized caches
        cfg.sliding_window = window;
        if (gemma) {
          cfg.architecture = arch;
          cfg.sliding_window_pattern = 2;  // one layer with the window and one without
          cfg.attention_soft_cap = 2.0f;
        }
        if (window > 0u && !gemma) {
          for (int i = 0; i < 16; ++i) cfg.rope_freqs.push_back(1.0f + 0.5f * static_cast<float>(i));
        }
        Model m(backend, cfg);
        for (DataType kv : {DataType::F32, DataType::F16, DataType::Q8_0, DataType::Q4_0}) {
          for (int round = 0; round < Rounds(2); ++round) {
            Rng rng(static_cast<uint32_t>(round) + 1000u * static_cast<uint32_t>(kv));
            constexpr int kSeqs = 4;
            const uint32_t chunk = static_cast<uint32_t>(std::vector<int>{1, 3, 7, 512, 0}[static_cast<size_t>(rng.Below(5))]);
            Context c(m.model.Get(), 48, kSeqs, chunk, kv);
            std::vector<std::vector<int32_t>> texts(kSeqs);
            for (int step = 0; step < 12; ++step) {
              const size_t seq = static_cast<size_t>(rng.Below(kSeqs));
              const int32_t id = static_cast<int32_t>(seq);
              const int cut = rng.Below(static_cast<int>(texts[seq].size()) + 1);
              switch (rng.Below(6)) {
                case 0:
                  EXPECT_EQ(c.batch->SeqRemove(id, cut, -1), Result::Ok);
                  texts[seq].resize(static_cast<size_t>(cut));
                  break;
                case 1: {
                  const size_t to = static_cast<size_t>(rng.Below(kSeqs));
                  EXPECT_EQ(c.batch->SeqRemove(static_cast<int32_t>(to), to == seq ? cut : -1, -1), Result::Ok);
                  EXPECT_EQ(c.batch->SeqCopy(id, static_cast<int32_t>(to), -1, cut), Result::Ok);
                  texts[to].assign(texts[seq].begin(), texts[seq].begin() + cut);
                  break;
                }
                default: {
                  sdk::Batch b;
                  std::vector<std::pair<uint32_t, std::vector<int32_t>>> wanted;
                  auto after = texts;
                  const bool mixed = rng.Below(2) == 0;
                  size_t s = seq;
                  for (int n = 1 + rng.Below(14); n > 0; --n) {
                    if (mixed || rng.Below(4) == 0) s = static_cast<size_t>(rng.Below(kSeqs));
                    const int32_t token = rng.Below(static_cast<int>(kVocab));
                    const bool logits = rng.Below(4) == 0;
                    after[s].push_back(token);
                    const uint32_t i = b.Add(token, static_cast<int32_t>(s), logits);
                    if (logits) wanted.emplace_back(i, after[s]);
                  }
                  const uint32_t used = c.Used();
                  const Result hr = c.Eval(b);
                  if (used + b.Size() > 48u) {
                    EXPECT_EQ(hr, Result::ErrOutOfRange);
                    EXPECT_EQ(c.Used(), used);
                    break;
                  }
                  EXPECT_EQ(hr, Result::Ok);
                  texts = after;
                  for (const auto& [i, text] : wanted) {
                    const bool same = c.BatchLogits(i) == Alone(m.model.Get(), text, kv);
                    EXPECT_TRUE(same);
                    ++checked;
                  }
                }
              }
              for (size_t i = 0; i < texts.size(); ++i) {
                EXPECT_EQ(c.Length(static_cast<int32_t>(i)), static_cast<uint32_t>(texts[i].size()));
              }
            }
          }
        }
      }
    }
    EXPECT_TRUE(checked > 100);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

// Two layers, of which the first has a window.
llm::SyntheticLlamaConfig WindowModel(uint32_t window) {
  llm::SyntheticLlamaConfig cfg{};
  cfg.architecture = "gemma3";
  cfg.n_embd = 128;  // heads of 32, for the quantized caches
  cfg.sliding_window = window;
  cfg.sliding_window_pattern = 2;
  return cfg;
}

// The same random operations with the full cache and the small one. What the small one does not refuse has to give the
// same logits, bit for bit.
TEST_CASE(SmallWindowCacheMatchesTheFullOne) {
  {
    int checked = 0, refused = 0, went_back = 0, shifted = 0, loaded = 0;
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      for (uint32_t window : {1u, 2u, 5u}) {
        for (bool all_windowed : {false, true}) {
          auto cfg = WindowModel(window);
          if (all_windowed) cfg.windowed_layers = {true, true};
          Model m(backend, cfg);
          for (int round = 0; round < Rounds(12); ++round) {
            Rng rng(static_cast<uint32_t>(round) + 100u * window);
            const int n_seqs = 1 + rng.Below(3);
            const uint32_t chunk = round % 2 == 0 ? 1u : 1u + static_cast<uint32_t>(rng.Below(6));
            const bool few_texts = round % 3 == 0;  // then the sequences mostly share, shift and lose text
            const DataType kv = round % 4 == 3 ? DataType::Q8_0 : DataType::F32;
            constexpr uint32_t kLen = 64;
            Context full(m.model.Get(), kLen, static_cast<uint32_t>(n_seqs), chunk, kv);
            Context small(m.model.Get(), kLen, static_cast<uint32_t>(n_seqs), chunk, kv, true);
            const uint64_t rows = 2u * window * static_cast<uint32_t>(n_seqs) + chunk;
            EXPECT_EQ(small.Bytes(), full.Bytes() / (2u * kLen) * (all_windowed ? 2u * rows : kLen + rows));
            for (int step = 0; step < 60; ++step) {
              const int seq = rng.Below(n_seqs);
              const int length = static_cast<int>(full.Length(seq));
              // Mostly near the end, where the small cache still has the rows.
              const int cut = std::max(0, length - rng.Below(rng.Below(3) == 0 ? length + 1 : 6));
              const auto both = [&](const auto& run) {
                const Result hr = run(small);
                if (hr == Result::ErrNotImplemented) {
                  ++refused;
                  return false;
                }
                EXPECT_EQ(run(full), hr);
                return hr == Result::Ok;
              };
              const int kind = rng.Below(few_texts ? 9 : 14);
              switch (few_texts && kind == 5 ? 2 : kind) {
                case 0:
                  if (both([&](const Context& c) { return c.batch->SeqRemove(seq, cut, -1); }) && cut > 0) ++went_back;
                  break;
                case 1: {
                  const int from = std::max(0, cut - rng.Below(4));
                  (void)both([&](const Context& c) { return c.batch->SeqRemove(seq, from, cut); });  // a gap
                  break;
                }
                case 2: {
                  const int to = rng.Below(n_seqs);
                  const int from = rng.Below(3) == 0 ? rng.Below(length + 1) : -1;
                  (void)both([&](const Context& c) { return c.batch->SeqCopy(seq, to, from, cut); });
                  break;
                }
                case 3: {
                  const int from = rng.Below(length + 1);
                  const int distance = rng.Below(9) - 6;
                  if (both([&](const Context& c) { return c.batch->SeqShift(seq, from, -1, distance); })) ++shifted;
                  break;
                }
                case 4: {
                  const uint32_t keep = static_cast<uint32_t>(rng.Below(static_cast<int>(full.Length(0)) + 1));
                  const uint32_t discard = static_cast<uint32_t>(rng.Below(static_cast<int>(full.Length(0) - keep) + 1));
                  if (both([&](const Context& c) { return c.cache->ShiftKvCache(keep, discard); })) ++shifted;
                  break;
                }
                case 5: {
                  for (const Context* c : {&full, &small}) {
                    xpcom::ComPtr<xpcom::IBuffer> state;
                    if (c->cache->SaveState(state.Put()) != Result::Ok) break;  // there is a gap
                    const auto logits = c->Logits();
                    (void)c->EvalTokens({1, 2});
                    const Result hr = c->cache->LoadState(state->AsByteSlice());
                    if (hr == Result::ErrOutOfRange) continue;  // no room for copies of shared cells
                    EXPECT_EQ(hr, Result::Ok);
                    EXPECT_TRUE(c->Logits() == logits);
                    ++loaded;
                  }
                  break;
                }
                case 6:
                  if (rng.Below(6) == 0) (void)both([&](const Context& c) { return c.batch->SeqKeep(seq); });
                  break;
                default: {
                  sdk::Batch b;
                  std::vector<uint32_t> wanted;
                  int s = seq;
                  for (int n = 1 + rng.Below(12); n > 0; --n) {
                    if (rng.Below(4) == 0) s = rng.Below(n_seqs);
                    const bool logits = rng.Below(3) == 0;
                    const uint32_t i = b.Add(rng.Below(static_cast<int>(kVocab)), s, logits);
                    if (logits) wanted.push_back(i);
                  }
                  const Result hr = full.Eval(b);
                  EXPECT_EQ(small.Eval(b), hr);
                  if (hr != Result::Ok) {
                    EXPECT_EQ(hr, Result::ErrOutOfRange);
                    for (const Context* c : {&full, &small}) EXPECT_EQ(c->ctx->ResetKvCache(), Result::Ok);
                    break;
                  }
                  for (uint32_t i : wanted) {
                    const bool same = full.BatchLogits(i) == small.BatchLogits(i);
                    EXPECT_TRUE(same);
                    ++checked;
                  }
                }
              }
              for (int i = 0; i < n_seqs; ++i) EXPECT_EQ(small.Length(i), full.Length(i));
              EXPECT_EQ(small.Used(), full.Used());
            }
          }
        }
      }
    }
    EXPECT_TRUE(checked > 2000 && refused > 50 && went_back > 200 && shifted > 500 && loaded > 400);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(SmallWindowCacheWorksWithSharedText) {
  {
    Model m(BackendKind::Cpu, WindowModel(6));
    Rng rng(5);
    const std::vector<int32_t> text = RandomText(rng, 60);
    const auto part = [&](int from, int to) { return std::vector<int32_t>(text.begin() + from, text.begin() + to); };
    // Runs the same on a context with the full cache and one with the small one, of 25 rows. Then the next token of each
    // sequence has to get the same logits.
    const auto same = [&](const auto& run) {
      std::vector<std::vector<float>> logits[2];
      for (bool small : {false, true}) {
        Context c(m.model.Get(), 100, 2, 1, DataType::F32, small);
        run(c);
        sdk::Batch b;
        for (int32_t seq : {0, 1}) b.Add(7, seq, true);
        EXPECT_EQ(c.Eval(b), Result::Ok);
        for (uint32_t i : {0u, 1u}) logits[small ? 1 : 0].push_back(c.BatchLogits(i));
      }
      return logits[0] == logits[1];
    };
    // A copy that ends too early, or replaces the end with too little, is refused.
    {
      Context c(m.model.Get(), 100, 2, 1, DataType::F32, true);
      EXPECT_EQ(c.Eval(Of(part(0, 40), 0)), Result::Ok);
      EXPECT_EQ(c.Eval(Of(part(0, 3), 1)), Result::Ok);
      EXPECT_EQ(c.batch->SeqCopy(0, 1, -1, 12), Result::ErrNotImplemented);
      EXPECT_EQ(c.batch->SeqCopy(1, 0, 10, -1), Result::ErrNotImplemented);  // drops the end
      EXPECT_EQ(c.batch->SeqCopy(0, 1, 5, 14), Result::ErrNotImplemented);
      EXPECT_EQ(c.Length(0), 40u);
      EXPECT_EQ(c.Length(1), 3u);
      EXPECT_EQ(c.Used(), 43u);
      EXPECT_EQ(c.batch->SeqShift(0, 1, 3, -1), Result::ErrInvalidArg);  // position 0 is taken
      // Without 28 to 38, the last token would come right behind 27, and see tokens that are gone.
      EXPECT_EQ(c.batch->SeqRemove(0, 15, 39), Result::Ok);
      EXPECT_EQ(c.batch->SeqShift(0, 39, -1, -24), Result::ErrNotImplemented);
      EXPECT_EQ(c.Length(0), 40u);
    }
    // All rows are shared, so a shift needs room for copies.
    EXPECT_TRUE(same([&](const Context& c) {
      EXPECT_EQ(c.Eval(Of(part(0, 40), 0)), Result::Ok);
      EXPECT_EQ(c.batch->SeqCopy(0, 1, -1, -1), Result::Ok);
      EXPECT_EQ(c.batch->SeqShift(1, -1, -1, 3), Result::Ok);
    }));
    // The same with a gap that closes, so that tokens before it are needed again.
    EXPECT_TRUE(same([&](const Context& c) {
      EXPECT_EQ(c.Eval(Of(part(0, 40), 0)), Result::Ok);
      EXPECT_EQ(c.batch->SeqCopy(0, 1, -1, -1), Result::Ok);
      EXPECT_EQ(c.batch->SeqRemove(1, 35, 38), Result::Ok);
      EXPECT_EQ(c.batch->SeqShift(1, 38, -1, -3), Result::Ok);
    }));
    // And with a gap that moves: the tokens behind the shifted ones stay.
    EXPECT_TRUE(same([&](const Context& c) {
      EXPECT_EQ(c.Eval(Of(part(0, 40), 0)), Result::Ok);
      EXPECT_EQ(c.batch->SeqCopy(0, 1, -1, -1), Result::Ok);
      EXPECT_EQ(c.batch->SeqRemove(1, 20, 22), Result::Ok);
      EXPECT_EQ(c.batch->SeqShift(1, 18, 20, 2), Result::Ok);
    }));
    EXPECT_TRUE(same([&](const Context& c) {
      EXPECT_EQ(c.Eval(Of(part(0, 40), 0)), Result::Ok);
      EXPECT_EQ(c.Eval(Of(part(5, 45), 1)), Result::Ok);
      EXPECT_EQ(c.batch->SeqKeep(1), Result::Ok);
      EXPECT_EQ(c.Eval(Of(part(20, 29), 0)), Result::Ok);
    }));
    // The other sequence has the rows that a loaded text needs.
    EXPECT_TRUE(same([&](const Context& c) {
      xpcom::ComPtr<xpcom::IBuffer> state;
      EXPECT_EQ(c.Eval(Of(part(0, 40), 0)), Result::Ok);
      EXPECT_EQ(c.cache->SaveState(state.Put()), Result::Ok);
      EXPECT_EQ(c.ctx->ResetKvCache(), Result::Ok);
      EXPECT_EQ(c.Eval(Of(part(10, 50), 1)), Result::Ok);
      EXPECT_EQ(c.cache->LoadState(state->AsByteSlice()), Result::Ok);
    }));
    // Only the middle of a text is replaced, far before the rows that it needs.
    EXPECT_TRUE(same([&](const Context& c) {
      EXPECT_EQ(c.Eval(Of(part(0, 40), 0)), Result::Ok);
      EXPECT_EQ(c.Eval(Of(part(10, 50), 1)), Result::Ok);
      EXPECT_EQ(c.batch->SeqCopy(0, 1, 5, 14), Result::Ok);
    }));
    // The rows from before a long batch are still there, but do not belong to the end of the text.
    {
      Context c(m.model.Get(), 100, 1, 1, DataType::F32, true);
      EXPECT_EQ(c.EvalTokens(part(0, 10)), Result::Ok);
      EXPECT_EQ(c.EvalTokens(part(10, 50)), Result::Ok);
      xpcom::ComPtr<xpcom::IBuffer> state;
      EXPECT_EQ(c.cache->SaveState(state.Put()), Result::Ok);
      EXPECT_EQ(c.cache->LoadState(state->AsByteSlice()), Result::Ok);
      Result hr = Result::Ok;
      for (int end = 49; end > 40 && hr == Result::Ok; --end) {
        hr = c.cache->TruncateKvCache(static_cast<uint32_t>(end));
        if (hr != Result::Ok) break;
        EXPECT_EQ(c.EvalTokens(part(end, end + 1)), Result::Ok);
        EXPECT_TRUE(c.Logits() == Alone(m.model.Get(), part(0, end + 1)));
      }
      EXPECT_EQ(hr, Result::ErrNotImplemented);
    }
    // Single tokens take only the rows they need, so that the text can still go back.
    {
      Context c(m.model.Get(), 100, 1, 8, DataType::F32, true);
      for (int i = 0; i < 40; ++i) EXPECT_EQ(c.EvalTokens(part(i, i + 1)), Result::Ok);
      EXPECT_EQ(c.cache->TruncateKvCache(32), Result::Ok);
      EXPECT_EQ(c.EvalTokens(part(32, 33)), Result::Ok);
      EXPECT_TRUE(c.Logits() == Alone(m.model.Get(), part(0, 33)));
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(SmallWindowCacheSaysWhatItLost) {
  {
    auto rt = sdk::AcquireRuntime();
    auto cpu = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    auto dev = xpcom::MakeCom<FailingDevice>(cpu.Get());
    const auto gguf = llm::BuildSyntheticLlamaGguf(WindowModel(4));
    auto model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);
    Rng rng(3);
    const std::vector<int32_t> text = RandomText(rng, 40);
    const auto start = [&](size_t n) { return std::vector<int32_t>(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(n)); };

    Context c(model.Get(), 64, 1, 6, DataType::F32, true);
    EXPECT_EQ(c.EvalTokens(start(30)), Result::Ok);
    // At least a chunk can be taken back. Beyond the 14 rows, nothing changes.
    EXPECT_EQ(c.cache->TruncateKvCache(10), Result::ErrNotImplemented);
    EXPECT_EQ(c.Length(0), 30u);
    EXPECT_EQ(c.cache->TruncateKvCache(24), Result::Ok);
    EXPECT_EQ(c.EvalTokens({text[24]}), Result::Ok);
    EXPECT_TRUE(c.Logits() == Alone(model.Get(), start(25)));

    // A batch fails after more tokens than the cache has rows.
    dev->graphs_left = 3;
    EXPECT_EQ(c.EvalTokens(RandomText(rng, 24)), Result::ErrFailure);
    dev->graphs_left = 1000;
    EXPECT_EQ(c.Length(0), 25u);
    EXPECT_EQ(c.EvalTokens({text[25], text[26]}), Result::Ok);
    EXPECT_TRUE(c.Logits() == Alone(model.Get(), start(27)));

    // If a shift fails and what is left needs older rows, all has to go.
    dev->graphs_left = 0;
    EXPECT_EQ(c.cache->ShiftKvCache(2, 5), Result::ErrFailure);
    dev->graphs_left = 1000;
    EXPECT_EQ(c.Length(0), 0u);

    // Embed leaves the sequences as they are.
    EXPECT_EQ(c.EvalTokens(start(30)), Result::Ok);
    auto embedder = xpcom::QueryInterface<IEmbeddingExt>(c.ctx.Get());
    ASSERT_TRUE(embedder != nullptr);
    const sdk::Batch other = Of(RandomText(rng, 30), 0);
    const BatchDesc desc = other.Get();
    EmbeddingParams mean{};
    mean.pooling = PoolingType::Mean;
    EXPECT_EQ(embedder->Embed(const_cast<BatchDesc*>(&desc), &mean), Result::Ok);
    std::vector<float> small_vector(128), full_vector(128);
    EXPECT_EQ(embedder->GetEmbedding(0, MutableFloatSlice(small_vector.data(), 128)), Result::Ok);
    Context full(model.Get(), 64, 1, 6);
    auto full_embedder = xpcom::QueryInterface<IEmbeddingExt>(full.ctx.Get());
    EXPECT_EQ(full_embedder->Embed(const_cast<BatchDesc*>(&desc), &mean), Result::Ok);
    EXPECT_EQ(full_embedder->GetEmbedding(0, MutableFloatSlice(full_vector.data(), 128)), Result::Ok);
    EXPECT_TRUE(small_vector == full_vector);
    EXPECT_EQ(c.EvalTokens({text[30]}), Result::Ok);
    EXPECT_TRUE(c.Logits() == Alone(model.Get(), start(31)));

    // States only fit contexts of the same kind, and are checked.
    xpcom::ComPtr<xpcom::IBuffer> state, full_state;
    EXPECT_EQ(full.EvalTokens(start(31)), Result::Ok);
    EXPECT_EQ(c.ctx->ResetKvCache(), Result::Ok);  // the texts of Embed took the rows for going back
    EXPECT_EQ(c.EvalTokens(start(31)), Result::Ok);
    EXPECT_EQ(c.cache->SaveState(state.Put()), Result::Ok);
    EXPECT_EQ(full.cache->SaveState(full_state.Put()), Result::Ok);
    EXPECT_TRUE(state->AsByteSlice().length < full_state->AsByteSlice().length);
    EXPECT_EQ(full.cache->LoadState(state->AsByteSlice()), Result::ErrInvalidArg);
    EXPECT_EQ(c.cache->LoadState(full_state->AsByteSlice()), Result::ErrInvalidArg);
    const xpcom::ByteSlice bytes = state->AsByteSlice();
    std::vector<uint8_t> bad(bytes.data, bytes.data + bytes.length);
    EXPECT_EQ(bad[44], 2);  // the flag
    const size_t row_bytes = static_cast<size_t>(c.Bytes() / (64u + 14u));
    for (uint32_t rows : {0u, 2u, 7u, 0xFFFFFFFFu}) {  // 6 are saved, and 3 are needed
      std::memcpy(bad.data() + 48, &rows, sizeof(rows));
      EXPECT_EQ(c.cache->LoadState(xpcom::ByteSlice(bad.data(), bad.size())), Result::ErrInvalidArg);
      if (rows > 7u) continue;
      std::vector<uint8_t> fits = bad;  // the size is right for this number
      fits.resize(bad.size() + rows * row_bytes - 6u * row_bytes);
      EXPECT_EQ(c.cache->LoadState(xpcom::ByteSlice(fits.data(), fits.size())), Result::ErrInvalidArg);
    }
    for (size_t n : {size_t{48}, size_t{51}, bytes.length - 1u}) {
      const std::vector<uint8_t> cut(bytes.data, bytes.data + n);
      EXPECT_EQ(c.cache->LoadState(xpcom::ByteSlice(cut.data(), n)), Result::ErrInvalidArg);
    }
    EXPECT_EQ(c.Length(0), 31u);
    Context longer(model.Get(), 100, 1, 1, DataType::F32, true);  // has fewer rows
    EXPECT_EQ(longer.cache->LoadState(bytes), Result::Ok);
    EXPECT_EQ(longer.cache->TruncateKvCache(28), Result::Ok);  // it can go back by the second window
    EXPECT_EQ(longer.EvalTokens({text[28]}), Result::Ok);
    EXPECT_TRUE(longer.Logits() == Alone(model.Get(), start(29)));

    // Generation reads the prompt again if it has to.
    dev->graphs_left = 100000;
    auto small_gen = xpcom::QueryInterface<IGenerationExt>(c.ctx.Get());
    auto full_gen = xpcom::QueryInterface<IGenerationExt>(full.ctx.Get());
    const auto generate = [&](IGenerationExt* gen, const std::vector<int32_t>& prompt, uint32_t n, uint32_t keep = 2) {
      GenerationExParams p{};
      p.max_new_tokens = n;
      p.temperature = 0.0f;
      p.reuse_kv_prefix = 1;
      p.context_shift = 1;
      p.context_keep = keep;
      p.stop_token_id = -1;
      xpcom::ComPtr<xpcom::IBuffer> out;
      GenerationStats stats{};
      EXPECT_EQ(gen->GenerateEx(Int32Slice(prompt.data(), prompt.size()), &p, nullptr, out.Put(), &stats), Result::Ok);
      const auto slice = out->AsByteSlice();
      return std::string(reinterpret_cast<const char*>(slice.data), slice.length);
    };
    for (size_t n : {size_t{31}, size_t{12}, size_t{33}}) {
      EXPECT_TRUE(generate(small_gen.Get(), start(n), 120) == generate(full_gen.Get(), start(n), 120));
    }
    // Only two tokens move here, so their window begins before the ones that are dropped.
    EXPECT_TRUE(generate(small_gen.Get(), start(31), 120, 60) == generate(full_gen.Get(), start(31), 120, 60));

    // Where it would not be smaller, or there is no limit for the chunks, nothing changes.
    EXPECT_EQ(Context(model.Get(), 14, 1, 6, DataType::F32, true).Bytes(), Context(model.Get(), 14, 1, 6).Bytes());
    EXPECT_EQ(Context(model.Get(), 64, 1, 0, DataType::F32, true).Bytes(), full.Bytes());
    EXPECT_EQ(Context(model.Get(), 64, 1, 0xFFFFFFFFu, DataType::F32, true).Bytes(), full.Bytes());
    EXPECT_EQ(Context(model.Get(), 64, 1024, 6, DataType::F32, true).Bytes(), full.Bytes());
    EXPECT_TRUE(Context(model.Get(), 15, 1, 6, DataType::F32, true).Bytes() < Context(model.Get(), 15, 1, 6).Bytes());
    Model plain;  // has no window
    EXPECT_EQ(Context(plain.model.Get(), 64, 1, 6, DataType::F32, true).Bytes(), Context(plain.model.Get(), 64, 1, 6).Bytes());
    // An old program does not know the field.
    ContextExParams p{};
    p.max_seq_len = 64;
    p.max_ubatch_tokens = 6;
    p.small_window_cache = 1;
    p.struct_size = 32;
    auto old_ctx = sdk::CreateContextEx(model.Get(), p);
    auto old_cache = xpcom::QueryInterface<IKvCacheExt>(old_ctx.Get());
    KvCacheStats stats{};
    EXPECT_EQ(old_cache->GetKvCacheStats(&stats), Result::Ok);
    EXPECT_EQ(stats.allocated_bytes, full.Bytes());
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(BatchLogitsAreForTheChosenTokens) {
  {
    Model m;
    const std::vector<int32_t> a = {1, 5, 9, 13, 4}, b = {7, 19, 2};
    Context c(m.model.Get(), 32, 3, 2);
    std::vector<float> buffer(kVocab);
    const MutableFloatSlice out(buffer.data(), buffer.size());
    EXPECT_EQ(c.batch->GetBatchLogits(0, out), Result::ErrOutOfRange);  // nothing was evaluated

    // Without a mask: the last token of each sequence.
    std::vector<int32_t> tokens = a, seqs(a.size(), 0);
    tokens.insert(tokens.end(), b.begin(), b.end());
    seqs.insert(seqs.end(), b.size(), 2);
    BatchDesc d{};
    d.n_tokens = 8;
    d.token_ids = tokens.data();
    d.seq_ids = seqs.data();
    EXPECT_EQ(c.batch->EvalBatch(&d), Result::Ok);
    EXPECT_TRUE(c.BatchLogits(4) == Alone(m.model.Get(), a));
    EXPECT_TRUE(c.BatchLogits(7) == Alone(m.model.Get(), b));
    EXPECT_TRUE(c.Logits() == c.BatchLogits(4));  // those of sequence 0
    EXPECT_EQ(c.batch->GetBatchLogits(3, out), Result::ErrNotFound);
    EXPECT_EQ(c.batch->GetBatchLogits(8, out), Result::ErrOutOfRange);
    EXPECT_EQ(c.batch->GetBatchLogits(4, MutableFloatSlice(buffer.data(), kVocab - 1u)), Result::ErrInvalidArg);
    EXPECT_EQ(c.batch->GetBatchLogits(4, MutableFloatSlice(nullptr, kVocab)), Result::ErrInvalidArg);

    // A batch that asks for none, and one that fails and so changes nothing.
    EXPECT_EQ(c.Eval(Of({3}, 0)), Result::Ok);
    EXPECT_EQ(c.batch->GetBatchLogits(0, out), Result::ErrNotFound);
    const auto before = c.Logits();
    EXPECT_TRUE(before == Alone(m.model.Get(), a));
    EXPECT_EQ(c.Eval(Of({3}, 1, true)), Result::Ok);
    const auto three = c.BatchLogits(0);
    EXPECT_EQ(c.Eval(Of({4, 64}, 1, true)), Result::ErrInvalidArg);
    EXPECT_TRUE(c.BatchLogits(0) == three && c.Logits() == before);
    EXPECT_EQ(c.Length(1), 1u);

    // A mix with the methods for one text.
    EXPECT_EQ(c.EvalTokens({11, 12}), Result::Ok);
    EXPECT_TRUE(c.Logits() == Alone(m.model.Get(), {1, 5, 9, 13, 4, 3, 11, 12}));
    EXPECT_EQ(c.ctx->ResetKvCache(), Result::Ok);
    EXPECT_EQ(c.Used(), 0u);
    EXPECT_EQ(c.batch->GetBatchLogits(0, out), Result::ErrOutOfRange);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(EvalBatchChecksItsArguments) {
  {
    Model m;
    Context c(m.model.Get(), 8, 2);
    const auto eval = [&](std::vector<int32_t> tokens, std::vector<int32_t> positions, std::vector<int32_t> seqs) {
      BatchDesc d{};
      d.n_tokens = static_cast<uint32_t>(tokens.size());
      d.token_ids = tokens.data();
      if (!positions.empty()) d.positions = positions.data();
      if (!seqs.empty()) d.seq_ids = seqs.data();
      return c.batch->EvalBatch(&d);
    };
    const int32_t max = std::numeric_limits<int32_t>::max();
    const Result bad = Result::ErrInvalidArg;
    EXPECT_EQ(c.batch->EvalBatch(nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(eval({}, {}, {}), bad);
    EXPECT_EQ(eval({-1}, {}, {}), bad);
    EXPECT_EQ(eval({1}, {}, {2}), bad);
    EXPECT_EQ(eval({1}, {}, {-1}), bad);
    EXPECT_EQ(eval({1}, {-1}, {}), bad);
    EXPECT_EQ(eval({1}, {max}, {}), bad);
    EXPECT_EQ(eval({1, 2}, {0, 2}, {}), bad);
    EXPECT_EQ(eval({1, 2}, {0, 0}, {}), bad);
    EXPECT_EQ(eval({1, 2, 3, 4, 5, 6, 7, 8, 9}, {}, {}), Result::ErrOutOfRange);
    BatchDesc d{};
    d.n_tokens = 1;
    EXPECT_EQ(c.batch->EvalBatch(&d), bad);  // no tokens
    EXPECT_EQ(c.Used(), 0u);

    // Positions can start anywhere, and then go on.
    EXPECT_EQ(eval({1, 2, 3}, {5, 6, 0}, {0, 0, 1}), Result::Ok);
    EXPECT_EQ(c.Length(0), 7u);
    EXPECT_EQ(eval({1}, {8}, {}), bad);
    EXPECT_EQ(eval({1}, {7}, {}), Result::Ok);

    // A caller with an older struct: the rest is as if null.
    const int32_t token = 4, wrong_seq = 77;
    d.token_ids = &token;
    d.seq_ids = &wrong_seq;
    d.struct_size = offsetof(BatchDesc, positions);
    EXPECT_EQ(c.batch->EvalBatch(&d), Result::Ok);
    EXPECT_EQ(c.Length(0), 9u);
    d.struct_size = 0;
    EXPECT_EQ(c.batch->EvalBatch(&d), bad);
    EXPECT_EQ(c.Used(), 5u);

    uint32_t n = 0;
    for (int32_t seq : {-1, 2}) {
      EXPECT_EQ(c.batch->SeqRemove(seq, -1, -1), bad);
      EXPECT_EQ(c.batch->SeqCopy(seq, 0, -1, -1), bad);
      EXPECT_EQ(c.batch->SeqCopy(0, seq, -1, -1), bad);
      EXPECT_EQ(c.batch->SeqKeep(seq), bad);
      EXPECT_EQ(c.batch->SeqShift(seq, -1, -1, 1), bad);
      EXPECT_EQ(c.batch->GetSeqLength(seq, &n), bad);
    }
    EXPECT_EQ(c.batch->GetSeqLength(0, nullptr), Result::ErrInvalidPointer);
    for (int32_t delta : {-6, max, -max - 1, max - 8}) EXPECT_EQ(c.batch->SeqShift(0, -1, -1, delta), bad);
    EXPECT_EQ(c.batch->SeqKeep(1), Result::Ok);
    EXPECT_EQ(c.Length(0), 0u);
    EXPECT_EQ(c.Length(1), 1u);

    ContextExParams p{};
    for (uint32_t sequences : {0u, 1025u}) {
      p.max_sequences = sequences;
      xpcom::ComPtr<IInferenceContext> ctx;
      auto ext = xpcom::QueryInterface<IModelContextExt>(m.model.Get());
      EXPECT_EQ(ext->CreateContextEx(&p, ctx.Put()), bad);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

// A shift must not disturb the other sequences that use the same cells.
TEST_CASE(ShiftCopiesSharedCells) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_embd = 128;
      Model m(backend, cfg);
      const std::vector<int32_t> text = {1, 5, 9, 13, 4, 8, 22, 31, 17, 40}, next = {7, 19};
      for (DataType kv : {DataType::F32, DataType::Q8_0, DataType::Q4_0}) {
        // The same on a context without other sequences.
        Context alone(m.model.Get(), 32, 1, 512, kv);
        EXPECT_EQ(alone.EvalTokens(text), Result::Ok);
        EXPECT_EQ(alone.cache->ShiftKvCache(2, 3), Result::Ok);
        EXPECT_EQ(alone.EvalTokens(next), Result::Ok);

        Context c(m.model.Get(), 24, 3, 512, kv);
        EXPECT_EQ(c.EvalTokens(text), Result::Ok);
        EXPECT_EQ(c.batch->SeqCopy(0, 1, -1, -1), Result::Ok);
        EXPECT_EQ(c.batch->SeqCopy(0, 2, -1, 4), Result::Ok);
        EXPECT_EQ(c.Used(), 10u);
        EXPECT_EQ(c.batch->SeqRemove(1, 2, 5), Result::Ok);
        EXPECT_EQ(c.Length(1), 10u);  // there is a gap
        EXPECT_EQ(c.batch->SeqShift(1, 5, -1, -3), Result::Ok);
        EXPECT_EQ(c.Length(1), 7u);
        EXPECT_EQ(c.Used(), 15u);
        sdk::Batch b;
        for (int32_t seq = 0; seq < 3; ++seq) {
          for (int32_t t : next) b.Add(t, seq, true);
        }
        EXPECT_EQ(c.Eval(b), Result::Ok);
        const std::vector<int32_t> all = {1, 5, 9, 13, 4, 8, 22, 31, 17, 40, 7, 19}, start = {1, 5, 9, 13, 7, 19};
        EXPECT_TRUE(c.BatchLogits(1) == Alone(m.model.Get(), all, kv));
        EXPECT_TRUE(c.BatchLogits(3) == alone.Logits());
        EXPECT_TRUE(c.BatchLogits(5) == Alone(m.model.Get(), start, kv));

        // Only three cells are free, too few to copy what is shared with sequence 0. Nothing changes.
        EXPECT_EQ(c.batch->SeqCopy(0, 2, -1, -1), Result::Ok);
        EXPECT_EQ(c.Used(), 19u);
        EXPECT_EQ(c.batch->SeqShift(2, -1, -1, 5), Result::ErrOutOfRange);
        EXPECT_EQ(c.cache->ShiftKvCache(1, 2), Result::ErrOutOfRange);
        EXPECT_EQ(c.Length(0), 12u);
        EXPECT_EQ(c.Length(2), 12u);
        EXPECT_EQ(c.batch->SeqKeep(0), Result::Ok);
        EXPECT_EQ(c.cache->ShiftKvCache(1, 2), Result::Ok);
        EXPECT_EQ(c.Length(0), 10u);
        EXPECT_EQ(c.Used(), 10u);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(DeviceFailuresLeaveNoHalfText) {
  {
    auto rt = sdk::AcquireRuntime();
    auto cpu = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    auto dev = xpcom::MakeCom<FailingDevice>(cpu.Get());
    const auto gguf = llm::BuildSyntheticLlamaGguf({});
    auto model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);
    Context c(model.Get(), 32, 2, 2);
    EXPECT_EQ(c.EvalTokens({1, 5, 9}), Result::Ok);
    const auto before = c.Logits();

    // The second of three chunks fails.
    sdk::Batch b = Of({7, 19, 2}, 0, true);
    for (int32_t t : {4, 8, 22}) b.Add(t, 1, true);
    dev->graphs_left = 1;
    EXPECT_EQ(c.Eval(b), Result::ErrFailure);
    dev->graphs_left = 1;
    EXPECT_EQ(c.EvalTokens({7, 19, 2}), Result::ErrFailure);
    dev->graphs_left = 1000;
    EXPECT_EQ(c.Length(0), 3u);
    EXPECT_EQ(c.Length(1), 0u);
    EXPECT_EQ(c.Used(), 3u);
    EXPECT_TRUE(c.Logits() == before);
    EXPECT_EQ(c.Eval(b), Result::Ok);
    EXPECT_TRUE(c.BatchLogits(2) == Alone(model.Get(), {1, 5, 9, 7, 19, 2}));
    EXPECT_TRUE(c.BatchLogits(5) == Alone(model.Get(), {4, 8, 22}));

    // Keys that were not turned cannot be used. What is before the range stays.
    dev->graphs_left = 0;
    EXPECT_EQ(c.batch->SeqShift(0, 4, -1, 3), Result::ErrFailure);
    EXPECT_EQ(c.Length(0), 4u);
    EXPECT_EQ(c.cache->ShiftKvCache(1, 1), Result::ErrFailure);
    dev->graphs_left = 1000;
    EXPECT_EQ(c.Length(0), 1u);
    EXPECT_EQ(c.Length(1), 3u);
    EXPECT_EQ(c.Used(), 4u);

    // The range that is dropped is where the tokens would be now.
    EXPECT_EQ(c.ctx->ResetKvCache(), Result::Ok);
    EXPECT_EQ(c.EvalTokens({1, 5, 9, 7, 19, 2, 4, 8}), Result::Ok);
    EXPECT_EQ(c.batch->SeqRemove(0, 1, 4), Result::Ok);
    dev->graphs_left = 0;
    EXPECT_EQ(c.batch->SeqShift(0, 4, 6, -3), Result::ErrFailure);
    dev->graphs_left = 1000;
    EXPECT_EQ(c.Used(), 3u);
    EXPECT_EQ(c.Length(0), 8u);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

namespace {

constexpr uint32_t kEmbd = 128;  // not the size of the vocabulary

struct Embedder {
  Context c;
  xpcom::ComPtr<IEmbeddingExt> embed;

  Embedder(IModel* model, uint32_t len, uint32_t sequences, uint32_t chunk = 512)
      : c(model, len, sequences, chunk), embed(xpcom::QueryInterface<IEmbeddingExt>(c.ctx.Get())) {
    EXPECT_TRUE(embed != nullptr);
  }
  Result Embed(const sdk::Batch& b, PoolingType pooling, bool normalize = true) const {
    BatchDesc d = b.Get();
    EmbeddingParams p{};
    p.pooling = pooling;
    p.normalize = normalize ? 1u : 0u;
    return embed->Embed(&d, &p);
  }
  std::vector<float> Of(int32_t seq, uint32_t n = kEmbd) const {
    std::vector<float> out(n);
    EXPECT_EQ(embed->GetEmbedding(seq, MutableFloatSlice(out.data(), out.size())), Result::Ok);
    return out;
  }
  std::vector<float> OfToken(uint32_t i) const {
    std::vector<float> out(kEmbd);
    EXPECT_EQ(embed->GetTokenEmbedding(i, MutableFloatSlice(out.data(), out.size())), Result::Ok);
    return out;
  }
};

bool Near(const std::vector<float>& a, const std::vector<double>& b) {
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::fabs(a[i] - b[i]) > 1e-6 * std::max(1.0, std::fabs(b[i]))) return false;
  }
  return a.size() == b.size();
}

}  // namespace

TEST_CASE(PoolingCombinesTheTokenVectors) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_embd = kEmbd;
      Model m(backend, cfg);
      const std::vector<int32_t> a = {1, 5, 9, 13, 4, 8, 22}, b = {7, 19, 2};
      sdk::Batch only_a = Of(a, 0, true), only_b = Of(b, 0), both;
      for (size_t i = 0; i < a.size(); ++i) {  // mixed
        both.Add(a[i], 2);
        if (i < b.size()) both.Add(b[i], 0);
      }
      Embedder e(m.model.Get(), 32, 3);
      EXPECT_EQ(e.Embed(only_a, PoolingType::None, false), Result::Ok);
      std::vector<std::vector<float>> tokens;
      for (uint32_t i = 0; i < a.size(); ++i) tokens.push_back(e.OfToken(i));
      const auto normalized = [](std::vector<double> v) {
        const double length = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.0));
        for (double& x : v) x /= length;
        return v;
      };
      const auto to_double = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
      std::vector<double> mean(kEmbd);
      for (const auto& t : tokens) {
        for (size_t k = 0; k < mean.size(); ++k) mean[k] += t[k] / static_cast<double>(a.size());
      }

      const auto check = [&](PoolingType type, const std::vector<double>& expected) {
        EXPECT_EQ(e.Embed(only_a, type, false), Result::Ok);
        EXPECT_TRUE(Near(e.Of(0), expected));
        EXPECT_EQ(e.Embed(only_a, type), Result::Ok);
        const auto vector = e.Of(0);
        EXPECT_TRUE(Near(vector, normalized(expected)));
        // The same in a batch, in chunks, and with texts of its own in the context.
        EXPECT_EQ(e.Embed(only_b, type), Result::Ok);
        const auto vector_b = e.Of(0);
        EXPECT_TRUE(vector_b != vector);
        for (uint32_t chunk : {1u, 3u, 0u}) {
          Embedder other(m.model.Get(), 20, 3, chunk);
          EXPECT_EQ(other.c.Eval(Of({3, 3, 17}, 0)), Result::Ok);
          EXPECT_EQ(other.c.Eval(Of({40, 2}, 2)), Result::Ok);
          const auto logits = other.c.Logits();
          EXPECT_EQ(other.Embed(both, type), Result::Ok);
          EXPECT_TRUE(other.Of(2) == vector && other.Of(0) == vector_b);
          std::vector<float> none(kEmbd);
          const MutableFloatSlice out(none.data(), none.size());
          EXPECT_EQ(other.embed->GetEmbedding(1, out), Result::ErrNotFound);
          EXPECT_EQ(other.embed->GetEmbedding(3, out), Result::ErrInvalidArg);
          EXPECT_EQ(other.embed->GetEmbedding(-1, out), Result::ErrInvalidArg);
          EXPECT_EQ(other.embed->GetEmbedding(0, MutableFloatSlice(none.data(), kEmbd - 1u)), Result::ErrInvalidArg);
          EXPECT_EQ(other.embed->GetTokenEmbedding(0, out), Result::ErrNotFound);
          // The texts of the context are as they were.
          EXPECT_EQ(other.c.Used(), 5u);
          EXPECT_EQ(other.c.Length(0), 3u);
          EXPECT_EQ(other.c.Length(2), 2u);
          EXPECT_TRUE(other.c.Logits() == logits);
          EXPECT_EQ(other.c.EvalTokens({9}), Result::Ok);
          EXPECT_TRUE(other.c.Logits() == Alone(m.model.Get(), {3, 3, 17, 9}));
        }
      };
      check(PoolingType::Mean, mean);
      check(PoolingType::Cls, to_double(tokens.front()));
      check(PoolingType::Last, to_double(tokens.back()));

      // Without pooling, the mask chooses tokens.
      sdk::Batch some;
      for (size_t i = 0; i < a.size(); ++i) some.Add(a[i], 1, i == 2u || i == 5u);
      std::vector<float> none(kEmbd);
      const MutableFloatSlice out(none.data(), none.size());
      EXPECT_EQ(e.Embed(some, PoolingType::None, false), Result::Ok);
      EXPECT_TRUE(e.OfToken(2) == tokens[2] && e.OfToken(5) == tokens[5]);
      EXPECT_EQ(e.embed->GetTokenEmbedding(3, out), Result::ErrNotFound);
      EXPECT_EQ(e.embed->GetTokenEmbedding(7, out), Result::ErrOutOfRange);
      EXPECT_EQ(e.embed->GetEmbedding(1, out), Result::ErrNotFound);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(EmbedChecksItsArguments) {
  {
    const PoolingType kTypes[] = {
        PoolingType::None, PoolingType::Mean, PoolingType::Cls, PoolingType::Last, PoolingType::Rank};
    for (int32_t type = -1; type < 6; ++type) {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_embd = kEmbd;
      cfg.pooling_type = type;
      Model m(BackendKind::Cpu, cfg);
      Embedder e(m.model.Get(), 8, 2);
      const PoolingType expected = type < 0 || type > 4 ? PoolingType::None : kTypes[type];
      PoolingType pooling = PoolingType::Default;
      EXPECT_EQ(e.embed->GetDefaultPooling(&pooling), Result::Ok);
      EXPECT_TRUE(pooling == expected);
      const int32_t tokens[] = {1, 5};
      BatchDesc d{};
      d.n_tokens = 2;
      d.token_ids = tokens;
      const bool rank = expected == PoolingType::Rank;
      EXPECT_EQ(e.embed->Embed(&d, nullptr), rank ? Result::ErrNotImplemented : Result::Ok);
      if (expected == PoolingType::Last) {
        const auto vector = e.Of(0);
        EXPECT_EQ(e.Embed(Of({1, 5}, 0), PoolingType::Last), Result::Ok);
        EXPECT_TRUE(vector == e.Of(0));
      }
    }

    llm::SyntheticLlamaConfig wide{};
    wide.n_embd = kEmbd;
    Model m(BackendKind::Cpu, wide);
    Embedder e(m.model.Get(), 8, 2);
    EXPECT_EQ(e.embed->GetDefaultPooling(nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(e.embed->Embed(nullptr, nullptr), Result::ErrInvalidPointer);
    EXPECT_EQ(e.Embed(sdk::Batch(), PoolingType::Mean), Result::ErrInvalidArg);
    EXPECT_EQ(e.Embed(Of({64}, 0), PoolingType::Mean), Result::ErrInvalidArg);
    EXPECT_EQ(e.Embed(Of({1}, 2), PoolingType::Mean), Result::ErrInvalidArg);
    EXPECT_EQ(e.Embed(Of({1}, 0), static_cast<PoolingType>(6)), Result::ErrInvalidArg);
    std::vector<float> values(kEmbd);
    const MutableFloatSlice out(values.data(), values.size());
    EXPECT_EQ(e.embed->GetEmbedding(0, out), Result::ErrNotFound);  // nothing yet
    EXPECT_EQ(e.embed->GetTokenEmbedding(0, out), Result::ErrOutOfRange);

    // The text needs room beside the others. A failure keeps the last result.
    EXPECT_EQ(e.Embed(Of({1, 2}, 1), PoolingType::Last), Result::Ok);
    const auto vector = e.Of(1);
    EXPECT_EQ(e.c.EvalTokens({1, 2, 3}), Result::Ok);
    EXPECT_EQ(e.Embed(Of({1, 2, 3, 4, 5, 6}, 1), PoolingType::Last), Result::ErrOutOfRange);
    EXPECT_TRUE(e.Of(1) == vector);
    EXPECT_EQ(e.Embed(Of({1, 2, 3, 4, 5}, 1), PoolingType::Last), Result::Ok);
    EXPECT_EQ(e.c.Used(), 3u);

    const int32_t token = 5;
    BatchDesc d{};
    d.n_tokens = 1;
    d.token_ids = &token;
    EmbeddingParams p{};
    p.struct_size = 0;
    EXPECT_EQ(e.embed->Embed(&d, &p), Result::ErrInvalidArg);
    p.struct_size = offsetof(EmbeddingParams, normalize);  // a caller that does not know this field
    p.pooling = PoolingType::Last;
    p.normalize = 0;
    EXPECT_EQ(e.embed->Embed(&d, &p), Result::Ok);
    EXPECT_TRUE(std::fabs(std::inner_product(vector.begin(), vector.end(), vector.begin(), 0.0) - 1.0) < 1e-6);
    const auto last = e.Of(0);
    EXPECT_TRUE(std::fabs(std::inner_product(last.begin(), last.end(), last.begin(), 0.0) - 1.0) < 1e-6);

    llm::SyntheticLlamaConfig cfg{};
    cfg.causal = false;
    Model both_ways(BackendKind::Cpu, cfg);
    EXPECT_EQ(Embedder(both_ways.model.Get(), 8, 2).Embed(Of({1}, 0), PoolingType::Mean), Result::ErrNotImplemented);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(EmbedTextsFillsTheContext) {
  {
    llm::SyntheticLlamaConfig cfg{};
    cfg.n_embd = kEmbd;
    std::vector<int32_t> without_end, with_end;
    EXPECT_EQ(sdk::TokenizeText(Model(BackendKind::Cpu, cfg).model.Get(), "hello", without_end), Result::Ok);
    cfg.add_eos_token = true;
    Model m(BackendKind::Cpu, cfg);
    EXPECT_EQ(sdk::TokenizeText(m.model.Get(), "hello", with_end), Result::Ok);
    without_end.push_back(cfg.eos_token_id);
    EXPECT_TRUE(with_end == without_end);
    const std::vector<std::string> texts = {"a", "hello", "ab", "the cat", "b", "abc abc"};
    EmbeddingParams p{};
    p.pooling = PoolingType::Last;
    std::vector<std::vector<float>> expected;
    size_t longest = 0;
    for (const std::string& text : texts) {
      std::vector<int32_t> tokens;
      EXPECT_EQ(sdk::TokenizeText(m.model.Get(), text, tokens), Result::Ok);
      longest = std::max(longest, tokens.size());
      Embedder e(m.model.Get(), 64, 1);
      EXPECT_EQ(e.Embed(Of(tokens, 0), PoolingType::Last), Result::Ok);
      expected.push_back(e.Of(0));
    }
    std::vector<std::vector<float>> result;
    for (uint32_t sequences : {1u, 2u, 6u}) {
      for (uint32_t room : {0u, 3u, 100u}) {
        Context c(m.model.Get(), static_cast<uint32_t>(longest) + room + 2u, sequences);
        EXPECT_EQ(c.EvalTokens({1, 2}), Result::Ok);
        EXPECT_EQ(sdk::EmbedTexts(c.ctx.Get(), m.model.Get(), texts, sequences, p, result), Result::Ok);
        EXPECT_TRUE(result == expected);
      }
    }
    Context c(m.model.Get(), static_cast<uint32_t>(longest) - 1u, 6);
    EXPECT_EQ(sdk::EmbedTexts(c.ctx.Get(), m.model.Get(), texts, 6, p, result), Result::ErrOutOfRange);
    EXPECT_TRUE(result.empty());
    p.pooling = PoolingType::Default;  // none in this file
    EXPECT_EQ(sdk::EmbedTexts(c.ctx.Get(), m.model.Get(), texts, 6, p, result), Result::ErrInvalidArg);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

llm::SyntheticLlamaConfig EncoderConfig(const std::string& architecture) {
  llm::SyntheticLlamaConfig cfg{};
  cfg.architecture = architecture;
  cfg.n_embd = kEmbd;
  cfg.context_length = 12;
  cfg.causal = false;
  cfg.pooling_type = 1;
  return cfg;
}

TEST_CASE(EncodersSeeTheWholeText) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      for (const char* architecture : {"bert", "nomic-bert"}) {
        Model m(backend, EncoderConfig(architecture));
        const std::vector<int32_t> a = {1, 5, 9, 13, 4}, b = {7, 19, 2}, c = {33};
        Embedder e(m.model.Get(), 32, 3);
        const auto tokens_of = [&](const std::vector<int32_t>& text) {
          EXPECT_EQ(e.Embed(Of(text, 0, true), PoolingType::None, false), Result::Ok);
          std::vector<std::vector<float>> out;
          for (uint32_t i = 0; i < text.size(); ++i) out.push_back(e.OfToken(i));
          return out;
        };
        const auto of_a = tokens_of(a);
        // Every token depends on every other one, and on their order.
        for (size_t i = 0; i < a.size(); ++i) {
          auto changed = a;
          changed[i] = 50;
          const auto other = tokens_of(changed);
          for (size_t k = 0; k < a.size(); ++k) EXPECT_TRUE(other[k] != of_a[k]);
        }
        EXPECT_TRUE(tokens_of({1, 9, 5, 13, 4})[0] != of_a[0]);

        std::vector<double> mean(kEmbd);
        for (const auto& t : of_a) {
          for (size_t k = 0; k < mean.size(); ++k) mean[k] += t[k] / static_cast<double>(a.size());
        }
        EXPECT_EQ(e.Embed(Of(a, 0), PoolingType::Mean, false), Result::Ok);
        EXPECT_TRUE(Near(e.Of(0), mean));
        EXPECT_EQ(e.Embed(Of(a, 0), PoolingType::Cls, false), Result::Ok);
        EXPECT_TRUE(e.Of(0) == of_a.front());
        EXPECT_EQ(e.Embed(Of(a, 0), PoolingType::Last, false), Result::Ok);
        EXPECT_TRUE(e.Of(0) == of_a.back());

        // Mixed in one batch, whatever the size of the chunks.
        sdk::Batch all;
        for (size_t i = 0; i < a.size(); ++i) {
          all.Add(a[i], 2);
          if (i < b.size()) all.Add(b[i], 0);
          if (i < c.size()) all.Add(c[i], 1);
        }
        for (PoolingType type : {PoolingType::Mean, PoolingType::Cls, PoolingType::Last}) {
          std::vector<std::vector<float>> alone;
          for (const auto& text : {b, c, a}) {
            EXPECT_EQ(e.Embed(Of(text, 0), type), Result::Ok);
            alone.push_back(e.Of(0));
          }
          for (uint32_t chunk : {5u, 6u, 8u, 0u}) {
            Embedder other(m.model.Get(), 9, 3, chunk);
            EXPECT_EQ(other.Embed(all, type), Result::Ok);
            for (int32_t i = 0; i < 3; ++i) EXPECT_TRUE(other.Of(i) == alone[static_cast<size_t>(i)]);
            EXPECT_EQ(other.c.Used(), 0u);
          }
        }
        EXPECT_EQ(e.Embed(all, PoolingType::None, false), Result::Ok);  // the vectors keep the order of the batch
        EXPECT_EQ(e.embed->GetTokenEmbedding(0, MutableFloatSlice()), Result::ErrNotFound);  // no mask, so no vector
        sdk::Batch masked;
        for (size_t i = 0; i < a.size(); ++i) {
          masked.Add(a[i], 2, true);
          if (i < b.size()) masked.Add(b[i], 0, false);
        }
        EXPECT_EQ(e.Embed(masked, PoolingType::None, false), Result::Ok);
        EXPECT_TRUE(e.OfToken(0) == of_a[0] && e.OfToken(2) == of_a[1] && e.OfToken(7) == of_a[4]);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(EncodersOnlyMakeEmbeddings) {
  {
    Model m(BackendKind::Cpu, EncoderConfig("bert"));
    PoolingType pooling = PoolingType::Default;
    Embedder e(m.model.Get(), 32, 2, 13);
    EXPECT_EQ(e.embed->GetDefaultPooling(&pooling), Result::Ok);
    EXPECT_TRUE(pooling == PoolingType::Mean);
    EXPECT_EQ(e.Embed(Of({1, 2}, 0), PoolingType::Rank), Result::ErrNotImplemented);
    EXPECT_EQ(e.c.EvalTokens({1, 2}), Result::ErrNotImplemented);
    EXPECT_EQ(e.c.Eval(Of({1, 2}, 0)), Result::ErrNotImplemented);
    EXPECT_EQ(e.c.Used(), 0u);
    std::vector<float> logits(kVocab);
    EXPECT_EQ(e.c.ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())), Result::ErrNotInitialized);
    int32_t token = 0;
    EXPECT_EQ(e.c.ctx->SampleNextToken({}, &token), Result::ErrNotInitialized);
    xpcom::ComPtr<xpcom::IBuffer> buffer;
    GenerationStats stats{};
    const int32_t prompt[] = {1, 2};
    EXPECT_EQ(e.c.ctx->Generate(Int32Slice(prompt, 2), {}, nullptr, buffer.Put(), &stats), Result::ErrNotImplemented);
    EXPECT_EQ(e.c.cache->SaveState(buffer.Put()), Result::ErrNotImplemented);
    const std::vector<uint8_t> state(100);
    EXPECT_EQ(e.c.cache->LoadState(xpcom::ByteSlice(state.data(), state.size())), Result::ErrNotImplemented);
    KvCacheStats cache{};
    EXPECT_EQ(e.c.cache->GetKvCacheStats(&cache), Result::Ok);
    EXPECT_EQ(cache.allocated_bytes, 0u);

    // The model has 12 positions. A text also has to fit a chunk. A failure keeps the last result.
    const std::vector<int32_t> longest(12, 3), too_long(13, 3);
    EXPECT_EQ(e.Embed(Of(longest, 1), PoolingType::Last), Result::Ok);
    const auto vector = e.Of(1);
    EXPECT_EQ(e.Embed(Of(too_long, 1), PoolingType::Last), Result::ErrOutOfRange);
    EXPECT_TRUE(e.Of(1) == vector);
    EXPECT_EQ(Embedder(m.model.Get(), 32, 1, 11).Embed(Of(longest, 0), PoolingType::Last), Result::ErrOutOfRange);
    Model rotary(BackendKind::Cpu, EncoderConfig("nomic-bert"));
    EXPECT_EQ(Embedder(rotary.model.Get(), 32, 1).Embed(Of(too_long, 0), PoolingType::Last), Result::Ok);

    std::vector<std::vector<float>> result;
    EXPECT_EQ(sdk::EmbedTexts(e.c.ctx.Get(), nullptr, {"a"}, 1, {}, result), Result::ErrInvalidPointer);
    EXPECT_EQ(sdk::EmbedTexts(e.c.ctx.Get(), m.model.Get(), {"a", "b", "ab"}, 2, {}, result), Result::Ok);
    EXPECT_EQ(result.size(), size_t{3});

    // One matrix for the queries, keys and values is the same as three.
    for (uint32_t kv_heads : {4u, 2u}) {
      auto cfg = EncoderConfig("nomic-bert");
      cfg.n_kv_heads = kv_heads;
      Model three(BackendKind::Cpu, cfg);
      cfg.joint_qkv = true;
      Model one(BackendKind::Cpu, cfg);
      Embedder x(three.model.Get(), 32, 1), y(one.model.Get(), 32, 1);
      EXPECT_EQ(x.Embed(Of({4, 8, 15}, 0), PoolingType::Mean), Result::Ok);
      EXPECT_EQ(y.Embed(Of({4, 8, 15}, 0), PoolingType::Mean), Result::Ok);
      EXPECT_TRUE(x.Of(0) == y.Of(0));
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

// What the head of a reranker makes from the vector of a token, from the weights in the file.
std::vector<double> ClassifyByHand(const llm::SyntheticLlamaConfig& cfg, const std::vector<float>& vector, bool softmax) {
  const auto bytes = llm::BuildSyntheticLlamaGguf(cfg);
  llm::GgufFile gguf;
  EXPECT_TRUE(llm::ParseGguf(xpcom::ByteSlice(bytes.data(), bytes.size()), gguf));
  const auto weights = [&](const char* name) {
    std::vector<float> out;
    if (const llm::GgufTensorInfo* t = gguf.FindTensor(name)) {
      out.resize(static_cast<size_t>(t->ne[0] * t->ne[1]));
      std::memcpy(out.data(), bytes.data() + gguf.data_offset + t->relative_offset, out.size() * sizeof(float));
    }
    return out;
  };
  const auto apply = [&](const char* weight, const char* bias, const std::vector<double>& in) {
    const auto w = weights(weight), b = weights(bias);
    std::vector<double> out(w.size() / in.size());
    for (size_t r = 0; r < out.size(); ++r) {
      for (size_t k = 0; k < in.size(); ++k) out[r] += in[k] * w[r * in.size() + k];
      if (!b.empty()) out[r] += b[r];
    }
    return out;
  };
  std::vector<double> x(vector.begin(), vector.end());
  if (cfg.classifier_dense) {
    x = apply("cls.weight", "cls.bias", x);
    for (double& v : x) v = std::tanh(v);
  }
  x = apply("cls.output.weight", "cls.output.bias", x);
  if (softmax) {
    double sum = 0.0;
    for (double& v : x) sum += v = std::exp(v);
    for (double& v : x) v /= sum;
  }
  return x;
}

TEST_CASE(RerankersScoreOneToken) {
  {
    const std::vector<int32_t> a = {1, 5, 9, 13, 4}, b = {7, 19, 2};
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      for (const char* architecture : {"bert", "nomic-bert", "llama", "qwen3"}) {
        for (uint32_t n_classes : {1u, 3u}) {
          const bool encoder = architecture[0] == 'b' || architecture[0] == 'n';
          auto cfg = encoder ? EncoderConfig(architecture) : llm::SyntheticLlamaConfig{};
          cfg.architecture = architecture;
          cfg.n_embd = kEmbd;
          cfg.weight_type = DataType::F32;
          cfg.pooling_type = -1;
          cfg.n_classes = n_classes;
          cfg.classifier_dense = encoder;
          cfg.single_token_type = n_classes == 1u;
          Model m(backend, cfg);
          Embedder e(m.model.Get(), 32, 2);
          PoolingType pooling = PoolingType::None;
          EXPECT_EQ(e.embed->GetDefaultPooling(&pooling), Result::Ok);
          EXPECT_TRUE(pooling == PoolingType::Rank);
          std::vector<std::vector<float>> scores;
          for (const auto& text : {a, b}) {
            EXPECT_EQ(e.Embed(Of(text, 0), encoder ? PoolingType::Cls : PoolingType::Last, false), Result::Ok);
            const auto expected = ClassifyByHand(cfg, e.Of(0), cfg.architecture == "qwen3");
            EXPECT_EQ(expected.size(), size_t{n_classes});
            EXPECT_EQ(e.Embed(Of(text, 0), PoolingType::Default), Result::Ok);  // normalize has no effect
            scores.push_back(e.Of(0, n_classes));
            EXPECT_TRUE(Near(scores.back(), expected));
          }
          EXPECT_TRUE(scores[0] != scores[1] || (n_classes == 1u && cfg.architecture == "qwen3"));

          sdk::Batch both;
          for (size_t i = 0; i < a.size(); ++i) {
            both.Add(a[i], 1);
            if (i < b.size()) both.Add(b[i], 0);
          }
          for (uint32_t chunk : {5u, 0u}) {
            Embedder other(m.model.Get(), 9, 2, chunk);
            EXPECT_EQ(other.Embed(both, PoolingType::Rank), Result::Ok);
            EXPECT_TRUE(other.Of(1, n_classes) == scores[0] && other.Of(0, n_classes) == scores[1]);
          }
          std::vector<float> none(kEmbd);
          EXPECT_EQ(e.embed->GetEmbedding(0, MutableFloatSlice(none.data(), n_classes - 1u)), Result::ErrInvalidArg);
          EXPECT_EQ(e.embed->GetTokenEmbedding(0, MutableFloatSlice(none.data(), none.size())), Result::ErrNotFound);
          // The same context can make vectors again.
          EXPECT_EQ(e.Embed(Of(a, 0), PoolingType::Mean), Result::Ok);
          EXPECT_EQ(e.embed->GetEmbedding(0, MutableFloatSlice(none.data(), kEmbd - 1u)), Result::ErrInvalidArg);
          EXPECT_EQ(e.embed->GetEmbedding(0, MutableFloatSlice(none.data(), kEmbd)), Result::Ok);
        }
      }
    }
    // The file can choose vectors in spite of a head, and heads that work in another way give no scores.
    auto cfg = EncoderConfig("bert");
    cfg.n_classes = 1;
    Model mean(BackendKind::Cpu, cfg);
    PoolingType pooling = PoolingType::None;
    EXPECT_EQ(Embedder(mean.model.Get(), 32, 1).embed->GetDefaultPooling(&pooling), Result::Ok);
    EXPECT_TRUE(pooling == PoolingType::Mean);
    EXPECT_EQ(Embedder(mean.model.Get(), 32, 1).Embed(Of(a, 0), PoolingType::Rank), Result::Ok);
    cfg.classifier_activation = "tanh";
    Model tanh(BackendKind::Cpu, cfg);
    EXPECT_EQ(Embedder(tanh.model.Get(), 32, 1).Embed(Of(a, 0), PoolingType::Rank), Result::Ok);
    cfg.classifier_activation = "gelu";
    Model gelu(BackendKind::Cpu, cfg);
    EXPECT_EQ(Embedder(gelu.model.Get(), 32, 1).Embed(Of(a, 0), PoolingType::Rank), Result::ErrNotImplemented);
    EXPECT_EQ(Embedder(gelu.model.Get(), 32, 1).Embed(Of(a, 0), PoolingType::Mean), Result::Ok);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(PairsAreFormattedForTheModel) {
  {
    llm::SyntheticLlamaConfig cfg{};
    cfg.n_embd = kEmbd;
    cfg.tokenizer_model = "llama";
    cfg.add_space_prefix = false;
    cfg.custom_vocab = {"<unk>", "<s>", "</s>", "<q>"};
    cfg.custom_token_types = {2, 3, 3, 3};
    for (const char c : std::string("abcdefghijklmnopqrstuvwxyz<>/{}")) {
      cfg.custom_vocab.emplace_back(1, c);
      cfg.custom_token_types.push_back(1);
    }
    cfg.custom_scores.assign(cfg.custom_vocab.size(), 0.0f);
    // One token for each letter. Capital letters stand for the control tokens.
    const auto tokens_of = [&](const std::string& text) {
      std::vector<int32_t> out;
      for (const char c : text) {
        const std::string piece = c == 'S' ? "<s>" : c == 'E' ? "</s>" : c == 'Q' ? "<q>" : std::string(1, c);
        out.push_back(static_cast<int32_t>(
            std::find(cfg.custom_vocab.begin(), cfg.custom_vocab.end(), piece) - cfg.custom_vocab.begin()));
      }
      return out;
    };
    const auto pair = [&](const llm::SyntheticLlamaConfig& c, const char* query, const char* document) {
      Model m(BackendKind::Cpu, c);
      std::vector<int32_t> out;
      EXPECT_EQ(sdk::TokenizePair(m.model.Get(), query, document, out), Result::Ok);
      return out;
    };
    std::vector<int32_t> tokens = {1};
    {
      Model m(BackendKind::Cpu, cfg);
      EXPECT_EQ(sdk::TokenizePair(m.model.Get(), "a", "b", tokens), Result::ErrNotFound);
      EXPECT_TRUE(tokens.empty());
      EXPECT_EQ(sdk::TokenizePair(nullptr, "a", "b", tokens), Result::ErrInvalidPointer);
      auto rerank = xpcom::QueryInterface<IRerankExt>(m.model.Get());
      EXPECT_TRUE(rerank != nullptr);
      EXPECT_EQ(rerank->FormatPair("a", "b", nullptr), Result::ErrInvalidPointer);
    }
    cfg.add_bos_token = 1;
    cfg.add_eos_token = true;
    EXPECT_TRUE(pair(cfg, "ab", "cd") == tokens_of("SabEcdE"));
    EXPECT_TRUE(pair(cfg, "", "") == tokens_of("SEE"));
    EXPECT_TRUE(pair(cfg, "a</s>", "<q>{query}") == tokens_of("Sa</s>E<q>{query}E"));
    cfg.separator_token_id = 3;
    EXPECT_TRUE(pair(cfg, "ab", "cd") == tokens_of("SabEQcdE"));
    cfg.add_bos_token = 0;
    cfg.add_eos_token = false;
    EXPECT_TRUE(pair(cfg, "ab", "cd") == tokens_of("abQcd"));

    // A template decides everything. What the user writes is never a control token or a placeholder.
    cfg.add_bos_token = 1;
    cfg.add_eos_token = true;
    cfg.rerank_template = "<q>x{query}</s>{document}<q>{query}";
    EXPECT_TRUE(pair(cfg, "ab", "cd") == tokens_of("QxabEcdQab"));
    EXPECT_TRUE(pair(cfg, "{document}<q>", "</s>{query}") == tokens_of("Qx{document}<q>E</s>{query}Q{document}<q>"));
    EXPECT_TRUE(pair(cfg, "", "") == tokens_of("QxEQ"));
    // Not even together with the text around it.
    cfg.rerank_template = "<{query}>{document}";
    EXPECT_TRUE(pair(cfg, "q", "/") == tokens_of("<q>/"));

    cfg.n_classes = 2;
    cfg.rerank_template = "<q>{query}</s>{document}<q>";
    Model m(BackendKind::Cpu, cfg);
    const std::vector<std::string> documents = {"c", "abc", "", "hello"};
    std::vector<float> expected, scores;
    Embedder e(m.model.Get(), 32, 1);
    for (const std::string& document : documents) {
      EXPECT_EQ(e.Embed(Of(tokens_of("QabE" + document + "Q"), 0), PoolingType::Rank), Result::Ok);
      expected.push_back(e.Of(0, 2)[0]);
    }
    for (uint32_t sequences : {1u, 3u}) {
      Context c(m.model.Get(), 16, sequences);
      EXPECT_EQ(sdk::Rerank(c.ctx.Get(), m.model.Get(), "ab", documents, sequences, scores), Result::Ok);
      EXPECT_TRUE(scores == expected);
    }
    std::vector<std::vector<float>> vectors;
    EXPECT_EQ(sdk::EmbedTexts(e.c.ctx.Get(), m.model.Get(), {"a"}, 1, {}, vectors), Result::ErrInvalidArg);
    Context small(m.model.Get(), 9, 1);
    EXPECT_EQ(sdk::Rerank(small.ctx.Get(), m.model.Get(), "ab", documents, 1, scores), Result::ErrOutOfRange);
    EXPECT_TRUE(scores.empty());
    cfg.n_classes = 0;
    Model writer(BackendKind::Cpu, cfg);
    Context c(writer.model.Get(), 32, 1);
    EXPECT_EQ(sdk::Rerank(c.ctx.Get(), writer.model.Get(), "ab", documents, 1, scores), Result::ErrNotImplemented);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(LayerNormAndGeluFollowTheirFormulas) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      Model m(backend);
      Rng rng(5);
      const uint32_t cols = 37, rows = 300;  // enough for more than one thread
      std::vector<float> x(cols * rows);
      for (float& v : x) v = static_cast<float>(rng.Below(20001) - 10000) / 1000.0f;
      std::fill_n(x.begin(), cols, 2.5f);  // no variance
      xpcom::ComPtr<IComputeGraph> graph;
      EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
      auto ext = xpcom::QueryInterface<IEncoderGraphExt>(graph.Get());
      EXPECT_TRUE(ext != nullptr);
      xpcom::ComPtr<ITensor> in, norm, exact, gelu;
      EXPECT_EQ(graph->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, cols, rows), in.Put()), Result::Ok);
      EXPECT_EQ(in->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(x.data()), x.size() * 4u)), Result::Ok);
      EXPECT_EQ(ext->LayerNorm(nullptr, 0.0f, norm.Put()), Result::ErrInvalidPointer);
      EXPECT_EQ(ext->GELU(in.Get(), nullptr), Result::ErrInvalidPointer);
      EXPECT_EQ(ext->LayerNorm(in.Get(), 0.5f, norm.Put()), Result::Ok);
      EXPECT_EQ(ext->LayerNorm(in.Get(), 0.0f, exact.Put()), Result::Ok);
      EXPECT_EQ(ext->GELU(in.Get(), gelu.Put()), Result::Ok);
      EXPECT_EQ(graph->Compile(), Result::Ok);
      EXPECT_EQ(graph->Compute(), Result::Ok);
      const auto read = [&](ITensor* t) {
        std::vector<float> out(x.size());
        EXPECT_EQ(t->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(out.data()), out.size() * 4u)), Result::Ok);
        return out;
      };
      const auto n = read(norm.Get()), n0 = read(exact.Get()), g = read(gelu.Get());
      bool ok = true;
      for (uint32_t r = 0; r < rows; ++r) {
        const float* v = x.data() + size_t{r} * cols;
        const double mean = std::accumulate(v, v + cols, 0.0) / cols;
        double variance = 0.0;
        for (uint32_t c = 0; c < cols; ++c) variance += (v[c] - mean) * (v[c] - mean) / cols;
        for (uint32_t c = 0; c < cols; ++c) {
          const size_t i = size_t{r} * cols + c;
          const double plain = variance > 0.0 ? (v[c] - mean) / std::sqrt(variance) : 0.0;
          ok = ok && std::fabs(n[i] - (v[c] - mean) / std::sqrt(variance + 0.5)) < 1e-5 && std::fabs(n0[i] - plain) < 1e-5;
          // The approximation is within 0.001 of the exact function.
          ok = ok && std::fabs(g[i] - 0.5 * v[c] * std::erfc(-v[c] / std::sqrt(2.0))) < 1e-3;
        }
      }
      EXPECT_TRUE(ok);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(SequencesHaveALimitOfTheirOwn) {
  // The factors for long texts go by the limit, and not by the cells that all sequences share.
  llm::SyntheticLlamaConfig cfg;
  cfg.architecture = "phi3";
  const uint32_t n_rot = cfg.n_embd / cfg.n_heads / 2u;
  cfg.short_rope_factors.assign(n_rot, 1.0f);
  for (uint32_t i = 0; i < n_rot; ++i) cfg.long_rope_factors.push_back(2.0f + static_cast<float>(i));
  cfg.original_context_length = 16;
  Model m(BackendKind::Cpu, cfg);
  const auto create = [&](uint32_t cells, uint32_t sequences, uint32_t limit, Result expected = Result::Ok) {
    ContextExParams params{};
    params.max_seq_len = cells;
    params.max_sequences = sequences;
    params.max_sequence_tokens = limit;
    Result hr = Result::ErrFailure;
    auto ctx = sdk::CreateContextEx(m.model.Get(), params, &hr);
    EXPECT_EQ(hr, expected);
    return ctx;
  };
  std::vector<int32_t> text;
  for (int32_t i = 0; i < 16; ++i) text.push_back(i * 3 + 1);
  const Int32Slice slice(text.data(), text.size());
  ModelInfo info{};
  ASSERT_EQ(m.model->GetModelInfo(&info), Result::Ok);
  const auto logits_of = [&](IInferenceContext* ctx) {
    std::vector<float> logits(info.vocab_size);
    EXPECT_EQ(ctx->ResetKvCache(), Result::Ok);
    EXPECT_EQ(ctx->EvalTokens(slice), Result::Ok);
    EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())), Result::Ok);
    return logits;
  };
  auto shared = create(64, 4, 16);
  ASSERT_TRUE(shared != nullptr);
  const auto expected = logits_of(create(16, 1, 0).Get());
  EXPECT_TRUE(logits_of(shared.Get()) == expected);
  EXPECT_TRUE(logits_of(create(64, 4, 0).Get()) != expected);
  EXPECT_TRUE(logits_of(create(64, 4, 17).Get()) != expected);
  create(64, 4, 64);
  create(64, 4, 65, Result::ErrInvalidArg);

  // The text in sequence 0 is as long as it can be, but there are free cells for others.
  auto batch = xpcom::QueryInterface<IBatchEvalExt>(shared.Get());
  auto cache = xpcom::QueryInterface<IKvCacheExt>(shared.Get());
  const int32_t token = 5;
  EXPECT_EQ(shared->EvalTokens(Int32Slice(&token, 1)), Result::ErrOutOfRange);
  sdk::Batch more;
  for (const int32_t id : text) more.Add(id, 1);
  BatchDesc d = more.Get();
  EXPECT_EQ(batch->EvalBatch(&d), Result::Ok);
  for (const int32_t seq : {0, 1}) {
    more.Clear();
    more.Add(token, 2);
    more.Add(token, seq);
    d = more.Get();
    EXPECT_EQ(batch->EvalBatch(&d), Result::ErrOutOfRange);
  }
  uint32_t length = 9;
  EXPECT_EQ(batch->GetSeqLength(2, &length), Result::Ok);
  EXPECT_EQ(length, 0u);
  more.Clear();
  more.Add(token, 2, false, 16);  // a text can start anywhere, but not behind the limit
  d = more.Get();
  EXPECT_EQ(batch->EvalBatch(&d), Result::ErrOutOfRange);
  EXPECT_EQ(batch->SeqShift(1, 0, -1, 1), Result::ErrOutOfRange);
  EXPECT_EQ(batch->SeqRemove(1, 14, -1), Result::Ok);
  EXPECT_EQ(batch->SeqShift(1, 0, -1, 2), Result::Ok);
  EXPECT_EQ(batch->SeqShift(1, 0, -1, 1), Result::ErrOutOfRange);

  // A longer state of another context does not fit, and generation ends at the limit or shifts the text.
  auto big = create(16, 1, 0);
  ASSERT_EQ(big->EvalTokens(slice), Result::Ok);
  xpcom::ComPtr<xpcom::IBuffer> state;
  ASSERT_EQ(xpcom::QueryInterface<IKvCacheExt>(big.Get())->SaveState(state.Put()), Result::Ok);
  const xpcom::ByteSlice bytes(state->Data(), state->Size());
  EXPECT_EQ(cache->LoadState(bytes), Result::Ok);
  EXPECT_EQ(xpcom::QueryInterface<IKvCacheExt>(create(64, 4, 15).Get())->LoadState(bytes), Result::ErrOutOfRange);
  for (const uint32_t shift : {0u, 1u}) {
    GenerationExParams params{};
    params.max_new_tokens = 24;
    params.stop_token_id = 1000;
    params.context_shift = shift;
    std::string out, same;
    GenerationStats stats{}, same_stats{};
    const std::vector<int32_t> prompt(text.begin(), text.begin() + 12);
    EXPECT_EQ(sdk::GenerateExWithCallback(shared.Get(), prompt, params, [](int32_t, xpcom::StringView) {}, out, &stats), Result::Ok);
    EXPECT_EQ(sdk::GenerateExWithCallback(big.Get(), prompt, params, [](int32_t, xpcom::StringView) {}, same, &same_stats), Result::Ok);
    EXPECT_EQ(stats.generated_tokens, same_stats.generated_tokens);
    EXPECT_EQ(out, same);
  }
  const std::vector<int32_t> too_long(17, 3);
  std::string out;
  EXPECT_EQ(sdk::GenerateExWithCallback(shared.Get(), too_long, {}, [](int32_t, xpcom::StringView) {}, out),
            Result::ErrOutOfRange);
}

TEST_CASE(EvalTokensStopsAtTheLastPosition) {
  {
    Model m;
    Context c(m.model.Get(), 8, 1);
    const int32_t max = std::numeric_limits<int32_t>::max();
    EXPECT_EQ(c.EvalTokens({1, 2}), Result::Ok);
    EXPECT_EQ(c.batch->SeqShift(0, 1, -1, max - 4), Result::Ok);
    EXPECT_EQ(c.Length(0), static_cast<uint32_t>(max - 2));
    EXPECT_EQ(c.EvalTokens({3, 4, 5}), Result::ErrOutOfRange);
    EXPECT_EQ(c.EvalTokens({3, 4}), Result::Ok);
    EXPECT_EQ(c.EvalTokens({5}), Result::ErrOutOfRange);
    EXPECT_EQ(c.Eval(Of({5}, 0)), Result::ErrInvalidArg);
    EXPECT_EQ(c.Length(0), static_cast<uint32_t>(max));
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GenerationAndStatesWorkBesideOtherSequences) {
  {
    Model m;
    // Three equal tokens, so that only their positions tell where the gap below is.
    const std::vector<int32_t> prompt = {1, 5, 5, 5, 4, 8}, other = {3, 3, 17, 40, 2, 6, 11};
    const auto generate = [&](const Context& c, uint32_t n, uint32_t shift) {
      GenerationExParams p{};
      p.max_new_tokens = n;
      p.temperature = 0.0f;
      p.stop_token_id = 1 << 20;  // never
      p.context_shift = shift;
      p.context_keep = 2;
      std::vector<int32_t> ids;
      std::string text;
      EXPECT_EQ(sdk::GenerateExWithCallback(
                    c.ctx.Get(), prompt, p,
                    [&](int32_t id, xpcom::StringView) {
                      ids.push_back(id);
                      return true;
                    },
                    text, nullptr),
                Result::Ok);
      return ids;
    };
    Rng rng(1);
    Context alone(m.model.Get(), 32, 1);
    Context c(m.model.Get(), 32 + 7, 2);
    EXPECT_EQ(c.Eval(Of(other, 1)), Result::Ok);  // takes the first cells
    // Both have room for 32 tokens, so both shift at the same places.
    EXPECT_TRUE(generate(c, 80, 1) == generate(alone, 80, 1));
    EXPECT_EQ(c.cache->TruncateKvCache(10), Result::Ok);
    EXPECT_EQ(alone.cache->TruncateKvCache(10), Result::Ok);
    EXPECT_EQ(c.Eval(Of({9}, 1, true)), Result::Ok);
    EXPECT_TRUE(c.BatchLogits(0) == Alone(m.model.Get(), {3, 3, 17, 40, 2, 6, 11, 9}));

    // The state is that of sequence 0, wherever its cells are.
    xpcom::ComPtr<xpcom::IBuffer> state, state_alone;
    EXPECT_EQ(c.EvalTokens({7}), Result::Ok);
    EXPECT_EQ(alone.EvalTokens({7}), Result::Ok);
    EXPECT_EQ(c.cache->SaveState(state.Put()), Result::Ok);
    EXPECT_EQ(alone.cache->SaveState(state_alone.Put()), Result::Ok);
    ASSERT_EQ(state->Size(), state_alone->Size());
    EXPECT_TRUE(std::memcmp(state->Data(), state_alone->Data(), state->Size()) == 0);
    EXPECT_EQ(c.EvalTokens({8, 9}), Result::Ok);
    EXPECT_EQ(c.cache->LoadState(state->AsByteSlice()), Result::Ok);
    EXPECT_EQ(c.Length(0), 11u);
    EXPECT_EQ(c.Length(1), 8u);
    EXPECT_EQ(c.EvalTokens({20}), Result::Ok);
    EXPECT_EQ(alone.EvalTokens({20}), Result::Ok);
    EXPECT_TRUE(c.Logits() == alone.Logits());

    // No room: 11 cells of sequence 0 are shared, so that loading would not free them.
    EXPECT_EQ(c.cache->TruncateKvCache(11), Result::Ok);
    EXPECT_EQ(c.batch->SeqCopy(0, 1, -1, -1), Result::Ok);
    EXPECT_EQ(c.EvalTokens(RandomText(rng, 20)), Result::Ok);
    EXPECT_EQ(c.batch->SeqCopy(0, 1, -1, -1), Result::Ok);
    EXPECT_EQ(c.cache->LoadState(state->AsByteSlice()), Result::ErrOutOfRange);
    EXPECT_EQ(c.Length(0), 31u);

    // A gap cannot be saved, and the reuse of a prompt stops at it.
    Context gap(m.model.Get(), 32, 1);
    EXPECT_EQ(gap.EvalTokens(prompt), Result::Ok);
    EXPECT_EQ(gap.batch->SeqRemove(0, 2, 3), Result::Ok);
    EXPECT_EQ(gap.cache->SaveState(state.Put()), Result::ErrNotImplemented);
    Context fresh(m.model.Get(), 32, 1);
    EXPECT_TRUE(generate(gap, 8, 0) == generate(fresh, 8, 0));
    KvCacheStats s{};
    EXPECT_EQ(gap.cache->GetKvCacheStats(&s), Result::Ok);
    EXPECT_EQ(s.last_reused_tokens, 2u);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(BatchGraphOperationsCheckTheirInput) {
  {
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      Model m(backend);
      constexpr uint32_t kDim = 8, kCells = 6;
      const auto make = [&](TensorDesc desc, const void* data) {
        xpcom::ComPtr<IDeviceBuffer> buffer;
        xpcom::ComPtr<ITensor> tensor;
        EXPECT_EQ(m.dev->AllocateBuffer(desc.ByteSize(), 0u, buffer.Put()), Result::Ok);
        EXPECT_EQ(m.dev->CreateTensor(desc, buffer.Get(), tensor.Put()), Result::Ok);
        EXPECT_EQ(tensor->WriteData(xpcom::ByteSlice(static_cast<const uint8_t*>(data), desc.ByteSize())), Result::Ok);
        return tensor;
      };
      const auto ints = [&](const std::vector<int32_t>& v, uint32_t width) {
        return make(width == 1u ? TensorDesc::Make1D(DataType::I32, v.size())
                                : TensorDesc::Make2D(DataType::I32, width, v.size() / width),
                    v.data());
      };
      const auto floats = [&](uint32_t n, float f) {
        std::vector<float> data(size_t{kDim} * n);
        for (size_t i = 0; i < data.size(); ++i) data[i] = std::sin(static_cast<float>(i) * f);
        return make(TensorDesc::Make3D(DataType::F32, kDim, 1, n), data.data());
      };
      auto q = floats(2, 0.7f), k = floats(kCells, 0.3f), v = floats(kCells, 0.9f);
      const auto attend = [&](const std::vector<int32_t>& runs, const std::vector<int32_t>& rows,
                              uint32_t run_width = 2, uint32_t row_width = 3) {
        xpcom::ComPtr<IComputeGraph> graph;
        EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
        auto ext = xpcom::QueryInterface<IBatchGraphExt>(graph.Get());
        EXPECT_TRUE(ext != nullptr);
        xpcom::ComPtr<ITensor> out;
        EXPECT_EQ(ext->FlashAttentionRuns(q.Get(), k.Get(), v.Get(), ints(runs, run_width).Get(),
                                          ints(rows, row_width).Get(), 0.0f, out.Put()),
                  Result::Ok);
        EXPECT_EQ(graph->Compile(), Result::Ok);
        std::vector<float> result;
        if (xpcom::Succeeded(graph->Compute())) {
          result.resize(size_t{2} * kDim);
          EXPECT_EQ(out->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(result.data()),
                                                          result.size() * sizeof(float))),
                    Result::Ok);
        }
        return result;
      };
      // The same rows in the same order, split in different ways.
      const auto expected = attend({1, 4}, {0, 0, 4, 0, 1, 2});
      EXPECT_EQ(expected.size(), size_t{2} * kDim);
      EXPECT_TRUE(attend({1, 2, 0, 0, 3, 2}, {0, 0, 4, 0, 1, 2}) == expected);
      EXPECT_TRUE(attend({1, 1, 2, 1, 3, 1, 4, 1}, {0, 0, 4, 1, 0, 2}) == expected);
      EXPECT_TRUE(attend({1, 4}, {0, 0, 4, 0, 1, 3}) != expected);
      const std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> wrong = {
          {{1, 6}, {0, 0, 1, 0, 0, 1}},           // past the cache
          {{-1, 3}, {0, 0, 1, 0, 0, 1}},          // before it
          {{0, -1}, {0, 0, 0, 0, 0, 0}},          // negative length
          {{0x7FFFFFFF, 2}, {0, 0, 1, 0, 0, 1}},  // would overflow
          {{1, 4}, {0, 0, 5, 0, 0, 1}},           // more rows than the runs have
          {{1, 4}, {0, 3, 2, 0, 0, 1}},           // so after skipping
          {{1, 4}, {1, 0, 1, 0, 0, 1}},           // no such run
          {{1, 4}, {-1, 0, 1, 0, 0, 1}},
          {{1, 4}, {0, -1, 1, 0, 0, 1}},
          {{1, 4}, {0, 0, -1, 0, 0, 1}},
          {{1, 4}, {0, 0x7FFFFFFF, 0x7FFFFFFF, 0, 0, 1}},
          {{1, 4}, {0, 0, 1}},  // for one token only
      };
      for (const auto& [runs, rows] : wrong) EXPECT_TRUE(attend(runs, rows).empty());
      EXPECT_TRUE(attend({1, 4, 0, 1}, {0, 0, 1, 0, 0, 1}, 4).empty());
      EXPECT_TRUE(attend({1, 4}, {0, 0, 1, 0, 0, 1}, 2, 2).empty());

      const auto rope = [&](const std::vector<int32_t>* positions, int32_t start) {
        xpcom::ComPtr<IComputeGraph> graph;
        EXPECT_EQ(m.dev->CreateGraph(graph.Put()), Result::Ok);
        RoPEParams p{};
        p.start_pos = start;
        xpcom::ComPtr<ITensor> out;
        if (positions != nullptr) {
          auto ext = xpcom::QueryInterface<IBatchGraphExt>(graph.Get());
          EXPECT_EQ(ext->RoPEWithPositions(k.Get(), ints(*positions, 1).Get(), nullptr, p, out.Put()), Result::Ok);
          xpcom::ComPtr<ITensor> none;
          EXPECT_EQ(ext->RoPEWithPositions(k.Get(), nullptr, nullptr, p, none.Put()), Result::ErrInvalidPointer);
        } else {
          EXPECT_EQ(graph->RoPE(k.Get(), p, out.Put()), Result::Ok);
        }
        EXPECT_EQ(graph->Compile(), Result::Ok);
        std::vector<float> result;
        if (xpcom::Succeeded(graph->Compute())) {
          result.resize(size_t{kCells} * kDim);
          EXPECT_EQ(out->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(result.data()),
                                                          result.size() * sizeof(float))),
                    Result::Ok);
        }
        return result;
      };
      const std::vector<int32_t> in_order = {7, 8, 9, 10, 11, 12}, mixed = {7, 0, 9, 3, 11, 500}, few = {1, 2, 3};
      EXPECT_TRUE(rope(&in_order, 99) == rope(nullptr, 7));
      const auto jumps = rope(&mixed, 0), base = rope(nullptr, 7);
      EXPECT_TRUE(std::equal(jumps.begin() + 2 * kDim, jumps.begin() + 3 * kDim, base.begin() + 2 * kDim));
      EXPECT_TRUE(!std::equal(jumps.begin() + kDim, jumps.begin() + 2 * kDim, base.begin() + kDim));
      EXPECT_TRUE(rope(&few, 0).empty());
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

int main() { return litenpu_test::RunAll("test_batch"); }
