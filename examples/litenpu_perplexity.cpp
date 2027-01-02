// Measures how well a model predicts a text, and how much that differs from a reference, like llama-perplexity.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "bench_report.hpp"
#include "core/thread_pool.hpp"
#include "litenpu.hpp"
#include "llm/gguf.hpp"
#include "multiple_choice.hpp"
#include "perplexity_report.hpp"
#include "tool_common.hpp"

namespace {

using namespace litenpu;

enum class Mode { Text, HellaSwag, Winogrande };

struct Options {
  Mode mode = Mode::Text;
  uint32_t n_tasks = 0;  // 0 = all
  std::string model, file, reference;
  bool compare = false;  // with the reference, instead of writing it
  uint32_t n_ctx = 512;
  bool has_n_ctx = false;
  uint32_t n_chunks = 0;  // 0 = all
  uint32_t stride = 0;
  uint32_t n_ubatch = 512;
  uint32_t n_threads = 0;
  DataType k_type = DataType::F32;
  DataType v_type = DataType::F32;
  BackendKind backend = BackendKind::Cpu;
  bool int8 = true;
  bool json = false;
};

void PrintUsage(std::FILE* to) {
  std::fprintf(to,
               "Usage: litenpu_perplexity -m <model.gguf> -f <text> [options]\n"
               "       litenpu_perplexity -m <model.gguf> --kl-divergence-base <file> --kl-divergence [options]\n\n"
               "Measures how well a model predicts a text: a lower perplexity is better. The text is cut into chunks, and\n"
               "the tokens in the second half of each count.\n\n"
               "  -m, --model <file>             GGUF model; the first file of a split one\n"
               "  -f, --file <file>              Text, such as wiki.test.raw of WikiText-2\n"
               "  -c, --ctx-size <n>             Tokens in a chunk (default 512)\n"
               "  --chunks <n>                   Use only the first n chunks (default all)\n"
               "  --ppl-stride <n>               Start a chunk every n tokens instead, and count the last n of each\n\n"
               "To see how much a smaller format changes a model, run the best one you have with --kl-divergence-base, and\n"
               "then the other one with both options. llama-perplexity can read and write the same files.\n"
               "  --kl-divergence-base <file>    Write the probabilities of all tokens to a file (large!)\n"
               "  --kl-divergence                Compare with that file. The text and -c come from it\n\n"
               "Multiple-choice tests, with files for llama-perplexity given with -f. The README says where to get them:\n"
               "  --hellaswag                    Which of 4 endings fits a text?\n"
               "  --winogrande                   Which of 2 words fits into a sentence?\n"
               "  --tasks <n>                    Use only n tasks, picked at random (default all)\n\n"
               "  -t, --threads <n>              Threads (default: one per core)\n"
               "  -ub, --ubatch-size <n>         Most tokens to evaluate at once (default 512). Less needs less memory\n"
               "  -ctk, --cache-type-k <type>    Type of the cached keys: f32 (default), f16, q8_0 or q4_0\n"
               "  -ctv, --cache-type-v <type>    The same for the values\n"
               "  --backend <name>               cpu (default) or hexagon\n"
               "  --act <int8|f32>               Round activations to int8 (default, faster) or not\n"
               "  -o, --output <format>          text (default) or json\n"
               "  -h, --help                     Show this text\n");
}

// Returns 0 to go on, or the exit code + 1.
int ParseOptions(int argc, char** argv, Options& o) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto is = [&](const char* a, const char* b) { return arg == a || arg == b; };
    if (is("-h", "--help")) {
      PrintUsage(stdout);
      return 1;
    }
    if (arg == "--kl-divergence") {
      o.compare = true;
      continue;
    }
    if (arg == "--hellaswag" || arg == "--winogrande") {
      const Mode mode = arg == "--hellaswag" ? Mode::HellaSwag : Mode::Winogrande;
      if (o.mode != Mode::Text && o.mode != mode) {
        std::fprintf(stderr, "Error: only one test at a time\n");
        return 3;
      }
      o.mode = mode;
      continue;
    }
    const std::string value = i + 1 < argc ? argv[i + 1] : "";
    bool ok = !value.empty();
    const auto number = [&](uint32_t& out, uint32_t least, uint32_t most) {
      ok = ok && bench::ParseNumber(value, out) && out >= least && out <= most;
    };
    if (is("-m", "--model")) {
      o.model = value;
    } else if (is("-f", "--file")) {
      o.file = value;
    } else if (is("-c", "--ctx-size")) {
      number(o.n_ctx, 4, 1u << 24u);
      o.has_n_ctx = true;
    } else if (arg == "--chunks") {
      number(o.n_chunks, 1, INT32_MAX);
    } else if (arg == "--tasks") {
      number(o.n_tasks, 1, INT32_MAX);
    } else if (arg == "--ppl-stride") {
      number(o.stride, 1, 1u << 24u);
    } else if (arg == "--kl-divergence-base") {
      o.reference = value;
    } else if (is("-t", "--threads")) {
      number(o.n_threads, 1, 64);
    } else if (is("-ub", "--ubatch-size")) {
      number(o.n_ubatch, 1, 1u << 24u);
    } else if (is("-ctk", "--cache-type-k")) {
      ok = ok && tools::ParseCacheType(value, o.k_type);
    } else if (is("-ctv", "--cache-type-v")) {
      ok = ok && tools::ParseCacheType(value, o.v_type);
    } else if (arg == "--backend") {
      ok = ok && (value == "cpu" || value == "hexagon");
      o.backend = value == "hexagon" ? BackendKind::HexagonHtp : BackendKind::Cpu;
    } else if (arg == "--act") {
      ok = ok && (value == "int8" || value == "f32");
      o.int8 = value != "f32";
    } else if (is("-o", "--output")) {
      ok = ok && (value == "text" || value == "json");
      o.json = value == "json";
    } else {
      std::fprintf(stderr, "Error: unknown option %s\n\n", arg.c_str());
      PrintUsage(stderr);
      return 3;
    }
    if (!ok) {
      std::fprintf(stderr, "Error: missing or wrong value for %s\n", arg.c_str());
      return 3;
    }
    ++i;
  }
  const char* error = nullptr;
  if (o.model.empty()) {
    error = "no model. Use -m <model.gguf>";
  } else if (o.compare && o.reference.empty()) {
    error = "--kl-divergence needs --kl-divergence-base <file>";
  } else if (o.compare && !o.file.empty()) {
    error = "--kl-divergence takes the text from the reference, so -f can not be used";
  } else if (!o.compare && o.file.empty()) {
    error = "no text. Use -f <file>";
  } else if (o.stride != 0u && !o.reference.empty()) {
    error = "--ppl-stride can not be used with a reference";
  } else if (o.mode == Mode::Text && o.n_tasks != 0u) {
    error = "--tasks needs --hellaswag or --winogrande";
  } else if (o.mode != Mode::Text && (!o.reference.empty() || o.compare || o.stride != 0u || o.n_chunks != 0u || o.has_n_ctx)) {
    error = "multiple-choice tests can not be used with -c, chunks, strides or a reference";
  } else if (o.stride >= o.n_ctx) {
    error = "--ppl-stride has to be less than -c";
  }
  if (error != nullptr) {
    std::fprintf(stderr, "Error: %s\n", error);
    return 3;
  }
  return 0;
}

int Fail(const std::string& message) {
  std::fprintf(stderr, "Error: %s\n", message.c_str());
  return 1;
}

int Fail(const std::string& message, xpcom::Result hr) { return Fail(message + ": " + xpcom::ResultToString(hr)); }

int FailContext(xpcom::Result hr) {
  return Fail(hr == xpcom::Result::ErrInvalidArg ? "cannot create the context. Does the head size fit the KV cache types?"
                                                 : "cannot create the context", hr);
}

// The text of a file, without its last line break, as llama.cpp reads it.
bool ReadText(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  out.assign(std::istreambuf_iterator<char>(in), {});
  if (!out.empty() && out.back() == '\n') out.pop_back();
  return !in.bad();
}

// The tokens to evaluate, and which of them count.
struct Chunks {
  std::vector<int32_t> tokens;
  size_t count = 0;
  size_t step = 0;       // from the start of one to that of the next
  size_t n_ctx = 0;
  size_t first_row = 0;  // the first token of a chunk whose prediction counts
};

std::string Split(const Options& o, Chunks& chunks) {
  chunks.n_ctx = o.n_ctx;
  const size_t n = chunks.tokens.size();
  if (o.stride == 0u) {
    chunks.step = o.n_ctx;
    chunks.first_row = o.n_ctx / 2u;
    chunks.count = n / o.n_ctx;
  } else {
    chunks.step = o.stride;
    chunks.first_row = o.n_ctx - o.stride - 1u;
    chunks.count = n < o.n_ctx ? 0u : (n - o.n_ctx) / o.stride + 1u;
  }
  if (chunks.count == 0u) {
    return "the text has only " + std::to_string(n) + " tokens, and a chunk needs " + std::to_string(o.n_ctx);
  }
  if (o.n_chunks != 0u) chunks.count = std::min<size_t>(chunks.count, o.n_chunks);
  return {};
}

// Multiple-choice tests: the right answer should have the most likely tokens on average.
int RunChoices(const Options& o, IModel* model, const ModelInfo& info, const char* activations) {
  constexpr uint32_t kMaxSequences = 64;
  const bool hellaswag = o.mode == Mode::HellaSwag;
  std::string text;
  if (!ReadText(o.file, text)) return Fail("cannot read " + o.file);
  std::vector<choice::Task> tasks;
  const std::string error = hellaswag ? choice::ParseHellaSwag(text, tasks) : choice::ParseWinogrande(text, tasks);
  if (!error.empty()) return Fail("cannot use " + o.file + ": " + error);
  choice::Select(tasks, o.n_tasks, hellaswag);

  xpcom::Result hr = xpcom::Result::Ok;
  std::vector<choice::Plan> plans(tasks.size());
  size_t n_cells = 512;
  for (size_t i = 0; i < tasks.size(); ++i) {
    std::vector<std::vector<int32_t>> tokens(tasks[i].texts.size());
    std::vector<size_t> n_opening;
    for (size_t k = 0; k < tokens.size() && xpcom::Succeeded(hr); ++k) {
      hr = sdk::TokenizeToVector(model, tasks[i].texts[k], info.add_bos_token, tokens[k]);
      if (xpcom::Failed(hr) || tasks[i].openings.empty()) continue;
      std::vector<int32_t> opening;
      hr = sdk::TokenizeToVector(model, tasks[i].openings[k], info.add_bos_token, opening);
      n_opening.push_back(opening.size());
    }
    if (xpcom::Failed(hr)) return Fail("cannot split the text into tokens", hr);
    if (!choice::MakePlan(std::move(tokens), n_opening, plans[i])) {
      return Fail("task " + std::to_string(tasks[i].number + 1u) + " has an answer without tokens of its own");
    }
    n_cells = std::max(n_cells, plans[i].Cells());
  }

  ContextExParams params{};
  params.max_seq_len = static_cast<uint32_t>(n_cells);
  params.max_ubatch_tokens = o.n_ubatch;
  params.enable_profiling = 0;
  params.k_cache_type = o.k_type;
  params.v_cache_type = o.v_type;
  params.max_sequences = kMaxSequences;
  auto ctx = sdk::CreateContextEx(model, params, &hr);
  auto batches = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
  if (!ctx || !batches) return FailContext(hr);

  // A token whose probability belongs to the score of an answer.
  struct Scored {
    uint32_t batch_index;
    int32_t token;
    size_t task, answer;
  };
  const size_t n_vocab = info.vocab_size;
  core::ThreadPool pool(o.n_threads);
  std::vector<std::vector<double>> scores(tasks.size());
  sdk::Batch batch;
  std::vector<Scored> scored;
  const auto evaluate = [&] {
    if (batch.Size() == 0u) return xpcom::Result::Ok;
    BatchDesc desc = batch.Get();
    XPCOM_TRY(batches->EvalBatch(&desc));
    std::vector<double> log_p(scored.size());
    std::atomic<bool> read{true};
    pool.ParallelFor(scored.size(), 1, [&](size_t first, size_t last) {
      std::vector<float> logits(n_vocab);
      for (size_t i = first; i < last; ++i) {
        // Neighbours often need the same logits.
        if (i == first || scored[i].batch_index != scored[i - 1u].batch_index) {
          if (xpcom::Failed(batches->GetBatchLogits(scored[i].batch_index, MutableFloatSlice(logits.data(), n_vocab)))) {
            read = false;
            return;
          }
        }
        const ppl::Softmax softmax = ppl::FindSoftmax(logits.data(), n_vocab);
        log_p[i] = -ppl::ScoreToken(logits.data(), softmax, static_cast<size_t>(scored[i].token)).nll;
      }
    });
    if (!read) return xpcom::Result::ErrFailure;
    for (size_t i = 0; i < scored.size(); ++i) scores[scored[i].task][scored[i].answer] += log_p[i];
    batch.Clear();
    scored.clear();
    return xpcom::Result::Ok;
  };

  size_t n_right = 0;
  std::vector<double> is_right;
  for (size_t next = 0; next < tasks.size();) {
    // As many tasks at once as fit. First what the answers have in common, then each answer as a sequence of its own.
    const size_t begin = next;
    size_t used = 0;
    int32_t n_sequences = 0;
    while (next < tasks.size() && used + plans[next].Cells() <= n_cells &&
           static_cast<size_t>(n_sequences) + plans[next].tokens.size() <= kMaxSequences) {
      used += plans[next].Cells();
      n_sequences += static_cast<int32_t>(plans[next].tokens.size());
      ++next;
    }
    hr = ctx->ResetKvCache();
    int32_t seq = 0;
    for (size_t t = begin; t < next; ++t) {
      const choice::Plan& p = plans[t];
      scores[t].assign(p.tokens.size(), 0.0);
      for (size_t i = 0; i < p.n_common; ++i) {
        const uint32_t index = batch.Add(p.tokens[0][i], seq, i + 1u == p.n_common);
        if (i + 1u != p.n_common) continue;
        for (size_t k = 0; k < p.tokens.size(); ++k) {
          if (p.scored[k].first == p.n_common) scored.push_back({index, p.tokens[k][p.n_common], t, k});
        }
      }
      seq += static_cast<int32_t>(p.tokens.size());
    }
    if (xpcom::Succeeded(hr)) hr = evaluate();
    seq = 0;
    for (size_t t = begin; t < next && xpcom::Succeeded(hr); ++t) {
      const choice::Plan& p = plans[t];
      for (size_t k = 0; k < p.tokens.size(); ++k) {
        if (k != 0u && p.n_common != 0u && xpcom::Succeeded(hr)) hr = batches->SeqCopy(seq, seq + static_cast<int32_t>(k), -1, -1);
      }
      for (size_t k = 0; k < p.tokens.size(); ++k) {
        // The last scored token needs no evaluation.
        for (size_t i = p.n_common; i + 1u < p.scored[k].second; ++i) {
          const bool counts = i + 1u >= p.scored[k].first;
          const uint32_t index = batch.Add(p.tokens[k][i], seq + static_cast<int32_t>(k), counts);
          if (counts) scored.push_back({index, p.tokens[k][i + 1u], t, k});
        }
      }
      seq += static_cast<int32_t>(p.tokens.size());
    }
    if (xpcom::Succeeded(hr)) hr = evaluate();
    if (xpcom::Failed(hr)) return Fail("cannot evaluate the tasks", hr);

    for (size_t t = begin; t < next; ++t) {
      size_t best = 0;
      for (size_t k = 0; k < scores[t].size(); ++k) {
        scores[t][k] /= static_cast<double>(plans[t].scored[k].second - plans[t].scored[k].first);
        if (std::isnan(scores[t][k])) return Fail("the model computes values that are not numbers");
        if (scores[t][k] > scores[t][best]) best = k;
      }
      n_right += best == tasks[t].right ? 1u : 0u;
      is_right.push_back(best == tasks[t].right ? 1.0 : 0.0);
      if (o.json) continue;
      std::printf("%zu\ttask %zu\t%.4f %%\t", t + 1u, tasks[t].number + 1u,
                  100.0 * static_cast<double>(n_right) / static_cast<double>(t + 1u));
      for (double s : scores[t]) std::printf("%.6f  ", s);
      std::printf("answer %zu, right %zu\n", best + 1u, tasks[t].right + 1u);
    }
    std::fflush(stdout);
    if (o.json) std::fprintf(stderr, "[%zu/%zu]\n", next, tasks.size());
  }

  const choice::Accuracy accuracy = choice::FindAccuracy(n_right, tasks.size());
  if (o.json) {
    std::vector<double> numbers, all_scores;
    for (size_t t = 0; t < tasks.size(); ++t) {
      numbers.push_back(static_cast<double>(tasks[t].number + 1u));
      all_scores.insert(all_scores.end(), scores[t].begin(), scores[t].end());
    }
    const bench::Row row = {{"model_filename", o.model},
                            {"test", std::string(hellaswag ? "hellaswag" : "winogrande")},
                            {"activations", std::string(activations)},
                            {"type_k", std::string(tools::CacheTypeName(o.k_type))},
                            {"type_v", std::string(tools::CacheTypeName(o.v_type))},
                            {"n_tasks", static_cast<uint64_t>(tasks.size())},
                            {"accuracy", accuracy.part},
                            {"accuracy_low", accuracy.low},
                            {"accuracy_high", accuracy.high},
                            {"tasks", numbers},
                            {"is_right", is_right},
                            {"scores", all_scores}};
    std::printf("%s\n", bench::RowToJson(row, false).c_str());
    return 0;
  }
  std::printf("\nActivations: %s, KV cache: %s/%s\n%s: %zu of %zu right, %.2f %%. 95 %% confidence interval: %.2f to %.2f %%\n",
              activations, tools::CacheTypeName(o.k_type), tools::CacheTypeName(o.v_type),
              hellaswag ? "HellaSwag" : "Winogrande", n_right, tasks.size(), 100.0 * accuracy.part, 100.0 * accuracy.low,
              100.0 * accuracy.high);
  return 0;
}

int Run(const Options& o) {
  xpcom::Result hr = xpcom::Result::Ok;
  auto rt = sdk::AcquireRuntime(&hr);
  if (!rt) return Fail("cannot start the runtime", hr);
  if (o.backend == BackendKind::HexagonHtp) {
    hr = rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
    if (xpcom::Failed(hr)) return Fail("cannot load the Hexagon plugin", hr);
  }
  DeviceConfig config{};
  config.hvx_threads = core::ThreadPool::ResolveThreadCount(o.n_threads);
  auto device = sdk::CreateDevice(rt.Get(), o.backend, config, &hr);
  if (!device) return Fail("cannot create the device", hr);
  const char* activations = tools::ActivationsName(tools::FindActivations(device.Get()));
  auto model = sdk::LoadModelFromFileEx(rt.Get(), device.Get(), o.model, {}, &hr);
  ModelInfo info{};
  if (!model || xpcom::Failed(hr = model->GetModelInfo(&info))) return Fail("cannot load " + o.model, hr);
  if (llm::IsEncoderArchitecture(info.architecture)) return Fail(o.model + " is an encoder, which does not predict text");
  if (o.mode != Mode::Text) return RunChoices(o, model.Get(), info, activations);

  // What to evaluate
  Chunks chunks;
  ppl::Reference reference;
  std::ifstream reference_in;
  std::ofstream reference_out;
  const size_t n_vocab = info.vocab_size;
  if (o.compare) {
    reference_in.open(o.reference, std::ios::binary);
    if (!reference_in) return Fail("cannot open " + o.reference);
    const std::string error = ppl::ReadReferenceHeader(reference_in, info.vocab_size, reference);
    if (!error.empty()) return Fail("cannot use " + o.reference + ": " + error);
    chunks.tokens = std::move(reference.tokens);
    chunks.n_ctx = chunks.step = reference.n_ctx;
    chunks.first_row = reference.n_ctx / 2u;
    chunks.count = o.n_chunks == 0u ? reference.n_chunks : std::min(reference.n_chunks, o.n_chunks);
  } else {
    std::string text;
    if (!ReadText(o.file, text)) return Fail("cannot read " + o.file);
    hr = sdk::TokenizeToVector(model.Get(), text, info.add_bos_token, chunks.tokens);
    if (xpcom::Failed(hr)) return Fail("cannot split the text into tokens", hr);
    const std::string error = Split(o, chunks);
    if (!error.empty()) return Fail(error);
  }
  const size_t n_rows = chunks.n_ctx - 1u - chunks.first_row;
  const size_t row_values = ppl::RowValues(n_vocab);
  ContextExParams params{};
  params.max_seq_len = static_cast<uint32_t>(chunks.n_ctx);
  params.max_ubatch_tokens = o.n_ubatch;
  params.enable_profiling = 0;
  params.k_cache_type = o.k_type;
  params.v_cache_type = o.v_type;
  auto ctx = sdk::CreateContextEx(model.Get(), params, &hr);
  auto batches = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
  if (!ctx || !batches) return FailContext(hr);

  // After everything that can fail before, because it empties a file that exists.
  if (!o.compare && !o.reference.empty()) {
    reference.n_ctx = o.n_ctx;
    reference.n_vocab = info.vocab_size;
    reference.n_chunks = static_cast<uint32_t>(chunks.count);
    reference.tokens.assign(chunks.tokens.begin(),
                            chunks.tokens.begin() + static_cast<std::ptrdiff_t>(chunks.count * chunks.n_ctx));
    std::fprintf(stderr, "Writing %.1f MiB to %s\n",
                 static_cast<double>(ppl::ReferenceFileSize(reference.n_ctx, reference.n_vocab, reference.n_chunks)) / 1048576.0,
                 o.reference.c_str());
    reference_out.open(o.reference, std::ios::binary | std::ios::trunc);
    if (!reference_out || !ppl::WriteReferenceHeader(reference_out, reference)) return Fail("cannot write " + o.reference);
  }

  core::ThreadPool pool(o.n_threads);
  ppl::Totals totals;
  std::vector<ppl::Score> scores(n_rows);
  std::vector<uint16_t> rows(o.reference.empty() ? 0u : n_rows * row_values);
  sdk::Batch batch;
  const auto start = std::chrono::steady_clock::now();
  for (size_t c = 0; c < chunks.count; ++c) {
    const int32_t* tokens = chunks.tokens.data() + c * chunks.step;
    if (o.compare) {
      reference_in.read(reinterpret_cast<char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(uint16_t)));
      if (!reference_in.good()) return Fail("cannot read " + o.reference);
      for (size_t r = 0; r < n_rows; ++r) {
        if (!ppl::IsValidRow(rows.data() + r * row_values)) return Fail(o.reference + " is damaged");
      }
    }
    hr = ctx->ResetKvCache();
    // In pieces, so that no more logits are in memory than necessary.
    for (size_t begin = 0; begin < chunks.n_ctx && xpcom::Succeeded(hr); begin += o.n_ubatch) {
      const size_t end = std::min<size_t>(begin + o.n_ubatch, chunks.n_ctx);
      batch.Clear();
      for (size_t i = begin; i < end; ++i) {
        const bool is_start = i == 0u && info.add_bos_token && info.bos_token_id >= 0;
        batch.Add(is_start ? info.bos_token_id : tokens[i], 0, i >= chunks.first_row && i + 1u < chunks.n_ctx);
      }
      BatchDesc desc = batch.Get();
      hr = batches->EvalBatch(&desc);
      const size_t from = std::max(begin, chunks.first_row), to = std::min(end, chunks.n_ctx - 1u);
      if (xpcom::Failed(hr) || from >= to) continue;
      std::atomic<bool> read{true};
      pool.ParallelFor(to - from, 1, [&](size_t first, size_t last) {
        std::vector<float> logits(n_vocab);
        for (size_t i = from + first; i < from + last; ++i) {
          const size_t r = i - chunks.first_row;
          if (xpcom::Failed(batches->GetBatchLogits(static_cast<uint32_t>(i - begin), MutableFloatSlice(logits.data(), n_vocab)))) {
            read = false;
            return;
          }
          const ppl::Softmax softmax = ppl::FindSoftmax(logits.data(), n_vocab);
          const auto next = static_cast<size_t>(tokens[i + 1u]);
          if (o.compare) {
            scores[r] = ppl::CompareToken(logits.data(), n_vocab, softmax, next, rows.data() + r * row_values);
          } else {
            scores[r] = ppl::ScoreToken(logits.data(), softmax, next);
            if (!rows.empty()) ppl::EncodeRow(logits.data(), n_vocab, softmax, rows.data() + r * row_values);
          }
        }
      });
      if (!read) hr = xpcom::Result::ErrFailure;
    }
    if (xpcom::Failed(hr)) return Fail("cannot evaluate the text", hr);
    for (const ppl::Score& s : scores) {
      if (std::isnan(s.nll)) return Fail("the model computes values that are not numbers");
      totals.Add(s, o.compare);
    }
    if (reference_out.is_open() &&
        !reference_out.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(uint16_t)))) {
      return Fail("cannot write " + o.reference + ". Is the disk full?");
    }

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "[%zu/%zu] perplexity %.4f", c + 1u, chunks.count, totals.Perplexity().mean);
    if (o.compare) std::fprintf(stderr, ", KL divergence %.6f", totals.Divergence().mean);
    std::fprintf(stderr, ", %.0f s left\n", seconds / static_cast<double>(c + 1u) * static_cast<double>(chunks.count - c - 1u));
  }
  if (reference_out.is_open()) {
    reference_out.close();
    if (!reference_out) return Fail("cannot write " + o.reference + ". Is the disk full?");
  }

  // Results
  const ppl::Estimate perplexity = totals.Perplexity();
  const std::vector<double> kld = totals.SortedDivergences(), change = totals.SortedProbabilityChanges();
  if (o.json) {
    bench::Row row = {{"model_filename", o.model},
                      {"activations", std::string(activations)},
                      {"type_k", std::string(tools::CacheTypeName(o.k_type))},
                      {"type_v", std::string(tools::CacheTypeName(o.v_type))},
                      {"n_ctx", static_cast<uint64_t>(chunks.n_ctx)},
                      {"stride", uint64_t{o.stride}},
                      {"n_chunks", static_cast<uint64_t>(chunks.count)},
                      {"n_tokens", static_cast<uint64_t>(totals.Count())},
                      {"ppl", perplexity.mean},
                      {"ppl_error", perplexity.error}};
    if (o.compare) {
      const auto add = [&](const std::string& name, const ppl::Estimate& e) {
        row.emplace_back(name, e.mean);
        row.emplace_back(name + "_error", e.error);
      };
      add("ppl_base", totals.BasePerplexity());
      add("log_ppl_ratio", totals.LogRatio());
      add("kld", totals.Divergence());
      add("p_change", totals.ProbabilityChange());
      add("p_change_rms", totals.RmsProbabilityChange());
      add("same_top", totals.SameTop());
      row.emplace_back("kld_max", kld.back());
      row.emplace_back("kld_p99", ppl::Percentile(kld, 0.99));
      row.emplace_back("kld_median", ppl::Percentile(kld, 0.5));
    }
    std::printf("%s\n", bench::RowToJson(row, false).c_str());
    return 0;
  }
  std::printf("Activations: %s, KV cache: %s/%s, %zu chunks of %zu tokens, %zu predictions\n\n", activations,
              tools::CacheTypeName(o.k_type), tools::CacheTypeName(o.v_type), chunks.count, chunks.n_ctx, totals.Count());
  const auto print = [](const char* name, const ppl::Estimate& e, double scale, const char* unit) {
    std::printf("%-34s %12.6f \xC2\xB1 %.6f%s\n", name, e.mean * scale, e.error * scale, unit);
  };
  print("Perplexity", perplexity, 1.0, "");
  if (!o.compare) return 0;
  print("Perplexity of the reference", totals.BasePerplexity(), 1.0, "");
  print("ln(perplexity / reference)", totals.LogRatio(), 1.0, "");
  print("KL divergence", totals.Divergence(), 1.0, "");
  print("Same most likely token", totals.SameTop(), 100.0, " %");
  print("Change of the right token's p", totals.ProbabilityChange(), 100.0, " %");
  print("Root mean square of that", totals.RmsProbabilityChange(), 100.0, " %");
  std::printf("\n%-20s %14s %14s\n", "", "KL divergence", "change of p");
  for (const auto& [name, part] : {std::pair{"Maximum", 1.0}, std::pair{"99.9 %", 0.999}, std::pair{"99 %", 0.99},
                                   std::pair{"95 %", 0.95}, std::pair{"90 %", 0.9}, std::pair{"Median", 0.5},
                                   std::pair{"10 %", 0.1}, std::pair{"5 %", 0.05}, std::pair{"1 %", 0.01},
                                   std::pair{"0.1 %", 0.001}, std::pair{"Minimum", 0.0}}) {
    std::printf("%-20s %14.6f %12.3f %%\n", name, ppl::Percentile(kld, part), 100.0 * ppl::Percentile(change, part));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (const int rc = ParseOptions(argc, argv, options); rc != 0) return rc - 1;
  if (!tools::SetInt8Activations(options.int8)) return Fail("cannot set the activation mode");
  const int rc = Run(options);
  (void)ShutdownRuntime();
  return rc;
}
