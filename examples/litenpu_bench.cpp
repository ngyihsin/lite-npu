// Measures how fast models run, like llama-bench.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bench_report.hpp"
#include "core/quant.hpp"
#include "core/thread_pool.hpp"
#include "litenpu.hpp"
#include "llm/gguf.hpp"
#include "llm/gguf_quantize.hpp"
#include "tool_common.hpp"

#ifndef LITENPU_BUILD_COMMIT
#define LITENPU_BUILD_COMMIT "unknown"
#endif

namespace {

using namespace litenpu;

enum class Format { Markdown, Csv, Json, JsonLines };

struct Options {
  std::vector<std::string> models;
  std::vector<uint32_t> n_prompt, n_gen, n_depth, n_ubatch, n_threads;
  std::vector<std::pair<uint32_t, uint32_t>> n_prompt_gen;
  std::vector<DataType> k_types, v_types;
  std::vector<BackendKind> backends;
  uint32_t repetitions = 5;
  Format format = Format::Markdown;
  bool int8 = true;
  bool warm_up = true;
  bool progress = false;
};

// What one row of the results measures.
struct Test {
  std::string model;
  BackendKind backend = BackendKind::Cpu;
  uint32_t n_threads = 0;
  uint32_t n_ubatch = 0;
  DataType k_type = DataType::F32;
  DataType v_type = DataType::F32;
  uint32_t n_depth = 0;
  uint32_t n_prompt = 0;
  uint32_t n_gen = 0;
};

void PrintUsage(std::FILE* to) {
  std::fprintf(to,
               "Usage: litenpu_bench -m <model.gguf> [options]\n\n"
               "Measures how many tokens per second a model reads (prompt) and writes (generation), with random tokens.\n\n"
               "Options:\n"
               "  -r, --repetitions <n>     How often to repeat each test (default 5)\n"
               "  -o, --output <format>     md (default), csv, json or jsonl\n"
               "  --act <int8|f32>          Round activations to int8 (default, faster) or not. One value per run\n"
               "  --no-warmup               Do not run each test once before measuring it\n"
               "  --progress                Say what runs on standard error\n"
               "  -h, --help                Show this text\n\n"
               "Tests. Each can have several values, and all combinations are measured: a list such as 1,2,4, a range\n"
               "such as 1-4, 128-512+128 or 1-8*2, or the option again:\n"
               "  -m, --model <file>        GGUF model; the first file of a split one\n"
               "  -p, --n-prompt <n>        Tokens to read (default 512, 0 = no such test)\n"
               "  -n, --n-gen <n>           Tokens to write (default 128, 0 = no such test)\n"
               "  -pg <prompt,gen>          Read and then write, measured together. One pair; repeat the option for more\n"
               "  -d, --n-depth <n>         Tokens that are in the KV cache before the test starts (default 0)\n"
               "  -ub, --ubatch-size <n>    Most tokens to evaluate at once (default 512)\n"
               "  -t, --threads <n>         Threads (default: one per core)\n"
               "  -ctk, --cache-type-k <t>  Type of the cached keys: f32 (default), f16, q8_0 or q4_0\n"
               "  -ctv, --cache-type-v <t>  The same for the values\n"
               "  --backend <name>          cpu (default) or hexagon\n\n"
               "The peak RSS is that of the test on Linux. Other systems only know the peak since the program started, so\n"
               "a later row can show the memory of an earlier one. The fields of json and jsonl say which it is.\n");
}

bool ParseCacheType(const std::string& name, DataType& out) {
  for (const auto& [known, type] : {std::pair{"f32", DataType::F32}, std::pair{"f16", DataType::F16},
                                    std::pair{"q8_0", DataType::Q8_0}, std::pair{"q4_0", DataType::Q4_0}}) {
    if (name == known) {
      out = type;
      return true;
    }
  }
  return false;
}

const char* CacheTypeName(DataType type) {
  return type == DataType::F16 ? "f16" : type == DataType::Q8_0 ? "q8_0" : type == DataType::Q4_0 ? "q4_0" : "f32";
}

// Returns 0 to go on, or the exit code + 1.
int ParseOptions(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto is = [&](const char* a, const char* b) { return arg == a || arg == b; };
    if (is("-h", "--help")) {
      PrintUsage(stdout);
      return 1;
    }
    if (arg == "--no-warmup") {
      options.warm_up = false;
      continue;
    }
    if (arg == "--progress") {
      options.progress = true;
      continue;
    }
    const bool has_value = i + 1 < argc;
    const std::string value = has_value ? argv[i + 1] : "";
    bool ok = has_value && !value.empty();
    const auto cache_types = [&](std::vector<DataType>& out) {
      for (const std::string& name : bench::SplitList(value)) {
        DataType type = DataType::F32;
        ok = ok && ParseCacheType(name, type);
        out.push_back(type);
      }
    };
    if (is("-m", "--model")) {
      for (std::string& path : bench::SplitList(value)) {
        ok = ok && !path.empty();
        options.models.push_back(std::move(path));
      }
    } else if (is("-p", "--n-prompt")) {
      ok = ok && bench::ParseNumbers(value, options.n_prompt);
    } else if (is("-n", "--n-gen")) {
      ok = ok && bench::ParseNumbers(value, options.n_gen);
    } else if (arg == "-pg") {
      const std::vector<std::string> pair = bench::SplitList(value);
      std::pair<uint32_t, uint32_t> n;
      ok = ok && pair.size() == 2u && bench::ParseNumber(pair[0], n.first) && bench::ParseNumber(pair[1], n.second);
      options.n_prompt_gen.push_back(n);
    } else if (is("-d", "--n-depth")) {
      ok = ok && bench::ParseNumbers(value, options.n_depth);
    } else if (is("-ub", "--ubatch-size")) {
      ok = ok && bench::ParseNumbers(value, options.n_ubatch);
      for (uint32_t n : options.n_ubatch) ok = ok && n != 0u;
    } else if (is("-t", "--threads")) {
      ok = ok && bench::ParseNumbers(value, options.n_threads);
      for (uint32_t n : options.n_threads) ok = ok && n != 0u && n <= 64u;
    } else if (is("-ctk", "--cache-type-k")) {
      cache_types(options.k_types);
    } else if (is("-ctv", "--cache-type-v")) {
      cache_types(options.v_types);
    } else if (arg == "--backend") {
      for (const std::string& name : bench::SplitList(value)) {
        ok = ok && (name == "cpu" || name == "hexagon");
        options.backends.push_back(name == "cpu" ? BackendKind::Cpu : BackendKind::HexagonHtp);
      }
    } else if (is("-r", "--repetitions")) {
      ok = ok && bench::ParseNumber(value, options.repetitions) && options.repetitions != 0u &&
           options.repetitions <= 10000u;
    } else if (is("-o", "--output")) {
      ok = ok && (value == "md" || value == "csv" || value == "json" || value == "jsonl");
      options.format = value == "csv"     ? Format::Csv
                       : value == "json"  ? Format::Json
                       : value == "jsonl" ? Format::JsonLines
                                          : Format::Markdown;
    } else if (arg == "--act") {
      ok = ok && (value == "int8" || value == "f32");
      options.int8 = value != "f32";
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
  if (options.models.empty()) {
    std::fprintf(stderr, "Error: no model. Use -m <model.gguf>\n");
    return 3;
  }
  if (options.n_prompt.empty()) options.n_prompt = {512};
  if (options.n_gen.empty()) options.n_gen = {128};
  if (options.n_depth.empty()) options.n_depth = {0};
  if (options.n_ubatch.empty()) options.n_ubatch = {512};
  if (options.n_threads.empty()) options.n_threads = {core::ThreadPool::ResolveThreadCount(0)};
  if (options.k_types.empty()) options.k_types = {DataType::F32};
  if (options.v_types.empty()) options.v_types = {DataType::F32};
  if (options.backends.empty()) options.backends = {BackendKind::Cpu};
  return 0;
}

// All combinations. Those with the same model and device follow each other.
std::vector<Test> MakeTests(const Options& o) {
  std::vector<Test> tests;
  Test t;
  const auto add = [&](uint32_t n_prompt, uint32_t n_gen) {
    if (n_prompt == 0u && n_gen == 0u) return;
    t.n_prompt = n_prompt;
    t.n_gen = n_gen;
    tests.push_back(t);
  };
  for (const std::string& model : o.models) {
    t.model = model;
    for (BackendKind backend : o.backends) {
      t.backend = backend;
      for (uint32_t threads : o.n_threads) {
        t.n_threads = threads;
        for (uint32_t ubatch : o.n_ubatch) {
          t.n_ubatch = ubatch;
          for (DataType k : o.k_types) {
            t.k_type = k;
            for (DataType v : o.v_types) {
              t.v_type = v;
              for (uint32_t depth : o.n_depth) {
                t.n_depth = depth;
                for (uint32_t n : o.n_prompt) add(n, 0);
                for (uint32_t n : o.n_gen) add(0, n);
                for (const auto& [p, g] : o.n_prompt_gen) add(p, g);
              }
            }
          }
        }
      }
    }
  }
  return tests;
}

class Printer {
 public:
  explicit Printer(Format format) : format_(format) {
    if (format_ == Format::Json) std::printf("[");
  }
  ~Printer() {
    if (format_ == Format::Json) std::printf(first_ ? "]\n" : "\n]\n");
  }
  Printer(const Printer&) = delete;
  Printer& operator=(const Printer&) = delete;

  void Print(const bench::Row& row) {
    switch (format_) {
      case Format::Json:
        std::printf("%s\n%s", first_ ? "" : ",", bench::RowToJson(row, false).c_str());
        break;
      case Format::JsonLines:
        std::printf("%s\n", bench::RowToJson(row, true).c_str());
        break;
      case Format::Csv:
        if (first_) std::printf("%s\n", bench::CsvHeader(row).c_str());
        std::printf("%s\n", bench::RowToCsv(row).c_str());
        break;
      case Format::Markdown:
        PrintMarkdown(row);
        break;
    }
    std::fflush(stdout);
    first_ = false;
  }

 private:
  void PrintMarkdown(const bench::Row& row) {
    const auto text = [&](const char* key) { return std::get<std::string>(*bench::Find(row, key)); };
    const auto count = [&](const char* key) { return std::get<uint64_t>(*bench::Find(row, key)); };
    const auto number = [&](const char* key) { return std::get<double>(*bench::Find(row, key)); };
    const auto mib = [&](const char* key) {
      return bench::Number(static_cast<double>(count(key)) / (1024.0 * 1024.0), "%.1f");
    };
    std::string test;
    if (count("n_prompt") != 0u) test = "pp" + std::to_string(count("n_prompt"));
    if (count("n_gen") != 0u) test += (test.empty() ? "tg" : "+tg") + std::to_string(count("n_gen"));
    if (count("n_depth") != 0u) test += " @ d" + std::to_string(count("n_depth"));
    const std::string k = text("type_k"), v = text("type_v");
    constexpr size_t kRight = 8;  // the last columns hold numbers
    const std::vector<size_t> widths = {28, 10, 4, 9, 10, 9, 7, 8, 9, 9, 17, 18};
    if (first_) {
      std::printf("%s\n%s\n",
                  bench::MarkdownLine({"model", "backend", "act", "KV type", "size MiB", "params M", "threads", "n_ubatch",
                                       "KV MiB", "peak MiB", "test", "t/s"},
                                      widths, kRight)
                      .c_str(),
                  bench::MarkdownRule(widths, kRight).c_str());
    }
    std::printf("%s\n",
                bench::MarkdownLine({text("model_type"), text("backends"), text("activations"), k == v ? k : k + "/" + v,
                                     mib("model_size"), bench::Number(static_cast<double>(count("model_n_params")) / 1e6, "%.1f"),
                                     std::to_string(count("n_threads")), std::to_string(count("n_ubatch")), mib("kv_bytes"),
                                     mib("peak_rss_bytes"), test,
                                     bench::Number(number("avg_ts"), "%.2f") + " \xC2\xB1 " +
                                         bench::Number(number("stddev_ts"), "%.2f")},
                                    widths, kRight)
                    .c_str());
  }

  Format format_;
  bool first_ = true;
};

std::string UtcTime() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
#if defined(_WIN32)
  (void)gmtime_s(&utc, &now);
#else
  (void)gmtime_r(&now, &utc);
#endif
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return text;
}

// A model on a device, which several tests can use.
struct Loaded {
  xpcom::ComPtr<INpuDevice> device;
  xpcom::ComPtr<IModel> model;
  ModelInfo info{};
  tools::Activations activations = tools::Activations::Unknown;
  std::string type;  // such as Q4_K_M, or the type that most of the bytes have
  uint64_t size = 0;
  uint64_t n_params = 0;
};

bool Load(IRuntime* rt, const Test& test, Loaded& out) {
  llm::GgufFile gguf;
  std::vector<xpcom::ComPtr<llm::MappedFileBuffer>> files;
  if (xpcom::Succeeded(llm::OpenGgufFiles(test.model, gguf, files))) {
    std::map<DataType, uint64_t> bytes;
    DataType most = DataType::F32;
    for (const llm::GgufTensorInfo& t : gguf.tensors) {
      const uint64_t of_type = bytes[t.dtype] += t.byte_size;
      if (of_type > bytes[most]) most = t.dtype;
      out.size += t.byte_size;
      out.n_params += t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    }
    if (const auto* file_type = gguf.FindMeta("general.file_type")) out.type = llm::FileTypeName(file_type->AsU32(UINT32_MAX));
    if (out.type.empty()) out.type = DataTypeName(most);
  }
  DeviceConfig config{};
  config.hvx_threads = test.n_threads;
  xpcom::Result hr = xpcom::Result::Ok;
  out.device = sdk::CreateDevice(rt, test.backend, config, &hr);
  if (!out.device) {
    std::fprintf(stderr, "Error: cannot create the device: %s\n", xpcom::ResultToString(hr));
    return false;
  }
  out.activations = tools::FindActivations(out.device.Get());
  out.model = sdk::LoadModelFromFileEx(rt, out.device.Get(), test.model, {}, &hr);
  if (!out.model || xpcom::Failed(out.model->GetModelInfo(&out.info))) {
    std::fprintf(stderr, "Error: cannot load %s: %s\n", test.model.c_str(), xpcom::ResultToString(hr));
    return false;
  }
  if (llm::IsEncoderArchitecture(out.info.architecture)) {
    std::fprintf(stderr, "Error: %s is an encoder, which has no KV cache and does not write text\n", test.model.c_str());
    return false;
  }
  return true;
}

// Random tokens, the same ones in every run.
class TokenSource {
 public:
  explicit TokenSource(const ModelInfo& info) : info_(info) {}
  int32_t Next() {
    state_ ^= state_ << 13u;
    state_ ^= state_ >> 7u;
    state_ ^= state_ << 17u;
    return static_cast<int32_t>(state_ % info_.vocab_size);
  }
  int32_t Start() { return info_.add_bos_token && info_.bos_token_id >= 0 ? info_.bos_token_id : Next(); }

 private:
  const ModelInfo& info_;
  uint64_t state_ = 0x9E3779B97F4A7C15ull;
};

xpcom::Result ReadPrompt(IInferenceContext* ctx, uint32_t n, TokenSource& tokens) {
  if (n == 0u) return xpcom::Result::Ok;
  uint32_t position = 0;
  XPCOM_TRY(ctx->GetCurrentPosition(&position));
  std::vector<int32_t> ids(n);
  for (int32_t& id : ids) id = tokens.Next();
  if (position == 0u) ids[0] = tokens.Start();
  return ctx->EvalTokens(Int32Slice(ids.data(), ids.size()));
}

xpcom::Result WriteTokens(IInferenceContext* ctx, uint32_t n, TokenSource& tokens) {
  int32_t id = tokens.Start();
  for (uint32_t i = 0; i < n; ++i) {
    XPCOM_TRY(ctx->EvalTokens(Int32Slice(&id, 1)));
    id = tokens.Next();
  }
  return xpcom::Result::Ok;
}

// Measures one test. samples_ns gets a value for each repetition.
xpcom::Result Measure(const Options& options, const Test& test, const Loaded& loaded, std::vector<double>& samples_ns,
                      uint64_t& kv_bytes) {
  ContextExParams params{};
  const uint64_t n_ctx = uint64_t{test.n_depth} + test.n_prompt + test.n_gen;
  if (n_ctx > UINT32_MAX / 2u) return xpcom::Result::ErrInvalidArg;
  params.max_seq_len = static_cast<uint32_t>(n_ctx);
  params.max_ubatch_tokens = test.n_ubatch;
  params.enable_profiling = 0;
  params.k_cache_type = test.k_type;
  params.v_cache_type = test.v_type;
  xpcom::Result hr = xpcom::Result::Ok;
  auto ctx = sdk::CreateContextEx(loaded.model.Get(), params, &hr);
  if (!ctx) return hr;
  auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get(), &hr);
  if (!cache) return hr;
  TokenSource tokens(loaded.info);

  if (options.warm_up) {
    XPCOM_TRY(ReadPrompt(ctx.Get(), test.n_prompt, tokens));
    if (test.n_gen != 0u) XPCOM_TRY(WriteTokens(ctx.Get(), 1, tokens));
    XPCOM_TRY(ctx->ResetKvCache());
  }
  xpcom::ComPtr<xpcom::IBuffer> state;  // at the depth
  if (test.n_depth != 0u) {
    XPCOM_TRY(ReadPrompt(ctx.Get(), test.n_depth, tokens));
    XPCOM_TRY(cache->SaveState(state.Put()));
  }
  for (uint32_t i = 0; i < options.repetitions; ++i) {
    XPCOM_TRY(ctx->ResetKvCache());
    if (state) XPCOM_TRY(cache->LoadState(xpcom::ByteSlice(state->Data(), state->Size())));
    const auto start = std::chrono::steady_clock::now();
    XPCOM_TRY(ReadPrompt(ctx.Get(), test.n_prompt, tokens));
    if (test.n_gen != 0u) XPCOM_TRY(WriteTokens(ctx.Get(), test.n_gen, tokens));
    samples_ns.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count());
  }
  KvCacheStats stats{};
  XPCOM_TRY(cache->GetKvCacheStats(&stats));
  kv_bytes = stats.allocated_bytes;
  return xpcom::Result::Ok;
}

int Run(const Options& options) {
  xpcom::Result hr = xpcom::Result::Ok;
  auto rt = sdk::AcquireRuntime(&hr);
  if (!rt) {
    std::fprintf(stderr, "Error: cannot start the runtime: %s\n", xpcom::ResultToString(hr));
    return 1;
  }
  for (BackendKind backend : options.backends) {
    if (backend != BackendKind::HexagonHtp) continue;
    hr = rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
    if (xpcom::Failed(hr)) {
      std::fprintf(stderr, "Error: cannot load the Hexagon plugin: %s\n", xpcom::ResultToString(hr));
      return 1;
    }
    break;
  }

  const std::vector<Test> tests = MakeTests(options);
  const std::string cpu = tools::CpuName();
  Printer printer(options.format);
  Loaded loaded;
  for (size_t i = 0; i < tests.size(); ++i) {
    const Test& t = tests[i];
    if (options.progress) {
      std::fprintf(stderr, "Test %zu of %zu: prompt %u, generation %u, depth %u, threads %u\n", i + 1u, tests.size(),
                   t.n_prompt, t.n_gen, t.n_depth, t.n_threads);
    }
    if (i == 0u || t.model != tests[i - 1u].model || t.backend != tests[i - 1u].backend ||
        t.n_threads != tests[i - 1u].n_threads) {
      loaded = {};
      if (!Load(rt.Get(), t, loaded)) return 1;
    }
    const bool peak_of_test = tools::ResetPeakRss();
    const std::string time = UtcTime();
    std::vector<double> ns;
    uint64_t kv_bytes = 0;
    hr = Measure(options, t, loaded, ns, kv_bytes);
    if (xpcom::Failed(hr)) {
      std::fprintf(stderr, "Error: a test failed: %s%s\n", xpcom::ResultToString(hr),
                   hr == xpcom::Result::ErrInvalidArg ? ". Does the head size fit the KV cache types?" : "");
      return 1;
    }
    const double n_tokens = static_cast<double>(t.n_prompt) + t.n_gen;
    std::vector<double> per_second;
    for (double x : ns) per_second.push_back(n_tokens * 1e9 / x);
    printer.Print({
        // Named as in llama-bench
        {"build_commit", std::string(LITENPU_BUILD_COMMIT)},
        {"cpu_info", cpu},
        {"backends", std::string(t.backend == BackendKind::Cpu ? "CPU" : "Hexagon")},
        {"model_filename", t.model},
        {"model_type", std::string(loaded.info.architecture) + " " + loaded.type},
        {"model_size", loaded.size},
        {"model_n_params", loaded.n_params},
        {"n_ubatch", uint64_t{t.n_ubatch}},
        {"n_threads", uint64_t{t.n_threads}},
        {"type_k", std::string(CacheTypeName(t.k_type))},
        {"type_v", std::string(CacheTypeName(t.v_type))},
        {"n_prompt", uint64_t{t.n_prompt}},
        {"n_gen", uint64_t{t.n_gen}},
        {"n_depth", uint64_t{t.n_depth}},
        {"test_time", time},
        {"avg_ns", static_cast<uint64_t>(bench::Mean(ns))},
        {"stddev_ns", static_cast<uint64_t>(bench::Deviation(ns))},
        {"avg_ts", bench::Mean(per_second)},
        {"stddev_ts", bench::Deviation(per_second)},
        // Only here
        {"activations", std::string(tools::ActivationsName(loaded.activations))},
        {"simd", std::string(core::ActiveSimdBackendName())},
        {"kv_bytes", kv_bytes},
        {"peak_rss_bytes", tools::PeakRssBytes()},
        {"peak_rss_of", std::string(peak_of_test ? "test" : "process")},
        {"samples_ns", ns},
        {"samples_ts", per_second},
    });
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (const int rc = ParseOptions(argc, argv, options); rc != 0) return rc - 1;
  if (!tools::SetInt8Activations(options.int8)) {
    std::fprintf(stderr, "Error: cannot set the activation mode\n");
    return 1;
  }
#if !defined(NDEBUG)
  std::fprintf(stderr, "Warning: this is a debug build, which is slow\n");
#endif
  const int rc = Run(options);
  (void)ShutdownRuntime();
  return rc;
}
