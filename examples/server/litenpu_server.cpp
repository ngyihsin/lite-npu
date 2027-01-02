// litenpu_server: an HTTP server with the API of OpenAI and llama-server, which answers several requests at once.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "litenpu/sdk.hpp"
#include "server/access.hpp"
#include "server/api.hpp"
#include "server/http_server.hpp"
#include "server/scheduler.hpp"
#include "tool_common.hpp"

using namespace litenpu;

namespace {

std::atomic<bool> g_stop{false};
void OnSignal(int) { g_stop = true; }

void PrintUsage() {
  std::cout << R"(Usage: litenpu_server -m model.gguf [options]

Model
  -m, --model PATH          GGUF file
  --alias NAME              name of the model for clients (default: that of the file)
  --chat-template-file PATH  a Jinja template for chats, instead of the one in the model
  --backend cpu|hexagon     (default: cpu)
  -t, --threads N           (default: one for each core)
  --no-mmap                 read the whole file instead of mapping it
  -c, --ctx-size N          tokens that all texts can have together (default: 16384)
  -np, --parallel N         replies to write at once; each can use ctx-size / N tokens (default: 4)
  -b, --batch-size N        most tokens to evaluate at once (default: 512)
  --kv-type TYPE            f32, f16, q8_0 or q4_0 (default: f16); also --cache-type-k and --cache-type-v
  --small-window-cache      save memory with models that have a sliding window

Network
  --host ADDRESS            where to listen (default: 127.0.0.1, which others can't reach)
  --port N                  0 takes any free one (default: 8080)
  --api-key KEY             clients must send one of these keys; can be repeated. Other users of this computer can see it
  --api-key-file PATH       one key in each line. The variable LITENPU_API_KEY works too
  --cors-origins LIST       websites that may use the server, such as https://example.com,http://localhost:3000;
                            * allows all (default: none)
  --timeout N               seconds for a client to send a request or take a part of the reply (default: 60)
  --max-body-mb N           size of a request (default: 4)
  --max-queue N             requests that can wait for a slot (default: 64)
  --no-log                  do not print a line for each request

What requests use if they say nothing else
  -n, --tokens N            most tokens of a reply (default: as many as fit)
  --temp X (0.8)   --top-k N (40)   --top-p X (0.95)   --min-p X (0.05)   --repeat-penalty X (1)   --repeat-last-n N (64)
)";
}

bool ParseNumber(const std::string& text, uint32_t min, uint32_t max, uint32_t& out) {
  if (text.empty() || text.size() > 10u || text.find_first_not_of("0123456789") != std::string::npos) return false;
  const unsigned long long v = std::strtoull(text.c_str(), nullptr, 10);
  if (v < min || v > max) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool ParseNumber(const std::string& text, float& out) {
  char* end = nullptr;
  out = std::strtof(text.c_str(), &end);
  return !text.empty() && *end == '\0' && out >= 0.0f && out <= std::numeric_limits<float>::max();
}

// Visible ASCII, as others can't be in a header.
bool AddKey(std::string key, std::vector<std::string>& keys) {
  while (!key.empty() && (key.back() == '\r' || key.back() == ' ')) key.pop_back();
  if (key.empty()) return true;
  for (const char c : key) {
    if (c <= ' ' || c > '~') return false;
  }
  keys.push_back(std::move(key));
  return true;
}

bool ReadKeys(const std::string& path, std::vector<std::string>& keys) {
  std::ifstream in(path);
  const size_t before = keys.size();
  for (std::string line; std::getline(in, line);) {
    if (!AddKey(line, keys)) return false;
  }
  return keys.size() > before;  // an empty file must not open the server
}

bool ReadFile(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  out.assign(std::istreambuf_iterator<char>(in), {});
  return !in.bad() && !out.empty();
}

bool AddOrigins(const std::string& list, std::vector<std::string>& origins) {
  for (size_t at = 0; at <= list.size();) {
    const size_t end = std::min(list.find(',', at), list.size());
    std::string origin = list.substr(at, end - at);
    at = end + 1u;
    while (!origin.empty() && origin.back() == '/') origin.pop_back();
    const std::string_view host = server::OriginHost(origin);
    if (origin != "*" && (host.empty() || host.find('/') != std::string_view::npos)) return false;
    origins.push_back(std::move(origin));
  }
  return true;
}

int Run(int argc, char** argv) {
  std::string model_path;
  BackendKind backend = BackendKind::Cpu;
  uint32_t threads = 0, ctx_size = 16384, port = 8080, timeout = 60, max_body_mb = 4, max_queue = 64;
  ModelLoadExParams load{};
  server::SchedulerOptions scheduling;
  server::HttpOptions http;
  server::ApiOptions api_options;
  api_options.sampling.params.temperature = 0.8f;
  api_options.sampling.params.top_k = 40;
  api_options.sampling.params.top_p = 0.95f;
  api_options.sampling.params.min_p = 0.05f;
  SamplerParams& sampling = api_options.sampling.params;
  http.log = [](const std::string& line) { std::cerr << line + "\n"; };
  constexpr uint32_t kMax = std::numeric_limits<int32_t>::max();

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      PrintUsage();
      return 0;
    }
    if (arg == "--no-mmap") {
      load.prefer_zero_copy_weights = 0;
      continue;
    }
    if (arg == "--small-window-cache") {
      scheduling.small_window_cache = true;
      continue;
    }
    if (arg == "--no-log") {
      http.log = nullptr;
      continue;
    }
    bool ok = i + 1 < argc;
    const std::string value = ok ? argv[++i] : "";
    const auto number = [&](uint32_t min, uint32_t max, uint32_t& out) { ok = ok && ParseNumber(value, min, max, out); };
    const auto real = [&](float& out) { ok = ok && ParseNumber(value, out); };
    if (arg == "-m" || arg == "--model") {
      model_path = value;
    } else if (arg == "--alias") {
      api_options.model_name = value;
    } else if (arg == "--chat-template-file") {
      ok = ok && ReadFile(value, api_options.chat_template);
    } else if (arg == "--backend") {
      ok = ok && (value == "cpu" || value == "hexagon");
      backend = value == "cpu" ? BackendKind::Cpu : BackendKind::HexagonHtp;
    } else if (arg == "-t" || arg == "--threads") {
      number(1, 1024, threads);
    } else if (arg == "-c" || arg == "--ctx-size") {
      number(2, kMax, ctx_size);
    } else if (arg == "-np" || arg == "--parallel") {
      number(1, 1024, scheduling.slots);
    } else if (arg == "-b" || arg == "--batch-size") {
      number(1, 1u << 20, scheduling.batch_tokens);
    } else if (arg == "--kv-type") {
      ok = ok && tools::ParseCacheType(value, scheduling.k_cache_type);
      scheduling.v_cache_type = scheduling.k_cache_type;
    } else if (arg == "--cache-type-k") {
      ok = ok && tools::ParseCacheType(value, scheduling.k_cache_type);
    } else if (arg == "--cache-type-v") {
      ok = ok && tools::ParseCacheType(value, scheduling.v_cache_type);
    } else if (arg == "--host") {
      ok = ok && !value.empty();
      http.host = value;
    } else if (arg == "--port") {
      number(0, 65535, port);
    } else if (arg == "--api-key") {
      const size_t before = http.api_keys.size();
      ok = ok && AddKey(value, http.api_keys) && http.api_keys.size() > before;  // not only spaces
    } else if (arg == "--api-key-file") {
      ok = ok && ReadKeys(value, http.api_keys);
    } else if (arg == "--cors-origins") {
      ok = ok && AddOrigins(value, http.cors_origins);
    } else if (arg == "--timeout") {
      number(1, 86400, timeout);
    } else if (arg == "--max-body-mb") {
      number(1, 1024, max_body_mb);
    } else if (arg == "--max-queue") {
      number(0, 4096, max_queue);
    } else if (arg == "-n" || arg == "--tokens") {
      number(1, kMax, api_options.max_tokens);
    } else if (arg == "--temp") {
      real(sampling.temperature);
    } else if (arg == "--top-k") {
      number(0, kMax, sampling.top_k);
    } else if (arg == "--top-p") {
      real(sampling.top_p);
    } else if (arg == "--min-p") {
      real(sampling.min_p);
    } else if (arg == "--repeat-penalty") {
      real(sampling.repeat_penalty);
    } else if (arg == "--repeat-last-n") {
      number(0, kMax, sampling.repeat_last_n);
    } else {
      std::cerr << "Unknown option " << arg << ". Use --help for a list.\n";
      return 2;
    }
    if (!ok) {
      std::cerr << "Missing or invalid value for " << arg << "\n";
      return 2;
    }
  }
  if (model_path.empty()) {
    std::cerr << "No model; use -m model.gguf, or --help for all options.\n";
    return 2;
  }
  if (const char* key = std::getenv("LITENPU_API_KEY"); key != nullptr && !AddKey(key, http.api_keys)) {
    std::cerr << "LITENPU_API_KEY has characters that a key can't have.\n";
    return 2;
  }
  scheduling.slot_tokens = ctx_size / scheduling.slots;
  scheduling.max_waiting = max_queue;
  if (scheduling.slot_tokens < 2u) {
    std::cerr << "--ctx-size is too small for " << scheduling.slots << " slots.\n";
    return 2;
  }
  if (api_options.model_name.empty()) {
    api_options.model_name = model_path.substr(model_path.find_last_of("/\\") + 1u);
  }
  api_options.log = http.log;
  http.port = static_cast<int>(port);
  http.timeout_seconds = static_cast<int>(timeout);
  http.max_body_bytes = size_t{max_body_mb} << 20;
  http.max_replies = scheduling.max_waiting + scheduling.slots;

  const bool is_public = http.host != "localhost" && !server::IsLoopback(http.host);
  const bool has_keys = !http.api_keys.empty();
  const std::string shown_host = http.host.find(':') == std::string::npos ? http.host : "[" + http.host + "]";
  server::HttpServer server(http);
  if (!server.Start()) {
    std::cerr << "Cannot listen on " << shown_host << ":" << port << ". Is the port in use?\n";
    return 1;
  }
  if (is_public && !has_keys) {
    std::cerr << "Warning: other computers may be able to use this server, as --host is " << http.host
              << " and there is no --api-key.\n";
  }

  xpcom::Result hr = xpcom::Result::Ok;
  auto runtime = sdk::AcquireRuntime(&hr);
  if (runtime && backend != BackendKind::Cpu) hr = runtime->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
  DeviceConfig config{};
  config.hvx_threads = threads;
  xpcom::ComPtr<INpuDevice> device;
  if (xpcom::Succeeded(hr)) device = sdk::CreateDevice(runtime.Get(), backend, config, &hr);
  if (!device) {
    std::cerr << "Cannot use the device: " << xpcom::ResultToString(hr) << "\n";
    return 1;
  }
  auto model = sdk::LoadModelFromFileEx(runtime.Get(), device.Get(), model_path, load, &hr);
  if (!model) {
    std::cerr << "Cannot load " << model_path << ": " << xpcom::ResultToString(hr) << "\n";
    return 1;
  }
  std::string error;
  auto scheduler = server::Scheduler::Create(model.Get(), scheduling, error);
  if (!scheduler) {
    std::cerr << "Cannot use the model: " << error << "\n";
    return 1;
  }
  auto api = server::Api::Create(model.Get(), api_options, scheduler->SlotTokens(), scheduler->Capacity(), error);
  if (!api) {
    std::cerr << "Cannot use the model or an option: " << error << "\n";
    return 1;
  }
  server.SetBackend(api.get(), scheduler.get());
  std::cout << "Listening on http://" << shown_host << ":" << server.Port() << " with " << scheduling.slots
            << " slots of " << scheduling.slot_tokens << " tokens" << std::endl;

  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);
  while (!g_stop && server.IsRunning()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const bool failed = !g_stop;
  std::cerr << (failed ? "The server can't take connections any more.\n" : "Stopping.\n");
  scheduler->Stop();
  server.Stop();
  return failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
