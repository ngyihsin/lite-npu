#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"

namespace {

using namespace litenpu;

std::string EscapeJson(const std::string& s) {
  std::ostringstream oss;
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        oss << "\\\"";
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\b':
        oss << "\\b";
        break;
      case '\f':
        oss << "\\f";
        break;
      case '\n':
        oss << "\\n";
        break;
      case '\r':
        oss << "\\r";
        break;
      case '\t':
        oss << "\\t";
        break;
      default:
        if (c < 0x20u) {
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<unsigned int>(c) << std::dec;
        } else {
          oss << static_cast<char>(c);
        }
        break;
    }
  }
  return oss.str();
}

int32_t ArgMax(const std::vector<float>& logits) {
  if (logits.empty()) return -1;
  size_t best = 0;
  float best_val = logits[0];
  for (size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best = i;
    }
  }
  return static_cast<int32_t>(best);
}

bool HasNonFinite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return true;
  }
  return false;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

void PrintUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " --model <path.gguf> [--prompt <text>] [--tokens <N>] [--ctx-len <N>]"
            << " [--threads <N>] [--no-parity] [--tokenize-only] [--prompts-stdin] [--json]\n"
            << "       " << argv0
            << " --model <path.gguf> --logits-out <file> --last <N> [--kv-type <F32|F16|Q8_0|Q4_0>] [--threads <N>] < token_ids\n"
            << "       " << argv0 << " --model <path.gguf> --batch --prompt <text> --prompt <text>... [--tokens <N>]"
            << " [--threads <N>]\n"
            << "       " << argv0 << " --model <path.gguf> --speculative [--draft-model <path.gguf>] --prompt <text>..."
            << " [--tokens <N>] [--threads <N>]\n"
            << "       " << argv0 << " --model <path.gguf> --compare-window-cache --prompt <text> --ctx-len <N> [--threads <N>]\n"
            << "       " << argv0 << " --model <path.gguf> --answer-chat [--tokens <N>] [--sample-seed <N>]"
            << " < NUL-separated messages, tools, JSON Schema of the reply (JSON), and"
            << " auto or required for strict tool calls; the last three are optional\n"
            << "       " << argv0 << " --model <path.gguf> --format-chat < NUL-separated role, text, role, text...\n"
            << "       " << argv0 << " --model <path.gguf> --format-chat-json < NUL-separated groups of 5: messages,"
            << " tools, variables (JSON), template (empty = the model's own), flags (g = generation prompt, t = thinking)\n";
}

std::vector<std::string> ReadNulSeparatedStdin();

// Prints the token IDs of the conversation on stdin, ready for the model's reply.
int PrintChatTokens(const std::string& model_path) {
  const std::vector<std::string> fields = ReadNulSeparatedStdin();
  std::vector<ChatMessage> messages;
  for (size_t i = 0; i + 1 < fields.size(); i += 2) {
    const ChatRole role = fields[i] == "system" ? ChatRole::System
                          : fields[i] == "user" ? ChatRole::User
                                                : ChatRole::Assistant;
    messages.push_back({role, fields[i + 1]});
  }
  auto rt = sdk::AcquireRuntime();
  auto dev = rt ? sdk::CreateDevice(rt.Get(), BackendKind::Cpu, {}) : nullptr;
  auto model = dev ? sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, {}) : nullptr;
  std::vector<int32_t> tokens;
  const xpcom::Result hr =
      model ? sdk::FormatChatToVector(model.Get(), messages, tokens) : xpcom::Result::ErrFailure;
  if (xpcom::Failed(hr)) {
    std::cerr << "Cannot format the chat: " << xpcom::ResultToString(hr) << "\n";
    return 1;
  }
  for (size_t i = 0; i < tokens.size(); ++i) std::cout << (i > 0 ? "," : "[") << tokens[i];
  std::cout << "]\n";
  return 0;
}

// For each request on stdin, prints a line with the token IDs of the conversation, or with "error: " and the reason.
int PrintJinjaChatTokens(const std::string& model_path) {
  const std::vector<std::string> fields = ReadNulSeparatedStdin();
  auto rt = sdk::AcquireRuntime();
  auto dev = rt ? sdk::CreateDevice(rt.Get(), BackendKind::Cpu, {}) : nullptr;
  auto model = dev ? sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, {}) : nullptr;
  if (!model) {
    std::cerr << "Cannot load " << model_path << "\n";
    return 1;
  }
  for (size_t i = 0; i + 4 < fields.size(); i += 5) {
    ChatFormatParams params{};
    params.messages_json = fields[i];
    params.tools_json = fields[i + 1];
    params.variables_json = fields[i + 2];
    params.template_source = fields[i + 3];
    params.add_generation_prompt = fields[i + 4].find('g') != std::string::npos ? 1u : 0u;
    params.enable_thinking = fields[i + 4].find('t') != std::string::npos ? 1u : 0u;
    std::vector<int32_t> tokens;
    std::string error;
    if (xpcom::Failed(sdk::FormatChatExToVector(model.Get(), params, tokens, &error))) {
      std::replace(error.begin(), error.end(), '\n', ' ');
      std::cout << "error: " << error << "\n";
      continue;
    }
    std::cout << "[";
    for (size_t k = 0; k < tokens.size(); ++k) std::cout << (k > 0 ? "," : "") << tokens[k];
    std::cout << "]\n";
  }
  return 0;
}

// Answers the conversation on stdin, NUL-separated messages and tools, both JSON. Prints each delta of the reply and
// then the whole message, one per line.
int AnswerChat(const std::string& model_path, uint32_t max_tokens, std::optional<uint64_t> sample_seed) {
  std::vector<std::string> fields = ReadNulSeparatedStdin();
  fields.resize(4);
  auto rt = sdk::AcquireRuntime();
  auto dev = rt ? sdk::CreateDevice(rt.Get(), BackendKind::Cpu, {}) : nullptr;
  auto model = dev ? sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, {}) : nullptr;
  if (!model) {
    std::cerr << "Cannot load " << model_path << "\n";
    return 1;
  }
  ChatFormatParams chat{};
  chat.messages_json = fields[0];
  chat.tools_json = fields[1];
  chat.local_time = 1722042061;
  std::vector<int32_t> tokens;
  std::string error;
  if (xpcom::Failed(sdk::FormatChatExToVector(model.Get(), chat, tokens, &error))) {
    std::cerr << "Cannot format the chat: " << error << "\n";
    return 1;
  }
  ChatReplyParams params{};
  params.tools_json = fields[1];
  params.prompt_tokens = Int32Slice(tokens.data(), tokens.size());
  auto parser = sdk::CreateReplyParser(model.Get(), params);
  ContextExParams cparams{};
  cparams.max_seq_len = static_cast<uint32_t>(tokens.size()) + max_tokens;
  auto ctx = sdk::CreateContextEx(model.Get(), cparams);
  if (!parser || !ctx) return 1;
  GenerationExParams gen{};
  gen.max_new_tokens = max_tokens;
  gen.temperature = sample_seed ? 1.0f : 0.0f;
  gen.seed = sample_seed.value_or(0u);
  xpcom::ComPtr<ISampler> grammar;
  if (!fields[2].empty()) {
    grammar = sdk::CreateJsonGrammar(model.Get(), fields[2], nullptr, &error);
    if (!grammar) {
      std::cerr << "Cannot use the schema: " << error << "\n";
      return 1;
    }
    gen.grammar = grammar.Get();
  }
  if (!fields[3].empty()) {
    grammar = sdk::CreateToolGrammar(model.Get(), params, fields[3] == "required" ? ToolChoice::Required : ToolChoice::Auto,
                                     nullptr, &error);
    if (!grammar) {
      std::cerr << "Cannot make a grammar for the tools: " << error << "\n";
      return 1;
    }
    gen.grammar = grammar.Get();
  }
  std::string text;
  bool ok = true;
  const xpcom::Result hr = sdk::GenerateExWithCallback(
      ctx.Get(), tokens, gen,
      [&](int32_t id, xpcom::StringView) {
        xpcom::ComPtr<xpcom::IBuffer> delta;
        ok = ok && xpcom::Succeeded(parser->AddTokens(Int32Slice(&id, 1), delta.Put()));
        if (delta) std::cout << delta->ToString() << "\n";
      },
      text);
  std::cerr << "Raw text: " << text << "\n";
  xpcom::ComPtr<xpcom::IBuffer> delta;
  xpcom::ComPtr<xpcom::IBuffer> message;
  if (xpcom::Failed(hr) || !ok || xpcom::Failed(parser->Finish(delta.Put(), message.Put()))) return 1;
  if (delta) std::cout << delta->ToString() << "\n";
  std::cout << message->ToString() << "\n";
  return 0;
}

// Evaluates the token IDs on stdin and writes the raw F32 logits after each of the last n_last tokens.
int DumpLogits(const std::string& model_path, const std::string& out_path, size_t n_last, uint32_t num_threads,
               const std::string& kv_type) {
  DataType cache_type = DataType::F32;
  for (DataType t : {DataType::F16, DataType::Q8_0, DataType::Q4_0}) {
    if (kv_type == DataTypeName(t)) cache_type = t;
  }
  if (kv_type != DataTypeName(cache_type)) {
    std::cerr << "Unknown KV cache type " << kv_type << "\n";
    return 2;
  }
  std::vector<int32_t> ids;
  for (int32_t id = 0; std::cin >> id;) ids.push_back(id);
  if (n_last == 0 || n_last > ids.size()) {
    std::cerr << "--last must be between 1 and the number of token IDs\n";
    return 2;
  }
  std::ofstream out(out_path, std::ios::binary);
  if (!out) {
    std::cerr << "Cannot write " << out_path << "\n";
    return 1;
  }
  auto rt = sdk::AcquireRuntime();
  DeviceConfig cfg{};
  cfg.hvx_threads = num_threads;
  auto dev = rt ? sdk::CreateDevice(rt.Get(), BackendKind::Cpu, cfg) : nullptr;
  auto model = dev ? sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, {}) : nullptr;
  ModelInfo mi{};
  ContextExParams cparams{};
  cparams.max_seq_len = static_cast<uint32_t>(ids.size());
  cparams.k_cache_type = cache_type;
  cparams.v_cache_type = cache_type;
  auto ctx = sdk::CreateContextEx(model.Get(), cparams);
  if (!ctx || xpcom::Failed(model->GetModelInfo(&mi))) {
    std::cerr << "Failed to load " << model_path << " with KV cache type " << kv_type << "\n";
    return 1;
  }
  std::vector<float> logits(mi.vocab_size);
  size_t done = 0;
  while (done < ids.size()) {
    const size_t n = (done == 0) ? ids.size() - n_last + 1u : 1u;
    if (xpcom::Failed(ctx->EvalTokens(Int32Slice(ids.data() + done, n))) ||
        xpcom::Failed(ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())))) {
      std::cerr << "Evaluation failed\n";
      return 1;
    }
    done += n;
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(logits.size() * sizeof(float)));
  }
  out.close();
  return out ? 0 : 1;
}

// Continues all prompts greedily, first each in a context of its own, then half of them in one batch, and then all. The
// logits must be the same, bit for bit.
int CompareBatch(const std::string& model_path, std::vector<std::string> prompts, uint32_t n_new, uint32_t num_threads) {
  using Clock = std::chrono::steady_clock;
  auto rt = sdk::AcquireRuntime();
  DeviceConfig cfg{};
  cfg.hvx_threads = num_threads;
  auto dev = rt ? sdk::CreateDevice(rt.Get(), BackendKind::Cpu, cfg) : nullptr;
  auto model = dev ? sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, {}) : nullptr;
  ModelInfo mi{};
  if (!model || xpcom::Failed(model->GetModelInfo(&mi))) {
    std::cerr << "Failed to load " << model_path << "\n";
    return 1;
  }
  const size_t n = prompts.size();
  std::vector<std::vector<int32_t>> texts(n);
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (xpcom::Failed(sdk::TokenizeToVector(model.Get(), prompts[i], mi.add_bos_token, texts[i])) || texts[i].empty()) {
      std::cerr << "Tokenize failed\n";
      return 1;
    }
    total += texts[i].size() + n_new;
  }
  std::vector<float> logits(mi.vocab_size);
  const MutableFloatSlice out(logits.data(), logits.size());
  const auto best = [&] {
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  };

  // Reads the weights in before the clock starts, so that the first run does not pay for that alone.
  {
    ContextExParams p{};
    p.max_seq_len = static_cast<uint32_t>(texts[0].size());
    auto ctx = sdk::CreateContextEx(model.Get(), p);
    if (!ctx || xpcom::Failed(ctx->EvalTokens(Int32Slice(texts[0].data(), texts[0].size())))) {
      std::cerr << "Evaluation failed\n";
      return 1;
    }
  }

  // expected[i][k]: the logits before new token k of prompt i.
  std::vector<std::vector<std::vector<float>>> expected(n);
  std::vector<double> alone_ms(n);
  for (size_t i = 0; i < n; ++i) {
    const auto start = Clock::now();
    ContextExParams p{};
    p.max_seq_len = static_cast<uint32_t>(texts[i].size()) + n_new;
    auto ctx = sdk::CreateContextEx(model.Get(), p);
    std::vector<int32_t> next = texts[i];
    for (uint32_t k = 0; k < n_new; ++k) {
      if (!ctx || xpcom::Failed(ctx->EvalTokens(Int32Slice(next.data(), next.size()))) ||
          xpcom::Failed(ctx->GetLogits(out))) {
        std::cerr << "Evaluation failed\n";
        return 1;
      }
      expected[i].push_back(logits);
      next.assign(1, best());
    }
    alone_ms[i] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }

  const auto run_batch = [&](size_t n_texts) {
    const auto start = Clock::now();
    ContextExParams p{};
    p.max_seq_len = static_cast<uint32_t>(total);
    p.max_sequences = static_cast<uint32_t>(n_texts);
    auto ctx = sdk::CreateContextEx(model.Get(), p);
    auto eval = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
    sdk::Batch batch;
    std::vector<uint32_t> last(n_texts);
    size_t different = 0;
    for (size_t i = 0; i < n_texts; ++i) {
      for (size_t t = 0; t < texts[i].size(); ++t) {
        last[i] = batch.Add(texts[i][t], static_cast<int32_t>(i), t + 1u == texts[i].size());
      }
    }
    for (uint32_t k = 0; k < n_new; ++k) {
      BatchDesc desc = batch.Get();
      if (!eval || xpcom::Failed(eval->EvalBatch(&desc))) {
        std::cerr << "Evaluation of the batch failed\n";
        return 1;
      }
      batch.Clear();
      for (size_t i = 0; i < n_texts; ++i) {
        if (xpcom::Failed(eval->GetBatchLogits(last[i], out))) return 1;
        if (std::memcmp(logits.data(), expected[i][k].data(), logits.size() * sizeof(float)) != 0) ++different;
        last[i] = batch.Add(best(), static_cast<int32_t>(i), true);
      }
    }
    const double batch_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    const double alone = std::accumulate(alone_ms.begin(), alone_ms.begin() + static_cast<std::ptrdiff_t>(n_texts), 0.0);
    std::cout << n_texts << " prompts, " << n_texts * n_new << " new tokens: " << alone << " ms one after another, "
              << batch_ms << " ms as a batch; logits differ for " << different << " tokens\n";
    return different == 0u ? 0 : 1;
  };
  if (n >= 4u) {
    if (const int rc = run_batch(n / 2u); rc != 0) return rc;
  }
  return run_batch(n);
}

// Continues each prompt without drafts and with those of a lookup and of a draft model, greedily and with sampling. The
// tokens and the last logits must be the same, and some drafts of each drafter must be right.
int CompareSpeculative(const std::string& model_path, const std::string& draft_path,
                       const std::vector<std::string>& prompts, uint32_t n_new, uint32_t num_threads) {
  auto rt = sdk::AcquireRuntime();
  DeviceConfig cfg{};
  cfg.hvx_threads = num_threads;
  auto dev = rt ? sdk::CreateDevice(rt.Get(), BackendKind::Cpu, cfg) : nullptr;
  auto model = dev ? sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, {}) : nullptr;
  auto factory = model ? xpcom::QueryInterface<IDrafterFactoryExt>(model.Get()) : nullptr;
  ModelInfo mi{};
  if (!factory || xpcom::Failed(model->GetModelInfo(&mi))) {
    std::cerr << "Failed to load " << model_path << "\n";
    return 1;
  }
  std::vector<std::vector<int32_t>> texts(prompts.size());
  ContextExParams p{};
  p.max_seq_len = 0;
  for (size_t i = 0; i < prompts.size(); ++i) {
    if (xpcom::Failed(sdk::TokenizeToVector(model.Get(), prompts[i], mi.add_bos_token, texts[i]))) return 1;
    p.max_seq_len = std::max(p.max_seq_len, static_cast<uint32_t>(texts[i].size()) + n_new);
  }

  std::vector<std::pair<std::string, xpcom::ComPtr<IDrafter>>> drafters(1);
  drafters[0].first = "lookup";
  LookupDrafterParams lookup{};
  if (xpcom::Failed(factory->CreateLookupDrafter(&lookup, drafters[0].second.Put()))) return 1;
  if (!draft_path.empty()) {
    auto draft_model = sdk::LoadModelFromFile(rt.Get(), dev.Get(), draft_path, {});
    auto draft_ctx = draft_model ? sdk::CreateContextEx(draft_model.Get(), p) : nullptr;
    ModelDrafterParams with_model{};
    drafters.emplace_back("draft model", nullptr);
    if (!draft_ctx ||
        xpcom::Failed(factory->CreateModelDrafter(draft_ctx.Get(), &with_model, drafters[1].second.Put()))) {
      std::cerr << "Cannot draft with " << draft_path << "\n";
      return 1;
    }
  }

  struct Output {
    std::vector<int32_t> ids;
    std::vector<float> logits;
    double ms = 0.0;
  };
  const auto run = [&](const std::vector<int32_t>& text, float temperature, IDrafter* drafter, SpeculativeStats& stats,
                       Output& out) {
    auto ctx = sdk::CreateContextEx(model.Get(), p);
    GenerationExParams gen{};
    gen.max_new_tokens = n_new;
    gen.temperature = temperature;
    gen.seed = 1;
    std::string reply;
    auto on_token = [&](int32_t id, xpcom::StringView) { out.ids.push_back(id); };
    GenerationStats gs{};
    xpcom::Result hr = xpcom::Result::Ok;
    if (drafter == nullptr) {
      hr = sdk::GenerateExWithCallback(ctx.Get(), text, gen, std::move(on_token), reply, &gs);
    } else {
      SpeculativeParams sp{};
      sp.drafter = drafter;
      hr = sdk::GenerateSpeculativeWithCallback(ctx.Get(), text, gen, sp, std::move(on_token), reply, &gs, &stats);
    }
    out.ms = gs.decode_ms;
    out.logits.resize(mi.vocab_size);
    return xpcom::Succeeded(hr) &&
           xpcom::Succeeded(ctx->GetLogits(MutableFloatSlice(out.logits.data(), out.logits.size())));
  };

  bool ok = true;
  std::vector<uint32_t> accepted(drafters.size());
  for (size_t i = 0; i < texts.size(); ++i) {
    for (const float temperature : {0.0f, 0.8f}) {
      SpeculativeStats stats{};
      Output expected;
      if (!run(texts[i], temperature, nullptr, stats, expected)) return 1;
      std::cout << "Prompt " << i << (temperature > 0.0f ? ", sampled: " : ", greedy: ") << expected.ids.size()
                << " tokens, " << expected.ms << " ms";
      for (size_t d = 0; d < drafters.size(); ++d) {
        Output got;
        if (!run(texts[i], temperature, drafters[d].second.Get(), stats, got)) return 1;
        const bool same = got.ids == expected.ids && got.logits.size() == expected.logits.size() &&
                          std::memcmp(got.logits.data(), expected.logits.data(), got.logits.size() * sizeof(float)) == 0;
        std::cout << "; " << drafters[d].first << " " << got.ms << " ms, " << stats.accepted_tokens << " of "
                  << stats.drafted_tokens << " accepted" << (same ? "" : ", DIFFERENT OUTPUT");
        ok = ok && same;
        accepted[d] += stats.accepted_tokens;
      }
      std::cout << "\n";
    }
  }
  for (size_t d = 0; d < drafters.size(); ++d) {
    if (accepted[d] != 0u) continue;
    std::cerr << "No token of the " << drafters[d].first << " was accepted\n";
    ok = false;
  }
  return ok ? 0 : 1;
}

// Fills a context with the full cache and one with the small window cache with the same text, which is the prompt over
// and over. The logits must be the same, bit for bit.
int CompareWindowCache(const std::string& model_path, const std::string& prompt, uint32_t ctx_len, uint32_t num_threads) {
  auto rt = sdk::AcquireRuntime();
  DeviceConfig cfg{};
  cfg.hvx_threads = num_threads;
  auto dev = rt ? sdk::CreateDevice(rt.Get(), BackendKind::Cpu, cfg) : nullptr;
  auto model = dev ? sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, {}) : nullptr;
  ModelInfo mi{};
  std::vector<int32_t> tokens;
  if (!model || xpcom::Failed(model->GetModelInfo(&mi)) ||
      xpcom::Failed(sdk::TokenizeToVector(model.Get(), prompt, mi.add_bos_token, tokens)) || tokens.empty()) {
    std::cerr << "Failed to load " << model_path << " or to tokenize the prompt\n";
    return 1;
  }
  const size_t n_prompt = tokens.size();
  while (tokens.size() < ctx_len) tokens.push_back(tokens[tokens.size() - n_prompt]);
  tokens.resize(ctx_len);

  std::vector<std::vector<float>> logits[2];
  uint64_t bytes[2] = {};
  for (uint32_t small : {0u, 1u}) {
    ContextExParams p{};
    p.max_seq_len = ctx_len;
    p.small_window_cache = small;
    auto ctx = sdk::CreateContextEx(model.Get(), p);
    auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get());
    KvCacheStats stats{};
    if (!cache || xpcom::Failed(cache->GetKvCacheStats(&stats))) return 1;
    bytes[small] = stats.allocated_bytes;
    const auto start = std::chrono::steady_clock::now();
    const auto eval = [&](size_t from, size_t to) {
      logits[small].emplace_back(mi.vocab_size);
      return xpcom::Succeeded(ctx->EvalTokens(Int32Slice(tokens.data() + from, to - from))) &&
             xpcom::Succeeded(ctx->GetLogits(MutableFloatSlice(logits[small].back().data(), mi.vocab_size)));
    };
    // Pieces of different sizes, and then token by token. Before that, it goes back a little.
    const size_t n_single = std::min<size_t>(ctx_len / 2u, 40u);
    size_t at = 0;
    for (size_t n = 1; at < ctx_len - n_single; n = n * 3u + 1u) {
      const size_t to = std::min<size_t>(at + n, ctx_len - n_single);
      if (!eval(at, to)) return 1;
      at = to;
    }
    at -= std::min<size_t>(at, 100u);
    if (xpcom::Failed(cache->TruncateKvCache(static_cast<uint32_t>(at)))) return 1;
    if (!eval(at, ctx_len - n_single)) return 1;
    for (at = ctx_len - n_single; at < ctx_len; ++at) {
      if (!eval(at, at + 1u)) return 1;
    }
    std::cout << (small != 0u ? "small" : "full") << " cache: " << bytes[small] << " bytes, "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() << " ms\n";
  }
  size_t different = 0;
  for (size_t i = 0; i < logits[0].size(); ++i) {
    if (std::memcmp(logits[0][i].data(), logits[1][i].data(), mi.vocab_size * sizeof(float)) != 0) ++different;
  }
  std::cout << "logits differ in " << different << " of " << logits[0].size() << " places\n";
  return different == 0u && bytes[1] < bytes[0] ? 0 : 1;
}

std::vector<std::string> ReadNulSeparatedStdin() {
  std::ostringstream oss;
  oss << std::cin.rdbuf();
  const std::string data = oss.str();
  std::vector<std::string> items;
  size_t start = 0;
  while (start <= data.size()) {
    const size_t pos = data.find('\0', start);
    if (pos == std::string::npos) {
      if (start < data.size()) {
        items.push_back(data.substr(start));
      }
      break;
    }
    items.push_back(data.substr(start, pos - start));
    start = pos + 1;
  }
  return items;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string logits_out;
  std::string kv_type = "F32";
  bool format_chat = false;
  bool format_chat_json = false;
  bool answer_chat = false;
  std::optional<uint64_t> sample_seed;
  size_t n_last = 0;
  std::vector<std::string> prompts;
  uint32_t max_tokens = 8;
  uint32_t ctx_len = 128;
  uint32_t num_threads = 0;
  bool verify_parity = true;
  bool tokenize_only = false;
  bool prompts_stdin = false;
  bool emit_json = false;
  bool batch = false;
  bool compare_window_cache = false;
  bool speculative = false;
  std::string draft_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--prompt" && i + 1 < argc) {
      prompts.push_back(argv[++i]);
    } else if (arg == "--tokens" && i + 1 < argc) {
      max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--ctx-len" && i + 1 < argc) {
      ctx_len = static_cast<uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--threads" && i + 1 < argc) {
      num_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--logits-out" && i + 1 < argc) {
      logits_out = argv[++i];
    } else if (arg == "--kv-type" && i + 1 < argc) {
      kv_type = argv[++i];
    } else if (arg == "--format-chat") {
      format_chat = true;
    } else if (arg == "--format-chat-json") {
      format_chat_json = true;
    } else if (arg == "--answer-chat") {
      answer_chat = true;
    } else if (arg == "--sample-seed" && i + 1 < argc) {
      sample_seed = std::stoull(argv[++i]);
    } else if (arg == "--last" && i + 1 < argc) {
      n_last = static_cast<size_t>(std::stoul(argv[++i]));
    } else if (arg == "--no-parity") {
      verify_parity = false;
    } else if (arg == "--tokenize-only") {
      tokenize_only = true;
    } else if (arg == "--prompts-stdin") {
      prompts_stdin = true;
    } else if (arg == "--compare-window-cache") {
      compare_window_cache = true;
    } else if (arg == "--speculative") {
      speculative = true;
    } else if (arg == "--draft-model" && i + 1 < argc) {
      draft_path = argv[++i];
    } else if (arg == "--batch") {
      batch = true;
    } else if (arg == "--json") {
      emit_json = true;
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return 2;
    }
  }

  if ((format_chat || format_chat_json || answer_chat) && !model_path.empty()) {
    const int rc = answer_chat   ? AnswerChat(model_path, max_tokens, sample_seed)
                   : format_chat ? PrintChatTokens(model_path)
                                 : PrintJinjaChatTokens(model_path);
    return (ShutdownRuntime() == xpcom::Result::Ok) ? rc : 1;
  }
  if (prompts_stdin) {
    auto stdin_prompts = ReadNulSeparatedStdin();
    prompts.insert(prompts.end(), stdin_prompts.begin(), stdin_prompts.end());
  }
  if (prompts.empty()) {
    prompts.push_back("Once upon a time");
  }
  const std::string& prompt = prompts.front();

  if (model_path.empty()) {
    std::cerr << "Error: --model <path.gguf> is required.\n";
    PrintUsage(argv[0]);
    return 2;
  }

  if (!logits_out.empty()) {
    const int rc = DumpLogits(model_path, logits_out, n_last, num_threads, kv_type);
    return (ShutdownRuntime() == xpcom::Result::Ok) ? rc : 1;
  }

  if (compare_window_cache) {
    if (prompts.empty()) {
      PrintUsage(argv[0]);
      return 2;
    }
    const int rc = CompareWindowCache(model_path, prompts.front(), ctx_len, num_threads);
    return (ShutdownRuntime() == xpcom::Result::Ok) ? rc : 1;
  }

  if (speculative) {
    const int rc = CompareSpeculative(model_path, draft_path, prompts, max_tokens, num_threads);
    return (ShutdownRuntime() == xpcom::Result::Ok) ? rc : 1;
  }

  if (batch) {
    const int rc = CompareBatch(model_path, prompts, max_tokens, num_threads);
    return (ShutdownRuntime() == xpcom::Result::Ok) ? rc : 1;
  }

  int exit_code = 0;
  {
    xpcom::Result hr = xpcom::Result::Ok;
    auto rt = sdk::AcquireRuntime(&hr);
    if (!rt) {
      std::cerr << "Failed to acquire runtime: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    if (tokenize_only) {
      auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu, {}, &hr);
      if (!cpu_dev) {
        std::cerr << "Failed to create CPU device: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      auto model = sdk::LoadModelFromFile(rt.Get(), cpu_dev.Get(), model_path, {}, &hr);
      if (!model) {
        std::cerr << "Failed to load GGUF (" << model_path
                  << "): " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      ModelInfo mi{};
      hr = model->GetModelInfo(&mi);
      if (xpcom::Failed(hr)) {
        std::cerr << "GetModelInfo failed: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }

      std::vector<std::vector<int32_t>> all_tokens;
      all_tokens.reserve(prompts.size());
      for (const std::string& p : prompts) {
        std::vector<int32_t> toks;
        hr = sdk::TokenizeToVector(model.Get(), p, mi.add_bos_token, toks);
        if (xpcom::Failed(hr)) {
          std::cerr << "Tokenize failed: " << xpcom::ResultToString(hr) << "\n";
          return 1;
        }
        all_tokens.push_back(std::move(toks));
      }

      if (emit_json) {
        std::cout << "{\"add_bos_token\":" << (mi.add_bos_token ? "true" : "false")
                  << ",\"tokenized\":[";
        for (size_t i = 0; i < all_tokens.size(); ++i) {
          if (i > 0) std::cout << ",";
          std::cout << "[";
          for (size_t j = 0; j < all_tokens[i].size(); ++j) {
            if (j > 0) std::cout << ",";
            std::cout << all_tokens[i][j];
          }
          std::cout << "]";
        }
        std::cout << "]}\n";
      } else {
        for (size_t i = 0; i < all_tokens.size(); ++i) {
          std::cout << "Prompt[" << i << "] (" << all_tokens[i].size() << " tokens):";
          for (int32_t t : all_tokens[i]) std::cout << " " << t;
          std::cout << "\n";
        }
      }
      // Cleanly release ComPtrs before ShutdownRuntime().
    } else {
    hr = rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
    if (xpcom::Failed(hr)) {
      std::cerr << "Failed to load Hexagon plugin: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    DeviceConfig hex_cfg{};
    hex_cfg.transport = HexagonTransportMode::Simulator;
    hex_cfg.enable_fusion = true;
    hex_cfg.hvx_threads = num_threads;
    auto hex_dev = sdk::CreateBestDevice(rt.Get(), hex_cfg, &hr);
    if (!hex_dev) {
      std::cerr << "Failed to create Hexagon simulator device: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    auto hex_model = sdk::LoadModelFromFile(rt.Get(), hex_dev.Get(), model_path, {}, &hr);
    if (!hex_model) {
      std::cerr << "Failed to load GGUF on Hexagon (" << model_path
                << "): " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    ModelInfo mi{};
    hr = hex_model->GetModelInfo(&mi);
    if (xpcom::Failed(hr)) {
      std::cerr << "GetModelInfo failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    std::vector<int32_t> prompt_tokens;
    hr = sdk::TokenizeToVector(hex_model.Get(), prompt, mi.add_bos_token, prompt_tokens);
    if (xpcom::Failed(hr) || prompt_tokens.empty()) {
      std::cerr << "Tokenize failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    ContextParams cparams{};
    cparams.max_seq_len = std::max<uint32_t>(ctx_len, static_cast<uint32_t>(prompt_tokens.size()) + max_tokens + 4u);
    xpcom::ComPtr<IInferenceContext> hex_ctx;
    hr = hex_model->CreateContext(cparams, hex_ctx.Put());
    if (xpcom::Failed(hr) || !hex_ctx) {
      std::cerr << "CreateContext failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    // 1. Batched prefill on Hexagon HTP Simulator.
    hr = hex_ctx->EvalTokens(Int32Slice(prompt_tokens.data(), prompt_tokens.size()));
    if (xpcom::Failed(hr)) {
      std::cerr << "Hexagon prefill EvalTokens failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }
    std::vector<float> hex_prefill(mi.vocab_size, 0.0f);
    hr = hex_ctx->GetLogits(MutableFloatSlice(hex_prefill.data(), hex_prefill.size()));
    if (xpcom::Failed(hr)) {
      std::cerr << "GetLogits failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }
    if (HasNonFinite(hex_prefill)) {
      std::cerr << "Non-finite (NaN/Inf) logits detected on Hexagon prefill!\n";
      return 1;
    }
    const int32_t top1_hex = ArgMax(hex_prefill);

    float max_hex_cpu_diff = 0.0f;
    float max_prefill_step_diff = 0.0f;

    if (verify_parity) {
      // 2. Step-by-step KV-cache parity on Hexagon.
      hr = hex_ctx->ResetKvCache();
      if (xpcom::Failed(hr)) {
        std::cerr << "ResetKvCache failed: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      for (int32_t tok : prompt_tokens) {
        hr = hex_ctx->EvalTokens(Int32Slice(&tok, 1));
        if (xpcom::Failed(hr)) {
          std::cerr << "Hexagon step EvalTokens failed: " << xpcom::ResultToString(hr) << "\n";
          return 1;
        }
      }
      std::vector<float> hex_step(mi.vocab_size, 0.0f);
      hr = hex_ctx->GetLogits(MutableFloatSlice(hex_step.data(), hex_step.size()));
      if (xpcom::Failed(hr)) {
        std::cerr << "GetLogits (step) failed: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      max_prefill_step_diff = MaxAbsDiff(hex_prefill, hex_step);
      const int32_t top1_step = ArgMax(hex_step);
      if (max_prefill_step_diff > 1e-3f || top1_step != top1_hex) {
        std::cerr << "Prefill vs step-by-step parity mismatch: max_diff=" << max_prefill_step_diff
                  << " top1_prefill=" << top1_hex << " top1_step=" << top1_step << "\n";
        return 1;
      }

      // 3. Hexagon vs CPU parity on identical GGUF file.
      DeviceConfig cpu_cfg{};
      cpu_cfg.hvx_threads = num_threads;
      auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu, cpu_cfg, &hr);
      if (!cpu_dev) {
        std::cerr << "Failed to create CPU device: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      auto cpu_model = sdk::LoadModelFromFile(rt.Get(), cpu_dev.Get(), model_path, {}, &hr);
      if (!cpu_model) {
        std::cerr << "Failed to load GGUF on CPU: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      xpcom::ComPtr<IInferenceContext> cpu_ctx;
      hr = cpu_model->CreateContext(cparams, cpu_ctx.Put());
      if (xpcom::Failed(hr)) {
        std::cerr << "CPU CreateContext failed: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      hr = cpu_ctx->EvalTokens(Int32Slice(prompt_tokens.data(), prompt_tokens.size()));
      if (xpcom::Failed(hr)) {
        std::cerr << "CPU EvalTokens failed: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      std::vector<float> cpu_prefill(mi.vocab_size, 0.0f);
      hr = cpu_ctx->GetLogits(MutableFloatSlice(cpu_prefill.data(), cpu_prefill.size()));
      if (xpcom::Failed(hr)) {
        std::cerr << "CPU GetLogits failed: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
      max_hex_cpu_diff = MaxAbsDiff(hex_prefill, cpu_prefill);
      const int32_t top1_cpu = ArgMax(cpu_prefill);
      if (max_hex_cpu_diff > 1e-3f || top1_cpu != top1_hex) {
        std::cerr << "Hexagon vs CPU parity mismatch: max_diff=" << max_hex_cpu_diff
                  << " top1_hex=" << top1_hex << " top1_cpu=" << top1_cpu << "\n";
        return 1;
      }
    }

    // 4. Deterministic greedy generation on Hexagon HTP Simulator.
    GenerationParams gparams{};
    gparams.max_new_tokens = max_tokens;
    gparams.stop_token_id = -1;
    gparams.sampling.temperature = 0.0f;

    std::vector<int32_t> generated_ids;
    std::string generated_text;
    GenerationStats gstats{};
    hr = sdk::GenerateWithCallback(
        hex_ctx.Get(),
        prompt_tokens,
        gparams,
        [&](int32_t id, xpcom::StringView /*piece*/) {
          generated_ids.push_back(id);
          return true;
        },
        generated_text,
        &gstats);
    if (xpcom::Failed(hr)) {
      std::cerr << "Generate failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    if (emit_json) {
      std::cout << "{";
      std::cout << "\"architecture\":\"" << EscapeJson(mi.architecture) << "\",";
      std::cout << "\"model_name\":\"" << EscapeJson(mi.model_name) << "\",";
      std::cout << "\"n_layers\":" << mi.n_layers << ",";
      std::cout << "\"n_embd\":" << mi.n_embd << ",";
      std::cout << "\"n_heads\":" << mi.n_heads << ",";
      std::cout << "\"n_kv_heads\":" << mi.n_kv_heads << ",";
      std::cout << "\"vocab_size\":" << mi.vocab_size << ",";
      std::cout << "\"dominant_weight_type\":\"" << DataTypeName(mi.dominant_weight_type) << "\",";
      std::cout << "\"add_bos_token\":" << (mi.add_bos_token ? "true" : "false") << ",";
      std::cout << "\"prompt_tokens\":[";
      for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << prompt_tokens[i];
      }
      std::cout << "],";
      std::cout << "\"top1_prefill_token\":" << top1_hex << ",";
      std::cout << "\"top1_prefill_logit\":" << std::setprecision(7) << hex_prefill[static_cast<size_t>(top1_hex)] << ",";
      std::cout << "\"max_hex_cpu_diff\":" << max_hex_cpu_diff << ",";
      std::cout << "\"max_prefill_step_diff\":" << max_prefill_step_diff << ",";
      std::cout << "\"generated_tokens\":[";
      for (size_t i = 0; i < generated_ids.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << generated_ids[i];
      }
      std::cout << "],";
      std::cout << "\"generated_text\":\"" << EscapeJson(generated_text) << "\",";
      std::cout << "\"prefill_ms\":" << gstats.prefill_ms << ",";
      std::cout << "\"decode_ms\":" << gstats.decode_ms;
      std::cout << "}\n";
    } else {
      std::cout << "Model: " << mi.model_name << " (" << mi.architecture << ", "
                << DataTypeName(mi.dominant_weight_type) << ", layers=" << mi.n_layers
                << ", embd=" << mi.n_embd << ", add_bos=" << (mi.add_bos_token ? "true" : "false")
                << ")\n";
      std::cout << "Prompt tokens (" << prompt_tokens.size() << "):";
      for (int32_t t : prompt_tokens) std::cout << " " << t;
      std::cout << "\n";
      std::cout << "Parity: max_hex_cpu_diff=" << max_hex_cpu_diff
                << ", max_prefill_step_diff=" << max_prefill_step_diff << "\n";
      std::cout << "Generated (" << generated_ids.size() << " tokens): \"" << generated_text << "\"\n";
    }
    }
  }

  if (ShutdownRuntime() != xpcom::Result::Ok) {
    std::cerr << "ShutdownRuntime failed!\n";
    exit_code = 1;
  }
  return exit_code;
}
