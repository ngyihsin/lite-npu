#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "core/quant.hpp"
#include "core/thread_pool.hpp"
#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"
#include "llm/synthetic_gguf.hpp"

namespace {

litenpu::DataType ParseQuantArg(const char* s) {
  if (std::strcmp(s, "f32") == 0) return litenpu::DataType::F32;
  if (std::strcmp(s, "f16") == 0) return litenpu::DataType::F16;
  if (std::strcmp(s, "bf16") == 0) return litenpu::DataType::BF16;
  if (std::strcmp(s, "q8_0") == 0) return litenpu::DataType::Q8_0;
  if (std::strcmp(s, "q4_1") == 0) return litenpu::DataType::Q4_1;
  if (std::strcmp(s, "q5_0") == 0) return litenpu::DataType::Q5_0;
  if (std::strcmp(s, "q5_1") == 0) return litenpu::DataType::Q5_1;
  if (std::strcmp(s, "q4_k") == 0) return litenpu::DataType::Q4_K;
  if (std::strcmp(s, "q5_k") == 0) return litenpu::DataType::Q5_K;
  if (std::strcmp(s, "q6_k") == 0) return litenpu::DataType::Q6_K;
  return litenpu::DataType::Q4_0;
}

bool ParseKvType(const char* s, litenpu::DataType& out) {
  using litenpu::DataType;
  for (const auto& [name, type] : {std::pair{"f32", DataType::F32}, std::pair{"f16", DataType::F16},
                                   std::pair{"q8_0", DataType::Q8_0}, std::pair{"q4_0", DataType::Q4_0}}) {
    if (std::strcmp(s, name) == 0) {
      out = type;
      return true;
    }
  }
  return false;
}

litenpu::HexagonPowerMode ParsePowerArg(const char* s) {
  if (std::strcmp(s, "balanced") == 0) return litenpu::HexagonPowerMode::Balanced;
  if (std::strcmp(s, "saver") == 0) return litenpu::HexagonPowerMode::PowerSaver;
  return litenpu::HexagonPowerMode::Burst;
}

const char* ProfileKindName(litenpu::QnnProfileEventKind k) {
  switch (k) {
    case litenpu::QnnProfileEventKind::GraphFinalize:
      return "Finalize";
    case litenpu::QnnProfileEventKind::GraphExecute:
      return "Execute";
    case litenpu::QnnProfileEventKind::BuiltinHtpBatch:
      return "BuiltinHTP";
    case litenpu::QnnProfileEventKind::CustomQhpiKernel:
      return "CustomQHPI";
  }
  return "Unknown";
}

struct Turn {
  litenpu::ChatRole role;
  std::string text;
  std::string json;  // the same with its reasoning; empty if there is none
};

// Whether standard output is a terminal that can show dimmed text.
bool CanDim() {
#if defined(_WIN32)
  if (_isatty(_fileno(stdout)) == 0) return false;
  HANDLE console = GetStdHandle(STD_OUTPUT_HANDLE);
  DWORD mode = 0;
  return GetConsoleMode(console, &mode) != 0 &&
         SetConsoleMode(console, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
#else
  return isatty(STDOUT_FILENO) != 0;
#endif
}

// Prints a reply as it arrives, with the reasoning dimmed or, if that is not possible, between tags.
class ReplyPrinter {
 public:
  explicit ReplyPrinter(bool dim) : dim_(dim) {}
  void Print(xpcom::IBuffer* delta) {
    if (delta == nullptr) return;
    const std::string json = delta->ToString();
    const std::string reasoning = litenpu::sdk::GetJsonString(json, "reasoning_content");
    const std::string content = litenpu::sdk::GetJsonString(json, "content");
    if (!reasoning.empty()) {
      if (!open_) std::cout << (dim_ ? "\x1b[2m" : "<think>\n");
      open_ = true;
      std::cout << reasoning;
    }
    if (!content.empty()) {
      Close();
      std::cout << content;
    }
    std::cout << std::flush;
  }
  void Close() {
    if (open_) std::cout << (dim_ ? "\x1b[0m\n\n" : "\n</think>\n\n") << std::flush;
    open_ = false;
  }

 private:
  bool dim_;
  bool open_ = false;
};

struct SamplingOptions {
  litenpu::SamplerParams params{};
  std::vector<std::string> dry_breakers = {"\n", ":", "\"", "*"};
  std::vector<litenpu::TokenBias> logit_bias;
  std::string grammar;
  std::string json_schema;
  bool ignore_schema_keywords = false;
  uint32_t mirostat = 0;  // 1 or 2 = instead of the samplers in order
  std::vector<litenpu::SamplerKind> order = {
      litenpu::SamplerKind::Penalties, litenpu::SamplerKind::Dry,  litenpu::SamplerKind::TopNSigma,
      litenpu::SamplerKind::TopK,      litenpu::SamplerKind::TypicalP, litenpu::SamplerKind::TopP,
      litenpu::SamplerKind::MinP,      litenpu::SamplerKind::Xtc,  litenpu::SamplerKind::Temperature};

  SamplingOptions() {
    params.temperature = 0.0f;
    params.min_p = 0.0f;
  }
};

// Reads names such as "top_k;temperature".
bool ParseSamplerOrder(const std::string& text, std::vector<litenpu::SamplerKind>& out) {
  using litenpu::SamplerKind;
  out.clear();
  for (size_t begin = 0; begin <= text.size();) {
    const size_t end = std::min(text.find(';', begin), text.size());
    std::string name = text.substr(begin, end - begin);
    for (char& c : name) c = c == '-' ? '_' : c;
    begin = end + 1u;
    bool found = false;
    for (const auto& [known, kind] :
         {std::pair{"penalties", SamplerKind::Penalties}, std::pair{"dry", SamplerKind::Dry},
          std::pair{"top_n_sigma", SamplerKind::TopNSigma}, std::pair{"top_k", SamplerKind::TopK},
          std::pair{"typ_p", SamplerKind::TypicalP}, std::pair{"typical_p", SamplerKind::TypicalP},
          std::pair{"top_p", SamplerKind::TopP}, std::pair{"min_p", SamplerKind::MinP},
          std::pair{"xtc", SamplerKind::Xtc}, std::pair{"temperature", SamplerKind::Temperature}}) {
      if (name == known) {
        out.push_back(kind);
        found = true;
      }
    }
    if (!found) return false;
  }
  return true;
}

// Puts the samplers together in the same way as llama.cpp.
xpcom::ComPtr<litenpu::ISamplerChain> MakeSampler(litenpu::IModel* model, const SamplingOptions& options) {
  using litenpu::SamplerKind;
  const std::vector<xpcom::StringView> breakers(options.dry_breakers.begin(), options.dry_breakers.end());
  std::vector<litenpu::SamplerParams> samplers;
  const auto add = [&](SamplerKind kind) {
    litenpu::SamplerParams p = options.params;
    p.kind = kind;
    p.dry_breakers = {breakers.data(), breakers.size()};
    p.logit_bias = {options.logit_bias.data(), options.logit_bias.size()};
    if (options.mirostat != 0u) p.dynatemp_range = 0.0f;
    samplers.push_back(p);
  };
  add(SamplerKind::LogitBias);
  if (options.mirostat != 0u) {
    add(SamplerKind::Temperature);
    add(options.mirostat == 1u ? SamplerKind::Mirostat : SamplerKind::MirostatV2);
  } else {
    for (const SamplerKind kind : options.order) add(kind);
    const bool greedy = !options.order.empty() && options.order.back() == SamplerKind::Temperature &&
                        options.params.temperature <= 0.0f && options.params.dynatemp_range <= 0.0f;
    add(greedy ? SamplerKind::Greedy : SamplerKind::Distribution);
  }
  xpcom::Result hr = xpcom::Result::Ok;
  std::string error;
  auto chain = litenpu::sdk::CreateSamplerChain(model, samplers, &hr, &error);
  if (!chain) std::cerr << "Cannot sample: " << (error.empty() ? xpcom::ResultToString(hr) : error.c_str()) << "\n";
  return chain;
}

struct ChatOptions {
  std::string system;
  std::string format;           // a built-in format; empty = the model's own template
  std::string template_source;  // a Jinja template to use instead
  bool thinking = true;
  litenpu::GenerationExParams gen{};
  SamplingOptions sampling;
  std::vector<std::string> stops;
  litenpu::SpeculativeParams speculative{};  // without a drafter = not used
};

constexpr const char* kCannotDraft = "This model can't go back in its text, so it cannot use drafts.\n";

// Generates with drafts if there is a drafter.
template <typename Callable>
xpcom::Result Generate(litenpu::IInferenceContext* ctx,
                       const std::vector<int32_t>& tokens,
                       const litenpu::GenerationExParams& gen,
                       const litenpu::SpeculativeParams& speculative,
                       Callable&& on_token,
                       std::string& text,
                       litenpu::GenerationStats& stats,
                       litenpu::SpeculativeStats& draft_stats) {
  if (speculative.drafter == nullptr) {
    return litenpu::sdk::GenerateExWithCallback(ctx, tokens, gen, std::forward<Callable>(on_token), text, &stats);
  }
  return litenpu::sdk::GenerateSpeculativeWithCallback(ctx, tokens, gen, speculative, std::forward<Callable>(on_token), text,
                                                       &stats, &draft_stats);
}

// Makes the drafter for --draft-model or --lookup-ngram. Null and a message if that fails.
xpcom::ComPtr<litenpu::IDrafter> MakeDrafter(litenpu::IRuntime* rt,
                                             litenpu::INpuDevice* dev,
                                             litenpu::IModel* model,
                                             const std::string& draft_path,
                                             const litenpu::ModelLoadExParams& load_params,
                                             uint32_t ctx_len,
                                             float p_min,
                                             uint32_t lookup_ngram) {
  using namespace litenpu;
  xpcom::ComPtr<IDrafter> drafter;
  auto factory = xpcom::QueryInterface<IDrafterFactoryExt>(model);
  if (!factory) return drafter;
  if (draft_path.empty()) {
    LookupDrafterParams p{};
    p.ngram_max = lookup_ngram;
    p.ngram_min = std::min(p.ngram_min, lookup_ngram);
    const xpcom::Result hr = factory->CreateLookupDrafter(&p, drafter.Put());
    if (xpcom::Failed(hr)) std::cerr << "Cannot draft: " << xpcom::ResultToString(hr) << "\n";
    return drafter;
  }
  xpcom::Result hr = xpcom::Result::Ok;
  auto draft_model = sdk::LoadModelFromFileEx(rt, dev, draft_path, load_params, &hr);
  ContextExParams cparams{};
  cparams.max_seq_len = ctx_len;
  auto draft_ctx = draft_model ? sdk::CreateContextEx(draft_model.Get(), cparams, &hr) : nullptr;
  if (!draft_ctx) {
    std::cerr << "Failed to load the draft model: " << xpcom::ResultToString(hr) << "\n";
    return drafter;
  }
  ModelDrafterParams p{};
  p.p_min = p_min;
  hr = factory->CreateModelDrafter(draft_ctx.Get(), &p, drafter.Put());  // keeps the context, and that the model
  if (hr == xpcom::Result::ErrInvalidArg) {
    std::cerr << "The draft model has another vocabulary than the model.\n";
  } else if (hr == xpcom::Result::ErrNotImplemented) {
    std::cerr << "This draft model cannot be used: it can't go back in its text, or does not write text.\n";
  } else if (xpcom::Failed(hr)) {
    std::cerr << "Cannot draft: " << xpcom::ResultToString(hr) << "\n";
  }
  return drafter;
}

void PrintDraftStats(const litenpu::SpeculativeStats& s) {
  std::cout << s.accepted_tokens << " of " << s.drafted_tokens << " drafted tokens accepted, " << s.evaluations
            << " evaluations\n";
}

void PrintUsage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " [--demo | --qnn-demo | --model <file.gguf>] [options]\n"
      << "  --backend <hexagon|cpu>   --threads <n>   --power <burst|balanced|saver>   --quant <type> (demo)\n"
      << "  --prompt <text>           Text to continue or, with --chat, a single message to answer\n"
      << "  --tokens <n>              Most tokens to generate (default 16, chat 512)\n"
      << "  --ctx-len <n>             Context length in tokens (default 256, chat 2048)\n"
      << "  --kv-type <type>          KV cache type: f32 (default), f16, q8_0 or q4_0\n"
      << "  --cache-type-k <type> --cache-type-v <type>   The same for keys or values only\n"
      << "  --small-window-cache      Keep only as many tokens as needed in the cache of layers with a sliding window\n"
      << "  --prompt-cache <file>     Load the KV cache from this file if it exists, and save it there at the end\n"
      << "  --context-shift           When the context is full, drop older tokens and go on (always on in chat)\n"
      << "  --keep <n>                Tokens at the start that --context-shift never drops (default 1)\n"
      << "  --no-mmap                 Copy the weights instead of using them in the model file (CPU)\n"
      << "  --mlock                   Keep the weights in RAM (CPU)\n"
      << "  --temp <t> --top-k <n> --top-p <p> --min-p <p> --seed <n>\n"
      << "  --repeat-penalty <x> --repeat-last-n <n> --freq-penalty <x> --pres-penalty <x>\n"
      << "  --top-n-sigma <n> --typical <p> --xtc-probability <p> --xtc-threshold <p>\n"
      << "  --dynatemp-range <t> --dynatemp-exp <x>      Vary the temperature with the entropy\n"
      << "  --dry-multiplier <x> --dry-base <x> --dry-allowed-length <n> --dry-penalty-last-n <n>\n"
      << "  --dry-sequence-breaker <text>   Instead of newline, colon, quote and asterisk (repeatable);\n"
      << "                            'none' = no breakers\n"
      << "  --mirostat <0|1|2> --mirostat-ent <tau> --mirostat-lr <eta>   Instead of the samplers above\n"
      << "  --logit-bias <id><+/-x>   Change the logit of a token, such as 42-1.5; 42-inf bans it (repeatable)\n"
      << "  --grammar <gbnf>          Only write what fits this grammar\n"
      << "  --grammar-file <file>     The same, from a file\n"
      << "  --json-schema <schema>    Only write JSON that is valid for this JSON Schema, such as '{}' for any JSON\n"
      << "  --json-schema-file <file> The same, from a file\n"
      << "  --json-schema-lenient     Ignore keywords that cannot be enforced, instead of an error\n"
      << "  --samplers <names>        Which to use and in what order, by default penalties;dry;top_n_sigma;\n"
      << "                            top_k;typ_p;top_p;min_p;xtc;temperature\n"
      << "  --stop <text>             End the output before this text (repeatable)\n"
      << "Speculative decoding (the same output, and faster if most suggestions are right):\n"
      << "  --draft-model <file>      A model with the same vocabulary that is much faster suggests the next tokens\n"
      << "  --lookup-ngram <n>        Suggest what followed the last 2 to n tokens earlier in the text, such as 4\n"
      << "  --draft-max <n>           Most tokens to suggest at once (default 5)\n"
      << "  --draft-min <n>           Ignore shorter suggestions (default 0)\n"
      << "  --draft-p-min <p>         --draft-model stops at a token that is less likely than this (default 0)\n"
      << "Embeddings:\n"
      << "  --embedding               Turn each --prompt (repeatable) into a vector and compare them\n"
      << "  --pooling <type>          none, mean, cls or last, instead of what the model says\n"
      << "  --no-normalize            Do not scale the vectors to length 1\n"
      << "  --embd-output <file>      Write the vectors to this file as JSON\n"
      << "  --rerank                  Sort each --document (repeatable) by how relevant it is for --prompt.\n"
      << "                            --embd-output then writes the scores\n"
      << "  --document <text>         A text for --rerank\n"
      << "Chat:\n"
      << "  --chat                    Talk to the model; reads messages from standard input\n"
      << "  --system <text>           System message\n"
      << "  --chat-template <name>    A built-in format instead of the model's template: chatml, llama3,\n"
      << "                            llama2 or zephyr\n"
      << "  --chat-template-file <f>  A Jinja template to use instead of the model's own\n"
      << "  --no-thinking             Ask a model that can reason to answer directly\n";
}

bool ParsePooling(const std::string& name, litenpu::PoolingType& out) {
  using litenpu::PoolingType;
  for (auto [n, type] : {std::pair{"none", PoolingType::None}, std::pair{"mean", PoolingType::Mean},
                         std::pair{"cls", PoolingType::Cls}, std::pair{"last", PoolingType::Last}}) {
    if (name == n) {
      out = type;
      return true;
    }
  }
  return false;
}

// Makes the context large enough for some texts, which are evaluated together if there is room.
void FitContext(litenpu::IModel* model, size_t longest, size_t total, size_t n_texts, litenpu::ContextExParams& p) {
  if (p.max_seq_len == 0u) p.max_seq_len = static_cast<uint32_t>(std::max(longest, std::min<size_t>(total, 4096u)));
  p.max_sequences = static_cast<uint32_t>(std::min<size_t>(n_texts, 64u));
  litenpu::ModelInfo info{};
  if (xpcom::Succeeded(model->GetModelInfo(&info)) && litenpu::llm::IsEncoderArchitecture(info.architecture)) {
    // These need a whole text at once.
    p.max_ubatch_tokens = std::max(p.max_ubatch_tokens, static_cast<uint32_t>(longest));
  }
}

// Sorts the documents by their scores for the query.
int RunRerank(litenpu::IModel* model,
              litenpu::ContextExParams cparams,
              const std::string& query,
              const std::vector<std::string>& documents,
              const std::string& path) {
  using namespace litenpu;
  size_t longest = 0, total = 0;
  for (const std::string& document : documents) {
    std::vector<int32_t> tokens;
    const xpcom::Result hr = sdk::TokenizePair(model, query, document, tokens);
    if (xpcom::Failed(hr)) {
      std::cerr << "This model is not a reranker (" << xpcom::ResultToString(hr) << ").\n";
      return 1;
    }
    longest = std::max(longest, tokens.size());
    total += tokens.size();
  }
  FitContext(model, longest, total, documents.size(), cparams);
  xpcom::Result hr = xpcom::Result::Ok;
  auto ctx = sdk::CreateContextEx(model, cparams, &hr);
  if (!ctx) {
    std::cerr << "Failed to create context: " << xpcom::ResultToString(hr) << "\n";
    return 1;
  }
  std::vector<float> scores;
  hr = sdk::Rerank(ctx.Get(), model, query, documents, cparams.max_sequences, scores);
  if (xpcom::Failed(hr)) {
    if (hr == xpcom::Result::ErrNotImplemented) {
      std::cerr << "This model is not a reranker.\n";
    } else if (hr == xpcom::Result::ErrOutOfRange) {
      std::cerr << "A document is too long for the model or for --ctx-len.\n";
    } else {
      std::cerr << "Failed to score the documents: " << xpcom::ResultToString(hr) << "\n";
    }
    return 1;
  }
  std::vector<size_t> order(scores.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
  std::cout << "=== Scores ===\n";
  for (size_t i : order) {
    char number[32];
    std::snprintf(number, sizeof(number), "%10.4f", static_cast<double>(scores[i]));
    std::cout << number << "  " << i + 1 << ": " << documents[i] << "\n";
  }
  if (path.empty()) return 0;
  std::ofstream out(path, std::ios::binary);
  out.precision(9);  // enough to read the same floats
  out << "{\"object\":\"list\",\"results\":[";
  for (size_t i = 0; i < order.size(); ++i) {
    out << (i > 0u ? "," : "") << "\n{\"index\":" << order[i] << ",\"relevance_score\":" << scores[order[i]] << "}";
  }
  out << "\n]}\n";
  out.close();
  if (!out) {
    std::cerr << "Cannot write " << path << "\n";
    return 1;
  }
  return 0;
}

// Makes a vector for each text, or for each of its tokens without pooling. Shows how similar the texts are, and writes
// the vectors to a file if it has a name.
int RunEmbedding(litenpu::IModel* model,
                 litenpu::ContextExParams cparams,
                 const std::vector<std::string>& texts,
                 litenpu::EmbeddingParams params,
                 const std::string& path) {
  using namespace litenpu;
  std::vector<std::vector<std::vector<float>>> vectors(texts.size());
  std::vector<size_t> lengths(texts.size());
  for (size_t i = 0; i < texts.size(); ++i) {
    std::vector<int32_t> tokens;
    if (xpcom::Failed(sdk::TokenizeText(model, texts[i], tokens)) || tokens.empty()) {
      std::cerr << "Text " << i + 1 << " has no tokens.\n";
      return 1;
    }
    lengths[i] = tokens.size();
  }
  FitContext(model, *std::max_element(lengths.begin(), lengths.end()),
             std::accumulate(lengths.begin(), lengths.end(), size_t{0}), texts.size(), cparams);
  ModelInfo info{};
  (void)model->GetModelInfo(&info);
  xpcom::Result hr = xpcom::Result::Ok;
  auto ctx = sdk::CreateContextEx(model, cparams, &hr);
  auto embed = xpcom::QueryInterface<IEmbeddingExt>(ctx.Get());
  if (!embed) {
    std::cerr << "Failed to create context: " << xpcom::ResultToString(hr) << "\n";
    return 1;
  }
  PoolingType pooling = params.pooling;
  if (pooling == PoolingType::Default) (void)embed->GetDefaultPooling(&pooling);
  if (pooling == PoolingType::Rank) {
    std::cerr << "This model scores documents. Use --rerank, or choose a --pooling type.\n";
    return 1;
  }
  if (pooling == PoolingType::None) {
    for (size_t i = 0; i < texts.size() && xpcom::Succeeded(hr); ++i) {
      std::vector<int32_t> tokens;
      (void)sdk::TokenizeText(model, texts[i], tokens);
      BatchDesc desc{};
      desc.n_tokens = static_cast<uint32_t>(tokens.size());
      desc.token_ids = tokens.data();
      hr = embed->Embed(&desc, &params);
      for (uint32_t t = 0; t < desc.n_tokens && xpcom::Succeeded(hr); ++t) {
        vectors[i].emplace_back(info.n_embd);
        hr = embed->GetTokenEmbedding(t, MutableFloatSlice(vectors[i].back().data(), info.n_embd));
      }
    }
  } else {
    std::vector<std::vector<float>> result;
    hr = sdk::EmbedTexts(ctx.Get(), model, texts, cparams.max_sequences, params, result);
    for (size_t i = 0; i < result.size(); ++i) vectors[i].push_back(std::move(result[i]));
  }
  if (hr == xpcom::Result::ErrOutOfRange) {
    std::cerr << "A text is too long for the model or for --ctx-len.\n";
    return 1;
  }
  if (xpcom::Failed(hr)) {
    std::cerr << "Failed to make embeddings: " << xpcom::ResultToString(hr) << "\n";
    return 1;
  }

  std::cout << "=== Embeddings ===\n";
  for (size_t i = 0; i < texts.size(); ++i) {
    std::cout << "  " << i + 1 << ": " << lengths[i] << " tokens, " << vectors[i].size() << " x " << info.n_embd << " [";
    for (size_t k = 0; k < std::min<size_t>(info.n_embd, 4u); ++k) std::cout << vectors[i][0][k] << ", ";
    std::cout << "...]\n";
  }
  if (pooling != PoolingType::None && texts.size() > 1u) {
    std::cout << "=== Cosine similarity ===\n";
    const auto dot = [](const std::vector<float>& a, const std::vector<float>& b) {
      return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
    };
    for (size_t i = 0; i < texts.size(); ++i) {
      std::cout << "  " << i + 1 << ":";
      for (size_t j = 0; j < texts.size(); ++j) {
        const std::vector<float>&a = vectors[i][0], &b = vectors[j][0];
        char number[32];
        std::snprintf(number, sizeof(number), " %7.4f", dot(a, b) / std::sqrt(dot(a, a) * dot(b, b)));
        std::cout << number;
      }
      std::cout << "\n";
    }
  }
  if (path.empty()) return 0;
  std::ofstream out(path, std::ios::binary);
  out.precision(9);  // enough to read the same floats
  out << "{\"object\":\"list\",\"data\":[";
  for (size_t i = 0; i < vectors.size(); ++i) {
    out << (i > 0u ? "," : "") << "\n{\"object\":\"embedding\",\"index\":" << i << ",\"embedding\":";
    if (pooling == PoolingType::None) out << "[";
    for (size_t t = 0; t < vectors[i].size(); ++t) {
      out << (t > 0u ? ",[" : "[");
      for (size_t k = 0; k < vectors[i][t].size(); ++k) out << (k > 0u ? "," : "") << vectors[i][t][k];
      out << "]";
    }
    out << (pooling == PoolingType::None ? "]}" : "}");
  }
  out << "\n]}\n";
  out.close();
  if (!out) {
    std::cerr << "Cannot write " << path << "\n";
    return 1;
  }
  return 0;
}

bool ParseUint(const char* s, uint64_t max, uint64_t& out) {
  if (*s < '0' || *s > '9') return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (errno != 0 || *end != '\0' || v > max) return false;
  out = v;
  return true;
}

bool ParseFloat(const char* s, float& out) {
  char* end = nullptr;
  out = std::strtof(s, &end);
  return end != s && *end == '\0' && std::isfinite(out);
}

// Reads a token ID with a signed number, such as "42-1.5" or "42-inf".
bool ParseLogitBias(const std::string& text, litenpu::TokenBias& out) {
  const size_t sign = text.find_first_of("+-");
  uint64_t id = 0;
  if (sign == std::string::npos ||
      !ParseUint(text.substr(0, sign).c_str(), std::numeric_limits<int32_t>::max(), id)) {
    return false;
  }
  out.token_id = static_cast<int32_t>(id);
  if (text.compare(sign, std::string::npos, "-inf") == 0) {
    out.bias = -std::numeric_limits<float>::infinity();
    return true;
  }
  return ParseFloat(text.c_str() + sign, out.bias);
}

// Loads a state saved by an earlier run. Starts without one if there is none or it does not fit.
void LoadPromptCache(litenpu::IInferenceContext* ctx, const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return;
  const std::vector<char> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto cache = xpcom::QueryInterface<litenpu::IKvCacheExt>(ctx);
  const xpcom::Result hr =
      cache ? cache->LoadState(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(data.data()), data.size()))
            : xpcom::Result::ErrNoInterface;
  if (xpcom::Failed(hr)) {
    std::cerr << "Not using " << path << ": it is damaged, or was saved with another model, cache type or longer context.\n";
  }
}

bool SavePromptCache(litenpu::IInferenceContext* ctx, const std::string& path) {
  auto cache = xpcom::QueryInterface<litenpu::IKvCacheExt>(ctx);
  xpcom::ComPtr<xpcom::IBuffer> state;
  if (!cache || xpcom::Failed(cache->SaveState(state.Put()))) {
    std::cerr << "Cannot save the prompt cache.\n";
    return false;
  }
  // Write to another file first, so that a failure does not destroy the old cache.
  const std::string temporary = path + ".tmp";
  std::ofstream out(temporary, std::ios::binary);
  out.write(reinterpret_cast<const char*>(state->Data()), static_cast<std::streamsize>(state->Size()));
  out.close();
  std::error_code error;
  if (out) std::filesystem::rename(temporary, path, error);
  if (!out || error) {
    std::cerr << "Cannot write " << path << "\n";
    std::filesystem::remove(temporary, error);
    return false;
  }
  return true;
}

// Lays out turns with the chosen built-in format or Jinja template, or else with the model's own template.
xpcom::Result FormatTurns(litenpu::IModel* model,
                          const ChatOptions& options,
                          const std::vector<Turn>& turns,
                          bool add_generation_prompt,
                          std::vector<int32_t>& tokens,
                          std::string& error) {
  using namespace litenpu;
  std::vector<ChatMessage> messages;
  std::string json = "[";
  for (const Turn& t : turns) {
    messages.push_back({t.role, t.text});
    if (json.size() > 1u) json += ",";
    const std::string plain = sdk::ChatMessagesToJson({messages.back()});
    json += t.json.empty() ? plain.substr(1, plain.size() - 2u) : t.json;
  }
  json += "]";
  error.clear();
  if (!options.format.empty()) {
    const xpcom::Result hr = sdk::FormatChatToVector(model, messages, tokens, options.format, add_generation_prompt);
    if (xpcom::Failed(hr)) error = "the model lacks the tokens of this format, or there is no such format";
    return hr;
  }
  ChatFormatParams params{};
  params.messages_json = json;
  params.template_source = options.template_source;
  params.add_generation_prompt = add_generation_prompt ? 1u : 0u;
  params.enable_thinking = options.thinking ? 1u : 0u;
  return sdk::FormatChatExToVector(model, params, tokens, &error);
}

// Lays out the conversation. If it takes more than max_tokens, forgets the oldest turns until it takes at most
// half of that, so that this is not needed again right away. Keeps the system message and the last message. If
// even those do not fit, forgets nothing.
xpcom::Result FormatToFit(litenpu::IModel* model,
                          const ChatOptions& options,
                          size_t max_tokens,
                          std::vector<Turn>& turns,
                          std::vector<int32_t>& tokens,
                          std::string& error) {
  using litenpu::ChatRole;
  std::vector<Turn> kept = turns;
  size_t limit = max_tokens;
  size_t dropped = 0;
  for (;;) {
    const xpcom::Result hr = FormatTurns(model, options, kept, true, tokens, error);
    const size_t first = kept[0].role == ChatRole::System ? 1u : 0u;
    if (xpcom::Failed(hr) || tokens.size() <= limit || kept.size() < first + 3u) {
      if (xpcom::Succeeded(hr) && dropped > 0u && tokens.size() <= max_tokens) {
        std::cerr << "(forgot the " << dropped << " oldest messages to make room)\n";
        turns = std::move(kept);
      }
      return hr;
    }
    limit = max_tokens / 2u;
    kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(first),
               kept.begin() + static_cast<std::ptrdiff_t>(first + 2u));  // a message and its answer
    dropped += 2u;
  }
}

// How many tokens at the start of a conversation must survive a context shift: the system message, or at
// least the start token.
uint32_t TokensToKeep(litenpu::IModel* model,
                      const ChatOptions& options,
                      const std::vector<Turn>& turns,
                      const std::vector<int32_t>& tokens) {
  std::vector<int32_t> head;
  std::string error;  // some templates need a user message
  if (turns[0].role != litenpu::ChatRole::System ||
      xpcom::Failed(FormatTurns(model, options, {turns[0]}, false, head, error))) {
    return 1;
  }
  size_t n = 0;
  while (n < head.size() && n < tokens.size() && head[n] == tokens[n]) ++n;
  return static_cast<uint32_t>(n);
}

// Answers the messages on standard input, or just single_prompt if it is not null.
int RunChat(litenpu::IModel* model,
            litenpu::IInferenceContext* ctx,
            const ChatOptions& options,
            const std::string* single_prompt) {
  using namespace litenpu;

  auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx);
  if (!cache) return 1;
  std::vector<Turn> turns;
  const auto reset = [&] {
    turns.clear();
    if (!options.system.empty()) turns.push_back({ChatRole::System, options.system, {}});
  };
  reset();

  const bool dim = CanDim();
  GenerationStats stats{};
  SpeculativeStats draft_stats{};
  uint32_t reused = 0;
  if (single_prompt == nullptr) {
    std::cout << "Type a message. /reset starts over, /stats shows speed, /quit ends.\n";
  }
  for (;;) {
    std::string line;
    if (single_prompt != nullptr) {
      line = *single_prompt;
    } else {
      std::cout << "\n> " << std::flush;
      if (!std::getline(std::cin, line)) {
        std::cout << "\n";
        return 0;
      }
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      if (line == "/quit") return 0;
      if (line == "/reset") {
        reset();
        continue;
      }
      if (line == "/stats") {
        const uint32_t evaluated = stats.prompt_tokens - reused;
        std::cout << "Last turn: " << stats.prompt_tokens << " prompt tokens (" << reused << " reused), "
                  << stats.generated_tokens << " generated\n"
                  << "Prefill: " << (stats.prefill_ms > 0.0 ? 1000.0 * evaluated / stats.prefill_ms : 0.0)
                  << " tok/s, decode: "
                  << (stats.decode_ms > 0.0 ? 1000.0 * stats.generated_tokens / stats.decode_ms : 0.0) << " tok/s\n";
        KvCacheStats kv{};
        (void)cache->GetKvCacheStats(&kv);
        std::cout << "KV cache: " << kv.current_pos << " of " << kv.max_seq_len << " tokens, "
                  << DataTypeName(kv.k_cache_type) << "/" << DataTypeName(kv.v_cache_type) << ", "
                  << static_cast<double>(kv.allocated_bytes) / (1024.0 * 1024.0) << " MiB\n";
        if (options.speculative.drafter != nullptr) {
          std::cout << "Drafts: ";
          PrintDraftStats(draft_stats);
        }
        continue;
      }
      if (line[0] == '/') {
        std::cout << "Unknown command. Use /reset, /stats or /quit.\n";
        continue;
      }
    }

    turns.push_back({ChatRole::User, line, {}});
    KvCacheStats kv{};
    (void)cache->GetKvCacheStats(&kv);
    std::vector<int32_t> tokens;
    std::string error;
    xpcom::Result hr = FormatToFit(model, options, kv.max_seq_len, turns, tokens, error);
    if (xpcom::Failed(hr)) {
      std::cerr << "Cannot format the conversation: " << (error.empty() ? xpcom::ResultToString(hr) : error.c_str())
                << ". Try --chat-template or --chat-template-file.\n";
      return 1;
    }

    std::string reply;
    GenerationExParams gen = options.gen;
    gen.context_shift = 1;
    gen.context_keep = TokensToKeep(model, options, turns, tokens);
    // Splits the reasoning off. The parser works on whole tokens, so it cannot tell where a stop string starts.
    ChatReplyParams reply_params{};
    reply_params.template_source = options.template_source;
    reply_params.prompt_tokens = Int32Slice(tokens.data(), tokens.size());
    xpcom::ComPtr<IChatReplyParser> parser;
    if (options.stops.empty()) parser = sdk::CreateReplyParser(model, reply_params, &hr);
    if (xpcom::Failed(hr)) {
      std::cerr << "Cannot read replies: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }
    ReplyPrinter printer(dim);
    hr = Generate(
        ctx, tokens, gen, options.speculative,
        [&](int32_t id, xpcom::StringView piece) {
          if (!parser) {
            std::cout << piece.ToStd() << std::flush;
            return;
          }
          xpcom::ComPtr<xpcom::IBuffer> delta;
          if (id >= 0) (void)parser->AddTokens(Int32Slice(&id, 1), delta.Put());
          printer.Print(delta.Get());
        },
        reply, stats, draft_stats);
    std::string message;
    if (parser) {
      xpcom::ComPtr<xpcom::IBuffer> delta;
      xpcom::ComPtr<xpcom::IBuffer> whole;
      if (xpcom::Succeeded(parser->Finish(delta.Put(), whole.Put()))) {
        printer.Print(delta.Get());
        message = whole->ToString();
        reply = sdk::GetJsonString(message, "content");
      }
      printer.Close();
    }
    std::cout << "\n";
    if (hr == xpcom::Result::ErrOutOfRange) {
      std::cerr << "This message does not fit in the context. Use a shorter one, or a larger --ctx-len.\n";
      if (single_prompt != nullptr) return 1;
      turns.pop_back();
      continue;
    }
    if (hr == xpcom::Result::ErrNotImplemented && options.speculative.drafter != nullptr) {
      std::cerr << kCannotDraft;
      return 1;
    }
    if (xpcom::Failed(hr)) {
      std::cerr << "Generation failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }
    (void)cache->GetKvCacheStats(&kv);
    reused = kv.last_reused_tokens;
    if (single_prompt != nullptr) return 0;
    turns.push_back({ChatRole::Assistant, reply, message});
  }
}

int RunQnnDemo(litenpu::BackendKind backend_kind, litenpu::HexagonPowerMode power) {
  using namespace litenpu;

  {
    xpcom::Result hr = xpcom::Result::Ok;
    auto rt = sdk::AcquireRuntime(&hr);
    if (!rt) {
      std::cerr << "Failed to acquire runtime: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    if (backend_kind == BackendKind::HexagonHtp) {
      hr = rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
      if (xpcom::Failed(hr)) {
        std::cerr << "Failed to load Hexagon plugin: " << xpcom::ResultToString(hr) << "\n";
        return 1;
      }
    }

    auto qnn = sdk::AcquireQnnBackend(rt.Get(), backend_kind, &hr);
    if (!qnn) {
      std::cerr << "Failed to query IQnnBackend: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    hr = qnn->LoadOpPackagePlugin(LITENPU_SAMPLE_QHPI_PKG_PATH, {});
    if (xpcom::Failed(hr)) {
      std::cerr << "Failed to load QHPI op package: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    DeviceConfig dcfg{};
    dcfg.transport = HexagonTransportMode::Auto;
    dcfg.power_mode = power;
    auto dev = sdk::CreateDevice(rt.Get(), backend_kind, dcfg, &hr);
    if (!dev) {
      std::cerr << "Failed to create device: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    DeviceInfo dev_info{};
    (void)dev->GetDeviceInfo(&dev_info);
    std::cout << "=== lite-npu QNN + QHPI Demo ===\n"
              << "  Device: " << dev_info.name << " (arch v" << dev_info.arch_version << ")\n";

    QnnContextConfig ccfg{};
    ccfg.enable_fusion = true;
    ccfg.enable_source_destructive_reuse = true;
    xpcom::ComPtr<IQnnContext> ctx;
    hr = qnn->CreateContext(dev.Get(), ccfg, ctx.Put());
    if (xpcom::Failed(hr)) {
      std::cerr << "CreateContext failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    xpcom::ComPtr<IQnnProfile> profile;
    (void)qnn->CreateProfile(QnnProfileLevel::Detailed, profile.Put());

    xpcom::ComPtr<IQnnGraph> graph;
    hr = ctx->CreateGraph("hybrid_qhpi_graph", graph.Put());
    if (xpcom::Failed(hr)) {
      std::cerr << "CreateGraph failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    constexpr uint64_t K = 32;
    constexpr uint64_t R = 4;
    constexpr uint64_t N = 8;

    std::vector<float> x_data(K * R), gamma_data(K, 1.0f), res_data(K * R, 0.25f);
    for (size_t i = 0; i < x_data.size(); ++i) {
      x_data[i] = std::sin(static_cast<float>(i) * 0.13f);
    }

    std::vector<float> w_f32(K * N);
    for (size_t i = 0; i < w_f32.size(); ++i) {
      w_f32[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.5f;
    }
    const uint64_t w_row_bytes = ComputeRowBytes(DataType::Q4_0, K);
    std::vector<uint8_t> w_q4(static_cast<size_t>(w_row_bytes * N));
    for (uint64_t n = 0; n < N; ++n) {
      core::QuantizeRowFromF32(
          DataType::Q4_0, w_f32.data() + n * K, w_q4.data() + n * w_row_bytes, K);
    }

    xpcom::ComPtr<ITensor> t_in, t_gamma, t_norm, t_norm_mul, t_custom, t_res, t_scaled, t_w, t_out;
    (void)graph->CreateTensor("x", QnnTensorRole::AppWrite, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_in.Put());
    (void)graph->CreateTensor("gamma", QnnTensorRole::Static, TensorDesc::Make1D(DataType::F32, K), nullptr,
                              xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(gamma_data.data()), gamma_data.size() * sizeof(float)), t_gamma.Put());
    (void)graph->CreateTensor("res", QnnTensorRole::Static, TensorDesc::Make2D(DataType::F32, K, R), nullptr,
                              xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(res_data.data()), res_data.size() * sizeof(float)), t_res.Put());
    (void)graph->CreateTensor("w_q4", QnnTensorRole::Static, TensorDesc::Make2D(DataType::Q4_0, K, N), nullptr,
                              xpcom::ByteSlice(w_q4.data(), w_q4.size()), t_w.Put());
    (void)graph->CreateTensor("t_norm", QnnTensorRole::Native, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_norm.Put());
    (void)graph->CreateTensor("t_norm_mul", QnnTensorRole::Native, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_norm_mul.Put());
    (void)graph->CreateTensor("t_custom", QnnTensorRole::Native, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_custom.Put());
    (void)graph->CreateTensor("t_scaled", QnnTensorRole::Native, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_scaled.Put());
    (void)graph->CreateTensor("y", QnnTensorRole::AppRead, TensorDesc::Make2D(DataType::F32, N, R), nullptr, {}, t_out.Put());

    // Built-in ops (fused into RmsNormMul on Finalize)
    (void)sdk::AddNode(graph.Get(), "n0", kBuiltinPackageName, "RmsNorm", {QnnParam::F32("eps", 1e-5f)}, {t_in.Get()}, {t_norm.Get()});
    (void)sdk::AddNode(graph.Get(), "n1", kBuiltinPackageName, "Mul", {}, {t_norm.Get(), t_gamma.Get()}, {t_norm_mul.Get()});
    // Custom QHPI Cooperative HVX op with Precompute + scratch + multi-slice
    (void)sdk::AddNode(graph.Get(), "n2", "acme.hexagon.ops", "FusedRmsNormSiLU", {QnnParam::F32("eps", 1e-5f)}, {t_norm_mul.Get(), t_gamma.Get()}, {t_custom.Get()});
    // Custom QHPI source_destructive op (reuses t_custom buffer in-place!)
    (void)sdk::AddNode(graph.Get(), "n3", "acme.hexagon.ops", "InPlaceResidualScale", {QnnParam::F32("scale", 0.5f)}, {t_custom.Get(), t_res.Get()}, {t_scaled.Get()});
    // Custom QHPI Exclusive HTP macrokernel (acquires SRM HMX lock) over Q4_0 weights
    (void)sdk::AddNode(graph.Get(), "n4", "acme.hexagon.ops", "ExclusiveQuantLinear", {}, {t_w.Get(), t_scaled.Get()}, {t_out.Get()});

    hr = graph->Finalize(profile.Get());
    if (xpcom::Failed(hr)) {
      std::cerr << "Finalize failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    // Serialize Context Binary & reload into a fresh context!
    xpcom::ComPtr<xpcom::IBuffer> bin;
    hr = ctx->GetBinary(bin.Put());
    if (xpcom::Failed(hr) || !bin) {
      std::cerr << "GetBinary failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }
    std::cout << "  Context Binary: " << bin->Size() << " bytes\n";

    xpcom::ComPtr<IQnnContext> reloaded_ctx;
    hr = qnn->CreateContextFromBinary(dev.Get(), ccfg, bin->AsByteSlice(), reloaded_ctx.Put());
    if (xpcom::Failed(hr) || !reloaded_ctx) {
      std::cerr << "CreateContextFromBinary failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    xpcom::ComPtr<IQnnGraph> reloaded_graph;
    (void)reloaded_ctx->RetrieveGraph("hybrid_qhpi_graph", reloaded_graph.Put());
    xpcom::ComPtr<ITensor> rx, ry;
    (void)reloaded_graph->FindTensor("x", rx.Put());
    (void)reloaded_graph->FindTensor("y", ry.Put());
    (void)rx->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(x_data.data()), x_data.size() * sizeof(float)));

    hr = sdk::ExecuteGraph(reloaded_graph.Get(), {}, profile.Get());
    if (xpcom::Failed(hr)) {
      std::cerr << "Execute failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    std::vector<float> y_out(N * R, 0.0f);
    (void)ry->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(y_out.data()), y_out.size() * sizeof(float)));
    std::cout << "  Output[0..3]:   " << y_out[0] << ", " << y_out[1] << ", " << y_out[2] << ", " << y_out[3] << "\n";

    QnnProfileSummary sum{};
    (void)profile->GetSummary(&sum);
    std::cout << "=== QNN Profile Summary ===\n"
              << "  Finalize / Execute: " << sum.finalize_usec << " us / " << sum.total_execute_usec << " us\n"
              << "  Fused ops:          " << sum.fused_ops << "\n"
              << "  In-place reused:    " << sum.inplace_reused_tensors << "\n"
              << "  HTP batches:        " << sum.htp_batch_invocations << "\n"
              << "  Custom QHPI calls:  " << sum.custom_kernel_invocations << "\n"
              << "  Total cycles:       " << sum.total_cycles << "\n";

    uint32_t ev_count = 0;
    (void)profile->GetEventCount(&ev_count);
    for (uint32_t i = 0; i < ev_count; ++i) {
      QnnProfileEvent ev{};
      (void)profile->GetEventAt(i, &ev);
      std::cout << "    [" << ProfileKindName(ev.kind) << "] " << ev.label
                << " (" << ev.duration_usec << " us, cycles=" << ev.estimated_cycles
                << ", slices=" << ev.slice_count
                << (ev.used_inplace_buffer ? ", in-place" : "") << ")\n";
    }

    if (auto hex = sdk::AsHexagonDevice(dev.Get())) {
      HexagonTelemetry tel{};
      if (xpcom::Succeeded(hex->GetTelemetry(&tel))) {
        std::cout << "=== Hexagon Telemetry ===\n"
                  << "  Total ops:        " << tel.total_ops_executed
                  << " (fused=" << tel.total_ops_fused
                  << ", HMX=" << tel.total_hmx_ops
                  << ", HVX=" << tel.total_hvx_ops << ")\n"
                  << "  Total DSP cycles: " << tel.total_dsp_cycles << "\n";
      }
    }
  }

  (void)ShutdownRuntime();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace litenpu;

  bool demo_mode = true;
  bool qnn_demo = false;
  BackendKind backend_kind = BackendKind::HexagonHtp;
  std::string model_path;
  std::string prompt = "Hello Qualcomm Hexagon NPU";
  bool has_prompt = false;
  bool chat = false;
  bool has_temp = false;
  uint32_t max_tokens = 0;  // 0 = default
  uint32_t ctx_len = 0;     // 0 = default
  uint32_t num_threads = 0;
  DataType k_type = DataType::F32;
  DataType v_type = DataType::F32;
  DataType quant = DataType::Q4_0;
  HexagonPowerMode power = HexagonPowerMode::Burst;
  std::string prompt_cache;
  std::string draft_path;
  float draft_p_min = 0.0f;
  uint32_t lookup_ngram = 0;
  bool draft_options = false;  // some were given
  ModelLoadExParams load_params{};
  bool small_window_cache = false;
  ChatOptions options;
  options.gen.context_keep = 1;
  SamplerParams& sampling = options.sampling.params;
  bool own_breakers = false;
  bool embedding = false;
  bool rerank = false;
  std::vector<std::string> documents;
  EmbeddingParams embedding_params{};
  std::string embedding_output;
  std::vector<std::string> prompts;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--demo") {
      demo_mode = true;
      continue;
    }
    if (arg == "--qnn-demo") {
      qnn_demo = true;
      continue;
    }
    if (arg == "--no-mmap") {
      load_params.prefer_zero_copy_weights = 0;
      continue;
    }
    if (arg == "--small-window-cache") {
      small_window_cache = true;
      continue;
    }
    if (arg == "--mlock") {
      load_params.lock_memory = 1;
      continue;
    }
    if (arg == "--embedding") {
      embedding = true;
      continue;
    }
    if (arg == "--rerank") {
      rerank = true;
      continue;
    }
    if (arg == "--no-normalize") {
      embedding_params.normalize = 0;
      continue;
    }
    if (arg == "--context-shift") {
      options.gen.context_shift = 1;
      continue;
    }
    if (arg == "--no-thinking") {
      options.thinking = false;
      continue;
    }
    if (arg == "--json-schema-lenient") {
      options.sampling.ignore_schema_keywords = true;
      continue;
    }
    if (arg == "--chat") {
      chat = true;
      continue;
    }
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 0;
    }

    // Everything else takes a value.
    const char* value = (i + 1 < argc) ? argv[++i] : nullptr;
    bool ok = value != nullptr;
    const auto u32 = [&](uint32_t& out) {
      uint64_t v = 0;
      ok = ok && ParseUint(value, std::numeric_limits<uint32_t>::max(), v);
      if (ok) out = static_cast<uint32_t>(v);
    };
    const auto f32 = [&](float& out) { ok = ok && ParseFloat(value, out); };
    const auto text = [&](std::string& out) {
      if (ok) out = value;
    };
    if (arg == "--model") {
      text(model_path);
      demo_mode = false;
    } else if (arg == "--backend") {
      if (ok) backend_kind = (std::strcmp(value, "cpu") == 0) ? BackendKind::Cpu : BackendKind::HexagonHtp;
    } else if (arg == "--prompt") {
      text(prompt);
      has_prompt = true;
      if (ok) prompts.push_back(prompt);
    } else if (arg == "--document") {
      if (ok) documents.emplace_back(value);
    } else if (arg == "--pooling") {
      ok = ok && ParsePooling(value, embedding_params.pooling);
    } else if (arg == "--embd-output") {
      text(embedding_output);
    } else if (arg == "--tokens") {
      u32(max_tokens);
    } else if (arg == "--ctx-len") {
      u32(ctx_len);
    } else if (arg == "--threads") {
      u32(num_threads);
    } else if (arg == "--quant") {
      if (ok) quant = ParseQuantArg(value);
    } else if (arg == "--prompt-cache") {
      text(prompt_cache);
    } else if (arg == "--keep") {
      u32(options.gen.context_keep);
    } else if (arg == "--kv-type") {
      ok = ok && ParseKvType(value, k_type);
      v_type = k_type;
    } else if (arg == "--cache-type-k") {
      ok = ok && ParseKvType(value, k_type);
    } else if (arg == "--cache-type-v") {
      ok = ok && ParseKvType(value, v_type);
    } else if (arg == "--power") {
      if (ok) power = ParsePowerArg(value);
    } else if (arg == "--system") {
      text(options.system);
    } else if (arg == "--chat-template") {
      text(options.format);
    } else if (arg == "--chat-template-file") {
      std::ifstream in(ok ? value : "", std::ios::binary);
      options.template_source.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
      ok = ok && !options.template_source.empty();
    } else if (arg == "--temp") {
      f32(sampling.temperature);
      has_temp = true;
    } else if (arg == "--top-k") {
      u32(sampling.top_k);
    } else if (arg == "--top-p") {
      f32(sampling.top_p);
    } else if (arg == "--min-p") {
      f32(sampling.min_p);
    } else if (arg == "--repeat-penalty") {
      f32(sampling.repeat_penalty);
      ok = ok && sampling.repeat_penalty > 0.0f;
    } else if (arg == "--repeat-last-n") {
      u32(sampling.repeat_last_n);
    } else if (arg == "--freq-penalty") {
      f32(sampling.frequency_penalty);
    } else if (arg == "--pres-penalty") {
      f32(sampling.presence_penalty);
    } else if (arg == "--top-n-sigma") {
      f32(sampling.top_n_sigma);
    } else if (arg == "--typical") {
      f32(sampling.typical_p);
    } else if (arg == "--xtc-probability") {
      f32(sampling.xtc_probability);
    } else if (arg == "--xtc-threshold") {
      f32(sampling.xtc_threshold);
    } else if (arg == "--dynatemp-range") {
      f32(sampling.dynatemp_range);
    } else if (arg == "--dynatemp-exp") {
      f32(sampling.dynatemp_exponent);
    } else if (arg == "--dry-multiplier") {
      f32(sampling.dry_multiplier);
    } else if (arg == "--dry-base") {
      f32(sampling.dry_base);
    } else if (arg == "--dry-allowed-length") {
      u32(sampling.dry_allowed_length);
    } else if (arg == "--dry-penalty-last-n") {
      u32(sampling.dry_last_n);
    } else if (arg == "--dry-sequence-breaker") {
      if (!own_breakers) options.sampling.dry_breakers.clear();
      own_breakers = true;
      if (ok && std::strcmp(value, "none") != 0) options.sampling.dry_breakers.emplace_back(value);
    } else if (arg == "--mirostat") {
      u32(options.sampling.mirostat);
      ok = ok && options.sampling.mirostat <= 2u;
    } else if (arg == "--mirostat-ent") {
      f32(sampling.mirostat_tau);
    } else if (arg == "--mirostat-lr") {
      f32(sampling.mirostat_eta);
    } else if (arg == "--logit-bias") {
      TokenBias bias{};
      ok = ok && ParseLogitBias(value, bias);
      options.sampling.logit_bias.push_back(bias);
    } else if (arg == "--grammar") {
      text(options.sampling.grammar);
      ok = ok && !options.sampling.grammar.empty();
    } else if (arg == "--json-schema") {
      text(options.sampling.json_schema);
      ok = ok && !options.sampling.json_schema.empty();
    } else if (arg == "--grammar-file" || arg == "--json-schema-file") {
      std::string& target = arg == "--grammar-file" ? options.sampling.grammar : options.sampling.json_schema;
      std::ifstream in(ok ? value : "", std::ios::binary);
      target.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
      ok = ok && !target.empty();
    } else if (arg == "--samplers") {
      ok = ok && ParseSamplerOrder(value, options.sampling.order);
    } else if (arg == "--seed") {
      u32(sampling.seed);
    } else if (arg == "--draft-model") {
      text(draft_path);
      ok = ok && !draft_path.empty();
    } else if (arg == "--lookup-ngram") {
      u32(lookup_ngram);
      ok = ok && lookup_ngram != 0u;
    } else if (arg == "--draft-max") {
      u32(options.speculative.draft_max);
      draft_options = true;
      ok = ok && options.speculative.draft_max != 0u;
    } else if (arg == "--draft-min") {
      u32(options.speculative.draft_min);
      draft_options = true;
    } else if (arg == "--draft-p-min") {
      f32(draft_p_min);
      draft_options = true;
      ok = ok && draft_p_min >= 0.0f && draft_p_min <= 1.0f;
    } else if (arg == "--stop") {
      ok = ok && *value != '\0';
      if (ok) options.stops.emplace_back(value);
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      PrintUsage(argv[0]);
      return 2;
    }
    if (!ok) {
      std::cerr << "Missing or invalid value for " << arg << "\n";
      return 2;
    }
  }
  const bool drafts = !draft_path.empty() || lookup_ngram != 0u;
  if (!draft_path.empty() && lookup_ngram != 0u) {
    std::cerr << "Use either --draft-model or --lookup-ngram.\n";
    return 2;
  }
  if (draft_options && !drafts) {
    std::cerr << "--draft-max, --draft-min and --draft-p-min need --draft-model or --lookup-ngram.\n";
    return 2;
  }
  if (draft_p_min > 0.0f && draft_path.empty()) {
    std::cerr << "--draft-p-min needs --draft-model.\n";
    return 2;
  }
  if (options.speculative.draft_min > options.speculative.draft_max) {
    std::cerr << "--draft-min must not be larger than --draft-max.\n";
    return 2;
  }
  if (max_tokens == 0) max_tokens = chat ? 512 : 16;
  if (rerank && (documents.empty() || !has_prompt)) {
    std::cerr << "--rerank needs --prompt and at least one --document.\n";
    return 1;
  }
  if (ctx_len == 0 && !embedding && !rerank) ctx_len = chat ? 2048 : 256;
  if (chat && !has_temp) sampling.temperature = 0.7f;
  options.gen.max_new_tokens = max_tokens;
  const std::vector<xpcom::StringView> stop_views(options.stops.begin(), options.stops.end());
  options.gen.stop_strings = StringViewSlice(stop_views.data(), stop_views.size());

  if (qnn_demo) {
    return RunQnnDemo(backend_kind, power);
  }

  {
    xpcom::Result hr = xpcom::Result::Ok;
    auto rt = sdk::AcquireRuntime(&hr);
    if (!rt) {
      std::cerr << "Failed to initialize lite-npu runtime: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    if (backend_kind == BackendKind::HexagonHtp) {
      hr = rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
      if (xpcom::Failed(hr)) {
        std::cerr << "Warning: failed to load Hexagon plugin (" << xpcom::ResultToString(hr)
                  << "), falling back to CPU.\n";
      }
    }

    DeviceConfig cfg{};
    cfg.transport = HexagonTransportMode::Auto;
    cfg.power_mode = power;
    cfg.enable_fusion = true;
    cfg.enable_hmx = true;
    cfg.enable_weight_tiling = true;
    cfg.hvx_threads = num_threads;

    auto dev = sdk::CreateDevice(rt.Get(), backend_kind, cfg, &hr);
    if (!dev && backend_kind == BackendKind::HexagonHtp) {
      dev = sdk::CreateBestDevice(rt.Get(), cfg, &hr);
    }
    if (!dev) {
      std::cerr << "Failed to create device: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    DeviceInfo dev_info{};
    (void)dev->GetDeviceInfo(&dev_info);
    std::cout << "=== lite-npu Device ===\n"
              << "  Name:      " << dev_info.name << "\n";
    if (dev_info.kind != BackendKind::Cpu) {
      std::cout << "  Arch:      Hexagon v" << dev_info.arch_version
                << " (HVX=" << dev_info.hvx_count << ", HMX=" << dev_info.hmx_count
                << ", VTCM=" << (dev_info.vtcm_size_bytes / (1024 * 1024)) << " MB)\n";
    }
    if (!dev_info.using_hardware_fastrpc) {
      std::cout << "  Threads:   " << core::ThreadPool::ResolveThreadCount(num_threads) << "\n"
                << "  SIMD:      " << core::ActiveSimdBackendName()
                << (core::Int8ActivationsEnabled() ? " (int8 activations)" : " (F32 activations)") << "\n";
    }
    std::cout
              << "  Transport: " << (dev_info.kind == BackendKind::Cpu
                                         ? "Host CPU"
                                         : (dev_info.using_hardware_fastrpc ? "FastRPC" : "HTP Simulator"))
              << " (zero-copy rpcmem=" << (dev_info.zero_copy_rpcmem ? "yes" : "no") << ")\n";

    std::vector<uint8_t> demo_gguf;
    xpcom::ComPtr<IModel> model;
    if (demo_mode) {
      llm::SyntheticLlamaConfig mcfg{};
      mcfg.weight_type = quant;
      demo_gguf = llm::BuildSyntheticLlamaGguf(mcfg);
      model = sdk::LoadModelFromMemory(
          rt.Get(),
          dev.Get(),
          xpcom::ByteSlice(demo_gguf.data(), demo_gguf.size()),
          {},
          &hr);
    } else {
      model = sdk::LoadModelFromFileEx(rt.Get(), dev.Get(), model_path, load_params, &hr);
      if (hr == xpcom::Result::ErrOutOfMemory && load_params.lock_memory != 0u) {
        std::cerr << "The system may not allow --mlock for this much memory (see 'ulimit -l' on Linux).\n";
      } else if (hr == xpcom::Result::ErrNotImplemented && load_params.lock_memory != 0u) {
        std::cerr << "--mlock only works with --backend cpu.\n";
      }
    }

    if (!model) {
      std::cerr << "Failed to load GGUF model: " << xpcom::ResultToString(hr) << "\n";
      if (hr == xpcom::Result::ErrNotImplemented) {
        std::cerr << "lite-npu does not support the architecture of this file, one of its settings, or the type of its "
                     "weights (such as i2_s in Microsoft's BitNet files; use TQ1_0 or TQ2_0).\n";
      }
      return 1;
    }

    ModelInfo mi{};
    (void)model->GetModelInfo(&mi);
    std::cout << "=== Model ===\n"
              << "  Name:      " << mi.model_name << " (" << mi.architecture << ")\n"
              << "  Layers:    " << mi.n_layers << ", Emb: " << mi.n_embd
              << ", Heads: " << mi.n_heads << "/" << mi.n_kv_heads
              << ", FFN: " << mi.n_ff << ", Weights: " << DataTypeName(mi.dominant_weight_type)
              << "\n";

    ContextExParams cparams{};
    cparams.max_seq_len = ctx_len;
    cparams.k_cache_type = k_type;
    cparams.v_cache_type = v_type;
    cparams.small_window_cache = small_window_cache ? 1u : 0u;

    if (rerank) return RunRerank(model.Get(), cparams, prompt, documents, embedding_output);
    if (embedding) {
      if (prompts.empty()) prompts.push_back(prompt);
      return RunEmbedding(model.Get(), cparams, prompts, embedding_params, embedding_output);
    }

    if (llm::IsEncoderArchitecture(mi.architecture)) {
      std::cerr << "This model does not write text. Use --embedding or --rerank.\n";
      return 1;
    }

    auto ctx = sdk::CreateContextEx(model.Get(), cparams, &hr);
    if (hr == xpcom::Result::ErrInvalidArg) {
      std::cerr << "This model's head size does not fit the KV cache type. Use --kv-type f16 or f32.\n";
      return 1;
    }
    if (xpcom::Failed(hr) || !ctx) {
      std::cerr << "Failed to create context: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    auto sampler = MakeSampler(model.Get(), options.sampling);
    if (!sampler) return 1;
    options.gen.sampler = sampler.Get();
    xpcom::ComPtr<ISampler> grammar;
    if (!options.sampling.grammar.empty() || !options.sampling.json_schema.empty()) {
      std::string error;
      SamplerParams params{};
      params.grammar = options.sampling.grammar;
      params.json_schema = options.sampling.json_schema;
      params.ignore_unsupported_schema_keywords = options.sampling.ignore_schema_keywords ? 1u : 0u;
      grammar = sdk::CreateGrammar(model.Get(), params, &hr, &error);
      if (!grammar) {
        std::cerr << "Cannot start: " << (error.empty() ? xpcom::ResultToString(hr) : error.c_str()) << "\n";
        return 1;
      }
      options.gen.grammar = grammar.Get();
    }

    xpcom::ComPtr<IDrafter> drafter;
    if (drafts) {
      drafter = MakeDrafter(rt.Get(), dev.Get(), model.Get(), draft_path, load_params, ctx_len, draft_p_min, lookup_ngram);
      if (!drafter) return 1;
      options.speculative.drafter = drafter.Get();
    }

    if (!prompt_cache.empty()) LoadPromptCache(ctx.Get(), prompt_cache);

    if (chat) {
      std::cout << "=== Chat ===\n";
      int rc = RunChat(model.Get(), ctx.Get(), options, has_prompt ? &prompt : nullptr);
      if (rc == 0 && !prompt_cache.empty() && !SavePromptCache(ctx.Get(), prompt_cache)) rc = 1;
      sampler.Reset();
      grammar.Reset();
      drafter.Reset();
      ctx.Reset();
      model.Reset();
      dev.Reset();
      rt.Reset();
      (void)ShutdownRuntime();
      return rc;
    }

    std::vector<int32_t> prompt_tokens;
    hr = sdk::TokenizeToVector(model.Get(), prompt, mi.add_bos_token, prompt_tokens);
    if (xpcom::Failed(hr)) {
      std::cerr << "Tokenization failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    std::cout << "=== Generation Stream ===\nPrompt: \"" << prompt << "\"\nOutput: ";
    std::string generated;
    GenerationStats gstats{};
    SpeculativeStats draft_stats{};
    hr = Generate(
        ctx.Get(),
        prompt_tokens,
        options.gen,
        options.speculative,
        [](int32_t /*id*/, xpcom::StringView piece) {
          std::cout << piece.ToStd() << std::flush;
          return true;
        },
        generated,
        gstats,
        draft_stats);
    std::cout << "\n";

    if (hr == xpcom::Result::ErrNotImplemented && drafts) {
      std::cerr << kCannotDraft;
      return 1;
    }
    if (xpcom::Failed(hr)) {
      std::cerr << "Generation failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    if (!prompt_cache.empty() && !SavePromptCache(ctx.Get(), prompt_cache)) return 1;

    const double prefill_tps =
        (gstats.prefill_ms > 0.0) ? (1000.0 * gstats.prompt_tokens / gstats.prefill_ms) : 0.0;
    const double decode_tps =
        (gstats.decode_ms > 0.0) ? (1000.0 * gstats.generated_tokens / gstats.decode_ms) : 0.0;

    std::cout << "=== Stats ===\n"
              << "  Prompt tokens:    " << gstats.prompt_tokens << "\n"
              << "  Generated tokens: " << gstats.generated_tokens << "\n"
              << "  Prefill / Decode: " << gstats.prefill_ms << " ms (" << prefill_tps
              << " tok/s) / " << gstats.decode_ms << " ms (" << decode_tps << " tok/s)\n"
              << "  NPU opbatches:    " << gstats.npu_opbatches << "\n"
              << "  Fused ops/step:   " << (gstats.npu_opbatches ? gstats.npu_fused_ops / gstats.npu_opbatches : 0) << "\n"
              << "  DSP cycles:       " << gstats.npu_dsp_cycles << "\n";
    if (drafts) {
      std::cout << "  Drafts:           ";
      PrintDraftStats(draft_stats);
    }

    if (auto hex = sdk::AsHexagonDevice(dev.Get())) {
      HexagonTelemetry tel{};
      if (xpcom::Succeeded(hex->GetTelemetry(&tel))) {
        std::cout << "=== Hexagon Telemetry ===\n"
                  << "  rpcmem allocated: " << tel.rpcmem_allocated_bytes << " bytes ("
                  << tel.rpcmem_pinned_buffers << " pinned buffers)\n"
                  << "  Total ops:        " << tel.total_ops_executed
                  << " (fused=" << tel.total_ops_fused
                  << ", HMX=" << tel.total_hmx_ops
                  << ", HVX=" << tel.total_hvx_ops << ")\n"
                  << "  Total DSP cycles: " << tel.total_dsp_cycles << "\n";
      }
    }
  }

  (void)ShutdownRuntime();
  return 0;
}
