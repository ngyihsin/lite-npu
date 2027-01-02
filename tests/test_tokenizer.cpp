// Tests of the tokenizer itself, without a model.
//
// With arguments, compares a vocabulary with the tokens of llama.cpp instead:
//   test_tokenizer <vocabulary.gguf> <texts> <tokens> [--control]
// The files have the format of the .inp and .out files in llama.cpp's models directory. With --control, the names of
// control tokens in the texts become those tokens.

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>

#include "llm/gguf.hpp"
#include "llm/pre_tokenizer.hpp"
#include "llm/tokenizer.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using namespace litenpu::llm;

namespace {

constexpr int32_t kNormal = 1;
constexpr int32_t kUnknown = 2;
constexpr int32_t kControl = 3;
constexpr int32_t kUserDefined = 4;
constexpr int32_t kUnused = 5;
constexpr int32_t kByte = 6;

// Builds the metadata of a byte-level BPE vocabulary. Bytes 33 to 126 come first, each as its own token, then the space
// (U+0120), the newline (U+010A) and the tab (U+0109).
class Vocabulary {
 public:
  explicit Vocabulary(const std::string& pre) {
    for (char c = 33; c < 127; ++c) Add(std::string(1, c));
    Add("\xC4\xA0");
    Add("\xC4\x8A");
    Add("\xC4\x89");
    Set("tokenizer.ggml.model", std::string("gpt2"));
    if (!pre.empty()) Set("tokenizer.ggml.pre", pre);
  }

  int32_t Add(const std::string& text, int32_t type = kNormal) {
    tokens_.push_back(text);
    types_.push_back(type);
    return static_cast<int32_t>(tokens_.size() - 1u);
  }
  void Merge(const std::string& rule) { merges_.push_back(rule); }

  template <typename T>
  void Set(const std::string& key, T value) {
    file_.metadata[key].value = std::move(value);
  }

  bool Load(GgufTokenizer& tokenizer) {
    Set("tokenizer.ggml.tokens", tokens_);
    Set("tokenizer.ggml.token_type", types_);
    Set("tokenizer.ggml.merges", merges_);
    return tokenizer.InitFromGguf(file_);
  }

 private:
  GgufFile file_;
  std::vector<std::string> tokens_;
  std::vector<int32_t> types_;
  std::vector<std::string> merges_;
};

std::string Pieces(const GgufTokenizer& tokenizer, const std::vector<int32_t>& ids) {
  std::string out;
  for (const int32_t id : ids) out += "[" + tokenizer.TokenToPiece(id) + "]";
  return out;
}

const char kText[] =
    "I'LL say iPhone's OK.\r\n\r\n  if(x_1!=22) return//ok;\n/\n\t      y = 1234567.5\302\275 +$3`` Don'T"
    " <|a|> \344\270\255\346\226\207\343\201\202\343\202\253x\343\200\201\342\200\234Hi\342\200\235 "
    "\352\260\200\353\202\230\357\274\201 e\314\201t\303\251 \340\244\225\340\245\215\340\244\267 "
    "\340\270\201\340\271\210\340\270\262 na\303\257ve,  a\342\200\215b \331\241\331\242\331\243\331\244 "
    "IMGIMGABCDZ<sentinel:12>\r z\344\270\255A\357\275\261 12ab  99 b\n\n'sup      ";

// The lengths in bytes of the pieces into which llama.cpp b13800 splits kText.
const struct {
  std::vector<const char*> names;
  std::vector<size_t> lengths;
} kSplits[] = {
    {{"deepseek-coder"},
     {1, 1, 2, 4, 7, 1, 1, 3, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 2, 2, 1, 1, 1, 1, 6, 2, 3, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2, 4, 1, 1, 3, 1, 2, 1, 12, 1, 6, 2, 3, 1, 6, 3, 2, 2, 3, 1, 3, 3, 3, 1, 3, 3,
      3, 7, 1, 1, 2, 3, 1, 1, 2, 2, 2, 2, 12, 1, 8, 1, 1, 1, 1, 1, 2, 3, 4, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 1, 3, 6}},
    {{"deepseek-llm"},
     {1, 1, 2, 4, 7, 1, 1, 3, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 2, 1, 1, 1, 7, 2, 2, 1, 1, 1, 1, 6, 2, 2, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2, 4, 1, 1, 3, 1, 2, 1, 12, 1, 6, 2, 3, 1, 6, 3, 2, 2, 1, 2, 1, 9, 1, 9, 3, 2,
      2, 1, 1, 2, 3, 1, 1, 2, 2, 2, 2, 12, 1, 8, 1, 1, 1, 1, 1, 2, 3, 1, 4, 1, 1, 2, 2, 1, 1, 2, 1, 1, 1, 3, 6}},
    {{"chameleon"},
     {1, 1, 2, 4, 7, 1, 1, 3, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 1, 1, 2, 1, 1, 1, 1, 1, 4, 2, 1,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1, 14, 3, 3, 2, 3, 7, 3, 2,
      2, 3, 4, 3, 3, 4, 3, 3, 7, 1, 2, 1, 3, 1, 1, 2, 2, 2, 2, 1, 11, 1, 8, 1, 1, 1, 1, 1, 9, 1, 1, 1, 2, 2, 1, 1,
      2, 1, 1, 1, 3, 4, 2}},
    {{"default"},
     {1, 1, 2, 4, 7, 1, 1, 3, 1, 5, 3, 1, 1, 1, 1, 2, 2, 1, 7, 2, 2, 1, 1, 1, 7, 2, 1, 1, 1, 3, 3, 1, 1, 3, 1, 2,
      1, 2, 4, 1, 1, 1, 2, 1, 2, 14, 6, 2, 3, 7, 3, 2, 2, 3, 4, 3, 3, 4, 3, 3, 7, 1, 1, 2, 3, 1, 1, 8, 12, 1, 8,
      1, 2, 1, 1, 9, 1, 2, 2, 1, 1, 2, 2, 2, 1, 3, 6}},
    {{"falcon"},
     {1, 1, 2, 4, 7, 1, 1, 3, 1, 5, 3, 1, 1, 1, 1, 2, 2, 1, 7, 2, 2, 1, 1, 1, 7, 2, 1, 1, 1, 3, 3, 1, 1, 3, 1, 2,
      1, 2, 4, 1, 1, 1, 2, 1, 2, 14, 6, 2, 3, 7, 3, 2, 2, 3, 4, 3, 3, 4, 3, 3, 7, 1, 1, 2, 3, 1, 9, 12, 1, 8, 1,
      2, 1, 1, 9, 3, 2, 1, 3, 2, 2, 1, 3, 6}},
    {{"starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", "mellum2"},
     {1, 1, 2, 4, 7, 2, 3, 1, 5, 3, 1, 1, 1, 1, 2, 1, 1, 1, 7, 2, 2, 1, 1, 1, 7, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 2, 3, 1, 2, 4, 1, 1, 3, 1, 2, 14, 6, 2, 3, 7, 3, 2, 2, 3, 4, 3, 3, 4, 3, 3, 7, 1, 1, 2, 3, 1, 1, 2, 2, 2,
      2, 12, 1, 8, 1, 1, 1, 1, 1, 9, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 2, 2, 6}},
    {{"mpt", "gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0", "mellum",
      "modern-bert", "olmo", "jais", "exaone4", "trillion", "granite-docling"},
     {1, 1, 2, 4, 7, 2, 3, 1, 5, 3, 1, 1, 1, 1, 2, 2, 1, 7, 2, 2, 1, 1, 1, 7, 2, 2, 8, 1, 3, 3, 1, 2, 4, 1, 1, 3,
      1, 2, 14, 6, 2, 3, 7, 3, 2, 2, 3, 4, 3, 3, 4, 3, 3, 7, 1, 1, 2, 3, 1, 9, 12, 1, 8, 1, 2, 1, 1, 9, 3, 2, 1,
      3, 2, 1, 1, 2, 2, 6}},
    {{"exaone-moe"},
     {1, 3, 11, 2, 3, 2, 3, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3,
      1, 2, 4, 2, 3, 1, 2, 14, 6, 2, 3, 7, 3, 34, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1, 1, 1, 2, 9, 1, 1, 1, 2, 1,
      1, 1, 1, 2, 2, 2, 2, 6}},
    {{"tekken", "pixtral"},
     {1, 3, 4, 2, 5, 2, 3, 5, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 4, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3,
      1, 2, 4, 2, 3, 1, 2, 14, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1, 1, 1, 2, 5, 4, 1,
      1, 1, 2, 1, 1, 1, 1, 2, 2, 4, 6}},
    {{"tekken-num3"},
     {1, 3, 4, 2, 5, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 4, 6, 2, 2, 1, 1, 3, 3, 1, 3, 3, 1, 2, 4, 2, 3, 1,
      2, 14, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 2, 6, 12, 9, 1, 2, 2, 5, 4, 1, 2, 2, 1, 1, 2, 2, 2, 4, 6}},
    {{"spark2_5"},
     {1, 3, 4, 7, 2, 3, 1, 1, 1, 1, 1, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 1, 1, 1, 1, 6, 2, 2, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 2, 3, 1, 2, 4, 2, 3, 1, 2, 1, 12, 1, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12,
      9, 1, 1, 1, 1, 1, 2, 3, 4, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 4, 6}},
    {{"seed-coder"},
     {1, 3, 4, 7, 2, 3, 1, 4, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 1, 1, 1, 1, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 2, 3, 1, 2, 4, 2, 3, 1, 2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1,
      1, 1, 1, 1, 9, 1, 1, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 6}},
    {{"laguna"},
     {1, 3, 4, 7, 2, 3, 1, 4, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 1, 1, 1, 1, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 2, 3, 1, 2, 4, 2, 3, 1, 2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1,
      1, 1, 2, 9, 1, 1, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 6}},
    {{"qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge", "stablelm2", "megrez", "bailingmoe",
      "bailingmoe2", "llada-moe", "hunyuan", "grok-2", "solar-open"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3,
      1, 2, 4, 2, 3, 1, 2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1, 1, 1, 2,
      9, 1, 1, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 6}},
    {{"ufakzeka"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3,
      1, 2, 4, 2, 3, 1, 2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1, 1, 1, 2,
      9, 1, 1, 1, 2, 1, 1, 1, 1, 2, 2, 4, 6}},
    {{"qwen35", "qwen4"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3,
      1, 2, 4, 2, 3, 1, 2, 14, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1, 1, 1, 2, 9, 1, 1,
      1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 6}},
    {{"jais-2"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 4, 2, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 4, 2, 3,
      1, 2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 9, 1, 2, 2, 1, 1, 2, 2,
      2, 2, 2, 4, 2}},
    {{"afmoe"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 1, 3, 3, 1, 1, 2, 3, 1, 2, 4, 2, 3,
      1, 2, 1, 12, 1, 6, 2, 3, 1, 6, 3, 7, 10, 1, 9, 7, 1, 1, 2, 4, 1, 2, 6, 12, 9, 1, 2, 2, 2, 3, 1, 3, 1, 2, 2,
      2, 2, 2, 2, 4, 6}},
    {{"deepseek-v3", "hunyuan-dense", "hy_v4", "joyai-llm"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 4, 2, 3, 1,
      2, 1, 12, 1, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 2, 3, 4, 1, 2, 2, 2, 2, 2, 2,
      4, 6}},
    {{"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", "lfm2", "dbrx",
      "smaug-bpe", "chatglm-bpe", "glm4", "glm5"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 4, 2, 3, 1,
      2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 9, 1, 2, 2, 1, 1, 2, 2, 2,
      2, 2, 6}},
    {{"bilge"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 4, 2, 3, 1,
      2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 9, 1, 2, 2, 1, 1, 2, 2, 2,
      4, 6}},
    {{"minicpm5"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 4, 2, 3, 1,
      2, 14, 6, 2, 3, 7, 3, 2, 5, 4, 6, 4, 6, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 9, 1, 2, 2, 2, 2, 2, 2, 2,
      2, 6}},
    {{"k2-horizon"},
     {1, 3, 4, 7, 2, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 4, 2, 3, 1,
      2, 14, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 6, 1, 6, 2, 12, 9, 1, 2, 2, 9, 1, 2, 2, 1, 1, 2, 2, 2, 2, 2, 6}},
    {{"youtu"},
     {4, 4, 2, 7, 3, 5, 1, 3, 2, 1, 1, 2, 1, 1, 1, 7, 2, 2, 4, 6, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2,
      6, 3, 1, 2, 1, 12, 1, 6, 2, 3, 1, 6, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 2, 2, 2, 2, 12, 9, 1, 1, 1, 2, 2, 3, 4,
      1, 1, 1, 2, 1, 1, 1, 1, 2, 2, 4, 6}},
    {{"flint"},
     {4, 4, 2, 7, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 6, 3, 1, 2, 1,
      12, 1, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 2, 3, 4, 1, 2, 2, 2, 2, 2, 2, 4, 6}},
    {{"kimi-k2"},
     {4, 4, 2, 7, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 2, 2, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 6, 3, 1, 2, 1,
      6, 7, 6, 2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 2, 3, 4, 1, 2, 2, 1, 1, 2, 2, 2, 4,
      6}},
    {{"tiny_aya", "cohere2moe"},
     {4, 4, 2, 7, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 4, 6, 2, 2, 1, 1, 3, 3, 1, 3, 3, 1, 2, 6, 3, 1, 2, 14, 6,
      2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 2, 6, 12, 9, 1, 2, 2, 5, 4, 1, 2, 2, 2, 2, 2, 2, 4, 6}},
    {{"gpt-4o", "llama4", "kanana2", "talkie", "inkling2", "granite-embed-multi-97m", "minimax-m2"},
     {4, 4, 2, 7, 3, 5, 1, 3, 2, 1, 1, 2, 2, 1, 7, 2, 2, 4, 6, 2, 2, 1, 3, 3, 1, 1, 3, 3, 1, 2, 6, 3, 1, 2, 14, 6,
      2, 3, 7, 3, 7, 10, 10, 7, 1, 1, 2, 4, 1, 6, 2, 12, 9, 1, 2, 2, 5, 4, 1, 2, 2, 1, 1, 2, 2, 2, 4, 6}},
    {{"viking"},
     {4, 4, 9, 3, 6, 3, 1, 2, 1, 1, 1, 1, 1, 1, 12, 1, 1, 7, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2, 6, 2,
      1, 1, 1, 1, 14, 3, 8, 10, 7, 10, 10, 7, 2, 6, 1, 2, 2, 2, 2, 22, 1, 1, 1, 1, 9, 1, 1, 1, 2, 1, 1, 1, 1, 2,
      2, 4, 6}},
    {{"poro-chat", "bloom", "gpt3-finnish"},
     {4, 4, 9, 3, 6, 3, 1, 3, 1, 3, 1, 12, 1, 1, 7, 2, 2, 8, 1, 3, 6, 6, 2, 1, 1, 1, 1, 14, 3, 8, 10, 7, 10, 10,
      7, 2, 6, 9, 25, 1, 9, 5, 1, 3, 2, 2, 4, 6}},
};

}  // namespace

TEST_CASE(PreTokenizersSplitLikeLlamaCpp) {
  for (const auto& split : kSplits) {
    for (const char* name : split.names) {
      const PreTokenizerRules* rules = FindPreTokenizer(name);
      ASSERT_TRUE(rules != nullptr);
      std::vector<size_t> lengths;
      std::string joined;
      for (const std::string_view piece : PreTokenizer(*rules).Split(kText)) {
        lengths.push_back(piece.size());
        joined += piece;
      }
      if (lengths != split.lengths) std::cerr << name << " splits differently\n";
      EXPECT_TRUE(lengths == split.lengths);
      EXPECT_EQ(joined, kText);
    }
  }
  EXPECT_TRUE(FindPreTokenizer("no-such-name") == nullptr);
  EXPECT_TRUE(FindPreTokenizer("") == nullptr);
}

// Text that makes a pattern try many alternatives must not take quadratic time: the 200,000 digits would then need
// billions of steps.
TEST_CASE(PreTokenizersTakeLinearTime) {
  const auto start = std::chrono::steady_clock::now();
  const struct {
    const char* name;
    const char* unit;
    size_t size;
  } cases[] = {{"tekken-num3", "1", 200000}, {"tiny_aya", "1", 200000}, {"afmoe", "1", 200000},
               {"llama3", " ", 50000},       {"llama3", " \n", 50000},  {"exaone-moe", "A ", 50000}};
  for (const auto& c : cases) {
    std::string text;
    while (text.size() < c.size) text += c.unit;
    text += "x";
    size_t total = 0;
    for (const std::string_view piece : PreTokenizer(*FindPreTokenizer(c.name)).Split(text)) total += piece.size();
    EXPECT_EQ(total, text.size());
  }
  EXPECT_TRUE(std::chrono::steady_clock::now() - start < std::chrono::seconds(20));
}

TEST_CASE(InvalidUtf8KeepsItsBytes) {
  const std::string text = "a\xFF\xC3 \xE4\xB8 b\xF0\x9F\x9A";
  for (const char* name : {"llama3", "gpt-2", "tekken", "deepseek-v3"}) {
    std::string joined;
    for (const std::string_view piece : PreTokenizer(*FindPreTokenizer(name)).Split(text)) joined += piece;
    EXPECT_EQ(joined, text);
  }
  EXPECT_TRUE(PreTokenizer(*FindPreTokenizer("llama3")).Split("").empty());
}

TEST_CASE(WholeWordsAreNotMerged) {
  // The merges can only build "ab" and "c", but the vocabulary has "abc".
  for (const bool whole : {true, false}) {
    Vocabulary v(whole ? "tekken" : "gpt-4o");
    v.Add("ab");
    v.Add("abc");
    v.Merge("a b");
    GgufTokenizer t;
    ASSERT_TRUE(v.Load(t));
    EXPECT_EQ(Pieces(t, t.Encode("abc", false)), whole ? "[abc]" : "[ab][c]");
  }
}

TEST_CASE(StartAndEndTokenDefaults) {
  const auto load = [](const char* pre, int add_bos, int add_eos) {
    Vocabulary v(pre);
    if (add_bos >= 0) v.Set("tokenizer.ggml.add_bos_token", add_bos != 0);
    if (add_eos >= 0) v.Set("tokenizer.ggml.add_eos_token", add_eos != 0);
    GgufTokenizer t;
    EXPECT_TRUE(v.Load(t));
    return t;
  };
  EXPECT_TRUE(load("llama3", -1, -1).AddBosByDefault());
  EXPECT_TRUE(load("tekken", -1, -1).AddBosByDefault());
  EXPECT_FALSE(load("qwen2", -1, -1).AddBosByDefault());
  EXPECT_FALSE(load("starcoder", -1, -1).AddBosByDefault());
  EXPECT_FALSE(load("llama3", 0, -1).AddBosByDefault());
  EXPECT_TRUE(load("starcoder", 1, -1).AddBosByDefault());
  EXPECT_FALSE(load("llama3", -1, -1).AddEosByDefault());
  EXPECT_TRUE(load("llama3", -1, 1).AddEosByDefault());

  Vocabulary unknown("no-such-name");
  GgufTokenizer t;
  EXPECT_FALSE(unknown.Load(t));
}

TEST_CASE(SpecialTokensRemoveSpacesBesideThem) {
  const auto load = [](const char* name, const char* pre) {
    Vocabulary v(pre);
    v.Set("general.name", std::string(name));
    v.Add("<s>", kControl);
    v.Add("<|user|>", kControl);
    v.Add("<mask>", kControl);
    v.Add("[MASK]", kControl);
    GgufTokenizer t;
    EXPECT_TRUE(v.Load(t));
    return t;
  };
  const char text[] = "a <|user|> \n\tb <s> c";
  const GgufTokenizer phi = load("Phi-3 Mini", "default");
  EXPECT_EQ(Pieces(phi, phi.Encode(text, false)), "[a][ ][<|user|>][b][ ][<s>][ ][c]");
  EXPECT_EQ(Pieces(phi, phi.Encode("<|user|>  ", false)), "[<|user|>]");
  const GgufTokenizer other = load("Other", "default");
  EXPECT_EQ(Pieces(other, other.Encode(text, false)), "[a][ ][<|user|>][ ][\n][\t][b][ ][<s>][ ][c]");

  const GgufTokenizer jina = load("Jina", "jina-v2-de");
  EXPECT_EQ(Pieces(jina, jina.Encode("a  <mask> b [MASK]", false)), "[a][<mask>][ ][b][ ][[MASK]]");
  EXPECT_EQ(Pieces(jina, jina.Encode("  <mask>", false)), "[<mask>]");
  const GgufTokenizer modern = load("Modern-BERT base", "modern-bert");
  EXPECT_EQ(Pieces(modern, modern.Encode("a [MASK] b", false)), "[a][[MASK]][ ][b]");
}

TEST_CASE(PlainTextNeverBecomesControlTokens) {
  Vocabulary v("gpt-4o");
  v.Add("<unk>", kUnknown);
  v.Add("<|a|>", kControl);
  v.Add("<|b|>", kUserDefined);  // some files give control tokens this type
  v.Add("[EOT]", kNormal);       // or this one
  v.Add("<think>", kUserDefined);
  GgufTokenizer t;
  ASSERT_TRUE(v.Load(t));
  for (const char* name : {"<unk>", "<|a|>", "<|b|>", "[EOT]"}) {
    std::vector<int32_t> plain;
    t.EncodePlainText(name, plain);
    EXPECT_EQ(plain.size(), std::string(name).size());
    EXPECT_EQ(t.Encode(name, false).size(), 1u);
  }
  std::vector<int32_t> plain;
  t.EncodePlainText("<think>", plain);
  EXPECT_EQ(plain.size(), 1u);
}

TEST_CASE(EndOfReplyTokens) {
  const auto ends = [](std::initializer_list<const char*> names, const char* name) {
    Vocabulary v("gpt-4o");
    v.Set("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(v.Add("<|eos|>", kControl)));
    for (const char* n : names) v.Add(n, kControl);
    GgufTokenizer t;
    EXPECT_TRUE(v.Load(t));
    return t.IsEndOfGeneration(t.FindToken(name));
  };
  EXPECT_TRUE(ends({}, "<|eos|>"));
  EXPECT_TRUE(ends({"<|eom_id|>"}, "<|eom_id|>"));
  EXPECT_FALSE(ends({"<|start|>"}, "<|start|>"));
  EXPECT_TRUE(ends({"<|end|>"}, "<|end|>"));
  EXPECT_FALSE(ends({"<|end|>", "<|return|>", "<|call|>"}, "<|end|>"));
  EXPECT_TRUE(ends({"<|end|>", "<|return|>", "<|call|>"}, "<|return|>"));
  EXPECT_FALSE(ends({"<|end|>", "<|flush|>", "<|calls|>"}, "<|end|>"));
  EXPECT_TRUE(ends({"</s>"}, "</s>"));
  EXPECT_FALSE(ends({"</s>", "<|tool_response>"}, "</s>"));
  EXPECT_FALSE(ends({"</s>", "<rfl:parameter name=\""}, "</s>"));
  for (const char* name : {"<|fim_pad|>", "<|repo_name|>", "<reponame>", "<|file_sep|>", "[PAD]"}) EXPECT_TRUE(ends({name}, name));
  for (const char* name : {"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|user|>"}) EXPECT_FALSE(ends({name}, name));

  // Only the key says what this token is for.
  Vocabulary v("gpt-4o");
  v.Set("tokenizer.ggml.eom_token_id", static_cast<uint32_t>(v.Add("<|more|>", kControl)));
  GgufTokenizer t;
  ASSERT_TRUE(v.Load(t));
  EXPECT_TRUE(t.IsEndOfGeneration(t.FindToken("<|more|>")));
  Vocabulary flint("flint");
  flint.Add("<|user|>", kControl);
  ASSERT_TRUE(flint.Load(t));
  EXPECT_TRUE(t.IsEndOfGeneration(t.FindToken("<|user|>")));
}

TEST_CASE(SpecialTokens) {
  using Kind = SpecialTokenKind;
  const auto find = [](std::initializer_list<const char*> names, Kind kind, const char* key = nullptr, uint32_t value = 0) {
    Vocabulary v("gpt-4o");
    for (const char* n : names) v.Add(n, kUserDefined);
    if (key != nullptr) v.Set(std::string("tokenizer.ggml.") + key, value);
    GgufTokenizer t;
    EXPECT_TRUE(v.Load(t));
    const int32_t id = t.SpecialId(kind);
    if (kind == Kind::EndOfTurn && id >= 0) EXPECT_TRUE(t.IsEndOfGeneration(id));
    return id < 0 ? std::string() : t.TokenToPiece(id);
  };
  // The first one in a fixed order, wherever it is in the vocabulary.
  EXPECT_EQ(find({"<|endoftext|>", "<|im_end|>"}, Kind::EndOfTurn), "<|im_end|>");
  EXPECT_EQ(find({"<|im_end|>", "<|endoftext|>"}, Kind::EndOfTurn), "<|im_end|>");
  EXPECT_EQ(find({"<|end_of_text|>", "<|eot_id|>"}, Kind::EndOfTurn), "<|eot_id|>");
  EXPECT_EQ(find({"<|end|>", "<|endoftext|>"}, Kind::EndOfTurn), "<|end|>");
  EXPECT_EQ(find({"<|end|>", "<|return|>", "<|call|>"}, Kind::EndOfTurn), "<|return|>");
  for (const char* name : {"<|eot|>", "<|ifm|im_end|>", "[e~["}) {
    EXPECT_EQ(find({"<|end_of_text|>", name}, Kind::EndOfTurn), name);
  }
  EXPECT_EQ(find({"</s>"}, Kind::EndOfTurn), "");
  // A key goes first, if there is such a token.
  EXPECT_EQ(find({"<|im_end|>"}, Kind::EndOfTurn, "eot_token_id", 3), "$");
  EXPECT_EQ(find({"<|im_end|>"}, Kind::EndOfTurn, "eot_token_id", 1000000), "<|im_end|>");
  EXPECT_EQ(find({"<|im_end|>"}, Kind::EndOfTurn, "eot_token_id", 0xFFFFFFFFu), "<|im_end|>");

  EXPECT_EQ(find({"<fim_prefix>"}, Kind::InfillPrefix), "<fim_prefix>");
  EXPECT_EQ(find({"<\xEF\xBD\x9C" "fim\xE2\x96\x81hole\xEF\xBD\x9C>"}, Kind::InfillSuffix),
            "<\xEF\xBD\x9C" "fim\xE2\x96\x81hole\xEF\xBD\x9C>");
  EXPECT_EQ(find({"<\xEF\xBD\x9C" "fim\xE2\x96\x81" "end\xEF\xBD\x9C>"}, Kind::InfillMiddle),
            "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "end\xEF\xBD\x9C>");
  EXPECT_EQ(find({}, Kind::InfillPrefix, "prefix_token_id", 4), "%");
  EXPECT_EQ(find({}, Kind::InfillSuffix, "fim_suf_token_id", 5), "&");
  EXPECT_EQ(find({"<|repo_name|>"}, Kind::InfillRepository), "<|repo_name|>");
  EXPECT_EQ(find({"<|file_sep|>"}, Kind::InfillFile), "<|file_sep|>");
  EXPECT_EQ(find({}, Kind::InfillFile), "");
  EXPECT_EQ(find({}, Kind::Padding, "padding_token_id", 6), "\'");
  EXPECT_EQ(find({}, Kind::Padding), "");
  EXPECT_EQ(find({}, Kind::Separator, "seperator_token_id", 7), "(");

  // Names of control tokens have that type, whatever the file says.
  Vocabulary v("gpt-4o");
  v.Add("<|fim_middle|>", kUserDefined);
  v.Add("<think>", kUserDefined);
  GgufTokenizer t;
  ASSERT_TRUE(v.Load(t));
  EXPECT_TRUE(t.IsHidden(t.FindToken("<|fim_middle|>")));
  EXPECT_FALSE(t.IsHidden(t.FindToken("<think>")));
  EXPECT_FALSE(t.IsHidden(-1));
}

namespace {

struct Piece {
  std::string text;
  float score = 0.0f;
  int32_t type = kNormal;
};

// The metadata of a vocabulary that is no byte-level BPE.
GgufFile MakeFile(const std::string& model, const std::vector<Piece>& pieces) {
  std::vector<std::string> tokens;
  std::vector<float> scores;
  std::vector<int32_t> types;
  for (const Piece& p : pieces) {
    tokens.push_back(p.text);
    scores.push_back(p.score);
    types.push_back(p.type);
  }
  GgufFile file;
  file.metadata["tokenizer.ggml.model"].value = model;
  file.metadata["tokenizer.ggml.tokens"].value = tokens;
  file.metadata["tokenizer.ggml.scores"].value = scores;
  file.metadata["tokenizer.ggml.token_type"].value = types;
  return file;
}

template <typename T>
void Set(GgufFile& file, const std::string& key, T value) {
  file.metadata["tokenizer.ggml." + key].value = std::move(value);
}

std::string Join(const std::vector<int32_t>& ids) {
  std::string out;
  for (const int32_t id : ids) out += (out.empty() ? "" : " ") + std::to_string(id);
  return out;
}

const std::string kSpace = "\xE2\x96\x81";

// The character map of a Unigram vocabulary: every node of the trie gets 256 entries of its own.
std::vector<uint8_t> MakeCharMap(const std::vector<std::pair<std::string, std::string>>& rules) {
  std::vector<uint32_t> entries(512);
  std::string replacements;
  const auto set_base = [&](size_t at, size_t base) { entries[at] |= static_cast<uint32_t>(base ^ at) << 10; };
  set_base(0, 256);
  for (const auto& [from, to] : rules) {
    size_t base = 256;
    for (size_t i = 0; i < from.size(); ++i) {
      const size_t at = base ^ static_cast<uint8_t>(from[i]);
      if (entries[at] == 0u) {
        entries[at] = static_cast<uint8_t>(from[i]);
        set_base(at, entries.size());
        entries.resize(entries.size() + 256u);
      }
      base = entries[at] >> 10 ^ at;
      if (i + 1u < from.size()) continue;
      entries[at] |= 1u << 8;
      entries[base] = 1u << 31 | static_cast<uint32_t>(replacements.size());
      replacements += to + '\0';
    }
  }
  std::vector<uint8_t> out;
  const auto add = [&](uint32_t v) {
    for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<uint8_t>(v >> shift));
  };
  add(static_cast<uint32_t>(entries.size() * 4u));
  for (const uint32_t e : entries) add(e);
  out.insert(out.end(), replacements.begin(), replacements.end());
  return out;
}

GgufFile WordPieceFile() {
  std::vector<Piece> pieces;
  for (const char* text : {"[PAD]", "hello", "world", "un", "a", "!", "+", "\xE4\xB8\xAD", "\xE1\x84\x80", "caf"}) {
    pieces.push_back({text[0] == '[' ? text : kSpace + text, 0.0f, text[0] == '[' ? kControl : kNormal});
  }
  for (const char* text : {"believ", "able", "e", "s", "Hello", "\xC2\xB1"}) pieces.push_back({text});  // from 10 on
  pieces.push_back({kSpace + "Hello"});                                                              // 16
  pieces.push_back({kSpace + "caf\xC3\xA9"});                                                          // 17
  for (const char* text : {"[UNK]", "[CLS]", "[SEP]"}) pieces.push_back({text, 0.0f, kControl});       // 18
  GgufFile file = MakeFile("bert", pieces);
  Set(file, "unknown_token_id", uint32_t{18});
  Set(file, "bos_token_id", uint32_t{19});
  Set(file, "seperator_token_id", uint32_t{20});
  Set(file, "eos_token_id", uint32_t{0});  // not what ends a text
  return file;
}

GgufFile UnigramFile() {
  GgufFile file = MakeFile("t5", {{"<pad>", 0, kControl}, {"</s>", 0, kControl}, {"<unk>", 0, kUnknown},
                                  {kSpace, -2}, {"a", -3}, {"b", -3}, {kSpace + "a", -4}, {"ab", -5.5f}, {kSpace + "ab", -9},
                                  {"fi", -4}, {"<extra>", 0, kUserDefined}, {"\xC3\xA9", -6}, {"aba", -20, kUnused}, {"fib", 0, kUserDefined}});
  Set(file, "add_space_prefix", true);
  Set(file, "remove_extra_whitespaces", true);
  Set(file, "precompiled_charsmap", MakeCharMap({{"\xEF\xAC\x81", "fi"}, {"A", "a"}, {"e\xCC\x81", "\xC3\xA9"}, {"\t", " "}}));
  return file;
}

}  // namespace

// The rules of the next five tests are those of llama.cpp. scripts/verify_tokenizers.py compares real vocabularies.
TEST_CASE(WordPieceVocabularies) {
  GgufTokenizer t;
  ASSERT_TRUE(t.InitFromGguf(WordPieceFile()));
  const auto encode = [&](const std::string& text) { return Join(t.Encode(text, false)); };
  EXPECT_EQ(Join(t.Encode("hello", true)), "19 1");
  EXPECT_EQ(t.EosId(), 20);
  EXPECT_TRUE(t.AddBosByDefault() && t.AddEosByDefault());
  EXPECT_EQ(encode("  Hello\tWORLD! "), "1 2 5");
  EXPECT_EQ(encode("unbelievables"), "3 10 11 13");
  EXPECT_EQ(encode("unhappy hello"), "18 1");  // one unknown piece makes the whole word unknown
  EXPECT_EQ(encode("a+a"), "4 6 4");
  EXPECT_EQ(encode("a\xC2\xB1"), "4 15");  // only ASCII symbols are words of their own
  EXPECT_EQ(encode("a\xE4\xB8\xAD" "a"), "4 7 4");
  EXPECT_EQ(encode("caf\xC3\xA9"), "9 12");
  EXPECT_EQ(encode("cafe\xCC\x81"), "9 12");
  EXPECT_EQ(encode("a\xE2\x80\x8D\x01\xFF" "s"), "4 13");  // joiners, control characters and invalid bytes are dropped
  EXPECT_EQ(encode("\xEA\xB0\x80"), "8");
  EXPECT_EQ(encode("[CLS]a[SEP]"), "19 4 20");
  std::vector<int32_t> plain;
  t.EncodePlainText("[CLS]", plain);
  EXPECT_EQ(Join(plain), "18 18 18");
  EXPECT_EQ(encode(""), "");
  const std::vector<int32_t> ids = t.Encode("Hello world!", false);
  EXPECT_EQ(t.Decode(ids.data(), ids.size()), " hello world!");

  GgufFile cased = WordPieceFile();
  Set(cased, "normalizer.lowercase", false);
  ASSERT_TRUE(t.InitFromGguf(cased));
  EXPECT_EQ(encode("Hello caf\xC3\xA9"), "16 17");
  Set(cased, "normalizer.strip_accents", true);
  ASSERT_TRUE(t.InitFromGguf(cased));
  EXPECT_EQ(encode("Hello caf\xC3\xA9"), "16 9 12");
}

TEST_CASE(UnigramVocabularies) {
  GgufTokenizer t;
  ASSERT_TRUE(t.InitFromGguf(UnigramFile()));
  const auto encode = [&](const std::string& text) { return Join(t.Encode(text, false)); };
  EXPECT_TRUE(!t.AddBosByDefault() && t.AddEosByDefault() && t.EosId() == 1);
  EXPECT_EQ(Join(t.Encode("a", true)), "6");         // there is no start token
  EXPECT_EQ(encode("ab"), "6 5");                    // -7, better than -7.5 and -9
  EXPECT_EQ(encode("bab"), "3 5 7");
  EXPECT_EQ(encode("  a   b \t"), "6 3 5");          // spaces are merged
  EXPECT_EQ(encode("A\xEF\xAC\x81" "e\xCC\x81"), "6 9 11");  // the character map
  EXPECT_EQ(encode("\xEF\xAC\x81" "b"), "3 13");      // a user-defined token, once the map is applied
  EXPECT_EQ(encode("axyzb"), "6 2 5");               // unknown characters in a row are one token
  EXPECT_EQ(encode("a<extra>b"), "6 10 3 5");
  EXPECT_EQ(encode("a</s>a"), "6 1 6");
  EXPECT_EQ(encode("a\xFF"), "6 2");
  EXPECT_EQ(encode(" "), "");
  std::vector<int32_t> plain;
  t.EncodePlainText("</s>", plain);
  EXPECT_EQ(Join(plain), "3 2");
  const std::vector<int32_t> ids = t.Encode("a ab", false);
  EXPECT_EQ(t.Decode(ids.data(), ids.size()), "a ab");

  GgufFile file = UnigramFile();
  Set(file, "remove_extra_whitespaces", false);
  ASSERT_TRUE(t.InitFromGguf(file));
  EXPECT_EQ(encode("a  b"), "6 3 3 5");

  // With a token for every byte, unknown characters become bytes.
  std::vector<Piece> pieces = {{"<pad>", 0, kControl}, {"</s>", 0, kControl}, {"<unk>", 0, kUnknown}, {"a", -1}};
  const char* hex = "0123456789ABCDEF";
  for (size_t i = 0; i < 256; ++i) pieces.push_back({std::string("<0x") + hex[i / 16] + hex[i % 16] + ">", 0, kByte});
  ASSERT_TRUE(t.InitFromGguf(MakeFile("t5", pieces)));
  EXPECT_EQ(encode("a\xC3\xA9z"), Join({3, 4 + 0xC3, 4 + 0xA9, 4 + 'z'}));
  EXPECT_EQ(t.TokenToPiece(4 + 'z'), "z");
}

TEST_CASE(RwkvVocabularies) {
  std::vector<Piece> pieces = {{"<s>", 0, kControl}, {"\\x00"}, {"\\n"}, {"\\n\\n"}, {"a"}, {"ab"}, {"abcd"}, {"\\\\"},
                               {"\\xe4\\xb8"}, {"\\xad"}, {"\\'"}, {"b"}, {"c"}, {"\\t", 0, kUnused}};
  GgufFile file = MakeFile("rwkv", pieces);
  Set(file, "bos_token_id", uint32_t{0});
  GgufTokenizer t;
  ASSERT_TRUE(t.InitFromGguf(file));
  EXPECT_FALSE(t.AddBosByDefault() || t.AddEosByDefault());
  const std::string text = std::string("abcabcd\n\n\n\\'\xE4\xB8\xAD", 15) + '\0';
  const std::vector<int32_t> ids = t.Encode(text, false);
  EXPECT_EQ(Join(ids), "5 12 6 3 2 7 10 8 9 1");
  EXPECT_EQ(t.Decode(ids.data(), ids.size()), text);
  EXPECT_EQ(t.TokenToPiece(13), "\t");
  EXPECT_EQ(Join(t.Encode("a<s>b", false)), "4 0 11");
  std::vector<int32_t> plain;
  t.EncodePlainText("a<s>b", plain);
  EXPECT_EQ(Join(plain), "4 11");  // this vocabulary has no other tokens for "<s>"
}

TEST_CASE(CharacterBpeVocabularies) {
  std::vector<Piece> pieces = {{"<pad>", 0, kControl}, {"<bos>", 0, kControl}, {kSpace}, {"a"}, {"b"}, {kSpace + "a"},
                               {kSpace + "ab"}, {"\n"}, {"\n\n"}, {"\n\n\n"}, {"<0xFF>", 0, kByte}, {"<0xC3>", 0, kByte},
                               {"<0xA9>", 0, kByte}};
  GgufFile file = MakeFile("gemma4", pieces);
  Set(file, "bos_token_id", uint32_t{1});
  Set(file, "add_bos_token", false);  // some files say so by mistake
  GgufTokenizer t;
  EXPECT_FALSE(t.InitFromGguf(file));  // no merges
  Set(file, "merges", std::vector<std::string>{kSpace + " a", kSpace + "a b", "\n \n"});
  ASSERT_TRUE(t.InitFromGguf(file));
  const auto encode = [&](const std::string& text) { return Join(t.Encode(text, false)); };
  EXPECT_TRUE(t.AddBosByDefault());
  EXPECT_EQ(Join(t.Encode("ab ab", true)), "1 3 4 6");
  EXPECT_EQ(encode(" a\n\n\n a\n\n\n\nb"), "5 9 5 8 8 4");  // a run of newlines is one token, or else merged
  EXPECT_EQ(encode("\xC3\xA9\xFF"), "11 12 10");
  const std::vector<int32_t> ids = t.Encode(" ab\xC3\xA9\n", false);
  EXPECT_EQ(t.Decode(ids.data(), ids.size()), " ab\xC3\xA9\n");
  Set(file, "metaspace.prepend_scheme", std::string("first"));
  ASSERT_TRUE(t.InitFromGguf(file));
  EXPECT_EQ(encode("a<bos>a"), "5 1 3");
  EXPECT_EQ(encode(" a"), "5");
  EXPECT_EQ(Join(t.Encode("a", true)), "1 5");
}

TEST_CASE(BadVocabulariesAreRejected) {
  GgufTokenizer t;
  const auto loads = [&](const std::string& key, auto value) {
    GgufFile file = UnigramFile();
    Set(file, key, std::move(value));
    return t.InitFromGguf(file);
  };
  using Bytes = std::vector<uint8_t>;
  EXPECT_TRUE(loads("precompiled_charsmap", Bytes{4, 0, 0, 0, 0, 0, 0, 0, 0}));
  EXPECT_FALSE(loads("precompiled_charsmap", Bytes{}));
  EXPECT_FALSE(loads("precompiled_charsmap", Bytes{4, 0, 0, 0, 0, 0, 0, 0}));
  EXPECT_FALSE(loads("precompiled_charsmap", Bytes{3, 0, 0, 0, 0, 0, 0, 0, 0}));
  EXPECT_FALSE(loads("precompiled_charsmap", Bytes{255, 255, 255, 255, 0, 0, 0, 0, 0}));
  EXPECT_FALSE(loads("precompiled_charsmap", Bytes{4, 0, 0, 0, 0, 0, 0, 0, 'x'}));
  Bytes huge = {4, 0, 0, 0, 0, 0, 0, 0};
  huge.resize(5000, 'x');
  huge.push_back(0);
  EXPECT_FALSE(loads("precompiled_charsmap", huge));
  EXPECT_FALSE(loads("scores", std::vector<float>{1.0f}));
  EXPECT_FALSE(loads("normalizer.nfc", true));
  EXPECT_FALSE(loads("tokens", std::vector<std::string>{std::string(5000, 'x')}));

  // Whatever the map holds, reading it stays inside.
  std::vector<uint8_t> map = MakeCharMap({{"ab", "x"}, {"b", "yy"}, {"\xC3\xA9", "e"}});
  uint32_t state = 1;
  const auto random = [&] { return state = state * 1664525u + 1013904223u, state >> 8; };
  const size_t entries = map.size() - 9u;
  for (int i = 0; i < 300; ++i) {
    Bytes broken = map;
    for (int j = 0; j < 200; ++j) broken[4u + random() % entries] = static_cast<uint8_t>(random());
    if (loads("precompiled_charsmap", broken)) t.Encode("ab b\xC3\xA9 abab \xC3\xC3 aab", false);
  }
}

TEST_CASE(OtherVocabulariesTakeLinearTime) {
  GgufFile rwkv = MakeFile("rwkv", {{"a"}, {"aa"}, {"b"}});
  for (const GgufFile& file : {WordPieceFile(), UnigramFile(), rwkv}) {
    GgufTokenizer t;
    ASSERT_TRUE(t.InitFromGguf(file));
    for (const std::string part : {"a", "ab ", " ", "\xC3\xA9", "\xEF\xAC\x81", "un", "\xFF"}) {
      std::string text;
      while (text.size() < 1000000u) text += part;
      const auto start = std::chrono::steady_clock::now();
      t.Encode(text, false);
      const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
      EXPECT_TRUE(seconds.count() < 20.0);
    }
  }
}

TEST_CASE(PairSeparatorOnlyWhenTheFileAsks) {
  // BERT files name the token but turn it off, because the end token is the same one.
  for (const int mode : {0, 1, 2, 3}) {
    GgufFile file = MakeFile("bert", {{"[UNK]", 0, kUnknown}, {"[CLS]", 0, kControl}, {"[SEP]", 0, kControl}, {"a"}});
    if (mode != 3) Set(file, "seperator_token_id", int32_t{2});
    if (mode != 0) Set(file, "add_sep_token", mode != 1);
    GgufTokenizer t;
    ASSERT_TRUE(t.InitFromGguf(file));
    EXPECT_EQ(t.PairSeparatorId(), mode == 2 ? 2 : -1);
  }
}

TEST_CASE(CleanSpacesOnlyWhenTheFileAsks) {
  const std::string text = "It 's a test , he said . \" ' ok ' \" We 're done ! I 'd go .";
  for (const bool clean : {false, true}) {
    Vocabulary v("gpt-2");
    if (clean) v.Set("tokenizer.ggml.clean_spaces", true);
    GgufTokenizer t;
    ASSERT_TRUE(v.Load(t));
    const std::vector<int32_t> ids = t.Encode(text, false);
    EXPECT_EQ(t.Decode(ids.data(), ids.size()),
              clean ? "It's a test, he said. \"'ok'\" We're done! I 'd go." : text);
  }
}

namespace {

std::string ReadFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

bool LoadVocabulary(const char* gguf_path, GgufTokenizer& tokenizer) {
  MappedFile file;
  GgufFile gguf;
  if (xpcom::Succeeded(file.Open(gguf_path)) && ParseGguf(file.Bytes(), gguf) && tokenizer.InitFromGguf(gguf)) return true;
  std::cerr << gguf_path << ": cannot load the tokenizer\n";
  return false;
}

int CompareVocabulary(const char* gguf_path, const char* texts_path, const char* tokens_path, bool control) {
  GgufTokenizer tokenizer;
  if (!LoadVocabulary(gguf_path, tokenizer)) return 1;
  const std::string texts = ReadFile(texts_path);
  std::istringstream lines(ReadFile(tokens_path));
  const std::string separator = "\n__ggml_vocab_test__\n";
  size_t compared = 0;
  size_t different = 0;
  for (size_t pos = 0; pos < texts.size();) {
    const size_t end = std::min(texts.find(separator, pos), texts.size());
    const std::string text = texts.substr(pos, end - pos);
    pos = end + separator.size();
    std::string line;
    if (!std::getline(lines, line)) {
      std::cerr << tokens_path << ": has fewer lines than there are texts\n";
      return 1;
    }
    std::istringstream numbers(line);
    const std::vector<int32_t> expected{std::istream_iterator<int32_t>(numbers), {}};
    std::vector<int32_t> tokens;
    if (control) {
      tokens = tokenizer.Encode(text, false);
    } else {
      tokenizer.EncodePlainText(text, tokens);
    }
    ++compared;
    if (tokens == expected) continue;
    ++different;
    const size_t at = static_cast<size_t>(
        std::mismatch(tokens.begin(), tokens.end(), expected.begin(), expected.end()).first - tokens.begin());
    std::cerr << gguf_path << ": text " << compared << " differs from token " << at << " on, after \""
              << tokenizer.Decode(tokens.data(), at).substr(tokenizer.Decode(tokens.data(), at).size() / 2u)
              << "\"\n  lite-npu:";
    for (size_t i = at; i < std::min(at + 8u, tokens.size()); ++i) std::cerr << ' ' << tokens[i];
    std::cerr << "\n  expected:";
    for (size_t i = at; i < std::min(at + 8u, expected.size()); ++i) std::cerr << ' ' << expected[i];
    std::cerr << "\n";
  }
  std::cout << gguf_path << ": " << compared - different << "/" << compared << " texts have identical tokens\n";
  return different == 0u && compared > 0u ? 0 : 1;
}

}  // namespace

// The special tokens of a vocabulary, for scripts/verify_tokenizers.py.
int PrintSpecialTokens(const char* gguf_path) {
  GgufTokenizer t;
  if (!LoadVocabulary(gguf_path, t)) return 1;
  const char* names[] = {"BOS", "EOS", "EOT", "SEP", "PAD", "FIM PRE", "FIM SUF", "FIM MID", "FIM REP", "FIM SEP"};
  for (uint32_t i = 0; i < 10u; ++i) {
    const int32_t id = t.SpecialId(static_cast<SpecialTokenKind>(i));
    if (id >= 0) std::cout << names[i] << ' ' << id << '\n';
  }
  for (size_t i = 0; i < t.VocabSize(); ++i) {
    if (t.IsEndOfGeneration(static_cast<int32_t>(i))) std::cout << "EOG " << i << '\n';
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--special") return PrintSpecialTokens(argv[2]);
  if (argc == 4 || (argc == 5 && std::string(argv[4]) == "--control")) {
    return CompareVocabulary(argv[1], argv[2], argv[3], argc == 5);
  }
  if (argc != 1) {
    std::cerr << "usage: test_tokenizer [<vocabulary.gguf> <texts> <tokens> [--control]]\n       test_tokenizer --special <vocabulary.gguf>\n";
    return 2;
  }
  return litenpu_test::RunAll("test_tokenizer");
}
