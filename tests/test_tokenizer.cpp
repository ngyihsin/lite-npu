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

int CompareVocabulary(const char* gguf_path, const char* texts_path, const char* tokens_path, bool control) {
  MappedFile file;
  GgufFile gguf;
  GgufTokenizer tokenizer;
  if (xpcom::Failed(file.Open(gguf_path)) || !ParseGguf(file.Bytes(), gguf) ||
      !tokenizer.InitFromGguf(gguf)) {
    std::cerr << gguf_path << ": cannot load the tokenizer\n";
    return 1;
  }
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

int main(int argc, char** argv) {
  if (argc == 4 || (argc == 5 && std::string(argv[4]) == "--control")) {
    return CompareVocabulary(argv[1], argv[2], argv[3], argc == 5);
  }
  if (argc != 1) {
    std::cerr << "usage: test_tokenizer [<vocabulary.gguf> <texts> <tokens> [--control]]\n";
    return 2;
  }
  return litenpu_test::RunAll("test_tokenizer");
}
