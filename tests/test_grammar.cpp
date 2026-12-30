// Tests of SamplerKind::Grammar and GenerationExParams::grammar.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using xpcom::Result;

namespace {

constexpr float kInfinity = std::numeric_limits<float>::infinity();

// The vocabulary is <unk>, <s>, </s>, one token per byte, and these.
constexpr int32_t kEnd = 2;
constexpr int32_t kFirstByte = 3;
constexpr int32_t kAb = 259;
constexpr int32_t kAbc = 260;
constexpr int32_t kThink = 262;     // a control token
constexpr int32_t kEndThink = 263;  // a control token
constexpr int32_t kCall = 264;      // an ordinary token
constexpr int32_t kCallEndX = 265;
constexpr int32_t kUnused = 266;
constexpr int32_t kVocabSize = 267;

int32_t Byte(char c) { return kFirstByte + static_cast<uint8_t>(c); }

std::vector<int32_t> Bytes(const std::string& text) {
  std::vector<int32_t> ids;
  for (char c : text) ids.push_back(Byte(c));
  return ids;
}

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
    for (const auto& [name, type] : {std::pair<const char*, int>{"ab", 1}, {"abc", 1}, {"\xC3\xA9", 1}, {"<think>", 3},
                                     {"</think>", 3}, {"<call>", 4}, {"l>x", 1}, {"<pad>", 5}}) {
      cfg.custom_vocab.emplace_back(name);
      cfg.custom_token_types.push_back(type);
    }
    cfg.custom_scores.assign(cfg.custom_vocab.size(), -1.0f);
    cfg.add_space_prefix = false;
    dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
  }

  xpcom::ComPtr<ISampler> Grammar(const std::string& gbnf, const std::vector<std::string>& triggers = {}) {
    std::string error;
    auto grammar = sdk::CreateGrammar(model.Get(), gbnf, nullptr, &error, triggers);
    if (!grammar) std::fprintf(stderr, "%.200s: %s\n", gbnf.c_str(), error.c_str());
    EXPECT_TRUE(grammar != nullptr);
    return grammar;
  }

  std::string ErrorOf(const std::string& gbnf) {
    Result hr = Result::Ok;
    std::string error;
    const auto grammar = sdk::CreateGrammar(model.Get(), gbnf, &hr, &error);
    EXPECT_TRUE(grammar == nullptr);
    EXPECT_EQ(hr, Result::ErrInvalidArg);
    return error;
  }
};

std::vector<bool> Mask(ISampler* grammar) {
  std::vector<TokenCandidate> list;
  for (int32_t id = 0; id < kVocabSize; ++id) list.push_back({id, 1.0f, 0.0f});
  TokenCandidates c{};
  c.data = list.data();
  c.size = list.size();
  EXPECT_EQ(grammar->Apply(&c), Result::Ok);
  EXPECT_EQ(c.size, list.size());
  std::vector<bool> mask;
  for (const TokenCandidate& t : list) mask.push_back(t.logit > -kInfinity);
  return mask;
}

bool Allows(ISampler* grammar, int32_t id) {
  TokenCandidate one{id, 1.0f, 0.0f};
  TokenCandidates c{};
  c.data = &one;
  c.size = 1;
  EXPECT_EQ(grammar->Apply(&c), Result::Ok);
  return one.logit > -kInfinity;
}

// "yes" if the tokens fit from the start and the text can end there, "more" if it can only go on, or "no".
std::string Fits(ISampler* grammar, const std::vector<int32_t>& ids) {
  EXPECT_EQ(grammar->Reset(), Result::Ok);
  for (int32_t id : ids) {
    const bool allowed = Allows(grammar, id);
    EXPECT_EQ(grammar->Accept(id), allowed ? Result::Ok : Result::ErrInvalidArg);
    if (!allowed) return "no";
  }
  return Allows(grammar, kEnd) ? "yes" : "more";
}

struct Example {
  const char* grammar;
  std::vector<std::string> yes;
  std::vector<std::string> more;
  std::vector<std::string> no;
};

const std::vector<Example>& Examples() {
  static const std::vector<Example> examples = {
      {"root ::= \"yes\" | \"no\"", {"yes", "no"}, {"", "y", "n"}, {"x", "yn", "yess"}},
      {"root ::= \"\" | \"a\"", {"", "a"}, {}, {"b", "aa"}},
      {"root ::= \"a\"* \"b\"+ \"c\"?", {"b", "aabbc", "bc"}, {"", "aa"}, {"c", "bcc", "ba"}},
      {"root ::= \"ab\"{2} [0-9]{1,3} \"x\"{2,}", {"abab7xx", "abab123xxxx"}, {"aba", "abab1x"}, {"ababx", "abab1234"}},
      {"root ::= (\"a\" | \"b\" \"c\")* \"d\"", {"d", "abcad"}, {"ab"}, {"ac", "bd"}},
      {"root ::= (\"a\"?)*", {"", "aaaa"}, {}, {"b"}},
      {"root ::= \"x\"{0} \"y\"", {"y"}, {""}, {"x"}},
      {"root ::= (\"a\" root \"b\")?", {"", "ab", "aaabbb"}, {"aab"}, {"b", "abb"}},
      {"root ::= item (\",\" item)*\nitem ::= [a-c]+ | \"(\" root \")\"", {"a,(b,(c)),a"}, {"a,", "((a)"}, {",", "a)"}},
      // The rest of a line may go on in the next one only after ::= and | and in brackets.
      {"# a comment\n\nroot ::= # more\n  a |\n  (\n  \"y\"\n  )\r\na ::= \"x\"\n", {"x", "y"}, {""}, {"xy"}},
      // The last definition of a rule counts.
      {"a ::= \"x\"\nroot ::= a\na ::= \"y\"", {"y"}, {""}, {"x"}},
      {"root ::= \"\\x41\\u00e9\\U0001F600\\t\\r\\n\\\\\\\"\"", {"A\xC3\xA9\xF0\x9F\x98\x80\t\r\n\\\""}, {"A\xC3"}, {"B", "A\xC4"}},
      {"root ::= [^a-c\\]]+", {"d", "\xC3\xA9", "\xF0\x9F\x98\x80"}, {"\xC3", "\xF0\x9F"}, {"a", "]", std::string(1, '\0')}},
      {"root ::= [\\uD800-\\uDFFF] | \"\\uD7FF\"", {"\xED\x9F\xBF"}, {"\xED"}, {"\xED\xA0"}},  // not characters
      {"root ::= [\\uD800-\\uDFFF] | \"x\"", {"x"}, {""}, {"\xED"}},
      {"root ::= [a-]", {"a", "-"}, {""}, {"b"}},
      {"root ::= [-a]", {"a", "-"}, {""}, {"b"}},
      {"root ::= .", {"\n", "\xE4\xB8\x80"}, {"", "\xE4\xB8"}, {"ab", "\xFF", "\x80", "\xC0", "\xED\xA0", "\xF4\x90", "\xE0\x80"}},
      // Only one character that starts with these bytes is left out.
      {"root ::= [^\xC3\xA9]", {"\xC3\xA8"}, {"\xC3"}, {"\xC3\xA9"}},
      {"root ::= [\xC3\xA9-\xC3\xBC\xE4\xB8\x80-\xE9\xBE\xA5]", {"\xC3\xAA", "\xE4\xB8\x81"}, {"\xC3", "\xE5"}, {"\xC4", "\xC3\xA8", "\xEA"}},
  };
  return examples;
}

}  // namespace

TEST_CASE(GrammarsAcceptWhatTheyDescribe) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    for (const Example& e : Examples()) {
      auto grammar = s.Grammar(e.grammar);
      ASSERT_TRUE(grammar != nullptr);
      const auto check = [&](const std::vector<std::string>& texts, const char* expected) {
        for (const std::string& text : texts) {
          const std::string got = Fits(grammar.Get(), Bytes(text));
          if (got != expected) std::fprintf(stderr, "%s with '%s': %s\n", e.grammar, text.c_str(), got.c_str());
          EXPECT_EQ(got, std::string(expected));
        }
      };
      check(e.yes, "yes");
      check(e.more, "more");
      check(e.no, "no");
    }
    // Tokens of several characters.
    auto grammar = s.Grammar("root ::= \"a\" (\"bc\" | \"b\" [x-z])");
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), {kAbc}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {kAb, Byte('y')}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {kAb, kAb}), "no");
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(TheMaskAgreesWithSingleTokens) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    std::vector<std::string> grammars = {"root ::= ([^\"]* | <think> !</think>* </think>)* \"!\"",
                                         "root ::= (!<[3-200]> | [a-m]+)*"};
    for (const Example& e : Examples()) grammars.emplace_back(e.grammar);
    std::mt19937 rng(1);
    for (const std::string& text : grammars) {
      auto grammar = s.Grammar(text);
      ASSERT_TRUE(grammar != nullptr);
      for (int step = 0; step < 30; ++step) {
        const std::vector<bool> mask = Mask(grammar.Get());
        std::vector<int32_t> next;
        for (int32_t id = 0; id < kVocabSize; ++id) {
          EXPECT_EQ(Allows(grammar.Get(), id), static_cast<bool>(mask[static_cast<size_t>(id)]));
          if (mask[static_cast<size_t>(id)] && id != kEnd) next.push_back(id);
        }
        if (next.empty()) break;
        EXPECT_EQ(grammar->Accept(next[rng() % next.size()]), Result::Ok);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GrammarsCanNameTokens) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    auto grammar = s.Grammar("root ::= <think> (!</think>)* </think> [a-z<>]+");
    ASSERT_TRUE(grammar != nullptr);
    std::vector<int32_t> ids = {kThink, Byte('q'), kCall, 1, kEndThink, Byte('a')};
    EXPECT_EQ(Fits(grammar.Get(), ids), "yes");
    // Spelled out, it is not the token. The token never matches as text either.
    EXPECT_EQ(Fits(grammar.Get(), Bytes("<think>")), "no");
    ids.push_back(kThink);
    EXPECT_EQ(Fits(grammar.Get(), ids), "no");
    EXPECT_EQ(Fits(grammar.Get(), {kThink, kUnused}), "no");
    EXPECT_EQ(Fits(grammar.Get(), {kThink, kEnd}), "no");

    grammar = s.Grammar("root ::= <[259-260,264]> \"!\" | \"ab\" \"?\"");
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), {kAbc, Byte('!')}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {kCall, Byte('!')}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {Byte('a'), Byte('b'), Byte('?')}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {kAb, Byte('?')}), "no");  // named, so it does not match as text
    EXPECT_EQ(Fits(grammar.Get(), {Byte('a')}), "more");

    // As a token and as text at once.
    grammar = s.Grammar("root ::= !<[5]> \"x\" | [a] [b] \"y\"");
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), {kAb, Byte('x')}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {kAb, Byte('y')}), "yes");
    for (const char* text : {"root ::= !<[5]> | \"aby\"", "root ::= !<[5]> \"x\" | \"ab\""}) {
      grammar = s.Grammar(text);
      ASSERT_TRUE(grammar != nullptr);
      EXPECT_EQ(Fits(grammar.Get(), {kAb}), "yes");
    }
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(BadGrammarsAreExplained) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    const std::vector<std::pair<std::string, std::string>> examples = {
        {"", "there is no rule named root"},
        {"a ::= \"x\"", "there is no rule named root"},
        {"root ::= b-1", "the rule b-1 is used but not defined"},
        {"root ::= \"a\" (\"b\"\n", "line 2: expected )"},
        {"root ::= \"a\")", "line 1: expected the end of the line"},
        {"root ::= \"a\nb", "line 2: the grammar ends in the middle of a text or character class"},
        {"root ::= [a", "line 1: the grammar ends in the middle of a text or character class"},
        {"root ::= \"\\", "line 1: there is no such escape"},
        {"root ::= \"\\q\"", "line 1: there is no such escape"},
        {"root ::= \"\\u12\"", "line 1: expected 4 hexadecimal digits"},
        {"root ::= \"\\UFFFFFFFF\"", "line 1: there is no such character"},
        {"root ::= \"\xC3\"", "line 1: this is not valid UTF-8"},
        {"root ::= []", "line 1: this character class is empty"},
        {"root ::= [z-a]", "line 1: the end of this range is before its start"},
        {"root ::= *", "line 1: there is nothing to repeat here"},
        {"root ::= \"a\"{3,2}", "line 1: the largest number of repetitions is below the smallest"},
        {"root ::= \"a\"{2", "line 1: expected }"},
        {"root ::= \"a\"{,2}", "line 1: expected a number"},
        {"root ::= \"a\"{99999999999}", "line 1: this number is too large"},
        {"root ::= \"a\"{2000000000}", "line 1: the grammar is too large"},
        {"root ::= \"a\"{0,2000000000}", "line 1: the grammar is too large"},
        {"root = \"a\"", "line 1: expected ::="},
        {"root ::= \"a\"\n| \"b\"", "line 2: expected the name of a rule"},
        {"root ::= <nope>", "line 1: the model has no token <nope>"},
        {"root ::= <nope", "line 1: expected >"},
        {"root ::= <[1,2>", "line 1: expected ]>"},
        {"root ::= <[5-3]>", "line 1: the end of this range is before its start"},
        {"root ::= !\"a\"", "line 1: expected a token such as <think> or <[42]>"},
        {"root ::= root \"a\" | \"b\"", "the rule root starts with itself (left recursion)"},
        {"root ::= \"x\" a\na ::= b? c\nb ::= \"y\"\nc ::= b? b? a \"z\"", "the rule c starts with itself (left recursion)"},
    };
    for (const auto& [grammar, error] : examples) EXPECT_EQ(s.ErrorOf(grammar), "grammar: " + error);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(HostileGrammarsAreHandledQuickly) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    const auto start = std::chrono::steady_clock::now();

    // Deep nesting, in the grammar and in the text. Neither may use up the stack of the thread.
    const std::string open(50000, '(');
    const std::string close(50000, ')');
    auto grammar = s.Grammar("root ::= " + open + "\"a\"" + close);
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), Bytes("a")), "yes");
    grammar = s.Grammar("root ::= \"(\" root \")\" | \"a\"");
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), Bytes(open + "a" + close)), "yes");
    std::string chain = "root ::= r0\n";
    for (int i = 0; i < 50000; ++i) chain += "r" + std::to_string(i) + " ::= r" + std::to_string(i + 1) + "\n";
    grammar = s.Grammar(chain + "r50000 ::= \"a\"");
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), Bytes("a")), "yes");
    EXPECT_TRUE(s.ErrorOf(chain + "r50000 ::= r0 \"a\"").find("left recursion") != std::string::npos);

    // The number of ways doubles with each character. It gives up instead of using all memory.
    grammar = s.Grammar("root ::= \"a\" root \"b\" | \"a\" root \"c\" | \"a\"");
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), Bytes(std::string(100, 'a'))), "no");
    EXPECT_EQ(Fits(grammar.Get(), Bytes("aaabc")), "yes");
    EXPECT_EQ(s.ErrorOf("root ::= (\"a\"? \"b\"?){0,70000} \"c\""), "grammar: there are too many ways to start");

    // A long text that keeps making new stacks.
    grammar = s.Grammar("root ::= (\"(\" [a-z]* root [a-z]* \")\")*");
    ASSERT_TRUE(grammar != nullptr);
    std::string text;
    for (int i = 0; i < 2000; ++i) text += std::string(static_cast<size_t>(i % 40), '(') + std::string(static_cast<size_t>(i % 40), ')');
    EXPECT_EQ(Fits(grammar.Get(), Bytes(text)), "yes");

    // It clears its memory from time to time. That must not change where the text can end.
    grammar = s.Grammar("root ::= nested | \"(\"*\nnested ::= \"(\" nested \")\" | \"a\"");
    ASSERT_TRUE(grammar != nullptr);
    bool can_end = true;
    for (int i = 0; i < 50000; ++i) {
      EXPECT_EQ(grammar->Accept(Byte('(')), Result::Ok);
      can_end = can_end && Allows(grammar.Get(), kEnd);
    }
    EXPECT_TRUE(can_end);
    EXPECT_TRUE(Allows(grammar.Get(), Byte('a')));
    EXPECT_TRUE(std::chrono::steady_clock::now() - start < std::chrono::seconds(30));
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GrammarsCanStartLater) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    auto grammar = s.Grammar("root ::= \"<call>\" [0-9]+ \";\"", {"<call>", "[["});
    ASSERT_TRUE(grammar != nullptr);
    const std::vector<int32_t> free = Bytes("9 <cal <");
    EXPECT_EQ(Fits(grammar.Get(), free), "yes");  // may also end before the trigger
    // In one token, in several, and after the start of a trigger that came to nothing.
    for (const auto& trigger : {std::vector<int32_t>{kCall}, Bytes("<call>"), Bytes("<ca<call>")}) {
      std::vector<int32_t> ids = free;
      ids.insert(ids.end(), trigger.begin(), trigger.end());
      EXPECT_EQ(Fits(grammar.Get(), ids), "more");
      EXPECT_FALSE(Allows(grammar.Get(), Byte('a')));
      EXPECT_EQ(grammar->Accept(Byte('1')), Result::Ok);
      EXPECT_EQ(grammar->Accept(Byte(';')), Result::Ok);
      EXPECT_TRUE(Allows(grammar.Get(), kEnd));
      EXPECT_FALSE(Allows(grammar.Get(), Byte('a')));
    }
    // A token that completes the trigger and goes on with something the grammar does not allow.
    EXPECT_EQ(Fits(grammar.Get(), Bytes("<cal")), "yes");
    EXPECT_FALSE(Allows(grammar.Get(), kCallEndX));
    EXPECT_FALSE(static_cast<bool>(Mask(grammar.Get())[static_cast<size_t>(kCallEndX)]));
    EXPECT_TRUE(static_cast<bool>(Mask(grammar.Get())[static_cast<size_t>(Byte('q'))]));
    EXPECT_EQ(grammar->Accept(kCallEndX), Result::ErrInvalidArg);
    EXPECT_EQ(Fits(grammar.Get(), {Byte('q'), kCallEndX}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), Bytes("[[")), "no");  // the grammar does not start with it
    // A control token is not part of the text, so it interrupts the trigger.
    EXPECT_EQ(Fits(grammar.Get(), {Byte('<'), kThink, Byte('c'), Byte('a'), Byte('l'), Byte('l'), Byte('>'), Byte('z')}), "yes");

    // The trigger can start in the middle of a token.
    grammar = s.Grammar("root ::= \"c\" \"!\"", {"c"});
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), {Byte('x'), kAbc}), "more");
    EXPECT_EQ(Fits(grammar.Get(), {Byte('x'), kAbc, Byte('!')}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {Byte('x'), kAbc, Byte('x')}), "no");

    // Only a part of the token is then left, so it is not the token any more.
    grammar = s.Grammar("root ::= !<[5]> \"?\" | \"c\" \"!\"", {"c"});
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), {kAbc, Byte('!')}), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {kAbc, Byte('?')}), "no");

    // Tokens, also by the name of a control token.
    grammar = s.Grammar("root ::= <think> \"a\"", {"<think>"});
    ASSERT_TRUE(grammar != nullptr);
    EXPECT_EQ(Fits(grammar.Get(), Bytes("<think>b")), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {Byte('b'), kThink}), "more");
    EXPECT_EQ(Fits(grammar.Get(), {Byte('b'), kThink, Byte('b')}), "no");

    auto factory = xpcom::QueryInterface<ISamplerFactoryExt>(s.model.Get());
    ASSERT_TRUE(factory != nullptr);
    SamplerParams p{};
    p.kind = SamplerKind::Grammar;
    p.grammar = "root ::= \"ab\" \"!\"";
    const int32_t tokens[] = {kAb, kVocabSize};
    p.grammar_trigger_tokens = Int32Slice(tokens, 1);
    ASSERT_EQ(factory->CreateSampler(&p, grammar.Put(), nullptr), Result::Ok);
    EXPECT_EQ(Fits(grammar.Get(), Bytes("abab")), "yes");
    EXPECT_EQ(Fits(grammar.Get(), {Byte('x'), kAb}), "more");

    const auto error_of = [&] {
      xpcom::ComPtr<ISampler> sampler;
      xpcom::ComPtr<xpcom::IBuffer> error;
      EXPECT_EQ(factory->CreateSampler(&p, sampler.Put(), error.Put()), Result::ErrInvalidArg);
      return error ? error->ToString() : std::string();
    };
    p.grammar_trigger_tokens = Int32Slice(tokens, 2);
    EXPECT_EQ(error_of(), "grammar_trigger_tokens: there is no token 267");
    p.grammar_trigger_tokens = Int32Slice(nullptr, 1);
    EXPECT_EQ(error_of(), "grammar_trigger_tokens has no data");
    p.grammar_trigger_tokens = {};
    const std::string long_text(1025, 'x');
    const xpcom::StringView words[] = {"", long_text};
    p.grammar_trigger_words = {words, 1};
    EXPECT_EQ(error_of(), "one of the grammar_trigger_words is empty");
    p.grammar_trigger_words = {words + 1, 1};
    EXPECT_EQ(error_of(), "one of the grammar_trigger_words is longer than 1024 bytes");
    p.grammar_trigger_words = {nullptr, 1};
    EXPECT_EQ(error_of(), "grammar_trigger_words has no data");
    const std::vector<xpcom::StringView> many(65, "x");
    p.grammar_trigger_words = {many.data(), many.size()};
    EXPECT_EQ(error_of(), "more than 64 grammar_trigger_words");
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

TEST_CASE(GenerateExFollowsTheGrammar) {
  {
    Session s;
    ASSERT_TRUE(s.model != nullptr);
    xpcom::ComPtr<IInferenceContext> ctx;
    ContextParams cp{};
    cp.max_seq_len = 64;
    ASSERT_EQ(s.model->CreateContext(cp, ctx.Put()), Result::Ok);
    const std::vector<int32_t> prompt = {1, 70, 71, 72};
    std::string text;
    const auto run = [&](GenerationExParams p) {
      text.clear();
      p.max_new_tokens = 40;
      return sdk::GenerateExWithCallback(ctx.Get(), prompt, p, [](int32_t, xpcom::StringView) { return true; }, text);
    };

    auto numbers = s.Grammar("root ::= [0-9]{3} \"-\" [0-9]{2}");
    ASSERT_TRUE(numbers != nullptr);
    auto random = sdk::CreateSamplerChain(s.model.Get(), {[] {
                                            SamplerParams p{};
                                            p.kind = SamplerKind::Distribution;
                                            return p;
                                          }()});
    ASSERT_TRUE(random != nullptr);
    const auto is_number = [&] {
      bool ok = text.size() == 6u && text[3] == '-';
      for (size_t i = 0; ok && i < 6u; ++i) ok = i == 3u || (text[i] >= '0' && text[i] <= '9');
      return ok;
    };
    std::vector<std::string> seen;
    for (const float temperature : {0.0f, 1.0f, 5.0f}) {
      for (ISampler* sampler : {static_cast<ISampler*>(nullptr), static_cast<ISampler*>(random.Get())}) {
        for (const int32_t stop : {-1, 999999}) {
          GenerationExParams p{};
          p.temperature = temperature;
          p.top_k = 0;
          p.top_p = 1.0f;
          p.sampler = sampler;
          p.grammar = numbers.Get();
          p.stop_token_id = stop;  // the text ends where the grammar does, whatever this is
          ASSERT_EQ(run(p), Result::Ok);
          EXPECT_TRUE(is_number());
          const std::string first = text;
          ASSERT_EQ(run(p), Result::Ok);  // starts again from the beginning
          EXPECT_EQ(text, first);
        }
      }
    }

    // Without a rule against it, the grammar changes nothing.
    ASSERT_EQ(run({}), Result::Ok);
    const std::string expected = text;
    auto anything = s.Grammar("root ::= (!<[266]>)*");
    ASSERT_TRUE(anything != nullptr);
    GenerationExParams p{};
    p.grammar = anything.Get();
    ASSERT_EQ(run(p), Result::Ok);
    EXPECT_EQ(text, expected);

    // No token is left.
    auto nothing = s.Grammar("root ::= <[266]>");
    ASSERT_TRUE(nothing != nullptr);
    p.grammar = nothing.Get();
    EXPECT_EQ(run(p), Result::ErrNotFound);

    // A caller that does not know the field yet.
    p.struct_size = static_cast<uint32_t>(offsetof(GenerationExParams, grammar));
    ASSERT_EQ(run(p), Result::Ok);
    EXPECT_EQ(text, expected);

    // The prompt does not have to fit, but a grammar among the samplers gets it.
    p = GenerationExParams{};
    p.sampler = numbers.Get();
    EXPECT_EQ(run(p), Result::ErrInvalidArg);
  }
  EXPECT_EQ(ShutdownRuntime(), Result::Ok);
}

int main() { return litenpu_test::RunAll("test_grammar"); }
