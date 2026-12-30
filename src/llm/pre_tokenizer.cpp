#include "llm/pre_tokenizer.hpp"

#include <algorithm>
#include <cassert>
#include <iterator>
#include <utility>

#include "llm/unicode_tables.hpp"

namespace litenpu::llm {

void DecodeUtf8(std::string_view s, size_t pos, uint32_t& out_cp, size_t& out_len) noexcept {
  const auto byte = [&](size_t i) { return static_cast<uint8_t>(s[pos + i]); };
  const uint32_t first = byte(0);
  const size_t len = first < 0x80u             ? 1u
                     : (first & 0xE0u) == 0xC0u ? 2u
                     : (first & 0xF0u) == 0xE0u ? 3u
                     : (first & 0xF8u) == 0xF0u ? 4u
                                                : 0u;
  out_cp = 0xFFFDu;
  out_len = 1;
  if (len == 0u || pos + len > s.size()) return;
  uint32_t cp = len == 1u ? first : first & (0x7Fu >> len);
  for (size_t i = 1; i < len; ++i) {
    if ((byte(i) & 0xC0u) != 0x80u) return;
    cp = cp << 6 | (byte(i) & 0x3Fu);
  }
  out_cp = cp;
  out_len = len;
}

namespace {

using unicode::CharClass;

constexpr uint32_t Bit(CharClass c) { return 1u << static_cast<uint32_t>(c); }
constexpr uint32_t kHan = 1u << 16;

constexpr uint32_t kNumber = Bit(CharClass::Digit) | Bit(CharClass::OtherNumber);
constexpr uint32_t kLetter =
    Bit(CharClass::Upper) | Bit(CharClass::Lower) | Bit(CharClass::Title) | Bit(CharClass::OtherLetter);
constexpr uint32_t kMark = Bit(CharClass::Mark);
constexpr uint32_t kSpace = Bit(CharClass::Space);

bool IsHan(uint32_t cp) noexcept {
  return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x20000u && cp <= 0x2A6DFu) ||
         (cp >= 0x2A700u && cp <= 0x2EBEFu) || (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x2F800u && cp <= 0x2FA1Fu);
}

uint32_t ClassBits(uint32_t cp) noexcept {
  const auto* it = std::upper_bound(std::begin(unicode::kClassRanges), std::end(unicode::kClassRanges), cp << 4 | 15u);
  return 1u << (*(it - 1) & 15u) | (IsHan(cp) ? kHan : 0u);
}

struct Char {
  uint32_t cp;
  uint32_t bits;
};

struct CharSet {
  std::vector<std::pair<uint32_t, uint32_t>> ranges;  // inclusive
  uint32_t bits = 0;
  bool negated = false;

  bool Has(const Char& c) const noexcept {
    bool in = (c.bits & bits) != 0u;
    for (size_t i = 0; i < ranges.size() && !in; ++i) in = c.cp >= ranges[i].first && c.cp <= ranges[i].second;
    return in != negated;
  }
};

enum class Op : uint8_t {
  Set,        // x: index of the set that the next character must be in
  SetTimes,   // the same for the next y characters
  Match,
  Jump,       // x: target
  Fork,       // x: target to try first, y: target to try if that fails, memo: index among the forks
  Ahead,      // x: start of the lookahead's own code
  NotAhead,
  End,        // $
  WordEdge,   // \b
};

struct Instruction {
  Op op;
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t memo = 0;
};

}  // namespace

struct PreTokenizer::Program {
  std::vector<Instruction> code;
  std::vector<CharSet> sets;
  uint32_t forks = 0;
};

namespace {

// Compiles the parts of the usual regular expression syntax that the patterns below use. The patterns are constants, so
// a mistake in one is a bug: the tests compile all of them.
class Compiler {
 public:
  explicit Compiler(const char* pattern) : p_(pattern) {}

  PreTokenizer::Program Run() {
    const size_t min_length = Alternatives();
    assert(*p_ == '\0' && min_length > 0u);
    (void)min_length;
    Emit(Op::Match);
    // The code of lookaheads follows. They can contain lookaheads themselves.
    for (size_t i = 0; i < aheads_.size(); ++i) {
      out_.code[aheads_[i].first].x = Here();
      p_ = aheads_[i].second;
      Alternatives();
      Emit(Op::Match);
    }
    return std::move(out_);
  }

 private:
  uint32_t Here() const { return static_cast<uint32_t>(out_.code.size()); }

  uint32_t Emit(Op op, uint32_t x = 0, uint32_t y = 0) {
    out_.code.push_back({op, x, y, op == Op::Fork ? out_.forks++ : 0u});
    return Here() - 1u;
  }

  bool Take(std::string_view text) {
    if (std::string_view(p_).substr(0, text.size()) != text) return false;
    p_ += text.size();
    return true;
  }

  // The parsing functions return the smallest number of characters that a match has.
  size_t Alternatives() {
    size_t shortest = SIZE_MAX;
    std::vector<uint32_t> jumps;
    for (;;) {
      const char* start = p_;
      const uint32_t fork = Emit(Op::Fork);
      shortest = std::min(shortest, Sequence());
      if (!Take("|")) {
        // The last alternative needs no fork, so parse it again without one.
        Rewind(fork);
        p_ = start;
        Sequence();
        break;
      }
      jumps.push_back(Emit(Op::Jump));
      out_.code[fork].x = fork + 1u;
      out_.code[fork].y = Here();
    }
    for (const uint32_t jump : jumps) out_.code[jump].x = Here();
    return shortest;
  }

  // Drops the code from an instruction on, so that the pattern can be parsed again.
  void Rewind(uint32_t at) {
    for (uint32_t i = at; i < Here(); ++i) out_.forks -= out_.code[i].op == Op::Fork ? 1u : 0u;
    out_.code.resize(at);
    while (!aheads_.empty() && aheads_.back().first >= at) aheads_.pop_back();
  }

  size_t Sequence() {
    size_t length = 0;
    while (*p_ != '\0' && *p_ != '|' && *p_ != ')') length += Repeated();
    return length;
  }

  size_t Repeated() {
    const char* start = p_;
    const uint32_t code = Here();
    const size_t length = Single();
    uint32_t min = 1;
    uint32_t max = 1;
    if (Take("?")) {
      min = 0;
    } else if (Take("*")) {
      min = 0;
      max = 0;  // no limit
    } else if (Take("+")) {
      max = 0;
    } else if (Take("{")) {
      min = max = Number(10);
      if (Take(",")) max = *p_ == '}' ? 0u : Number(10);
      Take("}");
    } else {
      return length;
    }
    assert(length > 0u);  // a loop over nothing would not end
    const char* end = p_;
    const auto again = [&] {
      p_ = start;
      Single();
    };
    const bool one_set = Here() == code + 1u && out_.code[code].op == Op::Set;
    const uint32_t set = out_.code[code].x;
    Rewind(code);
    if (one_set && min > 1u) {
      Emit(Op::SetTimes, set, min);
    } else {
      for (uint32_t i = 0; i < min; ++i) again();
    }
    if (max == 0u) {
      const uint32_t fork = Emit(Op::Fork);
      again();
      Emit(Op::Jump, fork);
      out_.code[fork].x = fork + 1u;
      out_.code[fork].y = Here();
    } else {
      std::vector<uint32_t> forks;
      for (uint32_t i = min; i < max; ++i) {
        forks.push_back(Emit(Op::Fork));
        again();
      }
      for (const uint32_t fork : forks) {
        out_.code[fork].x = fork + 1u;
        out_.code[fork].y = Here();
      }
    }
    p_ = end;
    return length * min;
  }

  size_t Single() {
    if (Take("(?=") || Take("(?!")) {
      aheads_.emplace_back(Emit(p_[-1] == '=' ? Op::Ahead : Op::NotAhead), p_);
      SkipGroup();
      return 0;
    }
    if (Take("(?i:") || Take("(?:")) {
      const bool outer = std::exchange(any_case_, any_case_ || p_[-2] == 'i');
      const size_t length = Alternatives();
      Take(")");
      any_case_ = outer;
      return length;
    }
    if (Take("$")) return Emit(Op::End), 0;
    if (Take("\\b")) return Emit(Op::WordEdge), 0;
    CharSet set;
    if (Take("[")) {
      set.negated = Take("^");
      while (!Take("]")) AddToSet(set);
    } else {
      AddToSet(set);
    }
    out_.sets.push_back(std::move(set));
    Emit(Op::Set, static_cast<uint32_t>(out_.sets.size() - 1u));
    return 1;
  }

  void SkipGroup() {
    for (int depth = 1; depth > 0; ++p_) {
      assert(*p_ != '\0');
      if (*p_ == '\\') {
        ++p_;
      } else {
        depth += *p_ == '(' ? 1 : *p_ == ')' ? -1 : 0;
      }
    }
  }

  // Adds a character, a range or a class such as \p{L}.
  void AddToSet(CharSet& set) {
    static constexpr struct {
      const char* name;
      uint32_t bits;
    } kClasses[] = {
        {"\\p{L}", kLetter},
        {"\\p{Lu}", Bit(CharClass::Upper)},
        {"\\p{Ll}", Bit(CharClass::Lower)},
        {"\\p{Lt}", Bit(CharClass::Title)},
        {"\\p{Lm}", Bit(CharClass::OtherLetter)},  // Lm and Lo only occur together
        {"\\p{Lo}", Bit(CharClass::OtherLetter)},
        {"\\p{M}", kMark},
        {"\\p{N}", kNumber},
        {"\\p{Nd}", Bit(CharClass::Digit)},
        {"\\p{P}", Bit(CharClass::Punct)},
        {"\\p{S}", Bit(CharClass::Symbol)},
        {"\\p{Han}", kHan},
        {"\\s", kSpace},
    };
    for (const auto& c : kClasses) {
      if (Take(c.name)) {
        set.bits |= c.bits;
        return;
      }
    }
    if (Take("\\S")) {
      set.bits |= ~kSpace & ~kHan;
      return;
    }
    const uint32_t lo = Character();
    uint32_t hi = lo;
    if (p_[0] == '-' && p_[1] != ']' && Take("-")) hi = Character();
    set.ranges.emplace_back(lo, hi);
    if (any_case_ && lo == hi && lo >= 'a' && lo <= 'z') {
      set.ranges.emplace_back(lo - 32u, lo - 32u);
      if (lo == 's') set.ranges.emplace_back(0x17Fu, 0x17Fu);  // the long s
    }
  }

  uint32_t Character() {
    assert(static_cast<uint8_t>(*p_) - 1u < 127u);  // others are written as \x{...}
    if (Take("\\x{")) {
      const uint32_t cp = Number(16);
      Take("}");
      return cp;
    }
    if (Take("\\r")) return '\r';
    if (Take("\\n")) return '\n';
    if (Take("\\t")) return '\t';
    Take("\\");
    return static_cast<uint8_t>(*p_++);
  }

  uint32_t Number(uint32_t base) {
    uint32_t n = 0;
    for (;; ++p_) {
      const uint32_t digit = *p_ >= '0' && *p_ <= '9' ? static_cast<uint32_t>(*p_ - '0')
                             : *p_ >= 'A' && *p_ <= 'F' ? static_cast<uint32_t>(*p_ - 'A' + 10)
                                                        : base;
      if (digit >= base) return n;
      n = n * base + digit;
    }
  }

  const char* p_;
  PreTokenizer::Program out_;
  std::vector<std::pair<uint32_t, const char*>> aheads_;  // instruction, pattern
  bool any_case_ = false;
};

// Finds matches by trying alternatives in order, as Perl does. What follows a fork does not depend on how it was
// reached, so its outcome at each position is remembered, and no fork is tried twice at the same position.
class Matcher {
 public:
  Matcher(const PreTokenizer::Program& program, const Char* chars, size_t length)
      : program_(program), chars_(chars), length_(length), memo_((program.forks * (length + 1u) + 3u) / 4u) {}

  bool Match(size_t pos, size_t& end) { return Run(0, pos, false, end); }

 private:
  enum Outcome : uint8_t { kUnknown = 0, kFails = 1, kMatches = 2 };

  struct Attempt {
    uint32_t fork;
    bool second;
    size_t pos;
  };

  size_t MemoIndex(uint32_t pc, size_t pos) const { return program_.code[pc].memo * (length_ + 1u) + pos; }
  Outcome Known(uint32_t pc, size_t pos) const {
    const size_t i = MemoIndex(pc, pos);
    return static_cast<Outcome>(memo_[i / 4u] >> (i % 4u * 2u) & 3u);
  }
  void Remember(const Attempt& a, Outcome outcome) {
    const size_t i = MemoIndex(a.fork, a.pos);
    memo_[i / 4u] = static_cast<uint8_t>(memo_[i / 4u] | outcome << (i % 4u * 2u));
  }

  bool IsWord(size_t pos) const {
    return pos < length_ && ((chars_[pos].bits & (kLetter | kMark | kNumber)) != 0u || chars_[pos].cp == '_');
  }

  // Runs the code from pc on. For a lookahead only whether there is a match counts. Calls itself once per level of
  // nested lookaheads.
  bool Run(uint32_t pc, size_t pos, bool lookahead, size_t& end) {
    const size_t base = attempts_.size();
    for (;;) {
      const Instruction& in = program_.code[pc];
      bool ok = true;
      switch (in.op) {
        case Op::Set:
          ok = pos < length_ && program_.sets[in.x].Has(chars_[pos]);
          pos += 1u;
          break;
        case Op::SetTimes:
          ok = length_ - pos >= in.y;
          for (size_t i = 0; i < in.y && ok; ++i) ok = program_.sets[in.x].Has(chars_[pos + i]);
          pos += in.y;
          break;
        case Op::Match:
          return Finish(base, pos, lookahead, end);
        case Op::Jump:
          pc = in.x;
          continue;
        case Op::Fork: {
          const Outcome known = Known(pc, pos);
          if (known == kMatches) return Finish(base, pos, lookahead, end);
          if (known == kFails) {
            ok = false;
            break;
          }
          attempts_.push_back({pc, false, pos});
          pc = in.x;
          continue;
        }
        case Op::Ahead:
        case Op::NotAhead: {
          size_t ignored = 0;
          ok = Run(in.x, pos, true, ignored) == (in.op == Op::Ahead);
          break;
        }
        case Op::End:
          ok = pos == length_;
          break;
        case Op::WordEdge:
          ok = (pos > 0u && IsWord(pos - 1u)) != IsWord(pos);
          break;
      }
      if (ok) {
        ++pc;
        continue;
      }
      while (attempts_.size() > base && attempts_.back().second) {
        Remember(attempts_.back(), kFails);
        attempts_.pop_back();
      }
      if (attempts_.size() == base) return false;
      attempts_.back().second = true;
      pc = program_.code[attempts_.back().fork].y;
      pos = attempts_.back().pos;
    }
  }

  bool Finish(size_t base, size_t pos, bool lookahead, size_t& end) {
    if (lookahead) {
      for (size_t i = base; i < attempts_.size(); ++i) Remember(attempts_[i], kMatches);
    }
    attempts_.resize(base);
    end = pos;
    return true;
  }

  const PreTokenizer::Program& program_;
  const Char* chars_;
  size_t length_;
  std::vector<uint8_t> memo_;  // an Outcome in 2 bits, for each fork and position
  std::vector<Attempt> attempts_;
};

// Parts of the patterns.
#define CONTRACTION "'s|'t|'re|'ve|'m|'ll|'d"
#define WORD "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
#define PUNCTUATION " ?[^\\s\\p{L}\\p{N}]+"
#define SPACES "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
#define KANA_AND_HAN "\\x{4E00}-\\x{9FA5}\\x{3040}-\\x{30FF}"
#define UPPER "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]"
#define LOWER "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]"
#define CASED_WORD(suffix) \
  "[^\\r\\n\\p{L}\\p{N}]?" UPPER "*" LOWER "+" suffix "|[^\\r\\n\\p{L}\\p{N}]?" UPPER "+" LOWER "*" suffix
#define CASED_WORD_WITH_CONTRACTION CASED_WORD("(?i:" CONTRACTION ")?")
// Groups of 3 digits, counted from the right.
#define DIGIT_GROUP(digit) digit "{1,3}(?=(?:" digit "{3})*(?!" digit "))"

constexpr const char* kGpt2 = CONTRACTION "| ?\\p{L}+| ?\\p{N}+|" PUNCTUATION "|\\s+(?!\\S)";
constexpr const char* kLlama3 = "(?i:" CONTRACTION ")|" WORD "|\\p{N}{1,3}|" PUNCTUATION "[\\r\\n]*|" SPACES;
constexpr const char* kQwen2 = "(?i:" CONTRACTION ")|" WORD "|\\p{N}|" PUNCTUATION "[\\r\\n]*|" SPACES;
constexpr const char* kNumber1 = "\\p{N}";
constexpr const char* kNumber3 = "\\p{N}{1,3}";
constexpr const char* kKanaAndHan = "[" KANA_AND_HAN "]+";
constexpr const char* kDeepSeek3 =
    "[!-/:-@\\[-`{-~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|" SPACES;
constexpr const char* kDeepSeekScripts = "[\\x{800}-\\x{9FA5}\\x{AC00}-\\x{D7FF}]+";
constexpr const char* kLatinSentence = " ?[^\\s(|.,!?\\x{2026}\\x{3002}\\x{FF0C}\\x{3001}\\x{964}\\x{6D4}\\x{60C})]+";

struct NamedRules {
  std::vector<std::string_view> names;
  PreTokenizerRules rules;
};

// The names and rules are those of llama.cpp (src/llama-vocab.cpp). Left out are names that also need text to be
// normalized, or that belong to tokenizers that are not byte-level BPE.
const std::vector<NamedRules>& AllRules() {
  static const std::vector<NamedRules> all = {
      {{"default"}, {{"[\\p{P}$+<=>^~|]+", kGpt2, "\\p{N}+", "[0-9]{3}"}}},
      {{"gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0", "mellum",
        "modern-bert", "exaone4", "mpt", "olmo", "jais", "trillion", "granite-docling"},
       {{kGpt2}}},
      {{"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", "lfm2"},
       {{kLlama3}, true, true}},
      {{"dbrx", "smaug-bpe", "chatglm-bpe"}, {{kLlama3}}},
      {{"glm4", "glm5"}, {{kLlama3}, true}},
      {{"qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge", "megrez", "stablelm2", "hunyuan", "solar-open",
        "grok-2"},
       {{kQwen2}}},
      {{"starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", "mellum2"},
       {{kNumber1, kGpt2}}},
      {{"falcon"}, {{"[\\p{P}$+<=>^~|`]+", kGpt2, "[0-9]{3}"}}},
      {{"tekken", "pixtral"},
       {{CASED_WORD("") "|\\p{N}|" PUNCTUATION "[\\r\\n/]*|" SPACES}, true, true}},
      {{"tekken-num3"},
       {{CASED_WORD("") "|" DIGIT_GROUP("\\p{N}") "|\\p{N}{1,2}|" PUNCTUATION "[\\r\\n/]*|" SPACES}, true, true}},
      {{"gpt-4o", "llama4", "kanana2", "talkie", "minimax-m2"},
       {{CASED_WORD_WITH_CONTRACTION "|\\p{N}{1,3}|" PUNCTUATION "[\\r\\n/]*|" SPACES}}},
      {{"inkling2", "granite-embed-multi-97m"},
       {{CASED_WORD_WITH_CONTRACTION "|\\p{N}{1,3}|" PUNCTUATION "[\\r\\n/]*|" SPACES}, true}},
      {{"tiny_aya", "cohere2moe"},
       {{"\\p{Nd}{1,3}(?=(?:\\p{Nd}{3})*\\b)",
         CASED_WORD_WITH_CONTRACTION "|\\p{N}{1,3}|" PUNCTUATION "[\\r\\n/]*|" SPACES}}},
      {{"flint"},
       {{kNumber3, kKanaAndHan, CASED_WORD_WITH_CONTRACTION "| ?[\\p{P}\\p{S}]+[\\r\\n]*|" SPACES}}},
      {{"deepseek-llm"},
       {{"[\\r\\n]",
         "\\s?[A-Za-z\\x{B5}\\x{C0}-\\x{D6}\\x{D8}-\\x{F6}\\x{F8}-\\x{1BA}\\x{1BC}-\\x{1BF}\\x{1C4}-\\x{293}"
         "\\x{295}-\\x{2AF}\\x{370}-\\x{373}\\x{376}\\x{377}\\x{37B}-\\x{37D}\\x{37F}\\x{386}\\x{388}-\\x{38A}\\x{38C}"
         "\\x{38E}-\\x{3A1}\\x{3A3}-\\x{3F5}\\x{3F7}-\\x{481}\\x{48A}-\\x{52F}\\x{531}-\\x{556}\\x{10A0}-\\x{10C5}"
         "\\x{13A0}-\\x{13F5}\\x{13F8}-\\x{13FD}\\x{1C90}-\\x{1CBA}\\x{1CBD}-\\x{1CBF}\\x{1D00}-\\x{1D2B}"
         "\\x{1D6B}-\\x{1D77}\\x{1D79}-\\x{1D9A}\\x{1E00}-\\x{1F15}\\x{1F18}-\\x{1F1D}\\x{1F20}-\\x{1F45}"
         "\\x{1F48}-\\x{1F4D}\\x{1F50}-\\x{1F57}\\x{1F59}\\x{1F5B}\\x{1F5D}\\x{1F5F}-\\x{1F7D}\\x{1F80}-\\x{1FB4}"
         "\\x{1FB6}-\\x{1FBC}\\x{1FBE}\\x{1FC2}-\\x{1FC4}\\x{1FC6}-\\x{1FCC}\\x{1FD0}-\\x{1FD3}\\x{1FD6}-\\x{1FDB}"
         "\\x{1FE0}-\\x{1FEC}\\x{1FF2}-\\x{1FF4}\\x{1FF6}-\\x{1FFC}\\x{2102}\\x{2107}\\x{210A}-\\x{2113}\\x{2115}"
         "\\x{2119}-\\x{211D}\\x{2124}\\x{2126}\\x{2128}\\x{212A}-\\x{212D}\\x{212F}-\\x{2134}\\x{2139}"
         "\\x{213C}-\\x{213F}\\x{2145}-\\x{2149}\\x{214E}\\x{2183}\\x{2184}\\x{2C00}-\\x{2C7B}\\x{2C7E}-\\x{2CE4}"
         "\\x{2CEB}-\\x{2CEE}\\x{2CF2}\\x{2CF3}\\x{A640}-\\x{A66D}\\x{A680}-\\x{A69B}\\x{A722}-\\x{A76F}"
         "\\x{A771}-\\x{A787}\\x{A78B}-\\x{A78E}\\x{AB70}-\\x{ABBF}\\x{FB00}-\\x{FB06}\\x{FB13}-\\x{FB17}"
         "\\x{FF21}-\\x{FF3A}\\x{FF41}-\\x{FF5A}\\x{10400}-\\x{1044F}\\x{104B0}-\\x{104D3}\\x{104D8}-\\x{104FB}"
         "\\x{10C80}-\\x{10CB2}\\x{10CC0}-\\x{10CF2}\\x{118A0}-\\x{118DF}\\x{1E900}-\\x{1E943}]+",
         "\\s?[!-/:-~\\x{FF01}-\\x{FF0F}\\x{FF1A}-\\x{FF5E}\\x{2018}-\\x{201F}\\x{3000}-\\x{3002}]+", "\\s+$",
         kDeepSeekScripts, kNumber1}}},
      {{"deepseek-coder"}, {{"[\\r\\n]", "\\s?\\p{L}+", "\\s?\\p{P}+", kDeepSeekScripts, kNumber1}}},
      {{"deepseek-v3", "hunyuan-dense", "joyai-llm", "hy_v4"}, {{kNumber3, kKanaAndHan, kDeepSeek3}}},
      {{"spark2_5"},
       {{kNumber3, kKanaAndHan,
         "[!-/:-@\\[-`{-~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\\r\\n]|"
         "\\s+(?!\\S)|\\s+",
         kNumber1}}},
      {{"youtu"},
       {{"[\\x{1100}-\\x{11FF}\\x{302E}\\x{302F}\\x{3131}-\\x{318E}\\x{3200}-\\x{321E}\\x{3260}-\\x{327E}"
         "\\x{A960}-\\x{A97C}\\x{AC00}-\\x{D7A3}\\x{D7B0}-\\x{D7C6}\\x{D7CB}-\\x{D7FB}\\x{FFA0}-\\x{FFBE}"
         "\\x{FFC2}-\\x{FFC7}\\x{FFCA}-\\x{FFCF}\\x{FFD2}-\\x{FFD7}\\x{FFDA}-\\x{FFDC}]+|"
         "[\\x{FF01}\\x{2026}\\x{201C}\\x{201D}\\x{2018}\\x{2019}\\x{2014}\\x{FF1A}\\x{FF1B}\\x{FF0C}"
         "\\x{3001}-\\x{303F}\\x{FE30}-\\x{FE4F}]+|[\\x{3105}-\\x{312F}]+|[" KANA_AND_HAN "]+",
         CASED_WORD_WITH_CONTRACTION "|\\p{N}|" PUNCTUATION "[\\r\\n/]*|" SPACES},
        true}},
      {{"jais-2"},
       {{"(?i:" CONTRACTION ")|" WORD "|\\p{N}{1,3}|" PUNCTUATION "[\\r\\n]*|\\s*[\\r\\n]+|\\s{512}(?!\\S)|"
         "\\s{256}(?!\\S)|\\s{128}(?!\\S)|\\s{64}(?!\\S)|\\s{32}(?!\\S)|\\s{16}(?!\\S)|\\s{8}(?!\\S)|\\s{4}(?!\\S)|"
         "\\s{1,2}(?!\\S)|\\s"}}},
      {{"bilge"}, {{WORD "|\\p{N}{1,3}|" PUNCTUATION "[\\r\\n]*|" SPACES}}},
      {{"ufakzeka"}, {{WORD "|\\p{N}|" PUNCTUATION "[\\r\\n]*|" SPACES}}},
      {{"qwen35"},
       {{"(?i:" CONTRACTION ")|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
         SPACES}}},
      {{"qwen4"},
       {{"(?i:" CONTRACTION ")|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
         SPACES},
        true}},
      {{"poro-chat", "bloom", "gpt3-finnish"}, {{kLatinSentence}}},
      {{"viking"}, {{kLatinSentence, kNumber1}}},
      {{"chameleon"},
       {{"<sentinel:[0-9]+>", "IMGIMG[A-I]{1,4}Z", "[\\t\\n]|    |  ", kNumber1, "[\\p{P}!-/:-@\\[-`{-~]", kGpt2},
        false,
        true}},
      {{"kimi-k2"},
       {{"\\p{Han}+|[^\\r\\n\\p{L}\\p{N}]?(?:(?!\\p{Han})" UPPER ")*(?:(?!\\p{Han})" LOWER ")+(?i:" CONTRACTION ")?|"
         "[^\\r\\n\\p{L}\\p{N}]?(?:(?!\\p{Han})" UPPER ")+(?:(?!\\p{Han})" LOWER ")*(?i:" CONTRACTION ")?|"
         "\\p{N}{1,3}|" PUNCTUATION "[\\r\\n]*|" SPACES}}},
      {{"bailingmoe", "bailingmoe2", "llada-moe"},
       {{"(?i:'s|'d|'m|'t|'ll|'ve|'re)|" WORD "|\\p{N}|" PUNCTUATION "[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"}}},
      {{"seed-coder"},
       {{"(?i:" CONTRACTION ")|" WORD "|\\p{N}| ?[^\\s\\p{L}\\p{N}\\r\\n]+|" SPACES}}},
      {{"afmoe"},
       {{"\\p{N}+", DIGIT_GROUP("\\p{Nd}"),
         "[\\x{4E00}-\\x{9FFF}\\x{3400}-\\x{4DBF}\\x{F900}-\\x{FAFF}\\x{3040}-\\x{30FF}\\x{FF65}-\\x{FF9F}"
         "\\x{2F00}-\\x{2FDF}]+|[\\x{E00}-\\x{E7F}]+|[\\x{E80}-\\x{EFF}]+|[\\x{1780}-\\x{17FF}]+|"
         "[\\x{1000}-\\x{109F}\\x{AA60}-\\x{AA7F}\\x{A9E0}-\\x{A9FF}]+|[\\x{AC00}-\\x{D7AF}\\x{1100}-\\x{11FF}]+",
         kDeepSeek3}}},
      {{"laguna"}, {{"(?:\\r?\\n)+(?:[^\\r\\n]|\\r(?!\\n))*", kQwen2}}},
      {{"exaone-moe"},
       {{"(?i:" CONTRACTION ")|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}|" PUNCTUATION
         "[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"}}},
      {{"minicpm5"},
       {{kNumber3, "(?i:" CONTRACTION ")|" WORD "|\\p{N}+|" PUNCTUATION "[\\r\\n]*|" SPACES}, true}},
      {{"k2-horizon"},
       {{"(?i:" CONTRACTION ")|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}\\x{200C}\\x{200D}]+|\\p{N}{1,3}|" PUNCTUATION
         "[\\r\\n]*|" SPACES}}},
  };
  return all;
}

#undef CONTRACTION
#undef WORD
#undef PUNCTUATION
#undef SPACES
#undef KANA_AND_HAN
#undef UPPER
#undef LOWER
#undef CASED_WORD
#undef CASED_WORD_WITH_CONTRACTION
#undef DIGIT_GROUP

}  // namespace

const PreTokenizerRules* FindPreTokenizer(std::string_view name) {
  for (const NamedRules& r : AllRules()) {
    if (std::find(r.names.begin(), r.names.end(), name) != r.names.end()) return &r.rules;
  }
  return nullptr;
}

PreTokenizer::PreTokenizer(const PreTokenizerRules& rules) {
  auto programs = std::make_shared<std::vector<Program>>();
  for (const char* pattern : rules.patterns) programs->push_back(Compiler(pattern).Run());
  programs_ = std::move(programs);
}

std::vector<std::string_view> PreTokenizer::Split(std::string_view text) const {
  if (programs_ == nullptr) return {};
  std::vector<Char> chars;
  std::vector<size_t> offsets;  // of the characters in the text
  chars.reserve(text.size());
  offsets.reserve(text.size() + 1u);
  for (size_t pos = 0; pos < text.size();) {
    uint32_t cp = 0;
    size_t len = 0;
    DecodeUtf8(text, pos, cp, len);
    chars.push_back({cp, ClassBits(cp)});
    offsets.push_back(pos);
    pos += len;
  }
  offsets.push_back(text.size());

  std::vector<size_t> ends;  // of the pieces, in characters
  if (!chars.empty()) ends.push_back(chars.size());
  for (const Program& program : *programs_) {
    std::vector<size_t> next;
    size_t start = 0;
    for (const size_t end : ends) {
      Matcher matcher(program, chars.data() + start, end - start);
      size_t gap = 0;
      for (size_t pos = 0; pos < end - start;) {
        size_t match_end = 0;
        if (!matcher.Match(pos, match_end)) {
          ++pos;
          continue;
        }
        if (pos > gap) next.push_back(start + pos);
        next.push_back(start + match_end);
        pos = gap = match_end;
      }
      if (gap < end - start) next.push_back(end);
      start = end;
    }
    ends = std::move(next);
  }

  std::vector<std::string_view> pieces;
  pieces.reserve(ends.size());
  size_t start = 0;
  for (const size_t end : ends) {
    pieces.push_back(text.substr(offsets[start], offsets[end] - offsets[start]));
    start = end;
  }
  return pieces;
}

}  // namespace litenpu::llm
