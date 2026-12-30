#include "llm/grammar.hpp"

#include <algorithm>
#include <numeric>
#include <optional>

#include "llm/tokenizer.hpp"

namespace litenpu::llm {
namespace {

constexpr uint32_t kLastCharacter = 0x10FFFF;
constexpr size_t kMaxSymbols = 1u << 19;     // in a grammar
constexpr size_t kMaxVisits = 1u << 16;      // of stacks, to find those after one character
constexpr size_t kMaxNodes = 1u << 22;       // in memory
constexpr size_t kMaxTops = 1u << 22;        // in memory
constexpr size_t kMinCompactNodes = 1u << 16;

// Reads one byte of UTF-8. Returns false if it is not valid here. A character is complete if missing is 0.
bool DecodeByte(uint8_t byte, uint32_t& value, uint8_t& missing, uint8_t& low, uint8_t& high) {
  if (missing > 0u) {
    if (byte < low || byte > high) return false;
    value = (value << 6) | (byte & 0x3Fu);
    --missing;
  } else if (byte < 0x80u) {
    value = byte;
  } else if (byte >= 0xC2u && byte <= 0xDFu) {
    value = byte & 0x1Fu;
    missing = 1;
  } else if (byte >= 0xE0u && byte <= 0xEFu) {
    value = byte & 0x0Fu;
    missing = 2;
    low = byte == 0xE0u ? 0xA0 : 0x80;   // not longer than needed
    high = byte == 0xEDu ? 0x9F : 0xBF;  // no surrogates
    return true;
  } else if (byte >= 0xF0u && byte <= 0xF4u) {
    value = byte & 0x07u;
    missing = 3;
    low = byte == 0xF0u ? 0x90 : 0x80;
    high = byte == 0xF4u ? 0x8F : 0xBF;  // not above U+10FFFF
    return true;
  } else {
    return false;
  }
  low = 0x80;
  high = 0xBF;
  return true;
}

using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;

void Normalize(Ranges& ranges) {
  std::sort(ranges.begin(), ranges.end());
  Ranges merged;
  for (const auto& r : ranges) {
    if (!merged.empty() && r.first <= static_cast<uint64_t>(merged.back().second) + 1u) {
      merged.back().second = std::max(merged.back().second, r.second);
    } else {
      merged.push_back(r);
    }
  }
  ranges = std::move(merged);
}

// Everything from first to last that is not in the normalized ranges.
Ranges Invert(const Ranges& ranges, uint32_t first, uint32_t last) {
  Ranges out;
  uint64_t at = first;
  for (const auto& [begin, end] : ranges) {
    if (begin > at) out.emplace_back(static_cast<uint32_t>(at), begin - 1u);
    at = std::max(at, static_cast<uint64_t>(end) + 1u);
  }
  if (at <= last) out.emplace_back(static_cast<uint32_t>(at), last);
  return out;
}

// Whether a range has a value from low to high.
bool Overlaps(const Ranges& ranges, uint32_t low, uint32_t high) {
  const auto it = std::partition_point(ranges.begin(), ranges.end(), [&](const auto& r) { return r.second < low; });
  return it != ranges.end() && it->first <= high;
}

bool IsDigit(char c) { return c >= '0' && c <= '9'; }
bool IsNameChar(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || IsDigit(c) || c == '-'; }

uint64_t Pair(uint32_t a, uint32_t b) { return (static_cast<uint64_t>(a) << 32) | b; }

}  // namespace

GrammarVocab::GrammarVocab(const GgufTokenizer& tokenizer, size_t vocab_size)
    : spans_(vocab_size), flags_(vocab_size, 0u) {
  for (size_t i = 0; i < std::min(vocab_size, tokenizer.VocabSize()); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    const std::string text = tokenizer.TokenToPiece(id, false);
    const bool control = tokenizer.IsControlToken(id);
    if (control) flags_[i] |= kControl;
    if (control || !text.empty()) flags_[i] |= kExists;
    if (tokenizer.IsEndOfGeneration(id)) flags_[i] |= kEndsText;
    if ((flags_[i] & (kControl | kEndsText)) != 0u) continue;
    spans_[i] = {bytes_.size(), text.size()};
    bytes_ += text;
    if (!text.empty()) sorted_.push_back({id, 0u});
  }
  std::sort(sorted_.begin(), sorted_.end(), [&](const Entry& a, const Entry& b) {
    const int order = Text(a.id).compare(Text(b.id));
    return order != 0 ? order < 0 : a.id < b.id;
  });
  for (size_t i = 1; i < sorted_.size(); ++i) {
    const std::string_view a = Text(sorted_[i - 1u].id);
    const std::string_view b = Text(sorted_[i].id);
    const auto end = std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(std::min(a.size(), b.size())), b.begin());
    sorted_[i].common = static_cast<uint32_t>(end.first - a.begin());
  }
}

class GrammarParser {
 public:
  GrammarParser(Grammar& out, std::string_view source, const GgufTokenizer& tokenizer)
      : out_(out), source_(source), tokenizer_(tokenizer) {}

  std::string Run() {
    try {
      SkipSpace(true);
      while (pos_ < source_.size()) ParseRule();
      if (rule_ids_.count("root") == 0u) Fail("there is no rule named root", false);
      out_.root_ = rule_ids_.at("root");
      for (size_t i = 0; i < rules_.size(); ++i) {
        if (rules_[i].alternatives.empty()) {
          Fail("the rule " + rules_[i].name + " is used but not defined", false);
        }
      }
      Store();
      CheckLeftRecursion();
      return {};
    } catch (const Error& e) {
      return e.text;
    }
  }

 private:
  using Kind = Grammar::Kind;
  using Symbol = Grammar::Symbol;
  using Sequence = std::vector<Symbol>;
  struct Error {
    std::string text;
  };
  struct Rule {
    std::string name;  // for parts of a rule, that of the rule
    std::vector<Sequence> alternatives;
  };
  // A rule or group that is being read.
  struct Level {
    uint32_t rule;
    std::vector<Sequence> alternatives;
    Sequence sequence;
    size_t item = 0;  // where the last item starts in it, which * and so on repeat
  };

  [[noreturn]] void Fail(const std::string& what, bool with_place = true) const {
    if (!with_place) throw Error{what};
    const std::string_view before = source_.substr(0, std::min(pos_, source_.size()));
    throw Error{"line " + std::to_string(1 + std::count(before.begin(), before.end(), '\n')) + ": " + what};
  }

  char Peek(size_t ahead = 0) const { return pos_ + ahead < source_.size() ? source_[pos_ + ahead] : '\0'; }
  bool AtEnd() const { return pos_ >= source_.size(); }

  void SkipSpace(bool newlines) {
    for (; !AtEnd(); ++pos_) {
      if (Peek() == '#') {
        while (!AtEnd() && Peek() != '\n' && Peek() != '\r') ++pos_;
        if (AtEnd()) return;
      }
      const char c = Peek();
      if (c != ' ' && c != '\t' && !(newlines && (c == '\n' || c == '\r'))) return;
    }
  }

  std::string ParseName() {
    const size_t begin = pos_;
    while (IsNameChar(Peek())) ++pos_;
    if (pos_ == begin) Fail("expected the name of a rule");
    return std::string(source_.substr(begin, pos_ - begin));
  }

  uint32_t ParseNumber() {
    if (!IsDigit(Peek())) Fail("expected a number");
    uint64_t value = 0;
    for (; IsDigit(Peek()); ++pos_) {
      value = value * 10u + static_cast<uint64_t>(Peek() - '0');
      if (value > 0x7FFFFFFFu) Fail("this number is too large");
    }
    return static_cast<uint32_t>(value);
  }

  uint32_t ParseHex(size_t digits) {
    uint64_t value = 0;
    for (size_t i = 0; i < digits; ++i, ++pos_) {
      const char c = Peek();
      const int digit = IsDigit(c) ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
      if (digit < 0) Fail("expected " + std::to_string(digits) + " hexadecimal digits");
      value = value * 16u + static_cast<uint64_t>(digit);
    }
    if (value > kLastCharacter) Fail("there is no such character");
    return static_cast<uint32_t>(value);
  }

  uint32_t ParseCharacter() {
    if (Peek() == '\\') {
      const char c = Peek(1);
      pos_ += 2u;
      switch (c) {
        case 'x': return ParseHex(2);
        case 'u': return ParseHex(4);
        case 'U': return ParseHex(8);
        case 't': return '\t';
        case 'r': return '\r';
        case 'n': return '\n';
        case '\\':
        case '"':
        case '[':
        case ']':
        case '-': return static_cast<uint32_t>(c);
        default: Fail("there is no such escape");
      }
    }
    uint32_t value = 0;
    uint8_t missing = 0;
    uint8_t low = 0x80;
    uint8_t high = 0xBF;
    do {
      if (AtEnd()) Fail("the grammar ends in the middle of a text or character class");
      if (!DecodeByte(static_cast<uint8_t>(source_[pos_]), value, missing, low, high)) Fail("this is not valid UTF-8");
      ++pos_;
    } while (missing > 0u);
    return value;
  }

  uint32_t AddRule(std::string name) {
    CountSymbols(1);
    rules_.push_back({std::move(name), {}});
    return static_cast<uint32_t>(rules_.size() - 1u);
  }

  uint32_t FindRule(const std::string& name) {
    const auto it = rule_ids_.find(name);
    if (it != rule_ids_.end()) return it->second;
    const uint32_t id = AddRule(name);
    rule_ids_.emplace(name, id);
    return id;
  }

  Symbol AddSet(Kind kind, Ranges ranges) {
    out_.sets_.push_back(std::move(ranges));
    return {kind, static_cast<uint32_t>(out_.sets_.size() - 1u)};
  }

  Symbol OneCharacter(uint32_t c) {
    const auto [it, added] = characters_.emplace(c, 0u);
    if (added) it->second = AddSet(Kind::Character, {{c, c}}).value;
    return {Kind::Character, it->second};
  }

  void CountSymbols(size_t more) {
    symbol_count_ += more;
    if (symbol_count_ > kMaxSymbols) Fail("the grammar is too large");
  }

  Symbol ParseClass() {
    ++pos_;
    const bool inverted = Peek() == '^';
    if (inverted) ++pos_;
    Ranges ranges;
    while (Peek() != ']') {
      const uint32_t first = ParseCharacter();
      uint32_t last = first;
      if (Peek() == '-' && Peek(1) != ']') {
        ++pos_;
        last = ParseCharacter();
        if (last < first) Fail("the end of this range is before its start");
      }
      ranges.emplace_back(first, last);
      CountSymbols(1);
    }
    ++pos_;
    if (ranges.empty()) Fail("this character class is empty");
    Normalize(ranges);
    return AddSet(Kind::Character, inverted ? Invert(ranges, 1, kLastCharacter) : std::move(ranges));
  }

  Symbol ParseToken() {
    const bool inverted = Peek() == '!';
    if (inverted) ++pos_;
    if (Peek() != '<') Fail("expected a token such as <think> or <[42]>");
    Ranges ranges;
    if (Peek(1) == '[') {
      ++pos_;
      do {
        ++pos_;
        const uint32_t first = ParseNumber();
        uint32_t last = first;
        if (Peek() == '-') {
          ++pos_;
          last = ParseNumber();
          if (last < first) Fail("the end of this range is before its start");
        }
        ranges.emplace_back(first, last);
        CountSymbols(1);
      } while (Peek() == ',');
      if (Peek() != ']' || Peek(1) != '>') Fail("expected ]>");
      pos_ += 2u;
    } else {
      const size_t end = source_.find('>', pos_);
      if (end == std::string_view::npos) Fail("expected >");
      const std::string_view name = source_.substr(pos_, end + 1u - pos_);
      const int32_t id = tokenizer_.FindToken(name);
      if (id < 0) Fail("the model has no token " + std::string(name.substr(0, 100)));
      ranges.emplace_back(static_cast<uint32_t>(id), static_cast<uint32_t>(id));
      pos_ = end + 1u;
    }
    Normalize(ranges);
    out_.named_tokens_.insert(out_.named_tokens_.end(), ranges.begin(), ranges.end());
    return AddSet(Kind::Token, inverted ? Invert(ranges, 0, 0x7FFFFFFFu) : std::move(ranges));
  }

  // Replaces the last item by min to max of it. Without a max, there is no upper limit.
  void Repeat(Level& level, uint32_t min, std::optional<uint32_t> max) {
    if (level.item == level.sequence.size()) Fail("there is nothing to repeat here");
    if (max && *max < min) Fail("the largest number of repetitions is below the smallest");
    Symbol item = level.sequence[level.item];
    const std::string name = rules_[level.rule].name;
    if (level.sequence.size() - level.item > 1u) {
      const uint32_t rule = AddRule(name);
      rules_[rule].alternatives = {Sequence(level.sequence.begin() + static_cast<std::ptrdiff_t>(level.item),
                                            level.sequence.end())};
      CountSymbols(1);
      item = {Kind::Rule, rule};
    }
    level.sequence.resize(level.item);
    CountSymbols(min);
    level.sequence.insert(level.sequence.end(), min, item);
    if (!max) {
      const uint32_t rule = AddRule(name);  // more ::= item more | nothing
      CountSymbols(4);
      rules_[rule].alternatives = {{item, {Kind::Rule, rule}}, {}};
      level.sequence.push_back({Kind::Rule, rule});
    } else if (*max > min) {
      CountSymbols(static_cast<size_t>(*max - min) * 5u);
      std::optional<uint32_t> rest;
      for (uint32_t i = min; i < *max; ++i) {
        const uint32_t rule = AddRule(name);
        Sequence sequence = {item};
        if (rest) sequence.push_back({Kind::Rule, *rest});
        rules_[rule].alternatives = {std::move(sequence), {}};
        rest = rule;
      }
      level.sequence.push_back({Kind::Rule, *rest});
    }
  }

  void ParseRule() {
    const std::string name = ParseName();
    SkipSpace(false);
    if (Peek() != ':' || Peek(1) != ':' || Peek(2) != '=') Fail("expected ::=");
    pos_ += 3u;
    SkipSpace(true);

    std::vector<Level> levels;
    levels.push_back({FindRule(name), {}, {}, 0u});
    while (true) {
      Level& level = levels.back();
      const bool nested = levels.size() > 1u;
      const char c = Peek();
      const size_t item = level.sequence.size();
      if (c == '"') {
        ++pos_;
        while (Peek() != '"') {
          CountSymbols(1);
          level.sequence.push_back(OneCharacter(ParseCharacter()));
        }
        ++pos_;
        level.item = item;
      } else if (c == '[') {
        level.sequence.push_back(ParseClass());
        level.item = item;
      } else if (c == '<' || c == '!') {
        level.sequence.push_back(ParseToken());
        level.item = item;
      } else if (c == '.') {
        ++pos_;
        if (!any_) any_ = AddSet(Kind::Character, {{1u, kLastCharacter}});
        level.sequence.push_back(*any_);
        level.item = item;
      } else if (IsNameChar(c)) {
        level.sequence.push_back({Kind::Rule, FindRule(ParseName())});
        level.item = item;
      } else if (c == '(') {
        ++pos_;
        SkipSpace(true);
        const uint32_t rule = AddRule(rules_[level.rule].name);
        levels.push_back({rule, {}, {}, 0u});
        continue;
      } else if (c == '*' || c == '+' || c == '?') {
        ++pos_;
        Repeat(level, c == '+' ? 1u : 0u, c == '?' ? std::optional<uint32_t>(1u) : std::nullopt);
      } else if (c == '{') {
        ++pos_;
        SkipSpace(nested);
        const uint32_t min = ParseNumber();
        std::optional<uint32_t> max = min;
        SkipSpace(nested);
        if (Peek() == ',') {
          ++pos_;
          SkipSpace(nested);
          max = Peek() == '}' ? std::nullopt : std::optional<uint32_t>(ParseNumber());
          SkipSpace(nested);
        }
        if (Peek() != '}') Fail("expected }");
        ++pos_;
        Repeat(level, min, max);
      } else {
        CountSymbols(1);
        level.alternatives.push_back(std::move(level.sequence));
        level.sequence.clear();
        level.item = 0;
        if (c == '|') {
          ++pos_;
          SkipSpace(true);
          continue;
        }
        const uint32_t rule = level.rule;
        rules_[rule].alternatives = std::move(level.alternatives);
        levels.pop_back();
        if (levels.empty()) break;
        if (c != ')') Fail("expected )");
        ++pos_;
        Level& outer = levels.back();
        outer.item = outer.sequence.size();
        outer.sequence.push_back({Kind::Rule, rule});
      }
      CountSymbols(1);
      SkipSpace(levels.size() > 1u);
    }
    if (!AtEnd() && Peek() != '\n' && Peek() != '\r') Fail("expected the end of the line");
    SkipSpace(true);
  }

  void Store() {
    for (Rule& rule : rules_) {
      std::vector<uint32_t> starts;
      for (const Sequence& sequence : rule.alternatives) {
        starts.push_back(static_cast<uint32_t>(out_.symbols_.size()));
        out_.symbols_.insert(out_.symbols_.end(), sequence.begin(), sequence.end());
        out_.symbols_.push_back({Kind::End, 0u});
      }
      out_.rules_.push_back(std::move(starts));
    }
    Normalize(out_.named_tokens_);
  }

  // Rules that can produce nothing.
  std::vector<uint8_t> FindEmptyRules() const {
    std::vector<uint8_t> empty(rules_.size(), 0u);
    std::vector<uint32_t> left;                           // per alternative: symbols that produce something
    std::vector<uint32_t> owner;                          // per alternative: its rule
    std::vector<std::vector<uint32_t>> uses(rules_.size());  // per rule: the alternatives with it
    std::vector<uint32_t> todo;
    const auto mark = [&](uint32_t alternative) {
      const uint32_t rule = owner[alternative];
      if (empty[rule] == 0u) todo.push_back(rule);
      empty[rule] = 1u;
    };
    for (uint32_t r = 0; r < rules_.size(); ++r) {
      for (const Sequence& sequence : rules_[r].alternatives) {
        const uint32_t alternative = static_cast<uint32_t>(left.size());
        left.push_back(static_cast<uint32_t>(sequence.size()));
        owner.push_back(r);
        for (const Symbol& s : sequence) {
          if (s.kind == Kind::Rule) uses[s.value].push_back(alternative);
        }
        if (sequence.empty()) mark(alternative);
      }
    }
    while (!todo.empty()) {
      const uint32_t rule = todo.back();
      todo.pop_back();
      for (uint32_t alternative : uses[rule]) {
        if (--left[alternative] == 0u) mark(alternative);
      }
    }
    return empty;
  }

  // A rule must not start with itself, because its stack would grow forever. It may be nothing but itself, as in the
  // rule for (a?)*, because then the stack stays the same.
  void CheckLeftRecursion() const {
    struct Edge {
      uint32_t to;
      bool last;  // nothing comes after it
    };
    const std::vector<uint8_t> empty = FindEmptyRules();
    std::vector<std::vector<Edge>> edges(rules_.size());
    for (size_t r = 0; r < rules_.size(); ++r) {
      for (const Sequence& sequence : rules_[r].alternatives) {
        for (size_t i = 0; i < sequence.size() && sequence[i].kind == Kind::Rule; ++i) {
          edges[r].push_back({sequence[i].value, i + 1u == sequence.size()});
          if (empty[sequence[i].value] == 0u) break;
        }
      }
    }

    // Tarjan's algorithm: finds groups of rules that can all start with each other.
    constexpr uint32_t kNone = UINT32_MAX;
    std::vector<uint32_t> index(rules_.size(), kNone);
    std::vector<uint32_t> low(rules_.size(), 0u);
    std::vector<uint32_t> group(rules_.size(), kNone);
    std::vector<uint32_t> open;
    std::vector<std::pair<uint32_t, size_t>> path;  // a rule and its next edge
    uint32_t next_index = 0;
    for (uint32_t start = 0; start < rules_.size(); ++start) {
      if (index[start] != kNone) continue;
      path.emplace_back(start, 0u);
      while (!path.empty()) {
        const uint32_t rule = path.back().first;
        if (path.back().second == 0u) {
          index[rule] = low[rule] = next_index++;
          open.push_back(rule);
        }
        if (path.back().second < edges[rule].size()) {
          const uint32_t to = edges[rule][path.back().second++].to;
          if (index[to] == kNone) {
            path.emplace_back(to, 0u);
          } else if (group[to] == kNone) {
            low[rule] = std::min(low[rule], index[to]);
          }
          continue;
        }
        path.pop_back();
        if (!path.empty()) low[path.back().first] = std::min(low[path.back().first], low[rule]);
        if (low[rule] != index[rule]) continue;
        uint32_t member = 0;
        do {
          member = open.back();
          open.pop_back();
          group[member] = rule;
        } while (member != rule);
      }
    }
    for (size_t r = 0; r < rules_.size(); ++r) {
      for (const Edge& e : edges[r]) {
        if (!e.last && group[e.to] == group[r]) {
          Fail("the rule " + rules_[r].name + " starts with itself (left recursion)", false);
        }
      }
    }
  }

  Grammar& out_;
  std::string_view source_;
  const GgufTokenizer& tokenizer_;
  size_t pos_ = 0;
  size_t symbol_count_ = 0;
  std::vector<Rule> rules_;
  std::unordered_map<std::string, uint32_t> rule_ids_;
  std::unordered_map<uint32_t, uint32_t> characters_;
  std::optional<Symbol> any_;
};

std::string Grammar::Parse(std::string_view source, const GgufTokenizer& tokenizer) {
  *this = Grammar{};
  return GrammarParser(*this, source, tokenizer).Run();
}

GrammarMatcher::GrammarMatcher(Grammar grammar, std::shared_ptr<const GrammarVocab> vocab)
    : grammar_(std::move(grammar)), vocab_(std::move(vocab)) {
  std::vector<uint8_t> is_text(grammar_.sets_.size(), 0u);
  for (const Grammar::Symbol& s : grammar_.symbols_) {
    if (s.kind == Grammar::Kind::Character) is_text[s.value] = 1u;
  }
  class_starts_ = {0u};
  for (size_t i = 0; i < is_text.size(); ++i) {
    if (is_text[i] == 0u) continue;
    for (const auto& [first, last] : grammar_.sets_[i]) {
      class_starts_.push_back(first);
      class_starts_.push_back(last + 1u);
    }
  }
  std::sort(class_starts_.begin(), class_starts_.end());
  class_starts_.erase(std::unique(class_starts_.begin(), class_starts_.end()), class_starts_.end());
  const auto find = [&](uint32_t c) {
    return static_cast<uint32_t>(std::upper_bound(class_starts_.begin(), class_starts_.end(), c) - class_starts_.begin() - 1);
  };
  for (uint32_t c = 0; c < 128u; ++c) ascii_classes_[c] = find(c);
  Reset();
}

uint32_t GrammarMatcher::ClassOf(uint32_t character) const {
  if (character < 128u) return ascii_classes_[character];
  return static_cast<uint32_t>(std::upper_bound(class_starts_.begin(), class_starts_.end(), character) -
                               class_starts_.begin() - 1);
}

void GrammarMatcher::Reset() {
  state_ = State{};
  Compact();
  std::vector<uint32_t> stacks;
  for (uint32_t start : grammar_.rules_[grammar_.root_]) {
    stacks.push_back(grammar_.symbols_[start].kind == Grammar::Kind::End ? kBottom : MakeNode(start, kBottom));
  }
  state_.set = MakeSet(std::move(stacks));
}

void GrammarMatcher::Compact() {
  const std::vector<Node> old_nodes = std::move(nodes_);
  StackSet kept;
  if (state_.set < sets_.size()) kept = std::move(sets_[state_.set]);
  nodes_.assign(1u, Node{0u, 0u});
  visited_.assign(1u, 0u);
  visit_ = 0;
  node_ids_.clear();
  sets_.assign(1u, StackSet{});
  total_tops_ = 0;
  set_ids_.clear();
  next_sets_.clear();

  // What is below was there first, so it has a smaller number.
  std::vector<uint32_t> needed;
  std::vector<uint32_t> new_ids(old_nodes.size(), 0u);
  for (uint32_t top : kept.tops) {
    for (uint32_t n = top; n != kBottom && new_ids[n] == 0u; n = old_nodes[n].below) {
      new_ids[n] = 1u;
      needed.push_back(n);
    }
  }
  std::sort(needed.begin(), needed.end());
  for (uint32_t n : needed) new_ids[n] = MakeNode(old_nodes[n].symbol, new_ids[old_nodes[n].below]);

  std::vector<uint32_t> stacks;
  for (uint32_t top : kept.tops) stacks.push_back(new_ids[top]);
  if (kept.complete) stacks.push_back(kBottom);
  state_.set = MakeSet(std::move(stacks));
  compact_at_ = std::max(kMinCompactNodes, nodes_.size() * 2u);
}

uint32_t GrammarMatcher::MakeNode(uint32_t symbol, uint32_t below) {
  const auto [it, added] = node_ids_.emplace(Pair(symbol, below), static_cast<uint32_t>(nodes_.size()));
  if (added) {
    nodes_.push_back({symbol, below});
    visited_.push_back(0u);
  }
  return it->second;
}

uint32_t GrammarMatcher::Pop(uint32_t node) {
  const Node n = nodes_[node];
  return grammar_.symbols_[n.symbol + 1u].kind == Grammar::Kind::End ? n.below : MakeNode(n.symbol + 1u, n.below);
}

uint32_t GrammarMatcher::MakeSet(std::vector<uint32_t> stacks) {
  if (stacks.empty()) return 0u;
  ++visit_;
  StackSet set;
  size_t visits = 0;
  while (!stacks.empty()) {
    const uint32_t node = stacks.back();
    stacks.pop_back();
    if (visited_[node] == visit_) continue;
    visited_[node] = visit_;
    // Too many ways to go on: treated as text that does not fit.
    if (++visits > kMaxVisits || nodes_.size() > kMaxNodes || total_tops_ > kMaxTops) return 0u;
    if (node == kBottom) {
      set.complete = true;
      continue;
    }
    const Grammar::Symbol symbol = grammar_.symbols_[nodes_[node].symbol];
    if (symbol.kind != Grammar::Kind::Rule) {
      set.tops.push_back(node);
      continue;
    }
    const uint32_t after = Pop(node);
    const std::vector<uint32_t>& starts = grammar_.rules_[symbol.value];
    if (visits + starts.size() > kMaxVisits) return 0u;
    for (uint32_t start : starts) {
      stacks.push_back(grammar_.symbols_[start].kind == Grammar::Kind::End ? after : MakeNode(start, after));
    }
  }
  std::sort(set.tops.begin(), set.tops.end());

  uint64_t hash = set.complete ? 1u : 2u;
  for (uint32_t top : set.tops) hash = (hash ^ top) * 0x9E3779B97F4A7C15u + (hash >> 29);
  const auto [first, last] = set_ids_.equal_range(hash);
  for (auto it = first; it != last; ++it) {
    const StackSet& other = sets_[it->second];
    if (other.complete == set.complete && other.tops == set.tops) return it->second;
  }
  const uint32_t id = static_cast<uint32_t>(sets_.size());
  total_tops_ += set.tops.size() + 8u;
  sets_.push_back(std::move(set));
  set_ids_.emplace(hash, id);
  return id;
}

bool GrammarMatcher::Contains(uint32_t place, uint32_t value) const {
  return Overlaps(grammar_.sets_[place], value, value);
}

uint32_t GrammarMatcher::NextSet(uint32_t set, uint32_t character) {
  const uint64_t key = Pair(set, ClassOf(character));
  const auto known = next_sets_.find(key);
  if (known != next_sets_.end()) return known->second;
  std::vector<uint32_t> stacks;
  const size_t count = sets_[set].tops.size();
  for (size_t i = 0; i < count; ++i) {
    const uint32_t top = sets_[set].tops[i];
    const Grammar::Symbol symbol = grammar_.symbols_[nodes_[top].symbol];
    if (symbol.kind == Grammar::Kind::Character && Contains(symbol.value, character)) stacks.push_back(Pop(top));
  }
  const uint32_t next = MakeSet(std::move(stacks));
  next_sets_.emplace(key, next);
  return next;
}

void GrammarMatcher::Feed(State& state, char byte) {
  if (!DecodeByte(static_cast<uint8_t>(byte), state.value, state.missing, state.low, state.high)) {
    state = State{};
  } else if (state.missing == 0u) {
    state.set = NextSet(state.set, state.value);
    state.value = 0;
  }
}

bool GrammarMatcher::CanStop(const State& state) const {
  if (state.missing == 0u || !state.Fits()) return state.Fits();
  const uint32_t rest = 6u * (state.missing - 1u);
  const uint32_t low = ((state.value << 6) | (state.low & 0x3Fu)) << rest;
  const uint32_t high = ((((state.value << 6) | (state.high & 0x3Fu)) + 1u) << rest) - 1u;
  for (uint32_t top : sets_[state.set].tops) {
    const Grammar::Symbol symbol = grammar_.symbols_[nodes_[top].symbol];
    if (symbol.kind == Grammar::Kind::Character && Overlaps(grammar_.sets_[symbol.value], low, high)) return true;
  }
  return false;
}

uint32_t GrammarMatcher::AfterToken(uint32_t set, int32_t id) {
  std::vector<uint32_t> stacks;
  const size_t count = sets_[set].tops.size();
  for (size_t i = 0; i < count; ++i) {
    const uint32_t top = sets_[set].tops[i];
    const Grammar::Symbol symbol = grammar_.symbols_[nodes_[top].symbol];
    if (symbol.kind == Grammar::Kind::Token && Contains(symbol.value, static_cast<uint32_t>(id))) {
      stacks.push_back(Pop(top));
    }
  }
  return MakeSet(std::move(stacks));
}

GrammarMatcher::State GrammarMatcher::Next(const State& from, int32_t id, std::string_view text) {
  if (!from.Fits() || !vocab_->Exists(id)) return {};
  // The token as such. In the middle of a character only text can follow.
  uint32_t after_token = 0;
  if (from.missing == 0u && text.size() == vocab_->Text(id).size()) after_token = AfterToken(from.set, id);

  State after_text;
  if (!text.empty() && !Overlaps(grammar_.named_tokens_, static_cast<uint32_t>(id), static_cast<uint32_t>(id))) {
    after_text = from;
    for (size_t i = 0; i < text.size() && after_text.Fits(); ++i) Feed(after_text, text[i]);
    if (!CanStop(after_text)) after_text = {};
  }
  if (after_token == 0u) return after_text;
  // Not both with half a character: only the part of the text that is complete could be joined with the token.
  if (after_text.Fits() && after_text.missing == 0u) {
    std::vector<uint32_t> stacks = sets_[after_token].tops;
    const StackSet& other = sets_[after_text.set];
    stacks.insert(stacks.end(), other.tops.begin(), other.tops.end());
    if (sets_[after_token].complete || other.complete) stacks.push_back(kBottom);
    after_token = MakeSet(std::move(stacks));
  }
  State out;
  out.set = after_token;
  return out;
}

void GrammarMatcher::Set(const State& state) {
  state_ = state;
  if (nodes_.size() > compact_at_ || total_tops_ > kMaxTops / 2u) Compact();
}

bool GrammarMatcher::Allows(int32_t id) {
  if (vocab_->EndsText(id)) return IsComplete();
  return Next(state_, id, vocab_->Text(id)).Fits();
}

bool GrammarMatcher::Accept(int32_t id) {
  if (vocab_->EndsText(id)) return IsComplete();
  const State next = Next(state_, id, vocab_->Text(id));
  if (!next.Fits()) return false;
  Set(next);
  return true;
}

void GrammarMatcher::FindAllowed(std::vector<uint8_t>& allowed) {
  allowed.assign(vocab_->Size(), 0u);
  const bool complete = IsComplete();

  // The texts are sorted, so go on from what each has in common with the one before.
  std::vector<State> states = {state_};
  for (const GrammarVocab::Entry& entry : vocab_->Sorted()) {
    states.resize(std::min<size_t>(states.size(), entry.common + 1u));
    const std::string_view text = vocab_->Text(entry.id);
    while (states.back().Fits() && states.size() <= text.size()) {
      State next = states.back();
      Feed(next, text[states.size() - 1u]);
      states.push_back(next);
    }
    if (CanStop(states.back())) allowed[static_cast<size_t>(entry.id)] = 1u;
  }
  for (const auto& [first, last] : grammar_.named_tokens_) {
    for (size_t id = first; id <= last && id < allowed.size(); ++id) allowed[id] = 0u;
  }

  if (state_.missing == 0u) {
    for (uint32_t top : sets_[state_.set].tops) {
      const Grammar::Symbol symbol = grammar_.symbols_[nodes_[top].symbol];
      if (symbol.kind != Grammar::Kind::Token) continue;
      for (const auto& [first, last] : grammar_.sets_[symbol.value]) {
        for (size_t id = first; id <= last && id < allowed.size(); ++id) {
          if (vocab_->Exists(static_cast<int32_t>(id))) allowed[id] = 1u;
        }
      }
    }
  }
  for (size_t id = 0; id < allowed.size(); ++id) {
    if (vocab_->EndsText(static_cast<int32_t>(id))) allowed[id] = complete ? 1u : 0u;
  }
}

}  // namespace litenpu::llm
