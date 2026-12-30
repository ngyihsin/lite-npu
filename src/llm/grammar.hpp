#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace litenpu::llm {

class GgufTokenizer;

// What a grammar needs to know about the tokens. Built once per model.
class GrammarVocab {
 public:
  GrammarVocab(const GgufTokenizer& tokenizer, size_t vocab_size);

  size_t Size() const noexcept { return flags_.size(); }
  bool EndsText(int32_t id) const noexcept { return (flags_[static_cast<size_t>(id)] & kEndsText) != 0u; }
  // False for places in the vocabulary that are not used.
  bool Exists(int32_t id) const noexcept { return (flags_[static_cast<size_t>(id)] & kExists) != 0u; }
  bool IsControl(int32_t id) const noexcept { return (flags_[static_cast<size_t>(id)] & kControl) != 0u; }
  // Empty for control tokens and those that end the text, because they are not part of it.
  std::string_view Text(int32_t id) const noexcept {
    const Span& s = spans_[static_cast<size_t>(id)];
    return std::string_view(bytes_).substr(s.begin, s.length);
  }

  // The tokens with a text, sorted by it.
  struct Entry {
    int32_t id;
    uint32_t common;  // how many bytes are the same as in the text of the entry before
  };
  const std::vector<Entry>& Sorted() const noexcept { return sorted_; }

 private:
  static constexpr uint8_t kEndsText = 1;
  static constexpr uint8_t kExists = 2;
  static constexpr uint8_t kControl = 4;
  struct Span {
    size_t begin = 0;
    size_t length = 0;
  };

  std::string bytes_;
  std::vector<Span> spans_;
  std::vector<uint8_t> flags_;
  std::vector<Entry> sorted_;
};

// The rules of a grammar in GBNF, the notation of llama.cpp.
class Grammar {
 public:
  // Returns what is wrong, or nothing.
  std::string Parse(std::string_view source, const GgufTokenizer& tokenizer);

 private:
  friend class GrammarParser;
  friend class GrammarMatcher;

  using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;  // sorted, with gaps between them
  enum class Kind : uint32_t {
    End,        // of an alternative
    Rule,       // value = the rule
    Character,  // value = its place in sets_
    Token,      // value = its place in sets_
  };
  struct Symbol {
    Kind kind;
    uint32_t value;
  };

  std::vector<Symbol> symbols_;                // all alternatives one after the other, each with an End
  std::vector<std::vector<uint32_t>> rules_;  // where the alternatives of each rule start in symbols_
  std::vector<Ranges> sets_;
  Ranges named_tokens_;  // match only where the grammar names tokens, never as text
  uint32_t root_ = 0;
};

// Follows a text through a grammar. It keeps all the ways in which the text can fit. Each is a stack of the symbols
// that are still to come. Stacks share their lower parts, and sets of stacks that were seen before are looked up, so
// that testing the whole vocabulary is fast. Text has to be valid UTF-8.
class GrammarMatcher {
 public:
  GrammarMatcher(Grammar grammar, std::shared_ptr<const GrammarVocab> vocab);

  struct State {
    uint32_t set = 0;  // place in sets_; 0 = the text does not fit
    // A character whose last bytes are still missing.
    uint32_t value = 0;
    uint8_t missing = 0;
    uint8_t low = 0x80;  // limits of the next byte
    uint8_t high = 0xBF;
    bool Fits() const noexcept { return set != 0u; }
  };

  // False if there are too many ways to fit even before any text.
  bool IsUsable() const noexcept { return state_.Fits(); }
  bool IsComplete() const { return state_.missing == 0u && sets_[state_.set].complete; }
  void Reset();

  // Sets allowed[id] for each token that can come next.
  void FindAllowed(std::vector<uint8_t>& allowed);
  bool Allows(int32_t id);
  // Returns false and changes nothing if the token does not fit.
  bool Accept(int32_t id);

  // The state after a token of which only this part of the text counts. A part never matches where the grammar names
  // tokens.
  State Current() const noexcept { return state_; }
  State Next(const State& from, int32_t id, std::string_view text);
  void Set(const State& state);

 private:
  static constexpr uint32_t kBottom = 0;  // the stack with nothing left
  struct Node {
    uint32_t symbol;
    uint32_t below;
  };
  struct StackSet {
    std::vector<uint32_t> tops;  // sorted; each symbol is a character or token
    bool complete = false;       // one way is to end here
  };

  uint32_t MakeNode(uint32_t symbol, uint32_t below);
  // The stack after the symbol at the top of this one.
  uint32_t Pop(uint32_t node);
  // Replaces rules at the top by what they stand for.
  uint32_t MakeSet(std::vector<uint32_t> stacks);
  uint32_t ClassOf(uint32_t character) const;
  uint32_t NextSet(uint32_t set, uint32_t character);
  void Feed(State& state, char byte);
  // Whether a token may end here, although it may be in the middle of a character.
  bool CanStop(const State& state) const;
  uint32_t AfterToken(uint32_t set, int32_t id);
  bool Contains(uint32_t place, uint32_t value) const;
  // Forgets all but the stacks of the current state.
  void Compact();

  Grammar grammar_;
  std::shared_ptr<const GrammarVocab> vocab_;
  State state_;

  std::vector<Node> nodes_;
  std::unordered_map<uint64_t, uint32_t> node_ids_;
  std::vector<uint32_t> visited_;  // per node: the last call of MakeSet that saw it
  uint32_t visit_ = 0;
  std::vector<StackSet> sets_;
  size_t total_tops_ = 0;
  std::unordered_multimap<uint64_t, uint32_t> set_ids_;  // by hash
  std::unordered_map<uint64_t, uint32_t> next_sets_;     // by set and class of characters
  // Characters that the grammar never tells apart are in the same class.
  std::vector<uint32_t> class_starts_;
  uint32_t ascii_classes_[128] = {};
  size_t compact_at_ = 0;
};

}  // namespace litenpu::llm
