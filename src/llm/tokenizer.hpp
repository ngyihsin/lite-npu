#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llm/gguf.hpp"
#include "llm/piece_index.hpp"
#include "llm/pre_tokenizer.hpp"

namespace litenpu::llm {

enum class TokenizerKind {
  GreedyFallback = 0,
  ByteLevelBpe = 1,
  SentencePiece = 2,
  CharacterBpe = 3,
  WordPiece = 4,
  Unigram = 5,
  Rwkv = 6,
};

// GGUF-backed tokenizer supporting:
// - Byte-level BPE ("gpt2": Llama 3, Qwen, Mistral, DeepSeek, StarCoder and others, see pre_tokenizer.cpp)
// - SentencePiece ("llama": Llama 1/2, Mistral, TinyLlama)
// - BPE on characters, with SentencePiece's spaces and byte tokens ("gemma4")
// - WordPiece ("bert": BERT and other embedding models)
// - Unigram ("t5": T5 and XLM-RoBERTa)
// - RWKV World ("rwkv")
// - Legacy greedy prefix matching fallback for synthetic test GGUFs without merges/scores.
class GgufTokenizer {
 public:
  bool InitFromGguf(const GgufFile& gguf);

  std::vector<int32_t> Encode(std::string_view text, bool add_bos) const;
  // Appends text encoded so that it contains no control tokens, whatever it spells. Appended after nothing or
  // after a control token.
  void EncodePlainText(std::string_view text, std::vector<int32_t>& out) const;
  // As above, but a control token may come from text that lies wholly inside one of the parts of text whose flag is
  // true. Each part ends at the given place, where the next one starts.
  void EncodeMarkedText(std::string_view text,
                        const std::vector<std::pair<size_t, bool>>& parts,
                        std::vector<int32_t>& out) const;
  // Returns the ID of a token spelled exactly like this, or -1.
  int32_t FindToken(std::string_view name) const;
  std::string Decode(const int32_t* tokens, size_t count, bool skip_special = false) const;
  std::string TokenToPiece(int32_t token_id, bool render_special = true) const;

  bool IsSpecialToken(int32_t token_id) const noexcept;
  // Ordinary text never becomes one of these.
  bool IsControlToken(int32_t id) const noexcept;
  bool IsEndOfGeneration(int32_t token_id) const noexcept;
  // TokenToPiece leaves it out without render_special.
  bool IsHidden(int32_t token_id) const noexcept;
  // -1 if the vocabulary has no such token.
  int32_t SpecialId(SpecialTokenKind kind) const noexcept;

  TokenizerKind Kind() const noexcept { return kind_; }
  int32_t BosId() const noexcept { return bos_id_; }
  int32_t EosId() const noexcept { return eos_id_; }
  int32_t UnkId() const noexcept { return unk_id_; }
  bool AddBosByDefault() const noexcept { return add_bos_default_; }
  bool AddEosByDefault() const noexcept { return add_eos_default_; }
  // The token to add between two texts of a pair, besides the end token of the first, or -1.
  int32_t PairSeparatorId() const noexcept { return pair_separator_id_; }
  size_t VocabSize() const noexcept { return vocab_.size(); }

 private:
  struct SpecialToken {
    std::string text;
    int32_t id;
    bool strip_left = false;   // removes spaces before it
    bool strip_right = false;  // removes spaces after it
  };

  void FindSpecialIds(const GgufFile& gguf);
  void FixTokenTypes(const GgufFile& gguf);
  void SetStripping(const GgufFile& gguf);
  void EncodeText(std::string_view text,
                  const std::vector<std::pair<size_t, bool>>& parts,
                  std::vector<int32_t>& out) const;
  bool InitWordPiece(const GgufFile& gguf);
  bool InitUnigram(const GgufFile& gguf);
  bool InitRwkv();
  // Leaves out control tokens. Returns false if a piece is too long.
  bool IndexPieces(const std::vector<std::string>& pieces);
  void EncodeBpeSegment(std::string_view segment, std::vector<int32_t>& out) const;
  void EncodeCharacterBpeSegment(std::string_view segment, bool add_leading_space, std::vector<int32_t>& out) const;
  // Merges neighbours as long as there is a rule for them.
  void MergeSymbols(std::vector<std::string> symbols, std::vector<std::string>& out) const;
  void EncodeWordPieceSegment(std::string_view segment, std::vector<int32_t>& out) const;
  void EncodeUnigramSegment(std::string_view segment, std::vector<int32_t>& out) const;
  // The spelling of text in a Unigram vocabulary.
  std::string NormalizeForUnigram(std::string_view text) const;
  // Finds the longest start of text that the character map of the file replaces. Returns its length, or 0.
  size_t FindReplacement(std::string_view text, std::string_view& out) const;
  void EncodeRwkvSegment(std::string_view segment, std::vector<int32_t>& out) const;
  void EncodeSpmSegment(std::string_view segment,
                        bool add_leading_space,
                        std::vector<int32_t>& out) const;
  void EncodeGreedySegment(std::string_view segment,
                           const std::vector<std::pair<size_t, bool>>& parts,
                           std::vector<int32_t>& out) const;
  // Finds a token that ordinary text may become, so never a control token. Returns -1 if there is none.
  int32_t FindTextToken(const std::string& name) const;

  TokenizerKind kind_ = TokenizerKind::GreedyFallback;
  PreTokenizer pre_tokenizer_;
  bool whole_words_ = false;
  std::vector<std::string> vocab_;
  std::vector<std::string> pieces_;  // Rwkv: the tokens without escapes
  PieceIndex index_;                 // WordPiece, Unigram, Rwkv
  std::vector<float> scores_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, uint32_t> bpe_ranks_;
  std::vector<SpecialToken> special_tokens_;           // longest first
  std::vector<uint32_t> special_by_first_byte_[256];  // indices in special_tokens_
  std::unordered_set<int32_t> eog_ids_;
  int32_t special_ids_[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};  // by SpecialTokenKind
  int32_t infill_padding_id_ = -1;
  int32_t end_of_message_id_ = -1;
  int32_t byte_token_ids_[256] = {};

  int32_t bos_id_ = 1;
  int32_t eos_id_ = 2;
  int32_t unk_id_ = 0;
  bool add_bos_default_ = true;
  bool add_eos_default_ = false;
  int32_t pair_separator_id_ = -1;
  bool clean_spaces_ = false;
  bool add_space_prefix_ = true;
  bool space_only_at_start_ = false;  // add it only before text that starts a prompt, and has no space itself
  bool lowercase_ = true;             // WordPiece
  bool strip_accents_ = true;         // WordPiece
  bool merge_spaces_ = false;         // Unigram
  bool has_all_bytes_ = false;        // Unigram: a token for each byte
  double unknown_score_ = 0.0;        // Unigram
  std::vector<uint32_t> char_map_;    // Unigram: a double array, see FindReplacement
  std::string replacements_;          // Unigram: strings that end with a zero
};

}  // namespace litenpu::llm
