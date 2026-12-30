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

namespace litenpu::llm {

enum class TokenizerKind {
  GreedyFallback = 0,
  ByteLevelBpe = 1,
  SentencePiece = 2,
};

enum class PreTokenizerKind {
  Gpt2 = 0,
  Llama3 = 1,
  Qwen2 = 2,
  SmolLM = 3,
};

// GGUF-backed tokenizer supporting:
// - Byte-level BPE ("gpt2": Llama 3, Qwen2/2.5/3, SmolLM/SmolLM2, GPT-2)
// - SentencePiece ("llama": Llama 1/2, Mistral, TinyLlama)
// - Legacy greedy prefix matching fallback for synthetic test GGUFs without merges/scores.
class GgufTokenizer {
 public:
  bool InitFromGguf(const GgufFile& gguf);

  std::vector<int32_t> Encode(std::string_view text, bool add_bos) const;
  // Appends text encoded so that it contains no control tokens, whatever it spells. Appended after nothing or
  // after a control token.
  void EncodePlainText(std::string_view text, std::vector<int32_t>& out) const;
  // Returns the ID of a token spelled exactly like this, or -1.
  int32_t FindToken(std::string_view name) const;
  std::string Decode(const int32_t* tokens, size_t count, bool skip_special = false) const;
  std::string TokenToPiece(int32_t token_id, bool render_special = true) const;

  bool IsSpecialToken(int32_t token_id) const noexcept;
  bool IsEndOfGeneration(int32_t token_id) const noexcept;

  TokenizerKind Kind() const noexcept { return kind_; }
  PreTokenizerKind PreKind() const noexcept { return pre_kind_; }
  int32_t BosId() const noexcept { return bos_id_; }
  int32_t EosId() const noexcept { return eos_id_; }
  int32_t UnkId() const noexcept { return unk_id_; }
  bool AddBosByDefault() const noexcept { return add_bos_default_; }
  size_t VocabSize() const noexcept { return vocab_.size(); }

 private:
  void EncodeText(std::string_view text, bool parse_control, std::vector<int32_t>& out) const;
  void EncodeBpeSegment(std::string_view segment, std::vector<int32_t>& out) const;
  void EncodeSpmSegment(std::string_view segment,
                        bool add_leading_space,
                        std::vector<int32_t>& out) const;
  void EncodeGreedySegment(std::string_view segment, bool parse_control, std::vector<int32_t>& out) const;
  // Finds a token that ordinary text may become, so never a control token. Returns -1 if there is none.
  int32_t FindTextToken(const std::string& name) const;
  bool IsControlToken(int32_t id) const noexcept;

  TokenizerKind kind_ = TokenizerKind::GreedyFallback;
  PreTokenizerKind pre_kind_ = PreTokenizerKind::Gpt2;
  std::vector<std::string> vocab_;
  std::vector<float> scores_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, uint32_t> bpe_ranks_;
  std::vector<std::pair<std::string, int32_t>> special_tokens_;  // Sorted longest-first.
  std::unordered_set<int32_t> eog_ids_;
  int32_t byte_token_ids_[256] = {};

  int32_t bos_id_ = 1;
  int32_t eos_id_ = 2;
  int32_t unk_id_ = 0;
  bool add_bos_default_ = true;
  bool add_space_prefix_ = true;
};

}  // namespace litenpu::llm
