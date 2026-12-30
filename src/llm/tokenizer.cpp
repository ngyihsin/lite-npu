#include "llm/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <queue>

#include "llm/unicode_tables.hpp"

namespace litenpu::llm {

namespace {

// GGUF llama_token_type enum values.
constexpr int32_t kTokenTypeNormal = 1;
constexpr int32_t kTokenTypeUnknown = 2;
constexpr int32_t kTokenTypeControl = 3;
constexpr int32_t kTokenTypeUserDefined = 4;
constexpr int32_t kTokenTypeUnused = 5;
constexpr int32_t kTokenTypeByte = 6;

// UTF-8 sequence for U+2581 LOWER ONE EIGHTH BLOCK ("▁") used by SentencePiece.
constexpr std::string_view kSpmSpace = "\xE2\x96\x81";

// Encodes a Unicode codepoint (up to U+FFFF) into UTF-8.
std::string EncodeUtf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80u) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return s;
}

// Decodes one UTF-8 codepoint starting at s[pos]. Invalid bytes advance by 1 and yield U+FFFD.
void DecodeUtf8(std::string_view s, size_t pos, uint32_t& out_cp, size_t& out_len) noexcept {
  const uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if ((b0 & 0x80u) == 0u) {
    out_cp = b0;
    out_len = 1;
    return;
  }
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    if ((b1 & 0xC0u) == 0x80u) {
      out_cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
      out_len = 2;
      return;
    }
  } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      out_cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      out_len = 3;
      return;
    }
  } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
      out_cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      out_len = 4;
      return;
    }
  }
  out_cp = 0xFFFDu;
  out_len = 1;
}

size_t Utf8CharLen(std::string_view s, size_t pos) noexcept {
  uint32_t cp = 0;
  size_t len = 1;
  DecodeUtf8(s, pos, cp, len);
  return len;
}

bool IsNewline(uint32_t cp) noexcept { return cp == '\r' || cp == '\n'; }

bool IsUnicodeSpace(uint32_t cp) noexcept {
  if (cp <= 0x20u) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
  }
  if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
      cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
    return true;
  }
  return cp >= 0x2000u && cp <= 0x200Au;
}

bool IsUnicodeDigit(uint32_t cp) noexcept { return unicode::IsNumber(cp); }

bool IsUnicodeLetter(uint32_t cp) noexcept { return unicode::IsLetter(cp); }

struct Gpt2ByteTables {
  std::array<std::string, 256> byte_to_utf8;
  std::unordered_map<std::string, uint8_t> utf8_to_byte;

  Gpt2ByteTables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp =
          direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : (256u + extra++);
      std::string u = EncodeUtf8(cp);
      utf8_to_byte[u] = static_cast<uint8_t>(b);
      byte_to_utf8[static_cast<size_t>(b)] = std::move(u);
    }
  }
};

const Gpt2ByteTables& GetGpt2ByteTables() {
  static const Gpt2ByteTables tables;
  return tables;
}

// Match English contractions ('s, 't, 're, 've, 'm, 'll, 'd).
size_t MatchContraction(std::string_view s, size_t pos, bool case_insensitive) noexcept {
  if (pos >= s.size() || s[pos] != '\'' || pos + 1 >= s.size()) return 0;
  auto norm = [case_insensitive](char ch) -> char {
    if (!case_insensitive) return ch;
    return static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  };
  const char c1 = norm(s[pos + 1]);
  if (pos + 2 < s.size()) {
    const char c2 = norm(s[pos + 2]);
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
      return 3;
    }
  }
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
    return 2;
  }
  return 0;
}

// GPT-2 pattern: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void PreTokenizeGpt2Segment(std::string_view text, std::vector<std::string_view>& chunks) {
  const size_t n = text.size();
  size_t pos = 0;
  while (pos < n) {
    // 1. Case-sensitive contractions.
    if (const size_t clen = MatchContraction(text, pos, false); clen > 0) {
      chunks.push_back(text.substr(pos, clen));
      pos += clen;
      continue;
    }

    uint32_t cp = 0;
    size_t clen = 0;
    DecodeUtf8(text, pos, cp, clen);

    // Helper for optional leading ' ' before a class.
    auto try_opt_space_class = [&](auto pred) -> bool {
      size_t p = pos;
      if (cp == ' ' && p + clen < n) {
        uint32_t ncp = 0;
        size_t nlen = 0;
        DecodeUtf8(text, p + clen, ncp, nlen);
        if (pred(ncp)) {
          p += clen;
          while (p < n) {
            DecodeUtf8(text, p, ncp, nlen);
            if (!pred(ncp)) break;
            p += nlen;
          }
          chunks.push_back(text.substr(pos, p - pos));
          pos = p;
          return true;
        }
      }
      if (pred(cp)) {
        p += clen;
        while (p < n) {
          uint32_t ncp = 0;
          size_t nlen = 0;
          DecodeUtf8(text, p, ncp, nlen);
          if (!pred(ncp)) break;
          p += nlen;
        }
        chunks.push_back(text.substr(pos, p - pos));
        pos = p;
        return true;
      }
      return false;
    };

    // 2.  ?\p{L}+
    if (try_opt_space_class(IsUnicodeLetter)) continue;
    // 3.  ?\p{N}+
    if (try_opt_space_class(IsUnicodeDigit)) continue;
    // 4.  ?[^\s\p{L}\p{N}]+
    if (try_opt_space_class([](uint32_t c) {
          return !IsUnicodeSpace(c) && !IsUnicodeLetter(c) && !IsUnicodeDigit(c);
        })) {
      continue;
    }

    // 5 & 6. \s+(?!\S) | \s+
    size_t p = pos;
    size_t last_ws_start = pos;
    size_t ws_count = 0;
    while (p < n) {
      uint32_t wcp = 0;
      size_t wlen = 0;
      DecodeUtf8(text, p, wcp, wlen);
      if (!IsUnicodeSpace(wcp)) break;
      last_ws_start = p;
      p += wlen;
      ++ws_count;
    }
    if (p < n && ws_count > 1) {
      p = last_ws_start;
    }
    chunks.push_back(text.substr(pos, p - pos));
    pos = p;
  }
}

// Pre-tokenizer implementing the exact Llama 3, Qwen2, SmolLM, and GPT-2 regex patterns:
// - Llama3: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// - Qwen2:  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// - SmolLM: two-pass { \p{N}, gpt2 } (splits each number into its own chunk, then applies GPT-2)
// - Gpt2:   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::string_view> PreTokenizeBpe(std::string_view text, PreTokenizerKind pre_kind) {
  std::vector<std::string_view> chunks;
  const size_t n = text.size();
  size_t pos = 0;

  if (pre_kind == PreTokenizerKind::Gpt2) {
    PreTokenizeGpt2Segment(text, chunks);
    return chunks;
  }

  if (pre_kind == PreTokenizerKind::SmolLM) {
    size_t span_start = 0;
    while (pos < n) {
      uint32_t cp = 0;
      size_t clen = 0;
      DecodeUtf8(text, pos, cp, clen);
      if (IsUnicodeDigit(cp)) {
        if (pos > span_start) {
          PreTokenizeGpt2Segment(text.substr(span_start, pos - span_start), chunks);
        }
        chunks.push_back(text.substr(pos, clen));
        pos += clen;
        span_start = pos;
      } else {
        pos += clen;
      }
    }
    if (span_start < n) {
      PreTokenizeGpt2Segment(text.substr(span_start, n - span_start), chunks);
    }
    return chunks;
  }

  // Llama 3 (max_digits = 3) and Qwen2 (max_digits = 1).
  const size_t max_digits = (pre_kind == PreTokenizerKind::Qwen2) ? 1u : 3u;

  while (pos < n) {
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (const size_t clen = MatchContraction(text, pos, true); clen > 0) {
      chunks.push_back(text.substr(pos, clen));
      pos += clen;
      continue;
    }

    uint32_t cp = 0;
    size_t clen = 0;
    DecodeUtf8(text, pos, cp, clen);

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (IsUnicodeLetter(cp)) {
      size_t p = pos + clen;
      while (p < n) {
        uint32_t ncp = 0;
        size_t nlen = 0;
        DecodeUtf8(text, p, ncp, nlen);
        if (!IsUnicodeLetter(ncp)) break;
        p += nlen;
      }
      chunks.push_back(text.substr(pos, p - pos));
      pos = p;
      continue;
    }
    if (!IsNewline(cp) && !IsUnicodeDigit(cp) && pos + clen < n) {
      uint32_t ncp = 0;
      size_t nlen = 0;
      DecodeUtf8(text, pos + clen, ncp, nlen);
      if (IsUnicodeLetter(ncp)) {
        size_t p = pos + clen + nlen;
        while (p < n) {
          DecodeUtf8(text, p, ncp, nlen);
          if (!IsUnicodeLetter(ncp)) break;
          p += nlen;
        }
        chunks.push_back(text.substr(pos, p - pos));
        pos = p;
        continue;
      }
    }

    // 3. \p{N}{1,max_digits}
    if (IsUnicodeDigit(cp)) {
      size_t p = pos + clen;
      size_t count = 1;
      while (p < n && count < max_digits) {
        uint32_t ncp = 0;
        size_t nlen = 0;
        DecodeUtf8(text, p, ncp, nlen);
        if (!IsUnicodeDigit(ncp)) break;
        p += nlen;
        ++count;
      }
      chunks.push_back(text.substr(pos, p - pos));
      pos = p;
      continue;
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    auto is_punct = [](uint32_t c) noexcept {
      return !IsUnicodeSpace(c) && !IsUnicodeLetter(c) && !IsUnicodeDigit(c);
    };
    bool match_punct = false;
    size_t p = pos;
    if (is_punct(cp)) {
      match_punct = true;
      p = pos + clen;
    } else if (cp == ' ' && pos + clen < n) {
      uint32_t ncp = 0;
      size_t nlen = 0;
      DecodeUtf8(text, pos + clen, ncp, nlen);
      if (is_punct(ncp)) {
        match_punct = true;
        p = pos + clen + nlen;
      }
    }
    if (match_punct) {
      while (p < n) {
        uint32_t ncp = 0;
        size_t nlen = 0;
        DecodeUtf8(text, p, ncp, nlen);
        if (!is_punct(ncp)) break;
        p += nlen;
      }
      while (p < n && IsNewline(static_cast<uint8_t>(text[p]))) {
        ++p;
      }
      chunks.push_back(text.substr(pos, p - pos));
      pos = p;
      continue;
    }

    // 5. \s*[\r\n]+
    // 6. \s+(?!\S)
    // 7. \s+
    p = pos;
    size_t last_nl_end = 0;
    size_t last_ws_start = pos;
    size_t ws_count = 0;
    while (p < n) {
      uint32_t wcp = 0;
      size_t wlen = 0;
      DecodeUtf8(text, p, wcp, wlen);
      if (!IsUnicodeSpace(wcp)) break;
      last_ws_start = p;
      p += wlen;
      ++ws_count;
      if (IsNewline(wcp)) {
        last_nl_end = p;
      }
    }
    if (last_nl_end > pos) {
      chunks.push_back(text.substr(pos, last_nl_end - pos));
      pos = last_nl_end;
      continue;
    }
    if (p < n && ws_count > 1) {
      p = last_ws_start;
    }
    chunks.push_back(text.substr(pos, p - pos));
    pos = p;
  }

  return chunks;
}

bool ResolvePreTokenizerKind(const GgufFile& gguf, PreTokenizerKind& out_kind) {
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.pre")) {
    const auto* s = v->AsString();
    if (s == nullptr) {
      return false;
    }
    if (*s == "qwen2" || *s == "deepseek-r1-qwen" || *s == "stablelm2") {
      out_kind = PreTokenizerKind::Qwen2;
      return true;
    }
    if (*s == "llama3" || *s == "llama-v3" || *s == "llama-bpe" || *s == "smaug-bpe" ||
        *s == "falcon3" || *s == "dbrx" || *s == "lfm2") {
      out_kind = PreTokenizerKind::Llama3;
      return true;
    }
    if (*s == "smollm" || *s == "starcoder" || *s == "refact" || *s == "command-r" ||
        *s == "codeshell") {
      out_kind = PreTokenizerKind::SmolLM;
      return true;
    }
    if (*s == "default" || *s == "gpt-2" || *s == "mpt" || *s == "olmo") {
      out_kind = PreTokenizerKind::Gpt2;
      return true;
    }
    // Present but unrecognized pre-tokenizer name: fail rather than silently guessing.
    return false;
  }

  // Architecture fallback only when tokenizer.ggml.pre is absent.
  if (const auto* v = gguf.FindMeta("general.architecture")) {
    if (const auto* arch = v->AsString()) {
      if (*arch == "qwen2" || *arch == "qwen3") {
        out_kind = PreTokenizerKind::Qwen2;
        return true;
      }
      if (*arch == "llama") {
        out_kind = PreTokenizerKind::Llama3;
        return true;
      }
    }
  }
  out_kind = PreTokenizerKind::Gpt2;
  return true;
}

bool ParseHexByteToken(std::string_view tok, uint8_t& out_byte) noexcept {
  if (tok.size() != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>') {
    return false;
  }
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const int hi = hex_val(tok[3]);
  const int lo = hex_val(tok[4]);
  if (hi < 0 || lo < 0) return false;
  out_byte = static_cast<uint8_t>((hi << 4) | lo);
  return true;
}

}  // namespace

bool GgufTokenizer::InitFromGguf(const GgufFile& gguf) {
  kind_ = TokenizerKind::GreedyFallback;
  pre_kind_ = PreTokenizerKind::Gpt2;
  vocab_.clear();
  scores_.clear();
  token_types_.clear();
  token_to_id_.clear();
  bpe_ranks_.clear();
  special_tokens_.clear();
  eog_ids_.clear();
  for (int i = 0; i < 256; ++i) byte_token_ids_[i] = -1;

  bos_id_ = 1;
  eos_id_ = 2;
  unk_id_ = 0;
  add_bos_default_ = true;
  add_space_prefix_ = true;

  if (const auto* v = gguf.FindMeta("general.architecture")) {
    if (const auto* arch = v->AsString()) {
      if (*arch == "qwen2" || *arch == "qwen3") {
        add_bos_default_ = false;
      }
    }
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.bos_token_id")) bos_id_ = v->AsI32(1);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.eos_token_id")) eos_id_ = v->AsI32(2);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.unknown_token_id")) unk_id_ = v->AsI32(0);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.add_bos_token")) {
    add_bos_default_ = v->AsBool(add_bos_default_);
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.add_space_prefix")) {
    add_space_prefix_ = v->AsBool(true);
  }

  if (const auto* v = gguf.FindMeta("tokenizer.ggml.tokens")) {
    if (const auto* arr = v->AsStringArray()) {
      vocab_ = *arr;
    }
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.scores")) {
    if (const auto* arr = v->AsF32Array()) {
      scores_ = *arr;
    }
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.token_type")) {
    if (const auto* arr = v->AsI32Array()) {
      token_types_ = *arr;
    }
  }

  std::string model_type;
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.model")) {
    if (const auto* s = v->AsString()) {
      model_type = *s;
    }
  }

  if (const auto* v = gguf.FindMeta("tokenizer.ggml.merges")) {
    if (const auto* merges = v->AsStringArray()) {
      bpe_ranks_.reserve(merges->size() * 2 + 1);
      for (size_t i = 0; i < merges->size(); ++i) {
        bpe_ranks_.emplace((*merges)[i], static_cast<uint32_t>(i));
      }
    }
  }

  if (!ResolvePreTokenizerKind(gguf, pre_kind_)) {
    return false;
  }

  if (model_type == "gpt2" || (!bpe_ranks_.empty() && model_type != "llama")) {
    kind_ = TokenizerKind::ByteLevelBpe;
  } else if (model_type == "llama" || !scores_.empty()) {
    kind_ = TokenizerKind::SentencePiece;
  } else {
    kind_ = TokenizerKind::GreedyFallback;
  }

  token_to_id_.reserve(vocab_.size() * 2 + 1);
  for (size_t i = 0; i < vocab_.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    token_to_id_.emplace(vocab_[i], id);

    uint8_t byte_val = 0;
    if (ParseHexByteToken(vocab_[i], byte_val)) {
      byte_token_ids_[byte_val] = id;
    }

    const int32_t ttype =
        (i < token_types_.size()) ? token_types_[i] : kTokenTypeNormal;
    if (!vocab_[i].empty() &&
        (ttype == kTokenTypeControl || ttype == kTokenTypeUserDefined)) {
      special_tokens_.emplace_back(vocab_[i], id);
    }
  }

  if (eos_id_ >= 0 && static_cast<size_t>(eos_id_) < vocab_.size()) {
    eog_ids_.insert(eos_id_);
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.eot_token_id")) {
    const int32_t eot = v->AsI32(-1);
    if (eot >= 0 && static_cast<size_t>(eot) < vocab_.size()) {
      eog_ids_.insert(eot);
    }
  }
  for (const char* eog_tok :
       {"<|eot_id|>", "<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|end|>"}) {
    auto it = token_to_id_.find(eog_tok);
    if (it != token_to_id_.end()) {
      eog_ids_.insert(it->second);
    }
  }

  // Sort special tokens longest-first so multi-character control tags match greedily.
  std::sort(special_tokens_.begin(),
            special_tokens_.end(),
            [](const auto& a, const auto& b) {
              if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
              return a.second < b.second;
            });
  return true;
}

bool GgufTokenizer::IsSpecialToken(int32_t token_id) const noexcept {
  if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_.size()) return false;
  if (static_cast<size_t>(token_id) < token_types_.size()) {
    const int32_t t = token_types_[static_cast<size_t>(token_id)];
    return t == kTokenTypeControl || t == kTokenTypeUserDefined || t == kTokenTypeUnused;
  }
  return token_id == bos_id_ || token_id == eos_id_;
}

bool GgufTokenizer::IsEndOfGeneration(int32_t token_id) const noexcept {
  return eog_ids_.find(token_id) != eog_ids_.end();
}

void GgufTokenizer::EncodeBpeSegment(std::string_view segment, std::vector<int32_t>& out) const {
  if (segment.empty()) return;
  const auto& tables = GetGpt2ByteTables();

  struct SymNode {
    std::string text;
    int prev = -1;
    int next = -1;
    bool alive = true;
  };
  struct PairCand {
    uint32_t rank;
    int left;
    int right;
    size_t combined_len;
    bool operator>(const PairCand& o) const noexcept {
      if (rank != o.rank) return rank > o.rank;
      return left > o.left;
    }
  };

  for (const std::string_view chunk : PreTokenizeBpe(segment, pre_kind_)) {
    if (chunk.empty()) continue;

    if (bpe_ranks_.empty()) {
      std::string full_sym;
      full_sym.reserve(chunk.size() * 2);
      for (unsigned char ch : chunk) {
        full_sym += tables.byte_to_utf8[ch];
      }
      const int32_t token = FindTextToken(full_sym);
      if (token >= 0) {
        out.push_back(token);
        continue;
      }
    }

    std::vector<SymNode> nodes;
    nodes.reserve(chunk.size());
    for (size_t i = 0; i < chunk.size(); ++i) {
      SymNode node;
      node.text = tables.byte_to_utf8[static_cast<unsigned char>(chunk[i])];
      node.prev = static_cast<int>(i) - 1;
      node.next = (i + 1 < chunk.size()) ? static_cast<int>(i + 1) : -1;
      nodes.push_back(std::move(node));
    }

    std::priority_queue<PairCand, std::vector<PairCand>, std::greater<PairCand>> pq;
    auto try_push = [&](int l, int r) {
      if (l < 0 || r < 0 || !nodes[static_cast<size_t>(l)].alive ||
          !nodes[static_cast<size_t>(r)].alive) {
        return;
      }
      const std::string& lt = nodes[static_cast<size_t>(l)].text;
      const std::string& rt = nodes[static_cast<size_t>(r)].text;
      std::string key;
      key.reserve(lt.size() + 1 + rt.size());
      key += lt;
      key.push_back(' ');
      key += rt;
      auto it = bpe_ranks_.find(key);
      if (it != bpe_ranks_.end()) {
        pq.push(PairCand{it->second, l, r, lt.size() + rt.size()});
      }
    };

    for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i) {
      try_push(i, i + 1);
    }

    while (!pq.empty()) {
      const PairCand top = pq.top();
      pq.pop();
      SymNode& ln = nodes[static_cast<size_t>(top.left)];
      SymNode& rn = nodes[static_cast<size_t>(top.right)];
      // Reject stale entries where either node has since grown via another merge.
      if (!ln.alive || !rn.alive || ln.next != top.right ||
          ln.text.size() + rn.text.size() != top.combined_len) {
        continue;
      }
      ln.text += rn.text;
      ln.next = rn.next;
      if (rn.next >= 0) {
        nodes[static_cast<size_t>(rn.next)].prev = top.left;
      }
      rn.alive = false;

      if (ln.prev >= 0) try_push(ln.prev, top.left);
      if (ln.next >= 0) try_push(top.left, ln.next);
    }

    for (int i = 0; i >= 0; i = nodes[static_cast<size_t>(i)].next) {
      const SymNode& nd = nodes[static_cast<size_t>(i)];
      if (!nd.alive) continue;
      const int32_t token = FindTextToken(nd.text);
      if (token >= 0) {
        out.push_back(token);
      } else {
        size_t p = 0;
        while (p < nd.text.size()) {
          const size_t cl = Utf8CharLen(nd.text, p);
          const int32_t token = FindTextToken(nd.text.substr(p, cl));
          if (token >= 0) {
            out.push_back(token);
          } else {
            out.push_back(unk_id_);
          }
          p += cl;
        }
      }
    }
  }
}

void GgufTokenizer::EncodeSpmSegment(std::string_view segment,
                                     bool add_leading_space,
                                     std::vector<int32_t>& out) const {
  if (segment.empty()) return;

  std::string norm;
  norm.reserve(segment.size() + 16);
  if (add_leading_space) {
    norm.append(kSpmSpace.data(), kSpmSpace.size());
  }
  for (char c : segment) {
    if (c == ' ') {
      norm.append(kSpmSpace.data(), kSpmSpace.size());
    } else {
      norm.push_back(c);
    }
  }

  struct SymNode {
    std::string text;
    int prev = -1;
    int next = -1;
    bool alive = true;
  };
  struct PairCand {
    float score;
    int left;
    int right;
    size_t combined_len;
    bool operator<(const PairCand& o) const noexcept {
      if (score != o.score) return score < o.score;
      return left > o.left;  // Prefer leftmost on equal score.
    }
  };

  std::vector<SymNode> nodes;
  size_t pos = 0;
  while (pos < norm.size()) {
    const size_t cl = Utf8CharLen(norm, pos);
    SymNode node;
    node.text = norm.substr(pos, cl);
    node.prev = static_cast<int>(nodes.size()) - 1;
    nodes.push_back(std::move(node));
    pos += cl;
  }
  for (size_t i = 0; i + 1 < nodes.size(); ++i) {
    nodes[i].next = static_cast<int>(i + 1);
  }

  std::priority_queue<PairCand> pq;
  auto try_push = [&](int l, int r) {
    if (l < 0 || r < 0 || !nodes[static_cast<size_t>(l)].alive ||
        !nodes[static_cast<size_t>(r)].alive) {
      return;
    }
    const std::string& lt = nodes[static_cast<size_t>(l)].text;
    const std::string& rt = nodes[static_cast<size_t>(r)].text;
    std::string merged;
    merged.reserve(lt.size() + rt.size());
    merged += lt;
    merged += rt;
    const int32_t token = FindTextToken(merged);
    if (token >= 0) {
      const size_t id = static_cast<size_t>(token);
      const float sc = (id < scores_.size()) ? scores_[id] : 0.0f;
      pq.push(PairCand{sc, l, r, lt.size() + rt.size()});
    }
  };

  for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i) {
    try_push(i, i + 1);
  }

  while (!pq.empty()) {
    const PairCand top = pq.top();
    pq.pop();
    SymNode& ln = nodes[static_cast<size_t>(top.left)];
    SymNode& rn = nodes[static_cast<size_t>(top.right)];
    // Reject stale entries where either node has since grown via another merge.
    if (!ln.alive || !rn.alive || ln.next != top.right ||
        ln.text.size() + rn.text.size() != top.combined_len) {
      continue;
    }
    ln.text += rn.text;
    ln.next = rn.next;
    if (rn.next >= 0) {
      nodes[static_cast<size_t>(rn.next)].prev = top.left;
    }
    rn.alive = false;

    if (ln.prev >= 0) try_push(ln.prev, top.left);
    if (ln.next >= 0) try_push(top.left, ln.next);
  }

  for (int i = 0; i >= 0; i = nodes[static_cast<size_t>(i)].next) {
    const SymNode& nd = nodes[static_cast<size_t>(i)];
    if (!nd.alive) continue;
    const int32_t token = FindTextToken(nd.text);
    if (token >= 0) {
      out.push_back(token);
    } else {
      for (unsigned char ch : nd.text) {
        if (byte_token_ids_[ch] >= 0) {
          out.push_back(byte_token_ids_[ch]);
        } else {
          out.push_back(unk_id_);
        }
      }
    }
  }
}

void GgufTokenizer::EncodeGreedySegment(std::string_view segment,
                                        bool parse_control,
                                        std::vector<int32_t>& out) const {
  size_t pos = 0;
  const uint32_t vocab_size = static_cast<uint32_t>(vocab_.size());
  while (pos < segment.size()) {
    size_t best_len = 0;
    int32_t best_id = 0;
    for (size_t id = 0; id < vocab_.size(); ++id) {
      const std::string& tok = vocab_[id];
      if (!tok.empty() && tok.size() > best_len && pos + tok.size() <= segment.size() &&
          segment.compare(pos, tok.size(), tok) == 0 &&
          (parse_control || !IsControlToken(static_cast<int32_t>(id)))) {
        best_len = tok.size();
        best_id = static_cast<int32_t>(id);
      }
    }
    if (best_len > 0) {
      out.push_back(best_id);
      pos += best_len;
    } else {
      const uint32_t fallback_span = vocab_size > 3 ? (vocab_size - 3) : 1;
      const int32_t id =
          static_cast<int32_t>(3u + (static_cast<uint8_t>(segment[pos]) % fallback_span));
      out.push_back(id);
      ++pos;
    }
  }
}

std::vector<int32_t> GgufTokenizer::Encode(std::string_view text, bool add_bos) const {
  std::vector<int32_t> tokens;
  if (add_bos && bos_id_ >= 0 && static_cast<size_t>(bos_id_) < vocab_.size()) {
    tokens.push_back(bos_id_);
  }
  EncodeText(text, true, tokens);
  return tokens;
}

void GgufTokenizer::EncodePlainText(std::string_view text, std::vector<int32_t>& out) const {
  EncodeText(text, false, out);
}

int32_t GgufTokenizer::FindTextToken(const std::string& name) const {
  const auto it = token_to_id_.find(name);
  return it != token_to_id_.end() && !IsControlToken(it->second) ? it->second : -1;
}

bool GgufTokenizer::IsControlToken(int32_t id) const noexcept {
  const size_t i = static_cast<size_t>(id);
  // Some files mark "<|...|>" control tokens as user-defined.
  if (i < token_types_.size()) {
    return token_types_[i] == kTokenTypeControl ||
           (token_types_[i] == kTokenTypeUserDefined && vocab_[i].compare(0, 2, "<|") == 0);
  }
  return id == bos_id_ || id == eos_id_;
}

int32_t GgufTokenizer::FindToken(std::string_view name) const {
  const auto it = token_to_id_.find(std::string(name));
  return it != token_to_id_.end() ? it->second : -1;
}

void GgufTokenizer::EncodeText(std::string_view text, bool parse_control, std::vector<int32_t>& tokens) const {
  if (text.empty()) return;

  // SentencePiece text gets a leading space at the start and after every special token.
  auto encode_plain = [&](std::string_view seg) {
    if (seg.empty()) return;
    switch (kind_) {
      case TokenizerKind::ByteLevelBpe:
        EncodeBpeSegment(seg, tokens);
        break;
      case TokenizerKind::SentencePiece:
        EncodeSpmSegment(seg, add_space_prefix_, tokens);
        break;
      case TokenizerKind::GreedyFallback:
        EncodeGreedySegment(seg, parse_control, tokens);
        break;
    }
  };

  if (special_tokens_.empty() || kind_ == TokenizerKind::GreedyFallback) {
    encode_plain(text);
    return;
  }

  size_t pos = 0;
  size_t plain_start = 0;
  while (pos < text.size()) {
    bool matched = false;
    for (const auto& [sp, sp_id] : special_tokens_) {
      if (pos + sp.size() <= text.size() && text.compare(pos, sp.size(), sp) == 0 &&
          (parse_control || !IsControlToken(sp_id))) {
        encode_plain(text.substr(plain_start, pos - plain_start));
        tokens.push_back(sp_id);
        pos += sp.size();
        plain_start = pos;
        matched = true;
        break;
      }
    }
    if (!matched) {
      ++pos;
    }
  }
  encode_plain(text.substr(plain_start));
}

std::string GgufTokenizer::TokenToPiece(int32_t token_id, bool render_special) const {
  if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_.size()) {
    return {};
  }
  const std::string& raw = vocab_[static_cast<size_t>(token_id)];
  const int32_t ttype = (static_cast<size_t>(token_id) < token_types_.size())
                            ? token_types_[static_cast<size_t>(token_id)]
                            : kTokenTypeNormal;

  if (ttype == kTokenTypeControl || ttype == kTokenTypeUnused) {
    return render_special ? raw : std::string{};
  }
  if (ttype == kTokenTypeUserDefined) {
    return raw;
  }

  if (kind_ == TokenizerKind::GreedyFallback) {
    return raw;
  }

  if (kind_ == TokenizerKind::SentencePiece) {
    uint8_t byte_val = 0;
    if (ttype == kTokenTypeByte || ParseHexByteToken(raw, byte_val)) {
      if (ParseHexByteToken(raw, byte_val)) {
        return std::string(1, static_cast<char>(byte_val));
      }
    }
    std::string out;
    out.reserve(raw.size());
    size_t pos = 0;
    while (pos < raw.size()) {
      if (pos + kSpmSpace.size() <= raw.size() &&
          raw.compare(pos, kSpmSpace.size(), kSpmSpace) == 0) {
        out.push_back(' ');
        pos += kSpmSpace.size();
      } else {
        out.push_back(raw[pos]);
        ++pos;
      }
    }
    return out;
  }

  const auto& tables = GetGpt2ByteTables();
  std::string out;
  out.reserve(raw.size());
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t cl = Utf8CharLen(raw, pos);
    const std::string sym = raw.substr(pos, cl);
    auto it = tables.utf8_to_byte.find(sym);
    if (it != tables.utf8_to_byte.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(sym);
    }
    pos += cl;
  }
  return out;
}

std::string GgufTokenizer::Decode(const int32_t* tokens,
                                  size_t count,
                                  bool skip_special) const {
  if (tokens == nullptr || count == 0) return {};
  std::string out;
  for (size_t i = 0; i < count; ++i) {
    out += TokenToPiece(tokens[i], !skip_special);
  }
  if (kind_ == TokenizerKind::SentencePiece && add_space_prefix_ && !out.empty() &&
      out[0] == ' ') {
    for (size_t i = 0; i < count; ++i) {
      const int32_t id = tokens[i];
      if (skip_special && IsSpecialToken(id)) continue;
      if (id >= 0 && static_cast<size_t>(id) < vocab_.size()) {
        const std::string& raw = vocab_[static_cast<size_t>(id)];
        if (raw.size() >= kSpmSpace.size() && raw.compare(0, kSpmSpace.size(), kSpmSpace) == 0) {
          out.erase(0, 1);
        }
      }
      break;
    }
  }
  return out;
}

}  // namespace litenpu::llm
