#include "llm/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <queue>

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

// Length of a UTF-8 codepoint starting at s[pos].
size_t Utf8CharLen(std::string_view s, size_t pos) noexcept {
  const uint8_t c = static_cast<uint8_t>(s[pos]);
  size_t len = 1;
  if ((c & 0x80u) == 0u) {
    len = 1;
  } else if ((c & 0xE0u) == 0xC0u) {
    len = 2;
  } else if ((c & 0xF0u) == 0xE0u) {
    len = 3;
  } else if ((c & 0xF8u) == 0xF0u) {
    len = 4;
  }
  return std::min(len, s.size() - pos);
}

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
      const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : (256u + extra++);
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

bool IsAsciiLetter(uint8_t c) noexcept {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool IsAsciiDigit(uint8_t c) noexcept { return c >= '0' && c <= '9'; }

bool IsAsciiSpace(uint8_t c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

bool IsLetterByte(uint8_t c) noexcept {
  // Treat ASCII letters and multi-byte UTF-8 lead bytes as word characters.
  return IsAsciiLetter(c) || c >= 0x80u;
}

// Match English contractions ('s, 't, 're, 've, 'm, 'll, 'd) case-insensitively (Llama 3 / Qwen2).
size_t MatchContraction(std::string_view s, size_t pos) noexcept {
  if (pos >= s.size() || s[pos] != '\'' || pos + 1 >= s.size()) return 0;
  const auto lower = [](char ch) -> char {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  };
  const char c1 = lower(s[pos + 1]);
  if (pos + 2 < s.size()) {
    const char c2 = lower(s[pos + 2]);
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
      return 3;
    }
  }
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
    return 2;
  }
  return 0;
}

// Deterministic Unicode-safe pre-tokenizer following Llama 3 / Qwen2 / GPT-2 splitting rules:
// contractions, optional-space + letters, 1-3 digits, optional-space + punctuation, newlines/spaces.
std::vector<std::string_view> PreTokenizeBpe(std::string_view text) {
  std::vector<std::string_view> chunks;
  size_t pos = 0;
  const size_t n = text.size();

  while (pos < n) {
    // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd).
    if (const size_t clen = MatchContraction(text, pos); clen > 0) {
      chunks.push_back(text.substr(pos, clen));
      pos += clen;
      continue;
    }

    const uint8_t c = static_cast<uint8_t>(text[pos]);

    // 2. Newlines (\r?\n+).
    if (c == '\r' || c == '\n') {
      const size_t start = pos;
      while (pos < n && (text[pos] == '\r' || text[pos] == '\n')) {
        ++pos;
      }
      chunks.push_back(text.substr(start, pos - start));
      continue;
    }

    // 3. Digits (groups of up to 3, matching Llama 3 / Qwen2 \p{N}{1,3}).
    if (IsAsciiDigit(c)) {
      const size_t start = pos;
      size_t count = 0;
      while (pos < n && count < 3 && IsAsciiDigit(static_cast<uint8_t>(text[pos]))) {
        ++pos;
        ++count;
      }
      chunks.push_back(text.substr(start, pos - start));
      continue;
    }

    // 4. Optional single leading space followed by letters or punctuation.
    if (c == ' ' && pos + 1 < n) {
      const uint8_t next = static_cast<uint8_t>(text[pos + 1]);
      if (IsLetterByte(next)) {
        const size_t start = pos;
        ++pos;
        while (pos < n && IsLetterByte(static_cast<uint8_t>(text[pos]))) {
          pos += Utf8CharLen(text, pos);
        }
        chunks.push_back(text.substr(start, pos - start));
        continue;
      }
      if (!IsAsciiSpace(next) && !IsAsciiDigit(next)) {
        const size_t start = pos;
        ++pos;
        while (pos < n) {
          const uint8_t nc = static_cast<uint8_t>(text[pos]);
          if (IsAsciiSpace(nc) || IsLetterByte(nc) || IsAsciiDigit(nc)) break;
          ++pos;
        }
        chunks.push_back(text.substr(start, pos - start));
        continue;
      }
    }

    // 5. Letters (without leading space).
    if (IsLetterByte(c)) {
      const size_t start = pos;
      while (pos < n && IsLetterByte(static_cast<uint8_t>(text[pos]))) {
        pos += Utf8CharLen(text, pos);
      }
      chunks.push_back(text.substr(start, pos - start));
      continue;
    }

    // 6. Whitespace run (spaces/tabs). Keep final space attached to the next word when possible.
    if (IsAsciiSpace(c)) {
      const size_t start = pos;
      while (pos < n && IsAsciiSpace(static_cast<uint8_t>(text[pos])) && text[pos] != '\r' &&
             text[pos] != '\n') {
        ++pos;
      }
      if (pos - start > 1 && pos < n && text[pos - 1] == ' ' && text[pos] != '\r' &&
          text[pos] != '\n') {
        --pos;
      }
      chunks.push_back(text.substr(start, pos - start));
      continue;
    }

    // 7. Punctuation / symbol run.
    const size_t start = pos;
    while (pos < n) {
      const uint8_t nc = static_cast<uint8_t>(text[pos]);
      if (IsAsciiSpace(nc) || IsLetterByte(nc) || IsAsciiDigit(nc)) break;
      ++pos;
    }
    chunks.push_back(text.substr(start, pos - start));
  }

  return chunks;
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

void GgufTokenizer::InitFromGguf(const GgufFile& gguf) {
  kind_ = TokenizerKind::GreedyFallback;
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

  if (const auto* v = gguf.FindMeta("tokenizer.ggml.bos_token_id")) bos_id_ = v->AsI32(1);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.eos_token_id")) eos_id_ = v->AsI32(2);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.unknown_token_id")) unk_id_ = v->AsI32(0);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.add_bos_token")) {
    add_bos_default_ = v->AsBool(true);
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
    // Keep first occurrence if duplicates exist.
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
    bool operator>(const PairCand& o) const noexcept {
      if (rank != o.rank) return rank > o.rank;
      return left > o.left;
    }
  };

  for (const std::string_view chunk : PreTokenizeBpe(segment)) {
    if (chunk.empty()) continue;

    // Fast path: whole chunk encoded in GPT-2 byte alphabet is already a single vocab token.
    std::string full_sym;
    full_sym.reserve(chunk.size() * 2);
    for (unsigned char ch : chunk) {
      full_sym += tables.byte_to_utf8[ch];
    }
    if (bpe_ranks_.empty()) {
      auto it = token_to_id_.find(full_sym);
      if (it != token_to_id_.end()) {
        out.push_back(it->second);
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
      std::string key;
      key.reserve(nodes[static_cast<size_t>(l)].text.size() + 1 +
                  nodes[static_cast<size_t>(r)].text.size());
      key += nodes[static_cast<size_t>(l)].text;
      key.push_back(' ');
      key += nodes[static_cast<size_t>(r)].text;
      auto it = bpe_ranks_.find(key);
      if (it != bpe_ranks_.end()) {
        pq.push(PairCand{it->second, l, r});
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
      if (!ln.alive || !rn.alive || ln.next != top.right) {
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
      auto it = token_to_id_.find(nd.text);
      if (it != token_to_id_.end()) {
        out.push_back(it->second);
      } else {
        // Fallback: emit individual UTF-8 GPT-2 byte tokens or unk_id_.
        size_t p = 0;
        while (p < nd.text.size()) {
          const size_t cl = Utf8CharLen(nd.text, p);
          auto bit = token_to_id_.find(nd.text.substr(p, cl));
          if (bit != token_to_id_.end()) {
            out.push_back(bit->second);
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
    std::string merged;
    merged.reserve(nodes[static_cast<size_t>(l)].text.size() +
                   nodes[static_cast<size_t>(r)].text.size());
    merged += nodes[static_cast<size_t>(l)].text;
    merged += nodes[static_cast<size_t>(r)].text;
    auto it = token_to_id_.find(merged);
    if (it != token_to_id_.end()) {
      const size_t id = static_cast<size_t>(it->second);
      const float sc = (id < scores_.size()) ? scores_[id] : 0.0f;
      pq.push(PairCand{sc, l, r});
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
    if (!ln.alive || !rn.alive || ln.next != top.right) {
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
    auto it = token_to_id_.find(nd.text);
    if (it != token_to_id_.end()) {
      out.push_back(it->second);
    } else {
      // Byte fallback via <0xXX> tokens when available.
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
                                        std::vector<int32_t>& out) const {
  size_t pos = 0;
  const uint32_t vocab_size = static_cast<uint32_t>(vocab_.size());
  while (pos < segment.size()) {
    size_t best_len = 0;
    int32_t best_id = 0;
    for (size_t id = 0; id < vocab_.size(); ++id) {
      const std::string& tok = vocab_[id];
      if (!tok.empty() && tok.size() > best_len && pos + tok.size() <= segment.size() &&
          segment.compare(pos, tok.size(), tok) == 0) {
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
  if (text.empty()) return tokens;

  auto encode_plain = [&](std::string_view seg, bool first_segment) {
    if (seg.empty()) return;
    switch (kind_) {
      case TokenizerKind::ByteLevelBpe:
        EncodeBpeSegment(seg, tokens);
        break;
      case TokenizerKind::SentencePiece:
        EncodeSpmSegment(seg, add_space_prefix_ && first_segment, tokens);
        break;
      case TokenizerKind::GreedyFallback:
        EncodeGreedySegment(seg, tokens);
        break;
    }
  };

  if (special_tokens_.empty() || kind_ == TokenizerKind::GreedyFallback) {
    encode_plain(text, true);
    return tokens;
  }

  // Split text around special/control tokens (longest match first).
  size_t pos = 0;
  size_t plain_start = 0;
  bool first_plain = true;
  while (pos < text.size()) {
    bool matched = false;
    for (const auto& [sp, sp_id] : special_tokens_) {
      if (pos + sp.size() <= text.size() && text.compare(pos, sp.size(), sp) == 0) {
        if (pos > plain_start) {
          encode_plain(text.substr(plain_start, pos - plain_start), first_plain);
          first_plain = false;
        }
        tokens.push_back(sp_id);
        pos += sp.size();
        plain_start = pos;
        first_plain = false;
        matched = true;
        break;
      }
    }
    if (!matched) {
      ++pos;
    }
  }
  if (plain_start < text.size()) {
    encode_plain(text.substr(plain_start), first_plain);
  }
  return tokens;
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

  // ByteLevelBpe: invert GPT-2 bytes_to_unicode mapping back to raw UTF-8 bytes.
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
  // SentencePiece models strip the single artificial leading space added by add_space_prefix.
  if (kind_ == TokenizerKind::SentencePiece && add_space_prefix_ && !out.empty() &&
      out[0] == ' ') {
    // Only strip if the first non-special token started with ▁.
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
