#include "llm/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <initializer_list>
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

size_t Utf8CharLen(std::string_view s, size_t pos) noexcept {
  uint32_t cp = 0;
  size_t len = 1;
  DecodeUtf8(s, pos, cp, len);
  return len;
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

bool IsQwen(const GgufFile& gguf) {
  const auto* v = gguf.FindMeta("general.architecture");
  const auto* arch = v != nullptr ? v->AsString() : nullptr;
  return arch != nullptr && (*arch == "qwen2" || *arch == "qwen3");
}

// The rules for the text of a BPE vocabulary, or nullptr if the file names rules that are not known.
const PreTokenizerRules* ResolvePreTokenizer(const GgufFile& gguf) {
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.pre")) {
    const auto* name = v->AsString();
    return name != nullptr ? FindPreTokenizer(*name) : nullptr;
  }
  // Files without a name: go by the architecture.
  if (IsQwen(gguf)) return FindPreTokenizer("qwen2");
  const auto* v = gguf.FindMeta("general.architecture");
  const auto* arch = v != nullptr ? v->AsString() : nullptr;
  if (arch != nullptr && *arch == "llama") return FindPreTokenizer("llama3");
  return FindPreTokenizer("gpt-2");
}

// The space characters of ASCII, which are what lstrip and rstrip remove.
bool IsAsciiSpace(char c) noexcept { return c == ' ' || (c >= '\t' && c <= '\r'); }

bool ContainsAny(std::string_view text, std::initializer_list<std::string_view> parts) {
  return std::any_of(parts.begin(), parts.end(), [&](auto p) { return text.find(p) != std::string_view::npos; });
}

// Removes the spaces that some word-based tokenizers put before punctuation and contractions. The same as llama.cpp and
// the clean_up_tokenization_spaces option of Hugging Face.
void CleanSpaces(std::string& text) {
  const auto replace = [&](std::string_view from, std::string_view to) {
    size_t n = 0;
    for (size_t i = 0; i < text.size();) {
      if (text.compare(i, from.size(), from) == 0) {
        for (const char c : to) text[n++] = c;
        i += from.size();
      } else {
        text[n++] = text[i++];
      }
    }
    text.resize(n);
  };
  for (const char* mark : {" ?", " !", " .", " ,"}) replace(mark, mark + 1);
  replace(" ' ", "'");
  for (const char* suffix : {" 's", " 'm", " 're", " 've"}) replace(suffix, suffix + 1);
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
  pre_tokenizer_ = {};
  whole_words_ = false;
  vocab_.clear();
  scores_.clear();
  token_types_.clear();
  token_to_id_.clear();
  bpe_ranks_.clear();
  special_tokens_.clear();
  for (auto& ids : special_by_first_byte_) ids.clear();
  eog_ids_.clear();
  for (int i = 0; i < 256; ++i) byte_token_ids_[i] = -1;

  bos_id_ = 1;
  eos_id_ = 2;
  unk_id_ = 0;
  add_bos_default_ = !IsQwen(gguf);
  add_eos_default_ = false;
  clean_spaces_ = false;
  add_space_prefix_ = true;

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
  if (kind_ == TokenizerKind::ByteLevelBpe) {
    const PreTokenizerRules* rules = ResolvePreTokenizer(gguf);
    if (rules == nullptr) return false;  // guessing would give wrong tokens without any warning
    pre_tokenizer_ = PreTokenizer(*rules);
    whole_words_ = rules->whole_words;
    add_bos_default_ = rules->add_bos;
    bos_id_ = eos_id_ = 11;  // those of GPT-2
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.bos_token_id")) bos_id_ = v->AsI32(1);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.eos_token_id")) eos_id_ = v->AsI32(2);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.unknown_token_id")) unk_id_ = v->AsI32(0);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.add_bos_token")) add_bos_default_ = v->AsBool(add_bos_default_);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.add_eos_token")) add_eos_default_ = v->AsBool(false);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.clean_spaces")) clean_spaces_ = v->AsBool(false);

  token_to_id_.reserve(vocab_.size() * 2 + 1);
  for (size_t i = 0; i < vocab_.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    token_to_id_.emplace(vocab_[i], id);

    uint8_t byte_val = 0;
    if (ParseHexByteToken(vocab_[i], byte_val)) {
      byte_token_ids_[byte_val] = id;
    }
  }

  if (const auto* v = gguf.FindMeta("tokenizer.ggml.eot_token_id")) {
    const int32_t eot = v->AsI32(-1);
    if (eot >= 0 && static_cast<size_t>(eot) < vocab_.size()) {
      eog_ids_.insert(eot);
    }
  }
  FixTokenTypes();

  // Longest first, so that the longest of several tokens that match at one place is used.
  for (size_t i = 0; i < vocab_.size(); ++i) {
    const int32_t type = i < token_types_.size() ? token_types_[i] : kTokenTypeNormal;
    if (!vocab_[i].empty() &&
        (type == kTokenTypeControl || type == kTokenTypeUserDefined || type == kTokenTypeUnknown)) {
      special_tokens_.push_back({vocab_[i], static_cast<int32_t>(i)});
    }
  }
  std::sort(special_tokens_.begin(), special_tokens_.end(), [](const auto& a, const auto& b) {
    return a.text.size() != b.text.size() ? a.text.size() > b.text.size() : a.id < b.id;
  });
  SetStripping(gguf);
  for (size_t i = 0; i < special_tokens_.size(); ++i) {
    special_by_first_byte_[static_cast<uint8_t>(special_tokens_[i].text[0])].push_back(static_cast<uint32_t>(i));
  }
  return true;
}

// Finds the tokens that end a reply by their names, and corrects the types of some tokens that files often get wrong.
// The names are those of llama.cpp.
void GgufTokenizer::FixTokenTypes() {
  const auto set_type = [&](int32_t id, int32_t type) {
    if (static_cast<size_t>(id) < token_types_.size()) token_types_[static_cast<size_t>(id)] = type;
  };
  for (const char* name :
       {"<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
        "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
        "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>",
        "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>", "[e~[", "<|ifm|im_end|>"}) {
    const int32_t id = FindToken(name);
    if (id < 0) continue;
    eog_ids_.insert(id);
    set_type(id, kTokenTypeControl);
  }
  // In the formats of gpt-oss and Solar, <|end|> only ends one part of a reply.
  const bool harmony = FindToken("<|return|>") >= 0 && FindToken("<|call|>") >= 0;
  const bool solar = FindToken("<|flush|>") >= 0 && (FindToken("<|calls|>") >= 0 || FindToken("<|call|>") >= 0);
  if (harmony || solar) eog_ids_.erase(FindToken("<|end|>"));
  // Gemma 4 has an ordinary token "</s>", for HTML.
  if (FindToken("<|tool_response>") >= 0 && FindToken("</s>") >= 0) {
    eog_ids_.erase(FindToken("</s>"));
    set_type(FindToken("</s>"), kTokenTypeNormal);
  }
  if (eos_id_ >= 0 && static_cast<size_t>(eos_id_) < vocab_.size()) eog_ids_.insert(eos_id_);
}

// Special tokens can remove the spaces next to them. GGUF files do not say which do, so like llama.cpp, go by the name
// of the model.
void GgufTokenizer::SetStripping(const GgufFile& gguf) {
  const auto text = [&](const char* key) {
    const auto* v = gguf.FindMeta(key);
    const auto* s = v != nullptr ? v->AsString() : nullptr;
    return s != nullptr ? *s : std::string();
  };
  const std::string pre = text("tokenizer.ggml.pre");
  std::string name = text("general.name");
  for (char& c : name) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
  const bool phi3 = ContainsAny(name, {"phi-3", "phi3"});
  const std::string_view mask = ContainsAny(pre, {"jina-v2-de", "jina-v2-es"}) ? "<mask>"
                                : ContainsAny(name, {"modern-bert"})          ? "[MASK]"
                                                                              : "";
  for (SpecialToken& t : special_tokens_) {
    t.strip_left = !mask.empty() && t.text == mask;
    t.strip_right = phi3 && t.text != "<unk>" && t.text != "<s>" && t.text != "<|endoftext|>";
  }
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

  for (const std::string_view chunk : pre_tokenizer_.Split(segment)) {
    if (whole_words_ || bpe_ranks_.empty()) {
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
          const int32_t part = FindTextToken(nd.text.substr(p, cl));
          if (part >= 0) out.push_back(part);  // these vocabularies have no token for unknown text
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
                                        const std::vector<std::pair<size_t, bool>>& parts,
                                        std::vector<int32_t>& out) const {
  size_t pos = 0;
  const uint32_t vocab_size = static_cast<uint32_t>(vocab_.size());
  auto part = parts.begin();
  while (pos < segment.size()) {
    while (part != parts.end() && part->first <= pos) ++part;
    size_t best_len = 0;
    int32_t best_id = 0;
    for (size_t id = 0; id < vocab_.size(); ++id) {
      const std::string& tok = vocab_[id];
      if (!tok.empty() && tok.size() > best_len && pos + tok.size() <= segment.size() &&
          segment.compare(pos, tok.size(), tok) == 0 &&
          ((part != parts.end() && part->second && pos + tok.size() <= part->first) || !IsControlToken(static_cast<int32_t>(id)))) {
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
  EncodeText(text, {{text.size(), true}}, tokens);
  return tokens;
}

void GgufTokenizer::EncodePlainText(std::string_view text, std::vector<int32_t>& out) const {
  EncodeText(text, {{text.size(), false}}, out);
}

void GgufTokenizer::EncodeMarkedText(std::string_view text,
                                     const std::vector<std::pair<size_t, bool>>& parts,
                                     std::vector<int32_t>& out) const {
  EncodeText(text, parts, out);
}

int32_t GgufTokenizer::FindTextToken(const std::string& name) const {
  const auto it = token_to_id_.find(name);
  return it != token_to_id_.end() && !IsControlToken(it->second) ? it->second : -1;
}

bool GgufTokenizer::IsControlToken(int32_t id) const noexcept {
  const size_t i = static_cast<size_t>(id);
  // Some files mark "<|...|>" control tokens as user-defined.
  if (i < token_types_.size()) {
    return token_types_[i] == kTokenTypeControl || token_types_[i] == kTokenTypeUnknown ||
           (token_types_[i] == kTokenTypeUserDefined && vocab_[i].compare(0, 2, "<|") == 0);
  }
  return id == bos_id_ || id == eos_id_;
}

int32_t GgufTokenizer::FindToken(std::string_view name) const {
  const auto it = token_to_id_.find(std::string(name));
  return it != token_to_id_.end() ? it->second : -1;
}

void GgufTokenizer::EncodeText(std::string_view text,
                               const std::vector<std::pair<size_t, bool>>& parts,
                               std::vector<int32_t>& tokens) const {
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
        EncodeGreedySegment(seg, parts, tokens);  // seg is always the whole text
        break;
    }
  };

  if (special_tokens_.empty() || kind_ == TokenizerKind::GreedyFallback) {
    encode_plain(text);
    return;
  }

  size_t pos = 0;
  size_t plain_start = 0;
  auto part = parts.begin();
  while (pos < text.size()) {
    while (part != parts.end() && part->first <= pos) ++part;
    const SpecialToken* found = nullptr;
    for (const uint32_t i : special_by_first_byte_[static_cast<uint8_t>(text[pos])]) {
      const SpecialToken& t = special_tokens_[i];
      const bool may_be_control = part != parts.end() && part->second && pos + t.text.size() <= part->first;
      if (text.compare(pos, t.text.size(), t.text) == 0 && (may_be_control || !IsControlToken(t.id))) {
        found = &t;
        break;
      }
    }
    if (found == nullptr) {
      ++pos;
      continue;
    }
    size_t plain_end = pos;
    while (found->strip_left && plain_end > plain_start && IsAsciiSpace(text[plain_end - 1u])) --plain_end;
    encode_plain(text.substr(plain_start, plain_end - plain_start));
    tokens.push_back(found->id);
    pos += found->text.size();
    while (found->strip_right && pos < text.size() && IsAsciiSpace(text[pos])) ++pos;
    plain_start = pos;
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
  if (clean_spaces_) CleanSpaces(out);
  return out;
}

}  // namespace litenpu::llm
