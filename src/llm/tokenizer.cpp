#include "llm/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <queue>

#include "llm/unicode.hpp"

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

// No real vocabulary comes close to this. It bounds the time that a hostile file can cost.
constexpr size_t kMaxPieceBytes = 4096;
constexpr size_t kMaxReplacedBytes = 256;

// Encodes a Unicode codepoint into UTF-8.
std::string EncodeUtf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80u) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp >= 0x10000u) {
    s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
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

bool GetBool(const GgufFile& gguf, const char* key, bool otherwise) {
  const auto* v = gguf.FindMeta(key);
  return v != nullptr ? v->AsBool(otherwise) : otherwise;
}

std::string UnescapeSpaces(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (size_t pos = 0; pos < raw.size();) {
    const bool space = raw.compare(pos, kSpmSpace.size(), kSpmSpace) == 0;
    out.push_back(space ? ' ' : raw[pos]);
    pos += space ? kSpmSpace.size() : 1u;
  }
  return out;
}

std::string EscapeSpaces(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 16u);
  for (const char c : text) {
    if (c == ' ') {
      out += kSpmSpace;
    } else {
      out.push_back(c);
    }
  }
  return out;
}

// The tokens of RWKV files are written with \t, \n, \r, \xAB and a backslash before other characters.
std::string UnescapeRwkv(std::string_view text) {
  std::string out;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '\\' || i + 1u == text.size()) {
      out.push_back(text[i]);
      continue;
    }
    const char c = text[++i];
    uint8_t byte = 0;
    if (c == 'x' && i + 2u < text.size() && ParseHexByteToken("<0x" + std::string(text.substr(i + 1u, 2)) + ">", byte)) {
      out.push_back(static_cast<char>(byte));
      i += 2u;
    } else {
      out.push_back(c == 't' ? '\t' : c == 'n' ? '\n' : c == 'r' ? '\r' : c);
    }
  }
  return out;
}

// The characters that BERT makes words of their own. The same as in llama.cpp and the tokenizers library.
bool IsSingleCharacterWord(uint32_t cp) noexcept {
  const auto cls = unicode::ClassOf(cp);
  return cls == unicode::CharClass::Punct || (cp < 0x7Fu && cls == unicode::CharClass::Symbol) ||
         (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x20000u && cp <= 0x2A6DFu) ||
         (cp >= 0x2A700u && cp <= 0x2B81Fu) || (cp >= 0x2B920u && cp <= 0x2CEAFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
         (cp >= 0x2F800u && cp <= 0x2FA1Fu);
}

}  // namespace

bool GgufTokenizer::InitFromGguf(const GgufFile& gguf) {
  kind_ = TokenizerKind::GreedyFallback;
  pre_tokenizer_ = {};
  whole_words_ = false;
  vocab_.clear();
  pieces_.clear();
  index_ = {};
  char_map_.clear();
  replacements_.clear();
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
  pair_separator_id_ = -1;
  clean_spaces_ = false;
  add_space_prefix_ = true;
  space_only_at_start_ = false;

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

  if (model_type == "gemma4") {
    kind_ = TokenizerKind::CharacterBpe;
  } else if (model_type == "bert") {
    kind_ = TokenizerKind::WordPiece;
  } else if (model_type == "t5") {
    kind_ = TokenizerKind::Unigram;
  } else if (model_type == "rwkv") {
    kind_ = TokenizerKind::Rwkv;
  } else if (model_type == "gpt2" || (!bpe_ranks_.empty() && model_type != "llama")) {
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
  } else if (kind_ == TokenizerKind::CharacterBpe) {
    if (bpe_ranks_.empty()) return false;
    bos_id_ = eos_id_ = unk_id_ = -1;
    add_space_prefix_ = GetBool(gguf, "tokenizer.ggml.add_space_prefix", false);
  } else if (kind_ == TokenizerKind::WordPiece) {
    // Texts end with a separator, which other vocabularies call the end token.
    bos_id_ = 101;
    eos_id_ = 102;
    unk_id_ = 100;
    if (const auto* v = gguf.FindMeta("tokenizer.ggml.seperator_token_id")) eos_id_ = v->AsI32(102);
    add_eos_default_ = clean_spaces_ = true;
  } else if (kind_ == TokenizerKind::Unigram) {
    bos_id_ = -1;
    eos_id_ = 1;
    unk_id_ = 2;
    add_bos_default_ = false;
    add_eos_default_ = true;
  } else if (kind_ == TokenizerKind::Rwkv) {
    bos_id_ = eos_id_ = unk_id_ = -1;
    add_bos_default_ = false;
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.bos_token_id")) bos_id_ = v->AsI32(1);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.eos_token_id")) {
    if (kind_ != TokenizerKind::WordPiece) eos_id_ = v->AsI32(2);
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.unknown_token_id")) unk_id_ = v->AsI32(0);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.add_bos_token")) add_bos_default_ = v->AsBool(add_bos_default_);
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.add_eos_token")) add_eos_default_ = v->AsBool(add_eos_default_);
  if (GetBool(gguf, "tokenizer.ggml.add_sep_token", false)) {
    if (const auto* v = gguf.FindMeta("tokenizer.ggml.seperator_token_id")) pair_separator_id_ = v->AsI32(-1);
  }
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.clean_spaces")) clean_spaces_ = v->AsBool(clean_spaces_);
  // These two have to be there, whatever the file says.
  if (kind_ == TokenizerKind::CharacterBpe || kind_ == TokenizerKind::WordPiece) add_bos_default_ = true;
  if (kind_ == TokenizerKind::WordPiece) add_eos_default_ = true;
  if (const auto* v = gguf.FindMeta("tokenizer.ggml.metaspace.prepend_scheme")) {
    const auto* scheme = v->AsString();
    space_only_at_start_ = scheme != nullptr && *scheme == "first";
    if (kind_ == TokenizerKind::CharacterBpe && space_only_at_start_) add_space_prefix_ = true;
  }

  token_to_id_.reserve(vocab_.size() * 2 + 1);
  for (size_t i = 0; i < vocab_.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    token_to_id_.emplace(vocab_[i], id);

    uint8_t byte_val = 0;
    if (ParseHexByteToken(vocab_[i], byte_val)) {
      byte_token_ids_[byte_val] = id;
    }
  }

  FindSpecialIds(gguf);
  FixTokenTypes(gguf);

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
  switch (kind_) {
    case TokenizerKind::WordPiece: return InitWordPiece(gguf);
    case TokenizerKind::Unigram: return InitUnigram(gguf);
    case TokenizerKind::Rwkv: return InitRwkv();
    default: return true;
  }
}

bool GgufTokenizer::IndexPieces(const std::vector<std::string>& pieces) {
  std::vector<int32_t> ids;
  ids.reserve(pieces.size());
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (pieces[i].size() > kMaxPieceBytes) return false;
    if (!pieces[i].empty() && !IsControlToken(static_cast<int32_t>(i))) ids.push_back(static_cast<int32_t>(i));
  }
  index_.Build(pieces, std::move(ids));
  return true;
}

bool GgufTokenizer::InitWordPiece(const GgufFile& gguf) {
  lowercase_ = GetBool(gguf, "tokenizer.ggml.normalizer.lowercase", true);
  strip_accents_ = GetBool(gguf, "tokenizer.ggml.normalizer.strip_accents", lowercase_);
  return IndexPieces(vocab_);
}

bool GgufTokenizer::InitUnigram(const GgufFile& gguf) {
  if (scores_.size() < vocab_.size()) return false;
  // Text would have to be composed first. Skipping that would give wrong tokens without any warning.
  if (GetBool(gguf, "tokenizer.ggml.normalizer.nfc", false)) return false;
  add_space_prefix_ = GetBool(gguf, "tokenizer.ggml.add_space_prefix", false);
  merge_spaces_ = GetBool(gguf, "tokenizer.ggml.remove_extra_whitespaces", false);

  float lowest = std::numeric_limits<float>::max();
  size_t bytes = 0;
  for (size_t i = 0; i < vocab_.size(); ++i) {
    const int32_t type = i < token_types_.size() ? token_types_[i] : kTokenTypeNormal;
    if (type == kTokenTypeNormal) lowest = std::min(lowest, scores_[i]);
    if (type == kTokenTypeByte) ++bytes;
  }
  unknown_score_ = static_cast<double>(lowest - 10.0f);
  has_all_bytes_ = bytes == 256u && std::all_of(std::begin(byte_token_ids_), std::end(byte_token_ids_),
                                                [](int32_t id) { return id >= 0; });

  if (const auto* v = gguf.FindMeta("tokenizer.ggml.precompiled_charsmap")) {
    // The size of the double array in bytes, the array, and the replacements.
    const auto* map = v->AsByteArray();
    if (map == nullptr || map->size() < 4u) return false;
    const auto word = [&](size_t at) {
      return static_cast<uint32_t>((*map)[at]) | static_cast<uint32_t>((*map)[at + 1u]) << 8 |
             static_cast<uint32_t>((*map)[at + 2u]) << 16 | static_cast<uint32_t>((*map)[at + 3u]) << 24;
    };
    const size_t size = word(0);
    if (size % 4u != 0u || size >= map->size() - 4u) return false;
    for (size_t at = 4; at < size + 4u; at += 4u) char_map_.push_back(word(at));
    replacements_.assign(map->begin() + static_cast<std::ptrdiff_t>(size + 4u), map->end());
    for (size_t at = 0; at < replacements_.size();) {
      const size_t end = replacements_.find('\0', at);
      if (end - at > kMaxReplacedBytes) return false;  // also if its zero is missing
      at = end + 1u;
    }
  }
  return IndexPieces(vocab_);
}

bool GgufTokenizer::InitRwkv() {
  pieces_.reserve(vocab_.size());
  for (const std::string& raw : vocab_) pieces_.push_back(UnescapeRwkv(raw));
  return IndexPieces(pieces_);
}

// Takes the tokens that the file names, and otherwise looks for the usual names. Those are from llama.cpp, except that the
// first one in this order counts if a vocabulary has several.
void GgufTokenizer::FindSpecialIds(const GgufFile& gguf) {
  const auto valid = [&](int32_t id) { return id >= 0 && static_cast<size_t>(id) < vocab_.size() ? id : -1; };
  const auto find = [&](std::initializer_list<const char*> keys, std::initializer_list<const char*> names) {
    for (const char* key : keys) {
      const auto* v = gguf.FindMeta(std::string("tokenizer.ggml.") + key + "_token_id");
      if (v != nullptr && valid(v->AsI32(-1)) >= 0) return v->AsI32(-1);
    }
    for (const char* name : names) {
      const int32_t id = FindToken(name);
      if (id < 0) continue;
      if (static_cast<size_t>(id) < token_types_.size()) token_types_[static_cast<size_t>(id)] = kTokenTypeControl;
      return id;
    }
    return -1;
  };
  const auto set = [&](SpecialTokenKind kind, int32_t id) { special_ids_[static_cast<size_t>(kind)] = id; };
  set(SpecialTokenKind::Bos, valid(bos_id_));
  set(SpecialTokenKind::Eos, valid(eos_id_));
  // In the formats of gpt-oss and Solar, other tokens than <|end|> end a turn. The last three names end a whole text.
  set(SpecialTokenKind::EndOfTurn,
      find({"eot"}, {"<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<turn|>", "<|return|>", "<|flush|>", "<|end|>",
                     "<end_of_utterance>", "<EOT>", "_<EOT>", "[EOT]", "<|eot|>", "<|ifm|im_end|>", "[e~[", "<|endoftext|>", "<|end_of_text|>",
                     "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"}));
  const bool has_end_separator = kind_ == TokenizerKind::WordPiece;
  const int32_t separator = find({"seperator"}, {});
  set(SpecialTokenKind::Separator, separator < 0 && has_end_separator ? valid(eos_id_) : separator);
  const int32_t padding = find({"padding"}, {});
  const bool pads_with_first = kind_ == TokenizerKind::WordPiece || kind_ == TokenizerKind::Unigram;
  set(SpecialTokenKind::Padding, padding < 0 && pads_with_first ? valid(0) : padding);
  set(SpecialTokenKind::InfillPrefix,
      find({"fim_pre", "prefix"}, {"<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>",
                                   "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "begin\xEF\xBD\x9C>", "<PRE>",
                                   "\xE2\x96\x81<PRE>", "<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>"}));
  set(SpecialTokenKind::InfillSuffix,
      find({"fim_suf", "suffix"}, {"<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>",
                                   "<\xEF\xBD\x9C" "fim\xE2\x96\x81hole\xEF\xBD\x9C>", "<SUF>",
                                   "\xE2\x96\x81<SUF>", "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>"}));
  set(SpecialTokenKind::InfillMiddle,
      find({"fim_mid", "middle"}, {"<|fim_middle|>", "<fim-middle>", "<fim_middle>",
                                   "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "end\xEF\xBD\x9C>", "<MID>",
                                   "\xE2\x96\x81<MID>", "<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>"}));
  set(SpecialTokenKind::InfillRepository,
      find({"fim_rep"}, {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"}));
  set(SpecialTokenKind::InfillFile, find({"fim_sep"}, {"<|file_sep|>", "<|plamo:file_separator|>"}));
  infill_padding_id_ = find({"fim_pad"}, {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"});
  end_of_message_id_ = find({"eom"}, {"<|eom_id|>"});
}

// Finds the tokens that end a reply by their names, and corrects the types of some tokens that files often get wrong.
// The names are those of llama.cpp.
void GgufTokenizer::FixTokenTypes(const GgufFile& gguf) {
  // The text for the middle is over when the next file or repository begins.
  for (const int32_t id : {special_ids_[static_cast<size_t>(SpecialTokenKind::EndOfTurn)], end_of_message_id_,
                           special_ids_[static_cast<size_t>(SpecialTokenKind::InfillRepository)],
                           special_ids_[static_cast<size_t>(SpecialTokenKind::InfillFile)], infill_padding_id_}) {
    if (id >= 0) eog_ids_.insert(id);
  }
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
  // Flint ends its turn with the name of the next role.
  const auto* pre = gguf.FindMeta("tokenizer.ggml.pre");
  if (pre != nullptr && pre->AsString() != nullptr && *pre->AsString() == "flint") {
    for (const char* name : {"<|user|>", "<|observation|>"}) {
      if (FindToken(name) >= 0) eog_ids_.insert(FindToken(name));
      set_type(FindToken(name), kTokenTypeControl);
    }
  }
  // Gemma 4 and others have an ordinary token "</s>", for HTML.
  const bool has_html = FindToken("<|tool_response>") >= 0 || FindToken("<|plamo:eos|>") >= 0 ||
                        FindToken("<rfl:parameter name=\"") >= 0;
  if (has_html && FindToken("</s>") >= 0) {
    eog_ids_.erase(FindToken("</s>"));
    set_type(FindToken("</s>"), kTokenTypeNormal);
  }
  if (eos_id_ >= 0 && static_cast<size_t>(eos_id_) < vocab_.size()) eog_ids_.insert(eos_id_);
  int32_t& end_of_turn = special_ids_[static_cast<size_t>(SpecialTokenKind::EndOfTurn)];
  if (end_of_turn >= 0 && !IsEndOfGeneration(end_of_turn)) end_of_turn = SpecialId(SpecialTokenKind::Eos);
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

bool GgufTokenizer::IsHidden(int32_t token_id) const noexcept {
  if (token_id < 0 || static_cast<size_t>(token_id) >= token_types_.size()) return false;
  const int32_t type = token_types_[static_cast<size_t>(token_id)];
  return type == kTokenTypeControl || (type == kTokenTypeUnused && kind_ != TokenizerKind::Rwkv);
}

int32_t GgufTokenizer::SpecialId(SpecialTokenKind kind) const noexcept {
  const auto index = static_cast<size_t>(kind);
  return index < std::size(special_ids_) ? special_ids_[index] : -1;
}

bool GgufTokenizer::IsEndOfGeneration(int32_t token_id) const noexcept {
  return eog_ids_.find(token_id) != eog_ids_.end();
}

void GgufTokenizer::MergeSymbols(std::vector<std::string> symbols, std::vector<std::string>& out) const {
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

  out.clear();
  if (symbols.empty()) return;
  std::vector<SymNode> nodes;
  nodes.reserve(symbols.size());
  for (size_t i = 0; i < symbols.size(); ++i) {
    SymNode node;
    node.text = std::move(symbols[i]);
    node.prev = static_cast<int>(i) - 1;
    node.next = (i + 1 < symbols.size()) ? static_cast<int>(i + 1) : -1;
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
    out.push_back(std::move(nodes[static_cast<size_t>(i)].text));
  }
}

void GgufTokenizer::EncodeBpeSegment(std::string_view segment, std::vector<int32_t>& out) const {
  const auto& tables = GetGpt2ByteTables();
  std::vector<std::string> merged;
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

    std::vector<std::string> symbols;
    symbols.reserve(chunk.size());
    for (const char c : chunk) symbols.push_back(tables.byte_to_utf8[static_cast<unsigned char>(c)]);
    MergeSymbols(std::move(symbols), merged);
    for (const std::string& text : merged) {
      const int32_t token = FindTextToken(text);
      if (token >= 0) {
        out.push_back(token);
        continue;
      }
      for (size_t p = 0; p < text.size();) {
        const size_t cl = Utf8CharLen(text, p);
        const int32_t part = FindTextToken(text.substr(p, cl));
        if (part >= 0) out.push_back(part);  // these vocabularies have no token for unknown text
        p += cl;
      }
    }
  }
}

void GgufTokenizer::EncodeCharacterBpeSegment(std::string_view segment,
                                              bool add_leading_space,
                                              std::vector<int32_t>& out) const {
  std::string text = EscapeSpaces(segment);
  if (add_leading_space) text.insert(0, kSpmSpace);
  std::vector<std::string> merged;
  // Lines, and the newlines between them, are encoded on their own.
  for (size_t begin = 0; begin < text.size();) {
    const bool newlines = text[begin] == '\n';
    const size_t end = std::min(newlines ? text.find_first_not_of('\n', begin) : text.find('\n', begin), text.size());
    if (newlines) {
      const int32_t token = FindTextToken(text.substr(begin, end - begin));
      if (token >= 0) {
        out.push_back(token);
        begin = end;
        continue;
      }
    }
    std::vector<std::string> symbols;
    while (begin < end) {
      const size_t length = Utf8CharLen(text, begin);
      symbols.push_back(text.substr(begin, length));
      begin += length;
    }
    MergeSymbols(std::move(symbols), merged);
    for (const std::string& piece : merged) {
      const int32_t token = FindTextToken(piece);
      if (token >= 0) {
        out.push_back(token);
        continue;
      }
      for (const char c : piece) {
        const int32_t byte = byte_token_ids_[static_cast<uint8_t>(c)];
        if (byte >= 0) out.push_back(byte);
      }
    }
  }
}

void GgufTokenizer::EncodeWordPieceSegment(std::string_view segment, std::vector<int32_t>& out) const {
  // The first piece of a word starts with a space in these files. The others start with "##" elsewhere.
  std::string word(kSpmSpace);
  const auto finish_word = [&] {
    if (word.size() == kSpmSpace.size()) return;
    const size_t first = out.size();
    for (size_t begin = 0; begin < word.size();) {
      int32_t best = -1;
      size_t best_end = begin;
      PieceIndex::Cursor cursor;
      for (size_t at = begin; at < word.size() && index_.Next(vocab_, cursor, word[at]); ++at) {
        const int32_t token = index_.Token(vocab_, cursor);
        if (token < 0) continue;
        best = token;
        best_end = at + 1u;
      }
      if (best < 0) {  // the whole word is unknown then
        out.resize(first);
        if (unk_id_ >= 0) out.push_back(unk_id_);
        break;
      }
      out.push_back(best);
      begin = best_end;
    }
    word.resize(kSpmSpace.size());
  };
  for (size_t pos = 0; pos < segment.size();) {
    uint32_t cp = 0;
    size_t length = 1;
    DecodeUtf8(segment, pos, cp, length);
    const std::string_view text = segment.substr(pos, length);
    pos += length;
    const uint32_t base = strip_accents_ ? unicode::BaseOf(cp) : cp;
    const auto cls = unicode::ClassOf(base);
    if (cls == unicode::CharClass::Space) {
      finish_word();
      continue;
    }
    if (base == 0u || base == 0xFFFDu || cls == unicode::CharClass::Control ||
        (strip_accents_ && cls == unicode::CharClass::Mark)) {
      continue;
    }
    const uint32_t normal = lowercase_ ? unicode::ToLower(base) : base;
    const bool alone = IsSingleCharacterWord(base);
    if (alone) finish_word();
    if (normal == cp) {
      word += text;
    } else {
      word += EncodeUtf8(normal);
    }
    if (alone) finish_word();
  }
  finish_word();
}

// The map is a trie in one array. The entry of a node holds the byte that leads to it in bits 0 to 7 (bit 31 is not
// set), whether a replacement ends there in bit 8, and an offset in bits 10 to 30, times 256 if bit 9 is set. Its own
// place XOR that offset is the place of its replacement, and that XOR the next byte is the place of the next node.
size_t GgufTokenizer::FindReplacement(std::string_view text, std::string_view& out) const {
  if (char_map_.empty()) return 0;
  const auto base = [](uint32_t entry) { return entry >> 10 << ((entry & (1u << 9)) >> 6); };
  size_t found = 0;
  uint32_t at = base(char_map_[0]);
  for (size_t i = 0; i < text.size() && i < kMaxReplacedBytes; ++i) {
    const uint32_t byte = static_cast<uint8_t>(text[i]);
    at ^= byte;
    if (byte == 0u || at >= char_map_.size()) break;
    const uint32_t entry = char_map_[at];
    if ((entry & (1u << 31 | 0xFFu)) != byte) break;
    at ^= base(entry);
    if (at >= char_map_.size()) break;
    if ((entry >> 8 & 1u) != 0u) {
      const size_t place = char_map_[at] & ~(1u << 31);
      if (place >= replacements_.size()) break;
      found = i + 1u;
      out = std::string_view(replacements_.c_str() + place);
    }
  }
  return found;
}

std::string GgufTokenizer::NormalizeForUnigram(std::string_view text) const {
  std::string out;
  out.reserve(text.size() * 3u);
  bool space_added = false;
  bool in_word = false;
  for (size_t pos = 0; pos < text.size();) {
    std::string_view part;
    size_t length = FindReplacement(text.substr(pos), part);
    if (length == 0u) {
      uint32_t cp = 0;
      DecodeUtf8(text, pos, cp, length);
      part = cp == 0xFFFDu ? std::string_view("\xEF\xBF\xBD") : text.substr(pos, length);
    }
    pos += length;
    for (const char c : part) {
      if (c == ' ') {
        in_word = false;
        if (!merge_spaces_) out += kSpmSpace;
        continue;
      }
      if (!in_word && ((add_space_prefix_ && !space_added) || merge_spaces_)) {
        out += kSpmSpace;
        space_added = true;
      }
      in_word = true;
      out.push_back(c);
    }
  }
  return out;
}

// Finds the tokens with the highest sum of scores (Viterbi), as SentencePiece does.
void GgufTokenizer::EncodeUnigramSegment(std::string_view segment, std::vector<int32_t>& out) const {
  const std::string text = NormalizeForUnigram(segment);
  struct Best {
    double score = -std::numeric_limits<double>::max();
    size_t begin = 0;
    int32_t token = -1;  // -1: unknown
  };
  std::vector<Best> best(text.size() + 1u);  // the last token of the best way to each place
  best[0].score = 0.0;
  const auto offer = [&](size_t begin, size_t end, int32_t token, double score) {
    if (best[begin].score + score > best[end].score) best[end] = {best[begin].score + score, begin, token};
  };
  for (size_t begin = 0; begin < text.size();) {
    const uint8_t lead = static_cast<uint8_t>(text[begin]);
    const size_t length =
        std::min<size_t>(lead < 0xC0u ? 1u : lead < 0xE0u ? 2u : lead < 0xF0u ? 3u : 4u, text.size() - begin);
    bool known = false;
    PieceIndex::Cursor cursor;
    for (size_t at = begin; at < text.size() && index_.Next(vocab_, cursor, text[at]); ++at) {
      const int32_t token = index_.Token(vocab_, cursor);
      if (token < 0) continue;
      const size_t id = static_cast<size_t>(token);
      const bool user_defined = id < token_types_.size() && token_types_[id] == kTokenTypeUserDefined;
      known = known || at + 1u - begin == length;
      offer(begin, at + 1u, token, user_defined ? 0.0 : static_cast<double>(scores_[id]));
    }
    if (!known) offer(begin, begin + length, -1, unknown_score_);
    begin += length;
  }

  // Go back from the end. Unknown characters in a row become one token, unless there are tokens for their bytes.
  const size_t first = out.size();
  bool after_unknown = false;
  for (size_t end = text.size(); end > 0u; end = best[end].begin) {
    const Best& b = best[end];
    if (b.token >= 0) {
      out.push_back(b.token);
    } else if (has_all_bytes_) {
      for (size_t at = end; at > b.begin; --at) out.push_back(byte_token_ids_[static_cast<uint8_t>(text[at - 1u])]);
    } else if (!after_unknown && unk_id_ >= 0) {
      out.push_back(unk_id_);
    }
    after_unknown = b.token < 0;
  }
  std::reverse(out.begin() + static_cast<std::ptrdiff_t>(first), out.end());
}

void GgufTokenizer::EncodeRwkvSegment(std::string_view segment, std::vector<int32_t>& out) const {
  for (size_t begin = 0; begin < segment.size();) {
    int32_t best = unk_id_;
    size_t end = begin + 1u;
    PieceIndex::Cursor cursor;
    for (size_t at = begin; at < segment.size() && index_.Next(pieces_, cursor, segment[at]); ++at) {
      const int32_t token = index_.Token(pieces_, cursor);
      if (token < 0) continue;
      best = token;
      end = at + 1u;
    }
    if (best >= 0) out.push_back(best);
    begin = end;
  }
}

void GgufTokenizer::EncodeSpmSegment(std::string_view segment,
                                     bool add_leading_space,
                                     std::vector<int32_t>& out) const {
  if (segment.empty()) return;

  std::string norm = EscapeSpaces(segment);
  if (add_leading_space) norm.insert(0, kSpmSpace);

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

  // SentencePiece text gets a leading space at the start and after every special token, or only at the start.
  const bool at_start = tokens.empty() || (tokens.size() == 1u && tokens[0] == bos_id_);
  auto encode_plain = [&](std::string_view seg) {
    if (seg.empty()) return;
    const bool leading_space =
        add_space_prefix_ && (!space_only_at_start_ || (at_start && seg.data() == text.data() && seg[0] != ' ' &&
                                                        seg.compare(0, kSpmSpace.size(), kSpmSpace) != 0));
    switch (kind_) {
      case TokenizerKind::ByteLevelBpe:
        EncodeBpeSegment(seg, tokens);
        break;
      case TokenizerKind::SentencePiece:
        EncodeSpmSegment(seg, leading_space, tokens);
        break;
      case TokenizerKind::CharacterBpe:
        EncodeCharacterBpeSegment(seg, leading_space, tokens);
        break;
      case TokenizerKind::WordPiece:
        EncodeWordPieceSegment(seg, tokens);
        break;
      case TokenizerKind::Unigram:
        EncodeUnigramSegment(seg, tokens);
        break;
      case TokenizerKind::Rwkv:
        EncodeRwkvSegment(seg, tokens);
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

  if (IsHidden(token_id)) {
    return render_special ? raw : std::string{};
  }
  if (ttype == kTokenTypeUserDefined) {
    return raw;
  }

  if (kind_ == TokenizerKind::GreedyFallback) {
    return raw;
  }

  if (kind_ == TokenizerKind::Rwkv) return pieces_[static_cast<size_t>(token_id)];

  if (kind_ != TokenizerKind::ByteLevelBpe) {
    uint8_t byte_val = 0;
    if (ttype == kTokenTypeByte || ParseHexByteToken(raw, byte_val)) {
      if (ParseHexByteToken(raw, byte_val)) {
        return std::string(1, static_cast<char>(byte_val));
      }
    }
    return UnescapeSpaces(raw);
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
  const bool added_space = kind_ == TokenizerKind::SentencePiece || kind_ == TokenizerKind::CharacterBpe ||
                           kind_ == TokenizerKind::Unigram;
  if (added_space && add_space_prefix_ && !out.empty() &&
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
