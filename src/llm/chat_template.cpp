#include "llm/chat_template.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>

namespace litenpu::llm {

namespace {

constexpr std::string_view kWhitespace = " \t\r\n\f\v";

std::string_view Trim(std::string_view s) {
  const size_t b = s.find_first_not_of(kWhitespace);
  if (b == std::string_view::npos) return {};
  return s.substr(b, s.find_last_not_of(kWhitespace) - b + 1u);
}

// Collects text and control tokens. Text between two control tokens is encoded in one piece, because
// tokens may span the border between the format's own text and the message.
class ChatWriter {
 public:
  ChatWriter(const GgufTokenizer& tokenizer, std::vector<int32_t>& out) : tokenizer_(tokenizer), out_(out) {}

  ChatWriter& Text(std::string_view text) {
    pending_.append(text);
    return *this;
  }

  ChatWriter& Control(std::string_view name) { return ControlId(tokenizer_.FindToken(name)); }

  ChatWriter& ControlId(int32_t id) {
    Flush();
    if (id < 0 || static_cast<size_t>(id) >= tokenizer_.VocabSize()) {
      missing_ = true;
    } else {
      out_.push_back(id);
    }
    return *this;
  }

  xpcom::Result Finish() {
    Flush();
    return missing_ ? xpcom::Result::ErrNotFound : xpcom::Result::Ok;
  }

 private:
  void Flush() {
    tokenizer_.EncodePlainText(pending_, out_);
    pending_.clear();
  }

  const GgufTokenizer& tokenizer_;
  std::vector<int32_t>& out_;
  std::string pending_;
  bool missing_ = false;
};

std::string_view RoleName(ChatRole role) {
  switch (role) {
    case ChatRole::System:
      return "system";
    case ChatRole::User:
      return "user";
    case ChatRole::Assistant:
      return "assistant";
  }
  return {};
}

std::string_view WithoutReasoning(std::string_view reply) {
  constexpr std::string_view kEnd = "</think>";
  const size_t end = reply.rfind(kEnd);
  if (end == std::string_view::npos) return reply;
  reply.remove_prefix(end + kEnd.size());
  const size_t start = reply.find_first_not_of('\n');
  return start == std::string_view::npos ? std::string_view{} : reply.substr(start);
}

void WriteLlama2(ChatWriter& w,
                 const GgufTokenizer& tokenizer,
                 const std::vector<ChatMessage>& messages,
                 std::string_view system,
                 size_t first) {
  for (size_t i = first; i < messages.size(); ++i) {
    const std::string_view raw = messages[i].content.ToStd();
    std::string_view text = Trim(raw);
    if (messages[i].role == ChatRole::User) {
      w.ControlId(tokenizer.BosId()).Text("[INST] ");
      if (i == first && !system.empty()) {
        w.Text("<<SYS>>\n").Text(system).Text("\n<</SYS>>\n\n");
        // The template trims the system and user text as one, so the space between them stays.
        const size_t last = raw.find_last_not_of(kWhitespace);
        text = (last == std::string_view::npos) ? std::string_view{} : raw.substr(0, last + 1u);
      }
      w.Text(text).Text(" [/INST]");
    } else {
      w.Text(" ").Text(text).Text(" ").ControlId(tokenizer.EosId());
    }
  }
}

}  // namespace

ChatTemplate DetectChatTemplate(const GgufFile& gguf) {
  ChatTemplate t;
  const auto* meta = gguf.FindMeta("tokenizer.chat_template");
  const std::string* source = (meta != nullptr) ? meta->AsString() : nullptr;
  if (source == nullptr) return t;
  const auto has = [&](std::string_view mark) { return source->find(mark) != std::string::npos; };

  if (has("<|im_start|>")) {
    t.format = ChatFormat::ChatMl;
  } else if (has("<|start_header_id|>") && has("<|eot_id|>")) {
    t.format = ChatFormat::Llama3;
  } else if (has("<<SYS>>") && has("[INST]")) {
    t.format = ChatFormat::Llama2;
  } else if (has("<|user|>") && has("<|assistant|>") && has("eos_token")) {
    t.format = ChatFormat::Zephyr;
  }

  for (const char* text : {"You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
                           "You are a helpful AI assistant named SmolLM, trained by Hugging Face"}) {
    if (t.format == ChatFormat::ChatMl && has(text)) t.default_system = text;
  }
  t.llama_date_lines = t.format == ChatFormat::Llama3 && has("Cutting Knowledge Date: December 2023");
  t.strip_reasoning = t.format == ChatFormat::ChatMl && has("</think>");
  return t;
}

ChatFormat ChatFormatFromName(std::string_view name) noexcept {
  for (ChatFormat f : {ChatFormat::ChatMl, ChatFormat::Llama3, ChatFormat::Llama2, ChatFormat::Zephyr}) {
    if (name == ChatFormatName(f)) return f;
  }
  return ChatFormat::None;
}

const char* ChatFormatName(ChatFormat format) noexcept {
  switch (format) {
    case ChatFormat::ChatMl:
      return "chatml";
    case ChatFormat::Llama3:
      return "llama3";
    case ChatFormat::Llama2:
      return "llama2";
    case ChatFormat::Zephyr:
      return "zephyr";
    case ChatFormat::None:
      break;
  }
  return "";
}

std::string TodayForLlama3() {
  static const char* const kMonths[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
  const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm{};
#if defined(_WIN32)
  if (localtime_s(&tm, &now) != 0) return "26 Jul 2024";
#else
  if (localtime_r(&now, &tm) == nullptr) return "26 Jul 2024";
#endif
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%02d %s %d", tm.tm_mday, kMonths[tm.tm_mon % 12], tm.tm_year + 1900);
  return buf;
}

xpcom::Result EncodeChat(const GgufTokenizer& tokenizer,
                         const ChatTemplate& tmpl,
                         const std::vector<ChatMessage>& messages,
                         bool add_generation_prompt,
                         std::string_view today,
                         std::vector<int32_t>& out) {
  out.clear();
  if (messages.empty()) return xpcom::Result::ErrInvalidArg;
  for (size_t i = 0; i < messages.size(); ++i) {
    if (RoleName(messages[i].role).empty()) return xpcom::Result::ErrInvalidArg;
    if (i > 0 && messages[i].role == ChatRole::System) return xpcom::Result::ErrInvalidArg;
  }

  const size_t first = (messages[0].role == ChatRole::System) ? 1u : 0u;
  std::string_view system = (first == 1u) ? messages[0].content.ToStd() : std::string_view(tmpl.default_system);
  bool has_system = first == 1u || !system.empty();
  ChatWriter w(tokenizer, out);

  switch (tmpl.format) {
    case ChatFormat::None:
      return xpcom::Result::ErrNotImplemented;

    case ChatFormat::ChatMl: {
      if (tokenizer.AddBosByDefault()) w.ControlId(tokenizer.BosId());
      const auto message = [&](std::string_view role, std::string_view text) {
        w.Control("<|im_start|>").Text(role).Text("\n").Text(text).Control("<|im_end|>").Text("\n");
      };
      if (has_system) message("system", system);
      for (size_t i = first; i < messages.size(); ++i) {
        const std::string_view text = messages[i].content.ToStd();
        const bool strip = tmpl.strip_reasoning && messages[i].role == ChatRole::Assistant;
        message(RoleName(messages[i].role), strip ? WithoutReasoning(text) : text);
      }
      if (add_generation_prompt) w.Control("<|im_start|>").Text("assistant\n");
      break;
    }

    case ChatFormat::Llama3: {
      w.ControlId(tokenizer.BosId());
      const auto header = [&](std::string_view role) {
        w.Control("<|start_header_id|>").Text(role).Control("<|end_header_id|>").Text("\n\n");
      };
      if (has_system || tmpl.llama_date_lines) {
        header("system");
        if (tmpl.llama_date_lines) {
          w.Text("Cutting Knowledge Date: December 2023\nToday Date: ").Text(today).Text("\n\n");
        }
        w.Text(Trim(system)).Control("<|eot_id|>");
      }
      for (size_t i = first; i < messages.size(); ++i) {
        header(RoleName(messages[i].role));
        w.Text(Trim(messages[i].content.ToStd())).Control("<|eot_id|>");
      }
      if (add_generation_prompt) header("assistant");
      break;
    }

    case ChatFormat::Llama2:
      // The format has no mark for a role on its own, so user and assistant must take turns, and a reply
      // can only follow a user message.
      for (size_t i = first; i < messages.size(); ++i) {
        const ChatRole expected = ((i - first) % 2u == 0) ? ChatRole::User : ChatRole::Assistant;
        if (messages[i].role != expected) return xpcom::Result::ErrInvalidArg;
      }
      if (messages.size() == first || (add_generation_prompt && messages.back().role != ChatRole::User)) {
        return xpcom::Result::ErrInvalidArg;
      }
      WriteLlama2(w, tokenizer, messages, system, first);
      break;

    case ChatFormat::Zephyr: {
      if (tokenizer.AddBosByDefault()) w.ControlId(tokenizer.BosId());
      const auto message = [&](std::string_view role, std::string_view text) {
        w.Text("<|").Text(role).Text("|>\n").Text(text).ControlId(tokenizer.EosId()).Text("\n");
      };
      if (has_system) message("system", system);
      for (size_t i = first; i < messages.size(); ++i) {
        message(RoleName(messages[i].role), messages[i].content.ToStd());
      }
      if (add_generation_prompt) w.Text("<|assistant|>\n");
      break;
    }
  }
  return w.Finish();
}

}  // namespace litenpu::llm
