#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "litenpu/abi_types.hpp"
#include "llm/gguf.hpp"
#include "llm/tokenizer.hpp"
#include "xpcom/xpcom.hpp"

namespace litenpu::llm {

enum class ChatFormat {
  None = 0,
  ChatMl,  // Qwen2 / Qwen2.5 / Qwen3, SmolLM2-Instruct
  Llama3,  // Llama 3 / 3.1 / 3.2
  Llama2,  // Llama 2 Chat
  Zephyr,  // TinyLlama Chat
};

// How to lay out a conversation. This is not a Jinja interpreter: the format is recognized from marks in
// tokenizer.chat_template, and only these known formats are supported.
struct ChatTemplate {
  ChatFormat format = ChatFormat::None;
  std::string default_system;    // used when the conversation has no system message
  bool llama_date_lines = false; // Llama 3.1+: the system message starts with the knowledge and today's date
  bool strip_reasoning = false;  // Qwen3: earlier replies are repeated without their <think> part
};

ChatTemplate DetectChatTemplate(const GgufFile& gguf);

// Accepts "chatml", "llama3", "llama2" and "zephyr"; returns None for anything else.
ChatFormat ChatFormatFromName(std::string_view name) noexcept;
const char* ChatFormatName(ChatFormat format) noexcept;

// Today as "26 Jul 2024", the form Llama 3.1+ expects.
std::string TodayForLlama3();

// Lays out messages as token IDs. Only the format's own marks become control tokens: message text that
// looks like one is encoded as ordinary text, so it cannot end its message or pose as another role.
// Fails with ErrInvalidArg for a message order the format cannot express, and with ErrNotFound if the
// vocabulary lacks a control token the format needs.
xpcom::Result EncodeChat(const GgufTokenizer& tokenizer,
                         const ChatTemplate& tmpl,
                         const std::vector<ChatMessage>& messages,
                         bool add_generation_prompt,
                         std::string_view today,
                         std::vector<int32_t>& out);

}  // namespace litenpu::llm
