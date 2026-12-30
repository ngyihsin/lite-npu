#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "llm/jinja.hpp"
#include "llm/json.hpp"

namespace litenpu::llm {

struct ChatPromptRequest {
  Json messages;   // as in OpenAI's API
  Json tools;      // null or empty for none
  Json variables;  // an object with more variables for the template, or null
  bool add_generation_prompt = true;
  bool enable_thinking = true;
  int64_t local_time = 0;  // seconds since 1970, for templates that show the date
};

// A chat template written in Jinja. It finds out what the template can handle and prepares messages for it.
class ChatPrompt {
 public:
  // bos and eos are the texts of the model's start and end token.
  bool Init(std::string_view source, std::string_view bos, std::string_view eos, std::string& error);

  // The text starts with bos if the template writes it.
  bool Render(const ChatPromptRequest& request, jinja::Text& out, std::string& error) const;

 private:
  bool RenderPrepared(Json messages, const ChatPromptRequest& request, jinja::Text& out, std::string& error) const;
  bool Prepare(Json& messages, std::string& error) const;

  jinja::Template template_;
  std::string bos_;
  std::string eos_;
  bool takes_text_ = true;        // message contents may be a string
  bool takes_parts_ = false;      // message contents may be a list of parts
  bool takes_system_ = true;
  bool takes_developer_ = false;  // has instructions from the developer besides those from the system
  std::string reasoning_field_;   // where the template looks for the reasoning in a reply; empty = "reasoning_content"
  bool reasoning_is_part_ = false;       // ... or a part of the content
  bool reasoning_or_content_ = false;    // a reply with tool calls cannot have both
  bool needs_reasoning_ = false;         // fails without the field
  bool trims_content_ = false;    // StepFun's models reason without end about spaces around a message
};

// The time to show in prompts: now, in the time zone of this computer, as if that were UTC.
int64_t LocalTime();

}  // namespace litenpu::llm
