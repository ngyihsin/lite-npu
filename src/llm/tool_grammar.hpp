#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "llm/chat_reply.hpp"

namespace litenpu::llm {

struct ToolGrammarOptions {
  ReplyFormat format = ReplyFormat::None;
  ReasoningFormat reasoning = ReasoningFormat::None;
  ChatReply::Start start = ChatReply::Start::Reply;  // where the prompt ends
  bool required = false;                              // at least one call, and no content before it
  bool parallel = true;                               // more than one call
  bool ignore_unsupported = false;                    // as for JsonSchemaToGbnf
  // The ID of a marker that is a control token, or -1.
  std::function<int32_t(const std::string&)> control_token;
};

// Makes a grammar in GBNF for a whole reply, with its reasoning, content and tool calls. ChatReply finds the same calls
// in the text, each of a known tool, and the arguments are valid for the schema of the tool.
//
// Returns why that is not possible, or nothing.
std::string ToolCallsToGbnf(const std::vector<ReplyTool>& tools, const ToolGrammarOptions& options, std::string& out_gbnf);

}  // namespace litenpu::llm
