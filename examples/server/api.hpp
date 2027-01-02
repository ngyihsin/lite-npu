// The JSON of the HTTP API: reads requests and writes responses. The form is that of OpenAI's API and llama-server.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/json.hpp"
#include "sampling_options.hpp"
#include "server/scheduler.hpp"

namespace litenpu::server {

// Thrown for everything that is the client's fault, and for a server that is busy.
struct ApiError {
  int status = 400;
  std::string message;
};

// The body of an error response.
std::string ErrorJson(int status, const std::string& message);

struct ApiOptions {
  std::string model_name;             // for clients
  tools::SamplingOptions sampling;    // for what a request does not say
  uint32_t max_tokens = 0xFFFFFFFFu;  // the same
  std::string chat_template;          // in Jinja; empty = the model's own
  std::function<void(const std::string&)> log;  // for what a client should know, but gets no error for; can be null
};

// Writes the responses of one request.
class ReplyWriter {
 public:
  virtual ~ReplyWriter() = default;
  ReplyWriter(const ReplyWriter&) = delete;
  ReplyWriter& operator=(const ReplyWriter&) = delete;

  // Adds an event, which is no error. Returns what a stream sends for it, which can be nothing. Throws ApiError.
  virtual std::string Chunk(const ReplyEvent& event) = 0;
  // The response without a stream.
  virtual std::string Whole() const = 0;
  // What a stream sends at the end.
  std::string End(bool usage) const;
  static std::string ErrorChunk(const std::string& message);

  // All choices have ended.
  bool IsDone() const noexcept { return open_ == 0u; }

 protected:
  ReplyWriter(const std::string& model_name, size_t n_choices, const char* id_prefix, const char* object);
  void Close(const ReplyEvent& last);
  // The response around a list of choices.
  llm::Json Around(llm::Json choices, bool usage) const;

 private:
  llm::Json Usage() const;

  llm::Json head_;
  std::vector<ReplyStats> stats_;
  size_t open_;
};

struct CompletionRequest {
  std::vector<Job> jobs;  // all with the same channel
  std::shared_ptr<ReplyWriter> writer;
  std::shared_ptr<ReplyChannel> channel;
  bool stream = false;
  bool stream_usage = false;
};

// All methods can be called by several threads at once.
class Api {
 public:
  // Null and the reason if the model lacks something.
  static std::unique_ptr<Api> Create(IModel* model, ApiOptions options, uint32_t slot_tokens, size_t capacity,
                                     std::string& error);

  // These throw ApiError.
  CompletionRequest ParseCompletion(const std::string& body) const;
  CompletionRequest ParseChat(const std::string& body) const;
  std::string ApplyTemplate(const std::string& body) const;
  std::string Tokenize(const std::string& body) const;
  std::string Detokenize(const std::string& body) const;

  std::string Models() const;
  const std::string& ModelName() const noexcept { return options_.model_name; }

 private:
  Api() = default;
  std::vector<int32_t> ToTokens(const std::string& text, uint32_t flags) const;
  int32_t ReadToken(const llm::Json& value, const char* name) const;
  std::string PieceOf(int32_t token) const;
  tools::SamplingOptions ReadSampling(const llm::Json& request) const;
  // What all kinds of replies have in common. Returns a job without a prompt.
  Job ReadJob(const llm::Json& request, CompletionRequest& out) const;
  void SetPrompt(Job& job, std::vector<int32_t> prompt, const tools::SamplingOptions& sampling) const;
  // For grammar, json_schema and response_format. Null if there is none.
  xpcom::ComPtr<ISampler> ReadTextGrammar(const llm::Json& request) const;
  struct Chat;
  Chat ReadChat(const llm::Json& request) const;
  std::vector<int32_t> Format(const Chat& chat, std::string* text) const;
  xpcom::ComPtr<ISampler> MakeToolGrammar(const Chat& chat, const ChatReplyParams& reply) const;
  void Log(const std::string& line) const {
    if (options_.log) options_.log(Printable(line));
  }

  xpcom::ComPtr<IModel> model_;
  xpcom::ComPtr<IVocabularyExt> vocabulary_;
  ModelInfo info_{};
  ApiOptions options_;
  uint32_t slot_tokens_ = 0;
  size_t capacity_ = 0;
  uint32_t n_tokens_ = 0;  // with a text
  std::vector<int32_t> end_tokens_;
  int64_t created_ = 0;
  mutable std::mutex parsing_;  // parsed JSON takes much more memory than its text, so one at a time
};

}  // namespace litenpu::server
