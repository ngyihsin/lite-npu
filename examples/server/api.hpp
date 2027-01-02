// The JSON of the HTTP API: reads requests and writes responses. The form is that of OpenAI's API and llama-server.
#pragma once

#include <cstdint>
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
};

struct CompletionRequest {
  std::vector<Job> jobs;  // one for each prompt, all with the same channel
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

// Writes the responses of one completion request.
class CompletionWriter {
 public:
  CompletionWriter(const std::string& model_name, size_t n_choices);

  // Adds an event, which is no error. Returns what a stream sends for it, or nothing.
  std::string Chunk(const ReplyEvent& event);
  // What a stream sends at the end.
  std::string End(bool usage) const;
  static std::string ErrorChunk(const std::string& message);
  // The response without a stream.
  std::string Whole() const;

  // All choices have ended.
  bool IsDone() const noexcept { return open_ == 0u; }

 private:
  struct Choice {
    std::string text;
    FinishReason finish = FinishReason::None;
    ReplyStats stats;
  };
  llm::Json Usage() const;
  void AddTimings(llm::Json& out) const;

  llm::Json head_;
  std::vector<Choice> choices_;
  size_t open_;
};

}  // namespace litenpu::server
