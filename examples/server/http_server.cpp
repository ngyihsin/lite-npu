#include "server/http_server.hpp"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <new>
#include <thread>
#include <utility>

namespace litenpu::server {

namespace {

constexpr const char* kJson = "application/json; charset=utf-8";
// More threads than replies, so that slow clients can't keep others from /health.
constexpr size_t kSpareThreads = 128;
constexpr const char* kTooMany = "too many requests are waiting";
constexpr std::chrono::milliseconds kPoll{100};  // how often to look whether a client is still there

void SetError(httplib::Response& response, int status, const std::string& message) {
  response.status = status;
  response.set_content(ErrorJson(status, message), kJson);
  if (status == 401) response.set_header("WWW-Authenticate", "Bearer");
  if (status == 503) response.set_header("Retry-After", "1");
}

std::string ErrorText(const ReplyEvent& event) {
  return *event.detail == '\0' ? event.error : std::string(event.error) + ": " + event.detail;
}

// Ends a request when its response is done, or nobody waits for it any more.
struct CancelOnExit {
  std::shared_ptr<ReplyChannel> channel;
  ~CancelOnExit() {
    if (channel) channel->Cancel();
  }
};

}  // namespace

class HttpServer::Impl {
 public:
  explicit Impl(HttpOptions options) : options_(std::move(options)), policy_(options_.cors_origins) {
    server_.new_task_queue = [n = options_.max_replies] { return new httplib::ThreadPool(8, n + kSpareThreads); };
    server_.set_payload_max_length(options_.max_body_bytes);
    server_.set_read_timeout(options_.timeout_seconds);
    server_.set_write_timeout(options_.timeout_seconds);
    server_.set_tcp_nodelay(true);
    // The default would let several servers share a port, and each would get some of the requests.
    server_.set_socket_options([](socket_t sock) {
#if defined(_WIN32)
      httplib::set_socket_opt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
      httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);  // so that a restart does not have to wait
#endif
    });
    server_.set_default_headers({{"Server", "litenpu"}, {"X-Content-Type-Options", "nosniff"}});
    server_.set_pre_routing_handler([this](const httplib::Request& request, httplib::Response& response) {
      return Admit(request, response) ? httplib::Server::HandlerResponse::Unhandled
                                      : httplib::Server::HandlerResponse::Handled;
    });
    // For errors that httplib finds itself.
    server_.set_error_handler([](const httplib::Request&, httplib::Response& response) {
      if (!response.body.empty()) return;
      const int status = response.status;
      SetError(response, status, status == 404   ? "there is no such page"
                                 : status == 413 ? "the body is too large"
                                                 : httplib::status_message(status));
    });
    server_.set_exception_handler([](const httplib::Request&, httplib::Response& response, std::exception_ptr error) {
      SetException(response, error);
    });
    if (options_.log) {
      server_.set_logger([this](const httplib::Request& request, const httplib::Response& response) {
        if (request.path == "/health" || request.path == "/v1/health") return;
        options_.log(Printable(request.method) + " " + Printable(request.path) + " " + std::to_string(response.status));
      });
    }

    for (const char* path : {"/health", "/v1/health"}) {
      server_.Get(path, [](const httplib::Request&, httplib::Response& response) {
        response.set_content("{\"status\": \"ok\"}", kJson);
      });
    }
    for (const char* path : {"/v1/models", "/models"}) {
      server_.Get(path, [this](const httplib::Request&, httplib::Response& response) {
        response.set_content(api_.load()->Models(), kJson);
      });
    }
    Post("/tokenize", [this](const httplib::Request&, httplib::Response& response, const std::string& body) {
      response.set_content(api_.load()->Tokenize(body), kJson);
    });
    Post("/detokenize", [this](const httplib::Request&, httplib::Response& response, const std::string& body) {
      response.set_content(api_.load()->Detokenize(body), kJson);
    });
    Post("/v1/completions", [this](const httplib::Request& request, httplib::Response& response, const std::string& body) {
      RefuseIfFull();
      Complete(request, response, api_.load()->ParseCompletion(body));
    });
    Post("/v1/chat/completions", [this](const httplib::Request& request, httplib::Response& response, const std::string& body) {
      RefuseIfFull();
      Complete(request, response, api_.load()->ParseChat(body));
    });
    Post("/apply-template", [this](const httplib::Request&, httplib::Response& response, const std::string& body) {
      response.set_content(api_.load()->ApplyTemplate(body), kJson);
    });
  }

  ~Impl() { Stop(); }

  bool Start() {
    port_ = options_.port == 0 ? server_.bind_to_any_port(options_.host)
                               : server_.bind_to_port(options_.host, options_.port) ? options_.port : -1;
    if (port_ <= 0) return false;
    thread_ = std::thread([this] { (void)server_.listen_after_bind(); });
    server_.wait_until_ready();
    return server_.is_running();
  }
  int Port() const noexcept { return port_; }
  bool IsRunning() const noexcept { return server_.is_running(); }
  void SetBackend(Api* api, Scheduler* scheduler) {
    scheduler_ = scheduler;
    api_.store(api);  // last, as this is what opens the other pages
  }
  void Stop() noexcept {
    server_.stop();
    if (thread_.joinable()) thread_.join();
  }

 private:
  static void SetException(httplib::Response& response, const std::exception_ptr& error) {
    try {
      std::rethrow_exception(error);
    } catch (const ApiError& e) {
      SetError(response, e.status, e.message);
    } catch (const std::bad_alloc&) {
      SetError(response, 503, "the server is out of memory");
    } catch (...) {
      SetError(response, 500, "internal error");
    }
  }

  // Before the body is read: is this client allowed to do that?
  bool Admit(const httplib::Request& request, httplib::Response& response) {
    RequestSource source{request.local_addr, request.get_header_value("Host"), request.get_header_value("Origin"),
                         request.get_header_value("Sec-Fetch-Site")};
    const std::string refusal = policy_.Refusal(source);
    if (!refusal.empty()) {
      SetError(response, 403, refusal);
      return false;
    }
    if (!policy_.AllowsAll()) response.set_header("Vary", "Origin");
    if (!source.origin.empty() && policy_.Allows(source.origin)) {
      response.set_header("Access-Control-Allow-Origin", policy_.AllowsAll() ? "*" : source.origin);
    }
    if (request.method == "OPTIONS") {
      response.status = 204;
      response.set_header("Access-Control-Allow-Methods", "GET, POST");
      response.set_header("Access-Control-Allow-Headers", "Authorization, *");
      response.set_header("Access-Control-Max-Age", "600");
      return false;
    }
    const bool is_health = request.path == "/health" || request.path == "/v1/health";
    if (!options_.api_keys.empty() && !is_health) {
      std::string key = request.get_header_value("X-Api-Key");
      const std::string authorization = request.get_header_value("Authorization");
      if (AsciiLower(authorization.substr(0, 7)) == "bearer ") key = authorization.substr(7);
      if (!IsKnownKey(options_.api_keys, key)) {
        SetError(response, 401, "the API key is missing or wrong");
        return false;
      }
    }
    if (api_.load() == nullptr) {
      SetError(response, 503, "the model is being loaded");
      return false;
    }
    return true;
  }

  using BodyHandler = std::function<void(const httplib::Request&, httplib::Response&, const std::string& body)>;

  void Post(const char* path, BodyHandler handler) {
    server_.Post(path, [this, handler = std::move(handler)](const httplib::Request& request, httplib::Response& response,
                                                            const httplib::ContentReader& read) {
      if (request.is_multipart_form_data()) return SetError(response, 415, "the body has to be JSON");
      // The read timeout is for each part, and a client could send very many.
      const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(options_.timeout_seconds);
      std::string body;
      bool late = false;
      const bool ok = read([&](const char* data, size_t size) {
        late = std::chrono::steady_clock::now() > end;
        if (!late) body.append(data, size);
        return !late;
      });
      if (!ok) {
        if (response.status != 413) SetError(response, late ? 408 : 400, late ? "the body took too long" : "the body is not complete");
        response.set_header("Connection", "close");
        return;
      }
      try {
        handler(request, response, body);
      } catch (...) {
        SetException(response, std::current_exception());
      }
    });
  }

  void RefuseIfFull() {
    if (scheduler_->IsFull()) throw ApiError{503, kTooMany};
  }

  // The next event, or false if the client is gone.
  template <typename IsGone>
  static bool Wait(ReplyChannel& channel, ReplyEvent& event, const IsGone& is_gone) {
    while (!channel.WaitFor(event, kPoll)) {
      if (is_gone()) return false;
    }
    return true;
  }

  void Complete(const httplib::Request& request, httplib::Response& response, CompletionRequest completion) {
    CancelOnExit guard{completion.channel};
    ReplyChannel& channel = *completion.channel;
    const std::shared_ptr<ReplyWriter> writer = completion.writer;
    switch (scheduler_->Submit(std::move(completion.jobs))) {
      case Scheduler::SubmitResult::Ok: break;
      case Scheduler::SubmitResult::Full: throw ApiError{503, kTooMany};
      case Scheduler::SubmitResult::Stopped: throw ApiError{503, "the server is stopping"};
    }
    // Also for a stream, so that an error before the first text has its own status.
    ReplyEvent event;
    if (!Wait(channel, event, request.is_connection_closed)) {
      response.status = 499;  // nobody gets this; it is for the log
      return;
    }
    if (event.finish == FinishReason::Error) throw ApiError{500, ErrorText(event)};

    if (!completion.stream) {
      (void)writer->Chunk(event);
      auto last_look = std::chrono::steady_clock::now();
      while (!writer->IsDone()) {
        // Wait only looks when there is nothing to read, and a fast model always has something.
        const auto now = std::chrono::steady_clock::now();
        const bool look = now - last_look > kPoll;
        if (look) last_look = now;
        if ((look && request.is_connection_closed()) || !Wait(channel, event, request.is_connection_closed)) {
          response.status = 499;
          return;
        }
        if (event.finish == FinishReason::Error) throw ApiError{500, ErrorText(event)};
        (void)writer->Chunk(event);
      }
      response.set_content(writer->Whole(), kJson);
      return;
    }

    response.set_header("Cache-Control", "no-cache");
    response.set_header("X-Accel-Buffering", "no");  // or some proxies collect the stream
    std::string first = writer->Chunk(event);
    auto shared = std::make_shared<CancelOnExit>();
    shared->channel = std::move(guard.channel);
    response.set_chunked_content_provider(
        "text/event-stream",
        [shared, writer, usage = completion.stream_usage, first = std::move(first)](size_t, httplib::DataSink& sink) mutable {
          const auto send = [&](const std::string& text) { return sink.write(text.data(), text.size()); };
          const auto fail = [&](const std::string& error) {
            if (!send(ReplyWriter::ErrorChunk(error))) return false;
            sink.done();
            return true;
          };
          if (!first.empty()) {
            if (!send(first)) return false;
            first.clear();
          } else {
            ReplyEvent next;
            if (!Wait(*shared->channel, next, [&] { return !sink.is_writable(); })) return false;
            if (next.finish == FinishReason::Error) return fail(ErrorText(next));
            std::string chunk;
            try {
              chunk = writer->Chunk(next);
            } catch (const ApiError& e) {
              return fail(e.message);
            }
            if (!chunk.empty() && !send(chunk)) return false;  // it is empty if text is held back
          }
          if (writer->IsDone()) {
            if (!send(writer->End(usage))) return false;
            sink.done();
          }
          return true;
        },
        [shared](bool) { shared->channel->Cancel(); });
  }

  const HttpOptions options_;
  const OriginPolicy policy_;
  httplib::Server server_;
  int port_ = -1;
  std::thread thread_;
  std::atomic<Api*> api_{nullptr};
  Scheduler* scheduler_ = nullptr;
};

HttpServer::HttpServer(HttpOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}
HttpServer::~HttpServer() = default;
bool HttpServer::Start() { return impl_->Start(); }
int HttpServer::Port() const noexcept { return impl_->Port(); }
bool HttpServer::IsRunning() const noexcept { return impl_->IsRunning(); }
void HttpServer::SetBackend(Api* api, Scheduler* scheduler) { impl_->SetBackend(api, scheduler); }
void HttpServer::Stop() noexcept { impl_->Stop(); }

}  // namespace litenpu::server
