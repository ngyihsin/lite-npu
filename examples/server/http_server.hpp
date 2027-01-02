// The HTTP side of litenpu_server.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "server/access.hpp"
#include "server/api.hpp"
#include "server/scheduler.hpp"

namespace litenpu::server {

struct HttpOptions {
  std::string host = "127.0.0.1";
  int port = 8080;  // 0 = any free one
  std::vector<std::string> api_keys;
  std::vector<std::string> cors_origins;
  size_t max_body_bytes = size_t{4} << 20;
  int timeout_seconds = 60;       // for a client to send its request, and to take a part of the response
  size_t max_replies = 68;        // that are generated or wait; each uses a thread
  std::function<void(const std::string&)> log;  // gets a line for each request; can be null
};

class HttpServer {
 public:
  explicit HttpServer(HttpOptions options);
  ~HttpServer();

  // Takes the port and begins to serve. False if the port can't be used. Before SetBackend, all answers are that the
  // model is being loaded.
  bool Start();
  int Port() const noexcept;
  // False if it can't take connections any more.
  bool IsRunning() const noexcept;
  // Both must live until Stop.
  void SetBackend(Api* api, Scheduler* scheduler);
  // Waits for the requests that are running, so stop the scheduler first.
  void Stop() noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace litenpu::server
