// litenpu_server: its parts, and the whole server with small random models.
#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "failing_device.hpp"
#include "litenpu/sdk.hpp"
#include "llm/json.hpp"
#include "llm/synthetic_gguf.hpp"
#include "program_test.hpp"
#include "server/access.hpp"
#include "server/api.hpp"
#include "server/http_server.hpp"
#include "server/scheduler.hpp"
#include "server/text_stream.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using litenpu_test::FailingDevice;
using llm::Json;

namespace {

constexpr const char* kPath = "/v1/completions";

struct Options {
  llm::SyntheticLlamaConfig model;
  server::SchedulerOptions scheduler;
  server::HttpOptions http;
  Options() {
    scheduler.slots = 4;
    scheduler.slot_tokens = 128;
    scheduler.batch_tokens = 32;
    http.port = 0;
  }
};

// The server in this process.
struct TestServer {
  xpcom::ComPtr<IRuntime> runtime = sdk::AcquireRuntime();
  xpcom::ComPtr<FailingDevice> device;
  xpcom::ComPtr<IModel> model;
  std::unique_ptr<server::Scheduler> scheduler;
  std::unique_ptr<server::Api> api;
  std::unique_ptr<server::HttpServer> http;

  explicit TestServer(Options o = {}) {
    auto cpu = sdk::CreateDevice(runtime.Get(), BackendKind::Cpu);
    device = xpcom::MakeCom<FailingDevice>(cpu.Get());
    device->graphs_left = 1 << 30;
    const auto gguf = llm::BuildSyntheticLlamaGguf(o.model);
    model = sdk::LoadModelFromMemory(runtime.Get(), device.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    EXPECT_TRUE(model != nullptr);
    std::string error;
    scheduler = server::Scheduler::Create(model.Get(), o.scheduler, error);
    EXPECT_TRUE(scheduler != nullptr);
    server::ApiOptions api_options;
    api_options.model_name = "tiny";
    api = server::Api::Create(model.Get(), api_options, scheduler->SlotTokens(), scheduler->Capacity(), error);
    EXPECT_TRUE(api != nullptr);
    o.http.max_replies = o.scheduler.slots + o.scheduler.max_waiting;
    http = std::make_unique<server::HttpServer>(o.http);
    EXPECT_TRUE(http->Start());
    http->SetBackend(api.get(), scheduler.get());
  }
  ~TestServer() {
    scheduler->Stop();
    http->Stop();
  }

  std::unique_ptr<httplib::Client> Client() const {
    auto client = std::make_unique<httplib::Client>("127.0.0.1", http->Port());
    client->set_read_timeout(120);
    return client;
  }
};

Json Parse(const std::string& text) {
  Json j;
  std::string error;
  EXPECT_TRUE(llm::ParseJson(text, j, error));
  return j;
}

// Goes down by names, and "0" for the first item of a list.
const Json& At(const Json& json, std::initializer_list<const char*> path) {
  static const Json none;
  const Json* j = &json;
  for (const char* name : path) {
    j = j->IsArray() ? (j->array.empty() ? nullptr : &j->array[0]) : j->Find(name);
    if (j == nullptr) return none;
  }
  return *j;
}

struct Reply {
  int status = -1;
  std::string body;
  Json json;
  std::string Text() const { return At(json, {"choices", "0", "text"}).string; }
  std::string Finish() const { return At(json, {"choices", "0", "finish_reason"}).string; }
  std::string Error() const { return At(json, {"error", "message"}).string; }
  int64_t Usage(const char* name) const { return At(json, {"usage", name}).integer; }
  int64_t Cached() const { return At(json, {"usage", "prompt_tokens_details", "cached_tokens"}).integer; }
};

Reply Post(const TestServer& s, const std::string& body, const char* path = kPath, const httplib::Headers& headers = {}) {
  const auto result = s.Client()->Post(path, headers, body, "application/json");
  Reply out;
  if (!result) return out;
  out.status = result->status;
  out.body = result->body;
  if (!out.body.empty() && out.body[0] == '{') out.json = Parse(out.body);
  return out;
}

// The texts of a stream, one for each choice.
struct Stream {
  int status = -1;
  std::vector<std::string> texts = std::vector<std::string>(8);
  std::vector<std::string> finishes = std::vector<std::string>(8);
  int events = 0;
  bool done = false;
  std::string error;
  Json usage;
};

Stream PostStream(const TestServer& s, const std::string& body) {
  Stream out;
  const auto result = s.Client()->Post(kPath, body, "application/json");
  if (!result) return out;
  out.status = result->status;
  if (out.status != 200) return out;
  const std::string& text = result->body;
  for (size_t at = 0; at < text.size();) {
    const size_t end = text.find("\n\n", at);
    EXPECT_TRUE(end != std::string::npos && text.compare(at, 6, "data: ") == 0 && !out.done);
    if (end == std::string::npos) break;
    const std::string data = text.substr(at + 6u, end - at - 6u);
    at = end + 2u;
    if (data == "[DONE]") {
      out.done = true;
      continue;
    }
    ++out.events;
    const Json event = Parse(data);
    if (event.Find("error") != nullptr) out.error = At(event, {"error", "message"}).string;
    if (event.Find("usage") != nullptr) out.usage = *event.Find("usage");
    const Json& choice = At(event, {"choices", "0"});
    if (choice.Find("index") == nullptr) continue;
    const auto index = static_cast<size_t>(At(choice, {"index"}).integer);
    EXPECT_TRUE(index < out.texts.size() && out.finishes[index].empty());
    out.texts[index] += At(choice, {"text"}).string;
    out.finishes[index] = At(choice, {"finish_reason"}).string;
  }
  return out;
}

std::string Body(const std::string& prompt, int tokens, const std::string& more = "") {
  return "{\"prompt\": " + prompt + ", \"temperature\": 0, \"ignore_eos\": true, \"max_tokens\": " +
         std::to_string(tokens) + more + "}";
}

// What the library generates without the server.
std::string Expected(IModel* model, const std::vector<int32_t>& prompt, uint32_t tokens) {
  ContextExParams params{};
  params.max_seq_len = 128;
  params.k_cache_type = params.v_cache_type = DataType::F16;  // as in the server
  auto context = sdk::CreateContextEx(model, params);
  std::vector<float> logits(64);
  std::vector<int32_t> reply;
  const auto eval = [&](Int32Slice ids) {
    XPCOM_TRY(context->EvalTokens(ids));
    return context->GetLogits(MutableFloatSlice(logits.data(), logits.size()));
  };
  xpcom::Result hr = eval(Int32Slice(prompt.data(), prompt.size()));
  while (xpcom::Succeeded(hr) && reply.size() < tokens) {
    logits[2] = -1e9f;  // the end token
    reply.push_back(static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin()));
    hr = eval(Int32Slice(&reply.back(), 1));
  }
  EXPECT_EQ(hr, xpcom::Result::Ok);
  std::string text;
  for (const int32_t id : reply) {
    xpcom::ComPtr<xpcom::IBuffer> piece;
    EXPECT_EQ(model->TokenToPiece(id, piece.Put()), xpcom::Result::Ok);
    text += id != 1 ? piece->ToString() : std::string();
  }
  return server::ToValidUtf8(text);
}

std::string ToJson(const std::vector<int32_t>& tokens) {
  std::string out = "[";
  for (const int32_t id : tokens) out += (out.size() > 1u ? "," : "") + std::to_string(id);
  return out + "]";
}

std::vector<int32_t> SomeTokens(size_t n, int32_t seed) {
  std::vector<int32_t> out;
  for (size_t i = 0; i < n; ++i) out.push_back(3 + static_cast<int32_t>((i * 7u + i * i + static_cast<size_t>(seed) * 13u) % 61u));
  return out;
}

bool WaitUntil(const std::function<bool()>& ready) {
  for (int i = 0; i < 6000; ++i) {
    if (ready()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// A server with room for replies that would take minutes.
Options Endless(uint32_t slots, size_t waiting) {
  Options o;
  o.scheduler.slots = slots;
  o.scheduler.slot_tokens = 100000;
  o.scheduler.max_waiting = waiting;
  return o;
}

// Reads a stream without an end until told to stop.
class Reader {
 public:
  explicit Reader(const TestServer& s, std::string body = Body("\"a\"", 99000, ", \"stream\": true"))
      : thread_([this, client = s.Client(), body = std::move(body)] {
          httplib::Request request;
          request.method = "POST";
          request.path = kPath;
          request.body = body;
          request.set_header("Content-Type", "application/json");
          request.content_receiver = [this](const char* data, size_t n, size_t, size_t) {
            tail_.append(data, n);
            if (tail_.size() > 2000u) tail_.erase(0, tail_.size() - 1000u);
            received += n;
            return !stop_;
          };
          const auto result = client->send(request);
          if (result) status = result->status;
          ended = true;
        }) {}
  ~Reader() { Stop(); }
  void Leave() { stop_ = true; }  // when something arrives
  void Stop() {
    Leave();
    if (thread_.joinable()) thread_.join();
  }
  void Join() { thread_.join(); }
  const std::string& Tail() const { return tail_; }  // after Join
  std::atomic<size_t> received{0};
  std::atomic<int> status{-1};
  std::atomic<bool> ended{false};

 private:
  std::atomic<bool> stop_{false};
  std::string tail_;
  std::thread thread_;
};

}  // namespace

TEST_CASE(TextIsOnlySentWhenItIsFinal) {
  server::TextStream s({"stop", "opa"});
  EXPECT_EQ(s.Append("Hello s"), std::string("Hello "));
  EXPECT_EQ(s.Append("t"), std::string());
  EXPECT_EQ(s.Append("ars"), std::string("star"));
  EXPECT_EQ(s.Append("to"), std::string());
  EXPECT_EQ(s.Append("pas"), std::string());  // "stop" comes first
  EXPECT_TRUE(s.Stopped());

  server::TextStream smile;
  EXPECT_EQ(smile.Append("a\xF0\x9F"), std::string("a"));
  EXPECT_EQ(smile.Append("\x99"), std::string());
  EXPECT_EQ(smile.Append("\x82!"), std::string("\xF0\x9F\x99\x82!"));
  EXPECT_EQ(smile.Append("\xC3(\xFF"), std::string("\xEF\xBF\xBD(\xEF\xBF\xBD"));
  EXPECT_EQ(smile.Append("\xE2\x82"), std::string());
  EXPECT_EQ(smile.Finish(), std::string("\xEF\xBF\xBD"));

  server::TextStream both({"\x82\xAC!"});  // also with a part of a character
  EXPECT_EQ(both.Append("x\xE2\x82\xAC"), std::string("x"));
  EXPECT_EQ(both.Append("?"), std::string("\xE2\x82\xAC?"));

  for (const char* bad : {"\xC0\x80", "\xE0\x80\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xF8", "\x80", "\xE2\x82"}) {
    EXPECT_TRUE(!server::IsValidUtf8(bad));
    EXPECT_TRUE(server::IsValidUtf8(server::ToValidUtf8(bad)));
  }
  EXPECT_TRUE(server::IsValidUtf8("a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x99\x82\xED\x9F\xBF\xF4\x8F\xBF\xBF"));
}

TEST_CASE(OtherWebsitesAreRefused) {
  const auto refused = [](const server::OriginPolicy& p, const char* local, const char* host, const char* origin = "",
                          const char* site = "") { return !p.Refusal({local, host, origin, site}).empty(); };
  const server::OriginPolicy none;
  EXPECT_TRUE(!refused(none, "127.0.0.1", "127.0.0.1:8080"));
  EXPECT_TRUE(!refused(none, "127.0.0.1", "LOCALHOST:8080"));
  EXPECT_TRUE(!refused(none, "::1", "[::1]:8080"));
  EXPECT_TRUE(!refused(none, "::ffff:127.0.0.1", "127.0.0.1:8080"));
  EXPECT_TRUE(!refused(none, "127.0.0.1", "localhost:8080", "http://localhost:8080", "same-origin"));
  EXPECT_TRUE(!refused(none, "192.168.0.5", "box.lan:8080"));  // not a browser
  EXPECT_TRUE(!refused(none, "192.168.0.5", "192.168.0.5:8080", "http://192.168.0.5:8080"));
  EXPECT_TRUE(!refused(none, "127.0.0.1", "localhost:8080", "", "none"));

  EXPECT_TRUE(refused(none, "127.0.0.1", "localhost:8080", "https://evil.example"));
  EXPECT_TRUE(refused(none, "127.0.0.1", "localhost:8080", "http://localhost:3000"));  // another program's page
  EXPECT_TRUE(refused(none, "127.0.0.1", "localhost:8080", "null"));
  EXPECT_TRUE(refused(none, "127.0.0.1", "localhost:8080", "", "cross-site"));
  EXPECT_TRUE(refused(none, "127.0.0.1", "localhost:8080", "", "same-site"));
  EXPECT_TRUE(refused(none, "127.0.0.1", "localhost:8080", "", "Cross-Site"));
  // A name that the website made point here.
  EXPECT_TRUE(refused(none, "127.0.0.1", "evil.example:8080"));
  EXPECT_TRUE(refused(none, "::ffff:127.0.0.1", "127.0.0.1.evil.example"));
  EXPECT_TRUE(refused(none, "127.0.0.1", ""));
  EXPECT_TRUE(refused(none, "127.0.0.1", "127.evil.example:8080", "http://127.evil.example:8080"));
  EXPECT_TRUE(refused(none, "192.168.0.5", "evil.example:8080", "http://evil.example:8080"));

  const server::OriginPolicy one({"https://App.example"});
  EXPECT_TRUE(!refused(one, "127.0.0.1", "localhost:8080", "https://app.example", "cross-site"));
  EXPECT_TRUE(!refused(one, "127.0.0.1", "app.example"));  // behind a proxy
  EXPECT_TRUE(refused(one, "127.0.0.1", "localhost:8080", "https://app.example.evil"));
  EXPECT_TRUE(refused(one, "127.0.0.1", "localhost:8080", "http://app.example"));
  EXPECT_TRUE(!refused(server::OriginPolicy({"*"}), "127.0.0.1", "evil.example", "https://evil.example", "cross-site"));
}

TEST_CASE(OnlyWholeKeysAreKnown) {
  const std::vector<std::string> keys = {"abc", "secret"};
  EXPECT_TRUE(server::IsKnownKey(keys, "abc") && server::IsKnownKey(keys, "secret"));
  for (const char* wrong : {"", "ab", "abcd", "abcabc", "Secret", "secre", "secretsecret"}) {
    EXPECT_TRUE(!server::IsKnownKey(keys, wrong));
  }
  EXPECT_TRUE(!server::IsKnownKey({}, "") && !server::IsKnownKey({""}, ""));
}

TEST_CASE(PagesWithoutReplies) {
  const TestServer s;
  auto client = s.Client();
  auto health = client->Get("/health");
  EXPECT_TRUE(health && health->status == 200 && health->body == "{\"status\": \"ok\"}");
  auto models = client->Get("/v1/models");
  EXPECT_TRUE(models && models->status == 200);
  if (models) {
    const Json list = Parse(models->body);
    EXPECT_EQ(At(list, {"data", "0", "id"}).string, std::string("tiny"));
    EXPECT_EQ(At(list, {"data", "0", "meta", "n_ctx"}).integer, int64_t{128});
  }
  auto missing = client->Get("/v1/nothing");
  EXPECT_TRUE(missing && missing->status == 404 && missing->body.find("no such page") != std::string::npos);

  const Reply tokens = Post(s, "{\"content\": \"ab a\", \"add_special\": true}", "/tokenize");
  EXPECT_EQ(tokens.status, 200);
  const Json& list = At(tokens.json, {"tokens"});
  EXPECT_TRUE(list.array.size() > 1u && list.array[0].integer == 1);
  const Reply pieces = Post(s, "{\"content\": \"ab a\", \"with_pieces\": true}", "/tokenize");
  EXPECT_EQ(At(pieces.json, {"tokens"}).array.size() + 1u, list.array.size());
  EXPECT_TRUE(At(pieces.json, {"tokens", "0", "piece"}).IsString());
  const Reply text = Post(s, "{\"tokens\": " + llm::JsonToString(list) + "}", "/detokenize");
  EXPECT_TRUE(text.status == 200 && At(text.json, {"content"}).IsString());
  EXPECT_EQ(Post(s, "{\"tokens\": []}", "/detokenize").body, std::string("{\"content\": \"\"}"));
  for (const char* bad : {"{}", "{\"tokens\": [64]}", "{\"tokens\": [-1]}", "{\"tokens\": [\"a\"]}", "{\"tokens\": 3}"}) {
    EXPECT_EQ(Post(s, bad, "/detokenize").status, 400);
  }
  EXPECT_EQ(Post(s, "{\"content\": 3}", "/tokenize").status, 400);
}

TEST_CASE(RepliesAreThoseOfTheLibrary) {
  const TestServer s;
  constexpr int kTokens = 20;
  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::string> expected;
  for (int i = 0; i < 6; ++i) {
    prompts.push_back(SomeTokens(5u + static_cast<size_t>(i) * 12u, i));
    expected.push_back(Expected(s.model.Get(), prompts.back(), kTokens));
  }
  // Alone, then all at once (more than there are slots), and as a stream.
  for (size_t i = 0; i < prompts.size(); ++i) {
    const Reply r = Post(s, Body(ToJson(prompts[i]), kTokens));
    EXPECT_EQ(r.status, 200);
    if (r.Text() != expected[i]) std::fprintf(stderr, "%zu: '%s' instead of '%s'\n", i, r.Text().c_str(), expected[i].c_str());
    EXPECT_EQ(r.Text(), expected[i]);
    EXPECT_EQ(r.Finish(), std::string("length"));
    EXPECT_EQ(r.Usage("prompt_tokens"), static_cast<int64_t>(prompts[i].size()));
    EXPECT_EQ(r.Usage("completion_tokens"), int64_t{kTokens});
    EXPECT_EQ(At(r.json, {"timings", "predicted_n"}).integer, int64_t{kTokens});
  }
  for (const bool stream : {false, true}) {
    std::vector<std::string> texts(prompts.size());
    std::vector<std::thread> threads;
    for (size_t i = 0; i < prompts.size(); ++i) {
      threads.emplace_back([&, i, stream] {
        const std::string body = Body(ToJson(prompts[i]), kTokens, stream ? ", \"stream\": true" : ", \"cache_prompt\": false");
        texts[i] = stream ? PostStream(s, body).texts[0] : Post(s, body).Text();
      });
    }
    for (std::thread& t : threads) t.join();
    EXPECT_TRUE(texts == expected);
  }
  // Several prompts in one request.
  const std::string list = "[" + ToJson(prompts[0]) + "," + ToJson(prompts[1]) + "," + ToJson(prompts[2]) + "]";
  const Reply whole = Post(s, Body(list, kTokens));
  const Stream stream = PostStream(s, Body(list, kTokens, ", \"stream\": true, \"stream_options\": {\"include_usage\": true}"));
  const std::vector<Json>& choices = At(whole.json, {"choices"}).array;
  EXPECT_EQ(choices.size(), size_t{3});
  for (size_t i = 0; i < choices.size(); ++i) {
    EXPECT_EQ(At(choices[i], {"text"}).string, expected[i]);
    EXPECT_EQ(stream.texts[i], expected[i]);
    EXPECT_EQ(stream.finishes[i], std::string("length"));
  }
  EXPECT_TRUE(stream.done && stream.error.empty());
  EXPECT_EQ(At(stream.usage, {"completion_tokens"}).integer, int64_t{3 * kTokens});
}

TEST_CASE(SeedsAndDefaults) {
  const TestServer s;
  const std::string random = "{\"prompt\": [5, 6], \"temperature\": 2, \"min_p\": 0, \"ignore_eos\": true, \"max_tokens\": 30";
  const std::string one = Post(s, random + ", \"seed\": 7}").Text();
  EXPECT_EQ(one, Post(s, random + ", \"seed\": 7}").Text());
  EXPECT_TRUE(one != Post(s, random + ", \"seed\": 8}").Text());
  EXPECT_TRUE(Post(s, random + "}").Text() != Post(s, random + "}").Text());
  EXPECT_TRUE(Post(s, random + ", \"seed\": -1}").Text() != Post(s, random + ", \"seed\": -1}").Text());
  // A bias in both forms, and numbers with a decimal point.
  for (const char* bias : {"{\"9\": 100}", "[[9, 100.0]]", "[[9.0, 1e2]]"}) {
    const Reply r = Post(s, "{\"prompt\": [5.0], \"max_tokens\": 3.0, \"top_k\": 1, \"logit_bias\": " + std::string(bias) + "}");
    xpcom::ComPtr<xpcom::IBuffer> piece;
    EXPECT_EQ(s.model->TokenToPiece(9, piece.Put()), xpcom::Result::Ok);
    EXPECT_EQ(r.Text(), piece->ToString() + piece->ToString() + piece->ToString());
  }
  // The model's own end.
  const Reply end = Post(s, "{\"prompt\": [5], \"logit_bias\": {\"2\": 100}, \"temperature\": 0}");
  EXPECT_TRUE(end.status == 200 && end.Text().empty() && end.Finish() == "stop" && end.Usage("completion_tokens") == 0);
}

TEST_CASE(FinishedTextsStayInTheCache) {
  Options o;
  o.scheduler.slots = 2;
  const TestServer s(o);
  const std::vector<int32_t> prompt = SomeTokens(40, 1);
  const Reply first = Post(s, Body(ToJson(prompt), 8));
  EXPECT_EQ(first.Cached(), int64_t{0});
  // The last token is evaluated again, to have logits.
  const Reply again = Post(s, Body(ToJson(prompt), 8));
  EXPECT_EQ(again.Cached(), int64_t{39});
  EXPECT_EQ(again.Text(), first.Text());
  const Reply fresh = Post(s, Body(ToJson(prompt), 8, ", \"cache_prompt\": false"));
  EXPECT_EQ(fresh.Cached(), int64_t{0});
  EXPECT_EQ(fresh.Text(), first.Text());
  // Two conversations keep their own slots.
  const std::vector<int32_t> other = SomeTokens(40, 2);
  (void)Post(s, Body(ToJson(other), 8));
  EXPECT_EQ(Post(s, Body(ToJson(prompt), 8)).Cached(), int64_t{39});
  EXPECT_EQ(Post(s, Body(ToJson(other), 8)).Cached(), int64_t{39});
  // Another end after a common start.
  std::vector<int32_t> changed(prompt.begin(), prompt.begin() + 20);
  for (const int32_t id : SomeTokens(15, 3)) changed.push_back(id);
  const Reply r = Post(s, Body(ToJson(changed), 8));
  EXPECT_TRUE(r.Cached() >= 20 && r.Cached() < 35);
  EXPECT_EQ(r.Text(), Expected(s.model.Get(), changed, 8));
}

TEST_CASE(RecurrentModelsReadPromptsAgain) {
  for (const char* arch : {"mamba", "rwkv7"}) {
    Options o;
    o.model.architecture = arch;
    o.model.n_embd = 32;
    o.model.n_heads = o.model.n_kv_heads = 0;
    o.model.n_ff = 48;
    o.model.weight_type = DataType::F32;
    o.model.random_norms = true;
    o.model.tied_embeddings = true;
    o.scheduler.slots = 2;
    const TestServer s(o);
    const std::vector<int32_t> prompt = SomeTokens(30, 1);
    const Reply first = Post(s, Body(ToJson(prompt), 1));
    EXPECT_EQ(first.status, 200);
    // Going back is not possible, but going on is.
    const Reply again = Post(s, Body(ToJson(prompt), 1));
    EXPECT_EQ(again.Cached(), int64_t{0});
    EXPECT_EQ(again.Text(), first.Text());
    std::vector<int32_t> longer = prompt;
    for (const int32_t id : SomeTokens(10, 2)) longer.push_back(id);
    const Reply more = Post(s, Body(ToJson(longer), 6));
    EXPECT_EQ(more.Cached(), int64_t{30});
    EXPECT_EQ(more.Text(), Expected(s.model.Get(), longer, 6));
  }
}

TEST_CASE(WhereRepliesEnd) {
  const TestServer s;
  const std::string prompt = ToJson(SomeTokens(10, 4));
  const std::string all = Post(s, Body(prompt, 30)).Text();
  EXPECT_TRUE(all.size() > 12u);
  // A stop string is not part of the text, also not in a stream.
  const std::string stop = all.substr(6, 5);
  Json stops = Json::String(stop);
  const size_t at = all.find(stop);
  if (server::IsValidUtf8(stop)) {
    const std::string more = ", \"stop\": [\"never in the text\", " + llm::JsonToString(stops) + "]";
    const Reply r = Post(s, Body(prompt, 30, more));
    EXPECT_EQ(r.Text(), all.substr(0, at));
    EXPECT_EQ(r.Finish(), std::string("stop"));
    const Stream stream = PostStream(s, Body(prompt, 30, more + ", \"stream\": true"));
    EXPECT_EQ(stream.texts[0], all.substr(0, at));
    EXPECT_EQ(stream.finishes[0], std::string("stop"));
  }
  // Nothing at all.
  const Reply none = Post(s, Body(prompt, 0));
  EXPECT_TRUE(none.status == 200 && none.Text().empty() && none.Usage("completion_tokens") == 0);
  // Until the slot is full. The last token does not need a place.
  const Reply full = Post(s, Body(prompt, -1));
  EXPECT_EQ(full.Usage("completion_tokens"), int64_t{128 - 10 + 1});
  EXPECT_EQ(full.Finish(), std::string("length"));
  EXPECT_EQ(Post(s, Body(ToJson(SomeTokens(128, 1)), 5)).Usage("completion_tokens"), int64_t{1});
  const Reply too_long = Post(s, Body(ToJson(SomeTokens(129, 1)), 5));
  EXPECT_TRUE(too_long.status == 400 && too_long.Error().find("129 tokens") != std::string::npos);
}

TEST_CASE(WrongRequestsAreErrors) {
  const TestServer s;
  const Reader running(s, Body("[7]", 120, ", \"stream\": true"));
  for (const char* body : {
           "", "{", "[]", "3", "{\"prompt\": \"\xFF\"}", "{}", "{\"prompt\": null}", "{\"prompt\": 3}", "{\"prompt\": []}",
           "{\"prompt\": [[]]}", "{\"prompt\": [64]}", "{\"prompt\": [-1]}", "{\"prompt\": [1.5]}", "{\"prompt\": [1e300]}",
           "{\"prompt\": [5, \"a\"]}", "{\"prompt\": [\"a\", 5]}", "{\"prompt\": [[5], [64]]}", "{\"prompt\": {\"a\": 1}}",
           "{\"prompt\": \"a\", \"n\": 2}", "{\"prompt\": \"a\", \"best_of\": 2}", "{\"prompt\": \"a\", \"logprobs\": 1}",
           "{\"prompt\": \"a\", \"echo\": true}", "{\"prompt\": \"a\", \"suffix\": \"b\"}",
           "{\"prompt\": \"a\", \"grammar\": \"root ::= [a]\"}", "{\"prompt\": \"a\", \"stream\": 1}",
           "{\"prompt\": \"a\", \"stream_options\": 1}", "{\"prompt\": \"a\", \"max_tokens\": -2}",
           "{\"prompt\": \"a\", \"max_tokens\": \"5\"}", "{\"prompt\": \"a\", \"max_tokens\": 1.5}",
           "{\"prompt\": \"a\", \"temperature\": \"hot\"}", "{\"prompt\": \"a\", \"temperature\": 1e999}",
           "{\"prompt\": \"a\", \"top_k\": -1}",
           "{\"prompt\": \"a\", \"repeat_penalty\": 0}", "{\"prompt\": \"a\", \"mirostat\": 3}",
           "{\"prompt\": \"a\", \"stop\": 3}", "{\"prompt\": \"a\", \"stop\": \"\"}", "{\"prompt\": \"a\", \"stop\": [1]}",
           "{\"prompt\": \"a\", \"seed\": \"x\"}", "{\"prompt\": \"a\", \"logit_bias\": 1}",
           "{\"prompt\": \"a\", \"logit_bias\": {\"64\": 1}}", "{\"prompt\": \"a\", \"logit_bias\": {\"x\": 1}}",
           "{\"prompt\": \"a\", \"logit_bias\": {\"5\": null}}", "{\"prompt\": \"a\", \"logit_bias\": [[5]]}",
       }) {
    const Reply r = Post(s, body);
    if (r.status != 400 || r.Error().empty()) std::fprintf(stderr, "status %d for %s\n", r.status, body);
    EXPECT_TRUE(r.status == 400 && !r.Error().empty());
  }
  // More prompts than could ever wait.
  std::string many = "[\"a\"";
  for (int i = 0; i < 68; ++i) many += ",\"a\"";
  EXPECT_EQ(Post(s, Body(many + "]", 1)).status, 400);
  // Fields that change nothing, or that we don't know.
  EXPECT_EQ(Post(s, Body("\"a\"", 1, ", \"n\": 1, \"echo\": false, \"logprobs\": null, \"suffix\": \"\", \"user\": \"me\"")).status, 200);
  // None of that disturbed others.
  EXPECT_TRUE(WaitUntil([&] { return running.ended.load(); }));
  EXPECT_EQ(running.status.load(), 200);
}

TEST_CASE(ClientsThatLeaveFreeTheirSlots) {
  const TestServer s(Endless(1, 4));
  {
    Reader reader(s);
    EXPECT_TRUE(WaitUntil([&] { return reader.received > 3000u; }));
    // This one leaves while it waits for the slot.
    auto impatient = s.Client();
    impatient->set_read_timeout(0, 300000);
    EXPECT_TRUE(!impatient->Post(kPath, Body("\"b\"", 99000), "application/json"));
    impatient.reset();
    EXPECT_TRUE(!reader.ended);
    reader.Stop();
  }
  // And this one without a stream.
  auto impatient = s.Client();
  impatient->set_read_timeout(0, 300000);
  EXPECT_TRUE(!impatient->Post(kPath, Body("\"c\"", 99000), "application/json"));
  impatient.reset();  // closes the connection
  EXPECT_EQ(Post(s, Body("\"d\"", 3)).status, 200);
}

TEST_CASE(TooManyRequests) {
  const TestServer s(Endless(1, 1));
  std::vector<std::unique_ptr<Reader>> readers;
  readers.push_back(std::make_unique<Reader>(s));
  EXPECT_TRUE(WaitUntil([&] { return readers[0]->received > 0u; }));
  // One of these can wait, and the others are refused at once.
  for (int i = 0; i < 3; ++i) readers.push_back(std::make_unique<Reader>(s));
  const auto refused = [&] {
    int n = 0;
    for (const auto& r : readers) n += r->status == 503 ? 1 : 0;
    return n;
  };
  EXPECT_TRUE(WaitUntil([&] { return refused() == 2; }));
  const auto full = s.Client()->Post(kPath, Body("\"a\"", 1), "application/json");
  EXPECT_TRUE(full && full->status == 503 && full->has_header("Retry-After"));
  // Two prompts in a request need two places.
  EXPECT_EQ(Post(s, Body("[\"a\", \"b\"]", 1)).status, 503);
  const auto health = s.Client()->Get("/health");
  EXPECT_TRUE(health && health->status == 200);
  for (const auto& r : readers) r->Leave();  // all, as those that wait need the slots of others
  EXPECT_TRUE(WaitUntil([&] { return Post(s, Body("\"a\"", 1)).status == 200; }));
}

TEST_CASE(SlowClientsDoNotBlockOthers) {
  const TestServer s(Endless(12, 20));
  std::vector<std::unique_ptr<Reader>> readers;
  for (int i = 0; i < 32; ++i) readers.push_back(std::make_unique<Reader>(s));
  const auto has_text = [](const std::unique_ptr<Reader>& r) { return r->received > 0u; };
  EXPECT_TRUE(WaitUntil([&] { return std::count_if(readers.begin(), readers.end(), has_text) >= 12; }));
  const auto start = std::chrono::steady_clock::now();
  const auto health = s.Client()->Get("/health");
  EXPECT_TRUE(health && health->status == 200);
  EXPECT_TRUE(std::chrono::steady_clock::now() - start < std::chrono::seconds(20));
  for (const auto& r : readers) EXPECT_TRUE(!r->ended);
  for (const auto& r : readers) r->Leave();
}

TEST_CASE(AFailedStepOnlyEndsItsReplies) {
  const TestServer s(Endless(2, 4));
  Reader a(s), b(s);
  EXPECT_TRUE(WaitUntil([&] { return a.received > 0u && b.received > 0u; }));
  s.device->graphs_left = 0;
  a.Join();
  b.Join();
  for (const Reader* r : {&a, &b}) {
    EXPECT_TRUE(r->status == 200 && r->Tail().find("the evaluation failed") != std::string::npos);
    EXPECT_TRUE(r->Tail().find("[DONE]") == std::string::npos);
  }
  const Reply failed = Post(s, Body("\"a\"", 3));
  EXPECT_TRUE(failed.status == 500 && failed.Error().find("the evaluation failed") == 0u);
  EXPECT_EQ(PostStream(s, Body("\"a\"", 3, ", \"stream\": true")).status, 500);  // nothing was sent yet
  s.device->graphs_left = 1 << 30;
  const std::vector<int32_t> prompt = SomeTokens(20, 1);
  EXPECT_EQ(Post(s, Body(ToJson(prompt), 5)).Text(), Expected(s.model.Get(), prompt, 5));
}

TEST_CASE(StoppingEndsAllRequests) {
  auto s = std::make_unique<TestServer>(Endless(1, 4));
  Reader running(*s), waiting(*s);
  EXPECT_TRUE(WaitUntil([&] { return running.received > 0u || waiting.received > 0u; }));
  const auto start = std::chrono::steady_clock::now();
  s.reset();
  EXPECT_TRUE(std::chrono::steady_clock::now() - start < std::chrono::seconds(20));
  running.Join();
  waiting.Join();
  // One had a stream. The other may have come too late for an answer.
  EXPECT_TRUE(running.Tail().find("the server is stopping") != std::string::npos ||
              waiting.Tail().find("the server is stopping") != std::string::npos);
}

TEST_CASE(KeysAndWebsites) {
  Options o;
  o.http.api_keys = {"abc", "def"};
  o.http.cors_origins = {"https://app.example"};
  const TestServer s(o);
  const std::string body = Body("\"a\"", 1);
  EXPECT_EQ(Post(s, body).status, 401);
  EXPECT_EQ(Post(s, body, kPath, {{"Authorization", "Bearer abd"}}).status, 401);
  EXPECT_EQ(Post(s, body, kPath, {{"Authorization", "abc"}}).status, 401);
  EXPECT_EQ(Post(s, body, kPath, {{"Authorization", "Bearer abc"}}).status, 200);
  EXPECT_EQ(Post(s, body, kPath, {{"X-Api-Key", "def"}}).status, 200);
  EXPECT_EQ(Post(s, body, "/v1/nothing").status, 401);
  auto client = s.Client();
  auto r = client->Get("/health");
  EXPECT_TRUE(r && r->status == 200);

  const httplib::Headers ours = {{"Authorization", "Bearer abc"}, {"Origin", "https://app.example"}};
  const httplib::Headers theirs = {{"Authorization", "Bearer abc"}, {"Origin", "https://evil.example"}};
  r = client->Post(kPath, ours, body, "application/json");
  EXPECT_TRUE(r && r->status == 200 && r->get_header_value("Access-Control-Allow-Origin") == "https://app.example");
  r = client->Post(kPath, theirs, body, "application/json");
  EXPECT_TRUE(r && r->status == 403 && !r->has_header("Access-Control-Allow-Origin"));
  EXPECT_TRUE(r && r->body.find("--cors-origins") != std::string::npos);
  // Browsers ask first, without a key.
  r = client->Options(kPath, {{"Origin", "https://app.example"}, {"Access-Control-Request-Method", "POST"}});
  EXPECT_TRUE(r && r->status == 204 && r->has_header("Access-Control-Allow-Headers"));
  r = client->Options(kPath, {{"Origin", "https://evil.example"}, {"Access-Control-Request-Method", "POST"}});
  EXPECT_TRUE(r && r->status == 403);
  r = client->Get("/health", httplib::Headers{{"Host", "evil.example"}});
  EXPECT_TRUE(r && r->status == 403);
}

TEST_CASE(LimitsOfABody) {
  Options o;
  o.http.max_body_bytes = 10000;
  o.http.timeout_seconds = 1;
  const TestServer s(o);
  const std::string fits = "{\"prompt\": \"a\", \"max_tokens\": 1, \"user\": \"" + std::string(9900, 'x') + "\"}";
  EXPECT_EQ(Post(s, fits).status, 200);
  const Reply large = Post(s, fits + std::string(200, ' '));
  EXPECT_TRUE(large.status == 413 || large.status == -1);  // it may close the connection before all is sent
  // In parts, without saying how much will come.
  auto client = s.Client();
  auto r = client->Post(kPath, [](size_t offset, httplib::DataSink& sink) {
    const std::string part(1000, ' ');
    if (offset > 50000u) sink.done();
    return sink.write(part.data(), part.size());
  }, "application/json");
  EXPECT_TRUE(!r || r->status == 413);
  // So slowly that the limit for each read is never reached.
  r = s.Client()->Post(kPath, 100, [](size_t, size_t, httplib::DataSink& sink) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    return sink.write(" ", 1);
  }, "application/json");
  EXPECT_TRUE(!r || r->status == 408);
  httplib::UploadFormDataItems form = {{"prompt", "a", "", ""}};
  r = s.Client()->Post(kPath, form);
  EXPECT_TRUE(r && r->status == 415);
  EXPECT_EQ(Post(s, Body("\"a\"", 1)).status, 200);
}

TEST_CASE(ModelsThatCannotWriteAreRefused) {
  auto runtime = sdk::AcquireRuntime();
  auto device = sdk::CreateDevice(runtime.Get(), BackendKind::Cpu);
  std::string error;
  server::SchedulerOptions options;
  options.slot_tokens = 1;
  EXPECT_TRUE(server::Scheduler::Create(nullptr, options, error) == nullptr && !error.empty());
  llm::SyntheticLlamaConfig config;
  config.architecture = "bert";
  config.tokenizer_model = "bert";
  const auto gguf = llm::BuildSyntheticLlamaGguf(config);
  auto model = sdk::LoadModelFromMemory(runtime.Get(), device.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
  if (model != nullptr) {
    options.slot_tokens = 64;
    error.clear();
    EXPECT_TRUE(server::Scheduler::Create(model.Get(), options, error) == nullptr);
    EXPECT_TRUE(!error.empty());
  }
}

TEST_CASE(TheProgram) {
  const litenpu_test::Output help = litenpu_test::RunProgram(LITENPU_SERVER_PATH, "--help");
  EXPECT_TRUE(help.status == 0 && help.text.find("--cors-origins") != std::string::npos);
  const litenpu_test::ModelFile file;
  for (const char* wrong : {"--port 70000", "--port -1", "--host \"\"", "--parallel 0", "--ctx-size 3 --parallel 2",
                            "--kv-type q9", "--api-key \"a b\"", "--api-key a --api-key \" \"", "--api-key-file /nowhere/at/all", "--cors-origins example.com",
                            "--cors-origins https://a.example/page", "--temp x", "--unknown 1", "--port"}) {
    EXPECT_TRUE(litenpu_test::RunProgram(LITENPU_SERVER_PATH, file.Argument() + wrong + " 2>&1").status != 0);
  }
  EXPECT_TRUE(litenpu_test::RunProgram(LITENPU_SERVER_PATH, "--port 0 -m /nowhere/at/all.gguf 2>&1").status != 0);
  // A port that is in use.
  const TestServer s;
  const litenpu_test::Output busy = litenpu_test::RunProgram(
      LITENPU_SERVER_PATH, file.Argument() + "--port " + std::to_string(s.http->Port()) + " 2>&1");
  EXPECT_TRUE(busy.status != 0 && busy.text.find("Cannot listen") != std::string::npos);
}

int main() { return litenpu_test::RunAll("test_server"); }
