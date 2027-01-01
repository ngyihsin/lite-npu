// For the tests of programs in examples.
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "litenpu.hpp"
#include "llm/json.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

namespace litenpu_test {

struct Output {
  int status = -1;
  std::string text;
};

// Runs a program and returns what it writes to standard output.
inline Output RunProgram(const std::string& path, const std::string& arguments) {
  std::string command = "\"" + path + "\" " + arguments;
#if defined(_WIN32)
  command = "\"" + command + "\"";  // cmd.exe drops the outer quotes
  std::FILE* pipe = _popen(command.c_str(), "r");
#else
  std::FILE* pipe = popen(command.c_str(), "r");
#endif
  Output out;
  if (pipe == nullptr) return out;
  char buffer[4096];
  for (size_t n = 0; (n = std::fread(buffer, 1, sizeof(buffer), pipe)) > 0u;) out.text.append(buffer, n);
#if defined(_WIN32)
  out.status = _pclose(pipe);
#else
  out.status = pclose(pipe);
#endif
  return out;
}

// A model file that is deleted again.
class ModelFile {
 public:
  static litenpu::llm::SyntheticLlamaConfig Config() {
    litenpu::llm::SyntheticLlamaConfig config{};
    config.weight_type = litenpu::DataType::Q8_0;
    config.n_heads = config.n_kv_heads = 2;  // heads of 32 values, for a Q8_0 cache
    return config;
  }
  explicit ModelFile(const litenpu::llm::SyntheticLlamaConfig& config = Config()) {
    const std::vector<uint8_t> bytes = litenpu::llm::BuildSyntheticLlamaGguf(config);
    path_ = std::filesystem::temp_directory_path() /
            ("litenpu test_program " + std::to_string(reinterpret_cast<uintptr_t>(this)) + ".gguf");
    std::ofstream out(path_, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    EXPECT_TRUE(out.good());
  }
  ~ModelFile() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  std::string Argument() const { return "-m \"" + path_.string() + "\" "; }

 private:
  std::filesystem::path path_;
};

inline std::string Text(const litenpu::llm::Json& row, const char* key) {
  const litenpu::llm::Json* v = row.Find(key);
  return v != nullptr && v->IsString() ? v->string : "(no text)";
}

inline double Float(const litenpu::llm::Json& v) {
  return v.type == litenpu::llm::Json::Type::Int ? static_cast<double>(v.integer) : v.number;
}

}  // namespace litenpu_test
