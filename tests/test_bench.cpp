#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "bench_report.hpp"
#include "litenpu.hpp"
#include "llm/json.hpp"
#include "llm/synthetic_gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;

namespace {

std::vector<uint32_t> Numbers(const char* text) {
  std::vector<uint32_t> out;
  EXPECT_TRUE(bench::ParseNumbers(text, out));
  return out;
}

bool IsRefused(const char* text) {
  std::vector<uint32_t> out;
  return !bench::ParseNumbers(text, out);
}

struct Output {
  int status = -1;
  std::string text;
};

// Runs litenpu_bench and returns what it writes to standard output.
Output RunBench(const std::string& arguments) {
  std::string command = std::string("\"") + LITENPU_BENCH_PATH + "\" " + arguments;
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

void SetActivationVariable(const char* value) {
#if defined(_WIN32)
  EXPECT_EQ(_putenv_s("LITENPU_DISABLE_INT8_ACT", value), 0);
#else
  EXPECT_EQ(setenv("LITENPU_DISABLE_INT8_ACT", value, 1), 0);
#endif
}

// A model file that is deleted again.
class ModelFile {
 public:
  ModelFile() {
    llm::SyntheticLlamaConfig config{};
    config.weight_type = DataType::Q8_0;
    config.n_heads = config.n_kv_heads = 2;  // heads of 32 values, for a Q8_0 cache
    const std::vector<uint8_t> bytes = llm::BuildSyntheticLlamaGguf(config);
    path_ = std::filesystem::temp_directory_path() /
            ("litenpu test_bench " + std::to_string(reinterpret_cast<uintptr_t>(this)) + ".gguf");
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

bool IsInteger(const llm::Json& row, const char* key, int64_t at_least) {
  const llm::Json* v = row.Find(key);
  return v != nullptr && v->type == llm::Json::Type::Int && v->integer >= at_least;
}

std::string Text(const llm::Json& row, const char* key) {
  const llm::Json* v = row.Find(key);
  return v != nullptr && v->IsString() ? v->string : "(no text)";
}

double Float(const llm::Json& v) {
  return v.type == llm::Json::Type::Int ? static_cast<double>(v.integer) : v.number;
}

}  // namespace

TEST_CASE(ListsAndRangesAreRead) {
  using List = std::vector<uint32_t>;
  EXPECT_TRUE(Numbers("512") == (List{512}));
  EXPECT_TRUE(Numbers("1,2,4") == (List{1, 2, 4}));
  EXPECT_TRUE(Numbers("3-6") == (List{3, 4, 5, 6}));
  EXPECT_TRUE(Numbers("128-512+128,7") == (List{128, 256, 384, 512, 7}));
  EXPECT_TRUE(Numbers("1-20*2") == (List{1, 2, 4, 8, 16}));
  EXPECT_TRUE(Numbers("5-5") == (List{5}));
  EXPECT_TRUE(Numbers("0") == (List{0}));
  EXPECT_TRUE(Numbers("4294967294-4294967295") == (List{4294967294u, 4294967295u}));
  for (const char* wrong : {"", ",", "1,", ",1", "a", "-1", "1-", "4-2", "1-4+", "1-4+0", "1-4*1", "1-4*0", "0-4*2", "1 ",
                            "1-2-3", "1.5", "4294967296", "1-5000"}) {
    if (!IsRefused(wrong)) std::fprintf(stderr, "  accepted '%s'\n", wrong);
    EXPECT_TRUE(IsRefused(wrong));
  }
}

TEST_CASE(MeanAndDeviationAreThoseOfASample) {
  EXPECT_NEAR(bench::Mean({2, 4, 4, 4, 5, 5, 7, 9}), 5.0, 1e-12);
  EXPECT_NEAR(bench::Deviation({2, 4, 4, 4, 5, 5, 7, 9}), std::sqrt(32.0 / 7.0), 1e-12);
  EXPECT_EQ(bench::Deviation({3}), 0.0);
  EXPECT_EQ(bench::Mean({}), 0.0);
}

TEST_CASE(FormatsQuoteTheirText) {
  const bench::Row row = {{"name", std::string("a \"b\"\\,\n|")}, {"n", uint64_t{18446744073709551615ull}}, {"x", 0.5},
                          {"bad", std::nan("")},                  {"yes", true},
                          {"list", std::vector<double>{1, 2.5}},  {"none", std::vector<double>{}}};
  for (bool one_line : {false, true}) {
    const std::string text = bench::RowToJson(row, one_line);
    llm::Json json;
    std::string error;
    EXPECT_TRUE(llm::ParseJson(text, json, error));
    EXPECT_EQ(Text(json, "name"), "a \"b\"\\,\n|");
    EXPECT_TRUE(json.Find("bad")->type == llm::Json::Type::Null);
    EXPECT_TRUE(json.Find("yes")->boolean);
    EXPECT_EQ(json.Find("list")->array.size(), 2u);
    EXPECT_EQ(json.Find("none")->array.size(), 0u);
    EXPECT_EQ(std::count(text.begin(), text.end(), '\n') == 0, one_line);
  }
  EXPECT_EQ(bench::CsvHeader(row), "name,n,x,bad,yes");
  const std::string csv = bench::RowToCsv(row);
  const std::string expected = "\"a \"\"b\"\"\\,\n|\",\"18446744073709551615\",\"0.500000\",\"null\",\"true\"";
  EXPECT_EQ(csv, expected);
  EXPECT_EQ(bench::MarkdownLine({"a|b", "1 \xC2\xB1 2"}, {5, 7}, 1), "| a\\|b  |   1 \xC2\xB1 2 |");
  EXPECT_EQ(bench::MarkdownRule({5, 7}, 1), "| :---- | ------: |");
}

TEST_CASE(ProgramMeasuresAllCombinations) {
  const ModelFile model;
  const std::string tests = "-p 20 -n 5 -pg 8,3 -d 0,9 -t 1-2 -ub 16 -ctk f32,q8_0 -ctv f16 -r 3 --backend cpu,hexagon ";
  const Output out = RunBench(model.Argument() + tests + "-o json");
  EXPECT_EQ(out.status, 0);
  llm::Json rows;
  std::string error;
  EXPECT_TRUE(llm::ParseJson(out.text, rows, error));
  EXPECT_EQ(rows.array.size(), 3u * 2u * 2u * 2u * 2u);
  size_t at_depth = 0, two_threads = 0, hexagon = 0, q8_keys = 0, both = 0;
  for (const llm::Json& row : rows.array) {
    for (const char* key : {"build_commit", "cpu_info", "model_filename", "model_type", "type_k", "type_v", "test_time", "simd"}) {
      EXPECT_TRUE(Text(row, key) != "(no text)");
    }
    for (const char* key : {"model_size", "model_n_params", "n_threads", "avg_ns", "kv_bytes", "peak_rss_bytes"}) {
      EXPECT_TRUE(IsInteger(row, key, 1));
    }
    for (const char* key : {"n_prompt", "n_gen", "n_depth", "stddev_ns"}) EXPECT_TRUE(IsInteger(row, key, 0));
    EXPECT_TRUE(IsInteger(row, "n_ubatch", 16));
    EXPECT_EQ(Text(row, "test_time").size(), 20u);
    EXPECT_EQ(Text(row, "type_v"), "f16");
    EXPECT_EQ(Text(row, "model_type"), "llama Q8_0");
    EXPECT_EQ(Text(row, "activations"), "int8");
    EXPECT_TRUE(Text(row, "peak_rss_of") == "test" || Text(row, "peak_rss_of") == "process");
    const llm::Json* ns = row.Find("samples_ns");
    const llm::Json* ts = row.Find("samples_ts");
    if (ns == nullptr || ts == nullptr || row.Find("avg_ts") == nullptr || row.Find("n_gen") == nullptr) continue;
    EXPECT_EQ(ns->array.size(), 3u);
    EXPECT_EQ(ts->array.size(), 3u);
    const auto n_tokens = static_cast<double>(row.Find("n_prompt")->integer + row.Find("n_gen")->integer);
    double sum = 0.0;
    for (size_t i = 0; i < ns->array.size(); ++i) {
      const double per_second = Float(ts->array[i]);
      EXPECT_TRUE(std::fabs(n_tokens * 1e9 / Float(ns->array[i]) / per_second - 1.0) < 1e-4);
      sum += per_second;
    }
    EXPECT_TRUE(std::fabs(sum / 3.0 / Float(*row.Find("avg_ts")) - 1.0) < 1e-4);
    at_depth += row.Find("n_depth")->integer == 9 ? 1u : 0u;
    two_threads += row.Find("n_threads")->integer == 2 ? 1u : 0u;
    both += n_tokens == 11.0 ? 1u : 0u;
    hexagon += Text(row, "backends") == "Hexagon" ? 1u : 0u;
    q8_keys += Text(row, "type_k") == "q8_0" ? 1u : 0u;
  }
  for (size_t half : {at_depth, two_threads, hexagon, q8_keys}) EXPECT_EQ(half, 24u);
  EXPECT_EQ(both, 16u);
}

TEST_CASE(OtherFormatsHaveOneLineForEachTest) {
  const ModelFile model;
  for (const auto& [format, lines] : {std::pair{"csv", 3}, std::pair{"jsonl", 2}, std::pair{"md", 4}}) {
    const Output out = RunBench(model.Argument() + "-p 4 -n 2 -r 1 --no-warmup -t 1 -o " + format);
    EXPECT_EQ(out.status, 0);
    EXPECT_EQ(std::count(out.text.begin(), out.text.end(), '\n'), lines);
  }
}

// The option must win over the environment, and the library must really follow it.
TEST_CASE(ActivationModeIsTheOneAskedFor) {
  const ModelFile model;
  for (const std::string mode : {"int8", "f32"}) {
    for (const char* variable : {"0", "1"}) {
      SetActivationVariable(variable);
      for (const char* backend : {"cpu", "hexagon"}) {
        const Output out = RunBench(model.Argument() + "-p 4 -n 0 -r 1 -t 1 -o jsonl --act " + mode + " --backend " + backend);
        llm::Json row;
        std::string error;
        EXPECT_TRUE(llm::ParseJson(out.text, row, error));
        EXPECT_EQ(Text(row, "activations"), mode);
      }
    }
  }
}

TEST_CASE(WrongOptionsAreErrors) {
  const ModelFile model;
  for (const char* wrong : {"-p", "-p x", "-pg 4", "-pg 4,5,6", "-t 0", "-t 65", "-ub 0", "-r 0", "-o xml", "--act q4",
                            "-ctk q5_0", "--backend gpu", "--nonsense"}) {
    const Output out = RunBench(model.Argument() + wrong);
    EXPECT_TRUE(out.status != 0);
    EXPECT_EQ(out.text, "");
  }
  EXPECT_TRUE(RunBench("-p 4").status != 0);
  EXPECT_TRUE(RunBench("-m no_such_file.gguf -p 4").status != 0);
}

int main() { return litenpu_test::RunAll("test_bench"); }
