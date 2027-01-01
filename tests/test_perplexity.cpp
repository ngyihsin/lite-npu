#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "litenpu.hpp"
#include "litenpu/sdk.hpp"
#include "llm/json.hpp"
#include "perplexity_report.hpp"
#include "program_test.hpp"
#include "test_harness.hpp"
#include "tool_common.hpp"

using namespace litenpu;
using litenpu_test::Float;
using litenpu_test::ModelFile;
using litenpu_test::Output;

namespace {

std::vector<uint16_t> Encode(const std::vector<float>& logits) {
  std::vector<uint16_t> row(ppl::RowValues(logits.size()), 0xFFFFu);
  ppl::EncodeRow(logits.data(), logits.size(), ppl::FindSoftmax(logits.data(), logits.size()), row.data());
  return row;
}

ppl::Score Compare(const std::vector<float>& logits, size_t token, const std::vector<uint16_t>& row) {
  return ppl::CompareToken(logits.data(), logits.size(), ppl::FindSoftmax(logits.data(), logits.size()), token, row.data());
}

Output Run(const std::string& arguments) { return litenpu_test::RunProgram(LITENPU_PERPLEXITY_PATH, arguments); }

double Field(const Output& out, const char* key) {
  llm::Json json;
  std::string error;
  if (out.status != 0 || !llm::ParseJson(out.text, json, error) || json.Find(key) == nullptr) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return Float(*json.Find(key));
}

// Files that are deleted again.
class Folder {
 public:
  Folder() : path_(std::filesystem::temp_directory_path() /
                   ("litenpu test_perplexity " + std::to_string(reinterpret_cast<uintptr_t>(this)))) {
    std::filesystem::create_directories(path_);
  }
  ~Folder() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  std::string operator/(const char* name) const { return (path_ / name).string(); }

 private:
  std::filesystem::path path_;
};

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

void WriteFile(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  EXPECT_TRUE(out.good());
}

std::string Quoted(const std::string& path) { return "\"" + path + "\" "; }

std::string SomeText(size_t n) {
  std::mt19937 random(7);
  std::string text;
  for (size_t i = 0; i < n; ++i) text += static_cast<char>('a' + random() % 26u);
  return text;
}

}  // namespace

TEST_CASE(KnownDistributionsHaveKnownScores) {
  // Equal logits: each token has the probability 1/V. The file then has the scale 0.
  const std::vector<float> equal(50, 3.5f);
  const std::vector<uint16_t> equal_row = Encode(equal);
  const ppl::Score same = Compare(equal, 7, equal_row);
  EXPECT_NEAR(same.nll, std::log(50.0), 1e-5);
  EXPECT_NEAR(same.nll_base, std::log(50.0), 1e-5);
  EXPECT_NEAR(same.kld, 0.0, 1e-5);
  EXPECT_TRUE(same.same_top);

  // (1/2, 1/4, 1/4) against (1/4, 1/4, 1/2)
  const auto l = static_cast<float>(std::log(2.0));
  const ppl::Score other = Compare({0, 0, l}, 0, Encode({l, 0, 0}));
  EXPECT_NEAR(other.nll, std::log(4.0), 1e-5);
  EXPECT_NEAR(other.nll_base, std::log(2.0), 1e-4);
  EXPECT_NEAR(other.kld, 0.25 * std::log(2.0), 1e-4);
  EXPECT_FALSE(other.same_top);
}

TEST_CASE(RowsKeepProbabilities) {
  std::mt19937 random(3);
  std::normal_distribution<float> normal(0.0f, 4.0f);
  for (size_t n_vocab : {1u, 2u, 31u, 1000u}) {
    std::vector<float> logits(n_vocab);
    for (float& x : logits) x = normal(random);
    if (n_vocab > 30u) logits[3] = -1000.0f;  // raised to the best one - 16
    const std::vector<uint16_t> row = Encode(logits);
    EXPECT_TRUE(ppl::IsValidRow(row.data()));
    EXPECT_EQ(row.size() % 2u, 0u);
    const ppl::Softmax softmax = ppl::FindSoftmax(logits.data(), n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
      const double exact = std::max(double{logits[i]} - softmax.max, -16.0) - softmax.log_sum;
      EXPECT_NEAR(-Compare(logits, i, row).nll_base, exact, 2e-4);
    }
    EXPECT_NEAR(Compare(logits, 0, row).kld, 0.0, 1e-4);
  }
}

TEST_CASE(TotalsHaveMeansAndErrors) {
  ppl::Totals totals;
  EXPECT_EQ(totals.Divergence().mean, 0.0);
  double sum = 0.0;
  for (int i = 0; i < 100; ++i) {
    ppl::Score s;
    s.nll = i % 2 == 0 ? 1.0 : 3.0;
    s.nll_base = s.nll - 0.5;  // always as much better, so that the ratio has no error
    s.kld = i;
    s.same_top = i < 90;
    sum += i;
    totals.Add(s, true);
  }
  EXPECT_EQ(totals.Count(), 100u);
  EXPECT_NEAR(totals.Perplexity().mean, std::exp(2.0), 1e-9);
  EXPECT_NEAR(totals.Perplexity().error, std::exp(2.0) / std::sqrt(99.0), 1e-9);
  EXPECT_NEAR(totals.LogRatio().mean, 0.5, 1e-9);
  EXPECT_NEAR(totals.LogRatio().error, 0.0, 1e-6);
  EXPECT_NEAR(totals.Divergence().mean, sum / 100.0, 1e-9);
  EXPECT_NEAR(totals.SameTop().mean, 0.9, 1e-9);
  const std::vector<double> kld = totals.SortedDivergences();
  EXPECT_NEAR(ppl::Percentile(kld, 0.0), 0.0, 1e-9);
  EXPECT_NEAR(ppl::Percentile(kld, 0.5), 49.5, 1e-9);
  EXPECT_NEAR(ppl::Percentile(kld, 1.0), 99.0, 1e-9);
}

TEST_CASE(DamagedHeadersAreRefused) {
  ppl::Reference r;
  r.n_ctx = 8;
  r.n_vocab = 5;
  r.n_chunks = 2;
  r.tokens.assign(16, 4);
  std::ostringstream out;
  EXPECT_TRUE(ppl::WriteReferenceHeader(out, r));
  const std::string good = out.str() + std::string(2u * 3u * 10u * 2u, '\0');
  const auto error = [](const std::string& bytes, uint32_t n_vocab) {
    std::istringstream in(bytes);
    ppl::Reference read;
    return ppl::ReadReferenceHeader(in, n_vocab, read);
  };
  const auto with = [&](size_t at, uint32_t value) {
    std::string bytes = good;
    std::memcpy(&bytes[at], &value, sizeof(value));
    return bytes;
  };
  EXPECT_EQ(error(good, 5), "");
  EXPECT_TRUE(error(good, 6).find("vocabulary") != std::string::npos);
  EXPECT_TRUE(error("", 5) != "");
  EXPECT_TRUE(error("_logits_", 5) != "");
  EXPECT_TRUE(error(good.substr(0, good.size() - 1u), 5).find("bytes") != std::string::npos);
  EXPECT_TRUE(error(good + "x", 5) != "");
  EXPECT_TRUE(error(with(0, 1), 5) != "");
  for (uint32_t wrong : {0u, 1u, 3u, 9u, 0x7FFFFFFFu, 0xFFFFFFFFu}) {
    EXPECT_TRUE(error(with(8, wrong), 5) != "");   // n_ctx
    EXPECT_TRUE(error(with(16, wrong), 5) != "");  // n_chunks
  }
  EXPECT_TRUE(error(with(20, 5), 5).find("token") != std::string::npos);
  EXPECT_TRUE(error(with(20 + 15 * 4, 0xFFFFFFFFu), 5).find("token") != std::string::npos);
}

TEST_CASE(ProgramAgreesWithItself) {
  const ModelFile model;
  const Folder folder;
  const std::string text = folder / "text.txt", base = folder / "base.bin";
  WriteFile(text, SomeText(200) + "\n");
  const std::string arguments = model.Argument() + "-o json -t 2 ";
  const std::string from_text = arguments + "-c 32 -f " + Quoted(text);
  const double ppl = Field(Run(from_text + "--act f32"), "ppl");
  EXPECT_TRUE(ppl > 1.0);

  // The size of the batches changes nothing.
  for (const char* ubatch : {"-ub 1", "-ub 7", "-ub 17"}) EXPECT_NEAR(Field(Run(from_text + "--act f32 " + ubatch), "ppl") / ppl, 1.0, 1e-4);

  const Output written = Run(from_text + "--act f32 --kl-divergence-base " + Quoted(base));
  EXPECT_NEAR(Field(written, "ppl"), ppl, 1e-5);
  const double n_chunks = Field(written, "n_chunks");
  EXPECT_TRUE(n_chunks >= 3.0);
  EXPECT_EQ(Field(written, "n_tokens"), n_chunks * 15.0);
  EXPECT_EQ(ReadFile(base).size(),
            static_cast<size_t>(ppl::ReferenceFileSize(32, 64, static_cast<uint32_t>(n_chunks))));

  const std::string compare = arguments + "--kl-divergence --kl-divergence-base " + Quoted(base);
  const Output same = Run(compare + "--act f32");
  EXPECT_NEAR(Field(same, "ppl"), ppl, 1e-5);
  EXPECT_NEAR(Field(same, "ppl_base") / ppl, 1.0, 1e-3);
  EXPECT_NEAR(Field(same, "kld"), 0.0, 1e-4);
  EXPECT_EQ(Field(same, "same_top"), 1.0);
  EXPECT_EQ(Field(Run(compare + "--chunks 2"), "n_chunks"), 2.0);

  // Anything less exact differs more, but not much.
  for (const char* other : {"--act int8", "--act f32 -ctk q8_0 -ctv q8_0", "--act f32 -ctk q4_0 -ctv q4_0"}) {
    const double kld = Field(Run(compare + other), "kld");
    if (!(kld > Field(same, "kld") && kld < 0.1)) std::fprintf(stderr, "  %s: %g\n", other, kld);
    EXPECT_TRUE(kld > Field(same, "kld") && kld < 0.1);
  }

  // Damaged rows
  const std::string good = ReadFile(base);
  const auto damage = [&](size_t at, float value) {
    std::string bytes = good;
    std::memcpy(&bytes[at], &value, sizeof(value));
    WriteFile(base, bytes);
    return Run(compare).status;
  };
  const size_t rows = 20u + static_cast<size_t>(n_chunks) * 32u * 4u;
  EXPECT_TRUE(damage(rows, std::numeric_limits<float>::quiet_NaN()) != 0);
  EXPECT_TRUE(damage(rows, -1.0f) != 0);
  EXPECT_TRUE(damage(rows + 4u, std::numeric_limits<float>::infinity()) != 0);
  EXPECT_TRUE(damage(rows + 4u, 50.0f) != 0);  // a probability above 1
  WriteFile(base, good.substr(0, good.size() / 2u));
  EXPECT_TRUE(Run(compare).status != 0);
}

// One token at a time, and the scores from their definition.
TEST_CASE(ProgramScoresTheNextToken) {
  const ModelFile model;
  const Folder folder;
  const std::string path = folder / "text.txt", text = SomeText(200);
  WriteFile(path, text);
  auto rt = sdk::AcquireRuntime();
  auto device = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
  const std::vector<uint8_t> bytes = llm::BuildSyntheticLlamaGguf(ModelFile::Config());
  auto loaded = sdk::LoadModelFromMemory(rt.Get(), device.Get(), xpcom::ByteSlice(bytes.data(), bytes.size()));
  auto ctx = sdk::CreateContextEx(loaded.Get(), {});
  auto batches = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());
  ModelInfo info{};
  EXPECT_EQ(loaded->GetModelInfo(&info), xpcom::Result::Ok);
  EXPECT_TRUE(info.add_bos_token);  // so that the start token of each chunk is tested too
  std::vector<int32_t> tokens;
  EXPECT_EQ(sdk::TokenizeToVector(loaded.Get(), text, true, tokens), xpcom::Result::Ok);
  for (const uint32_t stride : {0u, 9u}) {
    constexpr size_t kChunk = 32, kChunks = 3;
    const size_t step = stride == 0u ? kChunk : stride, first = stride == 0u ? kChunk / 2u : kChunk - stride - 1u;
    double sum = 0.0;
    size_t count = 0;
    for (size_t c = 0; c < kChunks; ++c) {
      EXPECT_EQ(ctx->ResetKvCache(), xpcom::Result::Ok);
      for (size_t i = 0; i + 1u < kChunk; ++i) {
        sdk::Batch batch;
        batch.Add(i == 0u ? info.bos_token_id : tokens[c * step + i], 0, true);
        BatchDesc desc = batch.Get();
        EXPECT_EQ(batches->EvalBatch(&desc), xpcom::Result::Ok);
        if (i < first) continue;
        std::vector<float> logits(info.vocab_size);
        EXPECT_EQ(batches->GetBatchLogits(0, MutableFloatSlice(logits.data(), logits.size())), xpcom::Result::Ok);
        double total = 0.0;
        for (float x : logits) total += std::exp(double{x});
        sum += std::log(total) - logits[static_cast<size_t>(tokens[c * step + i + 1u])];
        ++count;
      }
    }
    const double ppl = Field(Run(model.Argument() + "-o json -c 32 --chunks 3 -f " + Quoted(path) +
                                 (stride == 0u ? "" : "--ppl-stride 9")), "ppl");
    EXPECT_NEAR(ppl / std::exp(sum / static_cast<double>(count)), 1.0, 1e-5);
  }
}

// An error before the start must not empty a file that took long to compute.
TEST_CASE(ErrorsKeepAnExistingReference) {
  const ModelFile model;
  const Folder folder;
  const std::string text = folder / "text.txt", base = folder / "base.bin";
  WriteFile(text, SomeText(200));
  WriteFile(base, "precious");
  const std::string arguments = "-f " + Quoted(text) + "--kl-divergence-base " + Quoted(base);
  EXPECT_TRUE(Run(model.Argument() + arguments + "-c 100000").status != 0);
  llm::SyntheticLlamaConfig narrow = ModelFile::Config();
  narrow.n_heads = narrow.n_kv_heads = 4;  // heads of 16 values do not fit a Q8_0 cache
  const ModelFile other(narrow);
  EXPECT_TRUE(Run(other.Argument() + arguments + "-c 32 -ctk q8_0").status != 0);
  EXPECT_EQ(ReadFile(base), "precious");
}

// With a stride, each token is predicted from at least c - stride others. The same as chunks if nothing overlaps.
TEST_CASE(StridesCountTheEndOfEachChunk) {
  const ModelFile model;
  const Folder folder;
  const std::string text = folder / "text.txt";
  WriteFile(text, SomeText(200));
  const std::string arguments = model.Argument() + "-o json -t 1 --act f32 -c 32 -f " + Quoted(text);
  const Output chunks = Run(arguments + "--chunks 1");
  const Output stride = Run(arguments + "--chunks 1 --ppl-stride 15");  // the same 15 tokens
  EXPECT_NEAR(Field(stride, "ppl"), Field(chunks, "ppl"), 1e-6);
  EXPECT_EQ(Field(Run(arguments + "--chunks 3 --ppl-stride 8"), "n_tokens"), 24.0);
}

TEST_CASE(WrongOptionsAreErrors) {
  const ModelFile model;
  const Folder folder;
  const std::string text = folder / "text.txt";
  WriteFile(text, SomeText(200));
  const std::string file = "-f " + Quoted(text);
  for (const std::string& wrong :
       {std::string(), file + "-c 3", file + "-c 100000", file + "--chunks 0", file + "--ppl-stride 512", file + "--act x",
        file + "-ctk q5_0", file + "--nonsense", file + "-t 65", std::string("-f no_such_file"), std::string("--kl-divergence"),
        std::string("--kl-divergence --kl-divergence-base no_such_file"), file + "-c 32 --kl-divergence --kl-divergence-base x",
        file + "-c 32 --ppl-stride 8 --kl-divergence-base x"}) {
    const Output out = Run(model.Argument() + wrong);
    if (out.status == 0) std::fprintf(stderr, "  accepted '%s'\n", wrong.c_str());
    EXPECT_TRUE(out.status != 0);
    EXPECT_EQ(out.text, "");
  }
}

int main() {
  // The program uses int8 activations unless told otherwise. The calculations in this process have to do the same,
  // whatever the environment says.
  if (!litenpu::tools::SetInt8Activations(true)) return 1;
  const int rc = litenpu_test::RunAll("test_perplexity");
  (void)ShutdownRuntime();
  return rc;
}
