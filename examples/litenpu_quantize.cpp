// Converts a GGUF model to a smaller type, like llama-quantize.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "llm/gguf_quantize.hpp"

namespace {

void PrintUsage(std::FILE* to) {
  std::fprintf(to,
               "Usage: litenpu_quantize [options] <input.gguf> <output.gguf> <type>\n\n"
               "Converts the weights of a GGUF model to another type, usually from F16, BF16 or F32 to a smaller one.\n"
               "For a split model, give its first file; the output is always one file.\n\n"
               "Options:\n"
               "  --imatrix <file>    Importance matrix from llama-imatrix. Raises the quality of small types\n"
               "  --pure              Use the same type for all matrices, not the usual mix\n"
               "  --allow-requantize  Accept a model that is already quantized. This loses quality\n"
               "  --threads <n>       Threads to use (default: one per core)\n"
               "  --help              Show this text\n\n"
               "Types: %s\n",
               litenpu::llm::QuantizeTypeNames().c_str());
}

double MiB(uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

}  // namespace

int main(int argc, char** argv) {
  litenpu::llm::QuantizeOptions options;
  std::vector<std::string> files_and_type;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(stdout);
      return 0;
    }
    if (arg == "--pure") {
      options.pure = true;
    } else if (arg == "--allow-requantize") {
      options.allow_requantize = true;
    } else if (arg == "--imatrix") {
      options.imatrix = i + 1 < argc ? argv[++i] : "";
      if (options.imatrix.empty()) {
        std::fprintf(stderr, "Error: --imatrix needs a file\n");
        return 2;
      }
    } else if (arg == "--threads") {
      const char* text = i + 1 < argc ? argv[++i] : "";
      char* end = nullptr;
      const long threads = std::strtol(text, &end, 10);
      if (end == text || *end != '\0' || threads < 1 || threads > 1024) {
        std::fprintf(stderr, "Error: --threads needs a number from 1 to 1024\n");
        return 2;
      }
      options.threads = static_cast<uint32_t>(threads);
    } else if (arg.size() > 1u && arg[0] == '-') {
      std::fprintf(stderr, "Error: unknown option %s\n\n", arg.c_str());
      PrintUsage(stderr);
      return 2;
    } else {
      files_and_type.push_back(arg);
    }
  }
  if (files_and_type.size() != 3u) {
    PrintUsage(stderr);
    return 2;
  }
  options.input = files_and_type[0];
  options.output = files_and_type[1];
  options.type = files_and_type[2];

  uint64_t before = 0;
  uint64_t after = 0;
  size_t fallbacks = 0;
  size_t weighted = 0;
  options.on_tensor = [&](const litenpu::llm::QuantizeTensorReport& t) {
    before += t.bytes_before;
    after += t.bytes_after;
    fallbacks += t.fallback ? 1u : 0u;
    weighted += t.weighted ? 1u : 0u;
    std::printf("[%4zu/%4zu] %-32s %-5s -> %-5s %9.2f MiB%s\n", t.index + 1u, t.count, t.name.c_str(),
                litenpu::DataTypeName(t.from), litenpu::DataTypeName(t.to), MiB(t.bytes_after),
                t.fallback ? "  (row length does not fit the usual type)" : "");
    std::fflush(stdout);
  };

  std::string error;
  if (!litenpu::llm::QuantizeGguf(options, &error)) {
    std::fprintf(stderr, "Error: %s\n", error.c_str());
    return 1;
  }
  std::printf("\nWeights: %.2f MiB -> %.2f MiB\n", MiB(before), MiB(after));
  if (fallbacks != 0u) std::printf("%zu tensors have another type than usual, because of their row length\n", fallbacks);
  if (!options.imatrix.empty()) std::printf("%zu tensors were converted with the importance matrix\n", weighted);
  std::printf("Wrote %s\n", options.output.c_str());
  return 0;
}
