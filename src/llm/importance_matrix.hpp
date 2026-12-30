#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace litenpu::llm {

// How much each column of a model's matrices matters, as measured by llama-imatrix: the mean square of the
// activations that the column was multiplied with.
struct ImportanceMatrix {
  std::unordered_map<std::string, std::vector<float>> columns;  // by tensor name
  std::string dataset;                                          // the text it was measured on; may be empty
  uint32_t chunks = 0;                                          // 0 = unknown
};

// Reads the GGUF files of llama-imatrix and its older .dat files. False on failure, with the reason in error.
bool LoadImportanceMatrix(const std::string& path, ImportanceMatrix& out, std::string* error);

}  // namespace litenpu::llm
