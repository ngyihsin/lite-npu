#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "litenpu/abi_types.hpp"

namespace litenpu::llm {

struct QuantizeTensorReport {
  size_t index = 0;  // from 0
  size_t count = 0;  // tensors in the model
  std::string name;
  DataType from = DataType::F32;
  DataType to = DataType::F32;
  uint64_t bytes_before = 0;
  uint64_t bytes_after = 0;
  bool fallback = false;  // the row length does not fit the wanted type, so to is another one
  bool weighted = false;  // converted with the importance matrix
};

struct QuantizeOptions {
  std::string input;             // for a split model, its first file
  std::string output;            // one file; replaced if it exists
  std::string type;              // such as Q4_K_M, in upper or lower case; see QuantizeTypeNames
  std::string imatrix;           // importance matrix from llama-imatrix, or empty; raises the quality of small types
  bool pure = false;             // the same type for every matrix, instead of the usual mix
  bool allow_requantize = false;  // accept a model that is already quantized
  uint32_t threads = 0;          // 0 = one per core
  std::function<void(const QuantizeTensorReport&)> on_tensor;  // called before each tensor is written
};

// Not part of the litenpu library: its interface uses standard library types, which must not cross that boundary.
//
// Writes a copy of a GGUF model with its matrices in another type. Picks the same types and computes the same weights as
// llama-quantize; metadata and other tensors are copied unchanged. False on failure, with the reason in error; the
// output is then left as it was.
bool QuantizeGguf(const QuantizeOptions& options, std::string* error);

// The accepted types, separated by spaces.
std::string QuantizeTypeNames();

// The name of a value of general.file_type, such as Q4_K_M for 15. Empty if it is not one of the above.
std::string FileTypeName(uint32_t file_type);

}  // namespace litenpu::llm
