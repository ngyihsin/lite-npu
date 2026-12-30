#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace litenpu_test {

// Stores a vector of a GGUF file with rank 4, as current versions of llama.cpp do: [n, 1, 1, 1] instead of [n]. That
// takes 24 bytes more. model_name, which must be in the file once, becomes 8 bytes longer, so that the data stays
// aligned to 32 bytes.
inline void StoreVectorWithRank4(std::vector<uint8_t>& gguf, const std::string& tensor, const std::string& model_name) {
  const auto find = [&](const std::string& text) { return std::string(gguf.begin(), gguf.end()).find(text); };
  const auto insert = [&](size_t at, const std::vector<uint8_t>& bytes) {
    gguf.insert(gguf.begin() + static_cast<std::ptrdiff_t>(at), bytes.begin(), bytes.end());
  };
  const size_t rank_at = find(tensor) + tensor.size();
  gguf[rank_at] = 4;
  std::vector<uint8_t> ones(24, 0);
  ones[0] = ones[8] = ones[16] = 1;
  insert(rank_at + 4u + 8u, ones);

  const size_t name_at = find(model_name);
  gguf[name_at - 8u] = static_cast<uint8_t>(model_name.size() + 8u);  // the length, for names below 248 bytes
  insert(name_at + model_name.size(), std::vector<uint8_t>(8, 'x'));
}

}  // namespace litenpu_test
