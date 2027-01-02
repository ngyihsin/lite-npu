#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <new>
#include <vector>

namespace litenpu::core {

// Memory that the operations first_use to last_use of a graph need.
struct MemoryUse {
  size_t byte_size = 0;
  size_t first_use = 0;
  size_t last_use = 0;
  size_t offset = 0;  // the result of PlaceMemory
};

// Gives each use a place in one block, so that no two of them overlap while both are needed, and returns the size of the
// block. The places are aligned for the vectors of HVX. An operation never gets the memory of its own inputs for its
// result, because last_use is included.
// Throws std::bad_alloc if the block would be too large.
inline size_t PlaceMemory(std::vector<MemoryUse>& uses) {
  static constexpr size_t kAlignment = 128, kLimit = static_cast<size_t>(PTRDIFF_MAX) - kAlignment;
  const auto rounded = [](size_t size) { return (size + kAlignment - 1u) / kAlignment * kAlignment; };
  std::vector<size_t> starts(uses.size()), ends(uses.size());
  for (size_t i = 0; i < uses.size(); ++i) {
    if (uses[i].byte_size > kLimit) throw std::bad_alloc();
    starts[i] = ends[i] = i;
  }
  std::sort(starts.begin(), starts.end(), [&](size_t a, size_t b) {
    return uses[a].first_use != uses[b].first_use ? uses[a].first_use < uses[b].first_use : a < b;
  });
  std::sort(ends.begin(), ends.end(), [&](size_t a, size_t b) {
    return uses[a].last_use != uses[b].last_use ? uses[a].last_use < uses[b].last_use : a < b;
  });

  std::map<size_t, size_t> gaps;  // offset and size of the free parts, never next to each other
  size_t total = 0, n_ended = 0;
  for (const size_t i : starts) {
    for (; uses[ends[n_ended]].last_use < uses[i].first_use; ++n_ended) {
      size_t offset = uses[ends[n_ended]].offset, size = rounded(uses[ends[n_ended]].byte_size);
      if (size == 0u) continue;
      auto next = gaps.lower_bound(offset);
      if (next != gaps.end() && next->first == offset + size) {
        size += next->second;
        next = gaps.erase(next);
      }
      if (next != gaps.begin()) {
        const auto before = std::prev(next);
        if (before->first + before->second == offset) {
          before->second += size;
          continue;
        }
      }
      gaps.emplace(offset, size);
    }
    const size_t size = rounded(uses[i].byte_size);
    if (size == 0u) continue;
    auto best = gaps.end();
    for (auto gap = gaps.begin(); gap != gaps.end(); ++gap) {
      if (gap->second >= size && (best == gaps.end() || gap->second < best->second)) best = gap;
    }
    // Without one that is large enough, a gap at the end can grow.
    if (best == gaps.end() && !gaps.empty() && std::prev(gaps.end())->first + std::prev(gaps.end())->second == total) {
      best = std::prev(gaps.end());
    }
    const size_t offset = best != gaps.end() ? best->first : total;
    if (size > kLimit - offset) throw std::bad_alloc();
    if (best != gaps.end()) {
      const size_t rest = best->second > size ? best->second - size : 0u;
      gaps.erase(best);
      if (rest != 0u) gaps.emplace(offset + size, rest);
    }
    uses[i].offset = offset;
    total = std::max(total, offset + size);
  }
  return total;
}

}  // namespace litenpu::core
