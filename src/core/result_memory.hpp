#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "core/graph_memory.hpp"
#include "litenpu.hpp"

namespace litenpu::core {

// The number of references to an object.
inline uint32_t CountReferences(xpcom::ISupports* object) noexcept {
  object->AddRef();
  return object->Release();
}

// Which results of a graph can share memory, for both backends.
struct ResultPlan {
  static constexpr size_t kNone = SIZE_MAX;
  struct Result {
    MemoryUse use;
    bool used = false;    // by an operation that runs
    bool shared = false;  // has the place use.offset in the shared memory. The others need their own.
  };
  std::vector<Result> results;
  std::vector<size_t> operands;  // for each input and then each output of each operation: the result, or kNone
  size_t shared_size = 0;
};

// nodes are the operations that run, and other_nodes more of the graph that have references to tensors. results are the
// buffers from CreateResult, to which the graph has one reference. Throws std::bad_alloc.
template <typename Node, typename Buffer>
xpcom::Result PlanResults(const std::vector<Node>& nodes, const std::vector<Node>& other_nodes,
                          const std::vector<xpcom::ComPtr<Buffer>>& results, ResultPlan& plan) {
  struct TensorUse {
    uint32_t n_references = 0;  // from the operations
    size_t result = ResultPlan::kNone;
  };
  plan = ResultPlan{};
  plan.results.resize(results.size());
  std::vector<uint32_t> n_tensors(results.size());  // of the graph, on this buffer
  std::unordered_map<const IDeviceBuffer*, size_t> index_of;
  index_of.reserve(results.size());
  for (size_t r = 0; r < results.size(); ++r) {
    XPCOM_TRY(results[r]->GetByteSize(&plan.results[r].use.byte_size));
    index_of.emplace(results[r].Get(), r);
  }

  std::unordered_map<ITensor*, TensorUse> tensors;
  tensors.reserve(results.size() * 2u);
  for (const auto* list : {&nodes, &other_nodes}) {
    for (size_t n = 0; n < list->size(); ++n) {
      for (const auto* operands : {&(*list)[n].srcs, &(*list)[n].dsts}) {
        for (const auto& tensor : *operands) {
          const auto [at, is_new] = tensors.try_emplace(tensor.Get());
          TensorUse& t = at->second;
          ++t.n_references;
          if (is_new) {
            xpcom::ComPtr<IDeviceBuffer> buffer;
            XPCOM_TRY(tensor->GetBuffer(buffer.Put()));
            if (const auto found = index_of.find(buffer.Get()); found != index_of.end()) {
              t.result = found->second;
              ++n_tensors[t.result];
            }
          }
          if (list != &nodes) continue;
          plan.operands.push_back(t.result);
          if (t.result == ResultPlan::kNone) continue;
          ResultPlan::Result& r = plan.results[t.result];
          if (!r.used) r.use.first_use = n;
          r.used = true;
          r.use.last_use = n;
        }
      }
    }
  }

  // Nobody can get a tensor from a graph, so nobody can gain a reference after this.
  for (size_t r = 0; r < results.size(); ++r) {
    plan.results[r].shared = plan.results[r].used && !results[r]->IsExposed() &&
                             CountReferences(results[r].Get()) == n_tensors[r] + 1u;
  }
  for (const auto& [tensor, t] : tensors) {
    if (t.result != ResultPlan::kNone && CountReferences(tensor) != t.n_references) plan.results[t.result].shared = false;
  }

  std::vector<MemoryUse> uses;
  for (const auto& r : plan.results) {
    if (r.shared) uses.push_back(r.use);
  }
  plan.shared_size = PlaceMemory(uses);
  size_t next = 0;
  for (auto& r : plan.results) {
    if (r.shared) r.use = uses[next++];
  }
  return xpcom::Result::Ok;
}

// For tests: fills shared memory with NaN while no result needs it. Errors in the plan, and operations that do not write
// all of their result, then change what the graph computes.
inline bool FillsUnusedMemory() noexcept {
  static const bool enabled = [] {
    const char* env = std::getenv("LITENPU_FILL_UNUSED_MEMORY");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

}  // namespace litenpu::core
