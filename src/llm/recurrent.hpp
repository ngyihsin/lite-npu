#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "litenpu.hpp"
#include "llm/architecture.hpp"
#include "llm/gguf.hpp"
#include "xpcom/com_ptr.hpp"

// Models that keep a state of a fixed size for each sequence instead of a KV cache: Mamba, Mamba 2 and RWKV-7.
namespace litenpu::llm {

struct RecurrentLayer {
  using Tensor = xpcom::ComPtr<ITensor>;
  Tensor norm;
  // Mamba and Mamba 2.
  Tensor in;            // gives x and the gate; in Mamba 2 the gate, x, b, c and the steps
  Tensor conv;          // [n_kernel, n]
  Tensor conv_bias;
  Tensor project;       // only Mamba: gives the steps, b and c
  Tensor step;          // only Mamba
  Tensor step_bias;
  Tensor decay;         // a of IRecurrentGraphExt::SelectiveScan
  Tensor skip;          // [inner], how much of x is added to the result
  Tensor group_norm;    // only Mamba 2: [inner], for all groups
  Tensor out;
  // RWKV-7. The names are those in the paper.
  Tensor norm_bias;
  Tensor norm_2;
  Tensor norm_2_bias;
  Tensor lerp[6];       // [n_embd] each, for r, w, k, v, a and g
  Tensor w0, w1, w2;
  Tensor a0, a1, a2;
  Tensor v0, v1, v2;    // not in the first layer
  Tensor g1, g2;
  Tensor k_k, k_a, r_k;
  Tensor receptance, key, value, output;
  Tensor head_norm, head_norm_bias;
  Tensor channel_lerp, channel_key, channel_value;
};

struct RecurrentModel {
  Recurrence kind = Recurrence::None;
  uint32_t n_embd = 0;
  float norm_eps = 0.0f;
  // Mamba and Mamba 2.
  uint32_t n_kernel = 0;
  uint32_t inner = 0;
  uint32_t d_state = 0;
  uint32_t step_rank = 0;  // in Mamba 2, the number of heads
  uint32_t n_groups = 1;
  bool projection_norms = false;  // RMS norms for the steps, b and c, as in Falcon Mamba
  // RWKV-7.
  uint32_t head_size = 0;
  xpcom::ComPtr<ITensor> embd_norm;
  xpcom::ComPtr<ITensor> embd_norm_bias;
  xpcom::ComPtr<ITensor> shift;  // the kernel that gives the previous token
  std::vector<RecurrentLayer> layers;

  // How many values each state of a layer has for one sequence.
  std::vector<uint64_t> StateSizes() const;
};

using UploadFn = std::function<xpcom::Result(const GgufTensorInfo&, xpcom::ComPtr<ITensor>&)>;

// Reads the layers and their sizes. out.kind, n_embd and norm_eps must be set, and layers must have its size.
xpcom::Result LoadRecurrentLayers(const GgufFile& gguf,
                                  const std::string& arch,
                                  INpuDevice* device,
                                  const UploadFn& upload,
                                  RecurrentModel& out);

// The states of all sequences. Sequences that are copies of each other share a row until one of them goes on.
class SequenceStates {
 public:
  // One row for each sequence, or -1 if it has no tokens.
  using Rows = std::vector<int32_t>;

  xpcom::Result Allocate(INpuDevice* device, const RecurrentModel& model, size_t n_sequences, size_t n_rows);

  Rows& GetRows() noexcept { return rows_; }
  const Rows& GetRows() const noexcept { return rows_; }
  // A row that no sequence has, neither now nor in others. -1 if there is none.
  int32_t FindFree(const Rows& others) const noexcept;

  // The states of a layer, in the order of RecurrentModel::StateSizes.
  const std::vector<xpcom::ComPtr<ITensor>>& Get(size_t layer) const noexcept { return layers_[layer]; }
  size_t LayerCount() const noexcept { return layers_.size(); }
  uint64_t ByteSize() const noexcept;
  uint64_t RowByteSize() const noexcept { return row_bytes_; }  // of all layers together
  // Calls fn(view, byte size) for a row of each state.
  xpcom::Result ForEach(INpuDevice* device, int32_t row, const std::function<xpcom::Result(ITensor*, size_t)>& fn) const;

 private:
  Rows rows_;
  size_t n_rows_ = 0;
  uint64_t row_bytes_ = 0;
  std::vector<std::vector<xpcom::ComPtr<ITensor>>> layers_;
};

// Adds the layers to the graph. hidden is [n_embd, n_tokens], and runs is as in SequenceStateParams.
xpcom::Result BuildRecurrentLayers(IComputeGraph* graph,
                                   INpuDevice* device,
                                   const RecurrentModel& model,
                                   const SequenceStates& states,
                                   ITensor* runs,
                                   uint32_t n_tokens,
                                   xpcom::ComPtr<ITensor>& hidden);

}  // namespace litenpu::llm
