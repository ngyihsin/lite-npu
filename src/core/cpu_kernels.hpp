#pragma once

#include <cstdint>

#include "litenpu/abi_types.hpp"
#include "litenpu/htp_protocol.h"

namespace litenpu::core {

// Lightweight tensor view used by both the CPU fallback backend and the HTP simulator.
struct KernelTensorView {
  void* data = nullptr;
  DataType dtype = DataType::F32;
  uint32_t rank = 1;
  uint32_t ne[4] = {1, 1, 1, 1};
  uint32_t nb[4] = {0, 0, 0, 0};

  static KernelTensorView FromDesc(void* ptr, const TensorDesc& d) noexcept {
    KernelTensorView v;
    v.data = ptr;
    v.dtype = d.dtype;
    v.rank = d.rank;
    for (int i = 0; i < 4; ++i) {
      v.ne[i] = static_cast<uint32_t>(d.ne[i]);
      v.nb[i] = static_cast<uint32_t>(d.nb[i]);
    }
    return v;
  }

  static KernelTensorView FromHtp(void* ptr, const HtpTensorDesc& d) noexcept {
    KernelTensorView v;
    v.data = ptr;
    v.dtype = static_cast<DataType>(d.type);
    v.rank = 4;
    for (int i = 0; i < 4; ++i) {
      v.ne[i] = d.ne[i];
      v.nb[i] = d.nb[i];
    }
    return v;
  }
};

// Bit-cast helpers for packing float parameters inside HtpOpDesc::params[int32_t].
int32_t PackFloatParam(float v) noexcept;
float UnpackFloatParam(int32_t bits) noexcept;

class ThreadPool;

// Executes a single HtpOpDesc over resolved source/destination KernelTensorViews.
// When pool != nullptr, compute-heavy ops (MulMat, FlashAttention, RmsNorm, SwiGlu, Binary)
// are parallelized across worker threads.
// Returns HtpStatus::HTP_STATUS_OK on success.
HtpStatus ExecuteHtpOp(const HtpOpDesc& op,
                       const KernelTensorView* srcs,
                       uint32_t n_srcs,
                       const KernelTensorView* dsts,
                       uint32_t n_dsts,
                       ThreadPool* pool = nullptr) noexcept;

}  // namespace litenpu::core
