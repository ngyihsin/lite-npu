#include "hexagon/htp_simulator.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#include "core/cpu_kernels.hpp"

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace litenpu::hexagon {

namespace {

constexpr size_t kPageSize = 4096u;

size_t AlignUp(size_t n, size_t align) noexcept {
  return ((n + align - 1u) / align) * align;
}

void* AllocAligned(size_t size) {
  const size_t aligned = AlignUp(size > 0 ? size : kPageSize, kPageSize);
#if defined(_WIN32)
  void* p = _aligned_malloc(aligned, kPageSize);
#else
  void* p = nullptr;
  if (::posix_memalign(&p, kPageSize, aligned) != 0) {
    return nullptr;
  }
#endif
  if (p != nullptr) {
    std::memset(p, 0, aligned);
  }
  return p;
}

void FreeAligned(void* p) {
  if (p == nullptr) return;
#if defined(_WIN32)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

uint64_t EstimateOpCycles(const HtpOpDesc& op,
                          const HtpTensorDesc* tensors,
                          uint32_t n_tensors,
                          bool use_hmx,
                          HexagonPowerMode power_mode) noexcept {
  uint64_t work = 64u;
  if (op.dst[0] != HTP_INVALID_TENSOR_INDEX && op.dst[0] < n_tensors) {
    const HtpTensorDesc& dt = tensors[op.dst[0]];
    work = static_cast<uint64_t>(dt.ne[0]) * dt.ne[1] * dt.ne[2] * dt.ne[3];
    if (op.opcode == HTP_OP_MUL_MAT && op.src[0] < n_tensors) {
      work *= static_cast<uint64_t>(tensors[op.src[0]].ne[0]);
    }
  }
  uint64_t cycles = use_hmx ? (work / 64u + 128u) : (work / 16u + 96u);
  // Lower power modes emulate slower clock efficiency / higher effective cycle latency.
  switch (power_mode) {
    case HexagonPowerMode::Burst:
    case HexagonPowerMode::SustainedHighPerformance:
      break;
    case HexagonPowerMode::HighPerformance:
      cycles = cycles + cycles / 8u;
      break;
    case HexagonPowerMode::Balanced:
    case HexagonPowerMode::LowBalanced:
      cycles = cycles + cycles / 2u;
      break;
    default:
      cycles = cycles * 2u;
      break;
  }
  return cycles;
}

}  // namespace

HtpSimulator::~HtpSimulator() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& [ptr, _rec] : allocs_) {
    FreeAligned(ptr);
  }
  allocs_.clear();
  mapped_.clear();
}

void* HtpSimulator::AllocRpcMem(size_t size, int32_t* out_fd) {
  const size_t aligned = AlignUp(size > 0 ? size : kPageSize, kPageSize);
  void* ptr = AllocAligned(aligned);
  if (ptr == nullptr) {
    if (out_fd != nullptr) *out_fd = -1;
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  const int32_t fd = next_fd_++;
  try {
    allocs_[ptr] = AllocRecord{fd, aligned};
    mapped_[fd] = MappedRegion{ptr, aligned};
  } catch (const std::bad_alloc&) {
    allocs_.erase(ptr);
    FreeAligned(ptr);
    if (out_fd != nullptr) *out_fd = -1;
    return nullptr;
  }
  if (out_fd != nullptr) *out_fd = fd;
  return ptr;
}

void HtpSimulator::FreeRpcMem(void* ptr) {
  if (ptr == nullptr) return;
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = allocs_.find(ptr);
  if (it != allocs_.end()) {
    mapped_.erase(it->second.fd);
    allocs_.erase(it);
  }
  FreeAligned(ptr);
}

int32_t HtpSimulator::LookupFd(void* ptr) const {
  if (ptr == nullptr) return -1;
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = allocs_.find(ptr);
  return it != allocs_.end() ? it->second.fd : -1;
}

bool HtpSimulator::MmapFd(int32_t fd, void* ptr, size_t size) {
  if (fd < 0 || ptr == nullptr) return false;
  std::lock_guard<std::mutex> lock(mutex_);
  mapped_[fd] = MappedRegion{ptr, size};
  return true;
}

void HtpSimulator::MunmapFd(int32_t fd) {
  std::lock_guard<std::mutex> lock(mutex_);
  mapped_.erase(fd);
}

HtpStatus HtpSimulator::ProcessOpBatch(const HtpOpBatchReq& req,
                                       void* cmd_buf,
                                       size_t cmd_buf_size,
                                       HexagonPowerMode power_mode,
                                       bool enable_hmx,
                                       HtpOpBatchRsp& out_rsp) {
  std::memset(&out_rsp, 0, sizeof(out_rsp));
  out_rsp.seq = req.seq;

  if (cmd_buf == nullptr) {
    out_rsp.status = HTP_STATUS_INVAL_PARAMS;
    return HTP_STATUS_INVAL_PARAMS;
  }

  const size_t b_bytes = static_cast<size_t>(req.n_bufs) * sizeof(HtpBufDesc);
  const size_t t_bytes = static_cast<size_t>(req.n_tensors) * sizeof(HtpTensorDesc);
  const size_t o_bytes = static_cast<size_t>(req.n_ops) * sizeof(HtpOpDesc);
  const size_t p_bytes = static_cast<size_t>(req.n_ops) * sizeof(HtpProfDesc);
  if (b_bytes + t_bytes + o_bytes + p_bytes > cmd_buf_size) {
    out_rsp.status = HTP_STATUS_INVAL_PARAMS;
    return HTP_STATUS_INVAL_PARAMS;
  }

  auto* base = static_cast<uint8_t*>(cmd_buf);
  const auto* bufs = reinterpret_cast<const HtpBufDesc*>(base);
  const auto* tensors = reinterpret_cast<const HtpTensorDesc*>(base + b_bytes);
  const auto* ops = reinterpret_cast<const HtpOpDesc*>(base + b_bytes + t_bytes);
  auto* profs = reinterpret_cast<HtpProfDesc*>(base + b_bytes + t_bytes + o_bytes);
  if (p_bytes > 0) {
    std::memset(profs, 0, p_bytes);
  }

  // Snapshot and validate mapped buffers under lock.
  std::vector<MappedRegion> resolved_bufs(req.n_bufs);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (uint32_t i = 0; i < req.n_bufs; ++i) {
      auto it = mapped_.find(bufs[i].fd);
      if (it == mapped_.end()) {
        // Allow direct virtual address fallback if caller passed un-mmapped fd >= 0 with base.
        if (bufs[i].base != 0) {
          resolved_bufs[i] = MappedRegion{reinterpret_cast<void*>(static_cast<uintptr_t>(bufs[i].base)),
                                          static_cast<size_t>(bufs[i].size)};
        } else {
          out_rsp.status = HTP_STATUS_INVAL_PARAMS;
          return HTP_STATUS_INVAL_PARAMS;
        }
      } else {
        if (bufs[i].size > it->second.size) {
          out_rsp.status = HTP_STATUS_INVAL_PARAMS;
          return HTP_STATUS_INVAL_PARAMS;
        }
        resolved_bufs[i] = it->second;
      }
    }
  }

  // Resolve tensor descriptors into KernelTensorViews with bounds checking.
  std::vector<core::KernelTensorView> views(req.n_tensors);
  for (uint32_t i = 0; i < req.n_tensors; ++i) {
    const HtpTensorDesc& td = tensors[i];
    if (td.buf_index >= req.n_bufs) {
      out_rsp.status = HTP_STATUS_INVAL_PARAMS;
      return HTP_STATUS_INVAL_PARAMS;
    }
    const MappedRegion& reg = resolved_bufs[td.buf_index];
    if (td.data_offset > reg.size || td.size_bytes > reg.size - td.data_offset) {
      out_rsp.status = HTP_STATUS_INVAL_PARAMS;
      return HTP_STATUS_INVAL_PARAMS;
    }
    uint8_t* ptr = static_cast<uint8_t*>(reg.ptr) + td.data_offset;
    views[i] = core::KernelTensorView::FromHtp(ptr, td);
  }

  const auto batch_t0 = std::chrono::steady_clock::now();
  uint64_t total_cycles = 0;

  for (uint32_t i = 0; i < req.n_ops; ++i) {
    const HtpOpDesc& op = ops[i];
    core::KernelTensorView src_views[HTP_MAX_OP_INPUTS]{};
    core::KernelTensorView dst_views[HTP_MAX_OP_OUTPUTS]{};
    uint32_t n_srcs = 0;
    uint32_t n_dsts = 0;

    for (uint32_t s = 0; s < HTP_MAX_OP_INPUTS; ++s) {
      if (op.src[s] == HTP_INVALID_TENSOR_INDEX) break;
      if (op.src[s] >= req.n_tensors) {
        out_rsp.status = HTP_STATUS_INVAL_PARAMS;
        return HTP_STATUS_INVAL_PARAMS;
      }
      src_views[n_srcs++] = views[op.src[s]];
    }
    for (uint32_t d = 0; d < HTP_MAX_OP_OUTPUTS; ++d) {
      if (op.dst[d] == HTP_INVALID_TENSOR_INDEX) break;
      if (op.dst[d] >= req.n_tensors) {
        out_rsp.status = HTP_STATUS_INVAL_PARAMS;
        return HTP_STATUS_INVAL_PARAMS;
      }
      dst_views[n_dsts++] = views[op.dst[d]];
    }

    const auto op_t0 = std::chrono::steady_clock::now();
    const HtpStatus st = core::ExecuteHtpOp(op, src_views, n_srcs, dst_views, n_dsts, &pool_);
    const auto op_t1 = std::chrono::steady_clock::now();
    if (st != HTP_STATUS_OK) {
      out_rsp.status = static_cast<uint32_t>(st);
      return st;
    }

    const bool use_hmx =
        enable_hmx && (op.opcode == HTP_OP_MUL_MAT || op.opcode == HTP_OP_MUL_MAT_ID ||
                       op.opcode == HTP_OP_FLASH_ATTN || op.opcode == HTP_OP_FLASH_ATTN_RUNS ||
                       op.opcode == HTP_OP_FLASH_ATTN_ALIBI);
    const bool use_hvx = !use_hmx && (op.opcode != HTP_OP_NOP);
    const uint64_t cycles = EstimateOpCycles(op, tensors, req.n_tensors, use_hmx, power_mode);
    total_cycles += cycles;

    profs[i].cycles = cycles;
    profs[i].usec = static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(op_t1 - op_t0).count());
    profs[i].opcode = static_cast<uint16_t>(op.opcode);
    profs[i].used_hmx = use_hmx ? 1u : 0u;
    profs[i].used_hvx = use_hvx ? 1u : 0u;
  }

  const auto batch_t1 = std::chrono::steady_clock::now();
  out_rsp.status = HTP_STATUS_OK;
  out_rsp.total_cycles = total_cycles;
  out_rsp.total_usec = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(batch_t1 - batch_t0).count());
  return HTP_STATUS_OK;
}

}  // namespace litenpu::hexagon
