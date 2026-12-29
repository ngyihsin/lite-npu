#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "core/thread_pool.hpp"
#include "litenpu/abi_types.hpp"
#include "litenpu/htp_protocol.h"

namespace litenpu::hexagon {

// In-process Hexagon HTP & FastRPC simulator modeled on ggml-hexagon/stub/htp-drv-stub.cpp,
// upgraded with full numerical execution over serialized HtpOpBatch command buffers.
class HtpSimulator {
 public:
  HtpSimulator() = default;
  ~HtpSimulator();

  HtpSimulator(const HtpSimulator&) = delete;
  HtpSimulator& operator=(const HtpSimulator&) = delete;

  uint32_t ArchVersion() const noexcept { return arch_version_; }
  uint32_t HvxCount() const noexcept { return hvx_count_; }
  uint32_t HmxCount() const noexcept { return hmx_count_; }
  uint64_t VtcmSizeBytes() const noexcept { return vtcm_size_bytes_; }

  void SetNumThreads(uint32_t num_threads) { pool_.SetNumThreads(num_threads); }
  uint32_t NumThreads() const noexcept { return pool_.NumThreads(); }

  void* AllocRpcMem(size_t size, int32_t* out_fd);
  void FreeRpcMem(void* ptr);
  int32_t LookupFd(void* ptr) const;

  bool MmapFd(int32_t fd, void* ptr, size_t size);
  void MunmapFd(int32_t fd);

  // Validates all HtpBufDesc/HtpTensorDesc bounds against the mapped FD table,
  // executes every HtpOpDesc in order, fills HtpProfDesc entries, and returns HtpOpBatchRsp.
  HtpStatus ProcessOpBatch(const HtpOpBatchReq& req,
                           void* cmd_buf,
                           size_t cmd_buf_size,
                           HexagonPowerMode power_mode,
                           bool enable_hmx,
                           HtpOpBatchRsp& out_rsp);

 private:
  struct AllocRecord {
    int32_t fd = -1;
    size_t size = 0;
  };

  struct MappedRegion {
    void* ptr = nullptr;
    size_t size = 0;
  };

  uint32_t arch_version_ = 79u;
  uint32_t hvx_count_ = 8u;
  uint32_t hmx_count_ = 1u;
  uint64_t vtcm_size_bytes_ = 8ull * 1024ull * 1024ull;

  core::ThreadPool pool_;

  mutable std::mutex mutex_;
  int32_t next_fd_ = 1000;
  std::unordered_map<void*, AllocRecord> allocs_;
  std::unordered_map<int32_t, MappedRegion> mapped_;
};

}  // namespace litenpu::hexagon
