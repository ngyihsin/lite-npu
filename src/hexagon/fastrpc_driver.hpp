#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "litenpu/abi_types.hpp"
#include "litenpu/htp_protocol.h"

namespace litenpu::hexagon {

// Binary-compatible subset of Qualcomm FastRPC dspqueue_buffer.
struct FastRpcDspQueueBuffer {
  int32_t fd = -1;
  uint32_t offset = 0;
  uint32_t size = 0;
  uint32_t flags = 0;
  void* ptr = nullptr;
};

struct FastRpcDspCapability {
  uint32_t domain = 3;  // CDSP_DOMAIN_ID
  uint32_t attribute_id = 1;  // ARCH_VER
  uint32_t capability = 0;
};

// Dynamically loads libcdsprpc.so (or LITENPU_CDSPRPC_LIB override) without
// requiring the Hexagon SDK at compile time.
class FastRpcDriver {
 public:
  FastRpcDriver() = default;
  ~FastRpcDriver();

  FastRpcDriver(const FastRpcDriver&) = delete;
  FastRpcDriver& operator=(const FastRpcDriver&) = delete;

  // Attempts to dlopen libcdsprpc, resolve FastRPC/rpcmem/dspqueue symbols,
  // probe CDSP domain arch version, open htp_iface, and create a dspqueue.
  bool TryOpen(uint32_t domain_id = 3);
  void Close();

  bool IsOpen() const noexcept { return open_; }
  uint32_t ArchVersion() const noexcept { return arch_version_; }
  uint32_t DomainId() const noexcept { return domain_id_; }
  uint64_t QueueId() const noexcept { return queue_id_; }
  const std::string& LibraryPath() const noexcept { return loaded_lib_path_; }

  void* RpcMemAlloc(size_t size, int32_t* out_fd);
  void RpcMemFree(void* ptr);
  bool MapBuffer(int32_t fd, void* ptr, size_t size);
  void UnmapBuffer(int32_t fd, void* ptr, size_t size);

  bool SubmitOpBatch(const HtpOpBatchReq& req,
                     int32_t cmd_fd,
                     void* cmd_ptr,
                     size_t cmd_size,
                     HtpOpBatchRsp& out_rsp);

 private:
  void* dl_handle_ = nullptr;
  std::string loaded_lib_path_;
  bool open_ = false;
  uint32_t domain_id_ = 3;
  uint32_t arch_version_ = 0;
  uint64_t remote_handle_ = 0;
  void* dsp_queue_ = nullptr;
  uint64_t queue_id_ = 0;

  // Resolved C function pointers from libcdsprpc.
  void (*rpcmem_init_)() = nullptr;
  void (*rpcmem_deinit_)() = nullptr;
  void* (*rpcmem_alloc_)(int, uint32_t, int) = nullptr;
  void (*rpcmem_free_)(void*) = nullptr;
  int (*rpcmem_to_fd_)(void*) = nullptr;

  int (*remote_handle64_open_)(const char*, uint64_t*) = nullptr;
  int (*remote_handle64_close_)(uint64_t) = nullptr;
  int (*remote_session_control_)(uint32_t, void*, uint32_t) = nullptr;
  int (*fastrpc_mmap_)(int, int, void*, int, size_t, int) = nullptr;
  int (*fastrpc_munmap_)(int, int, void*, size_t) = nullptr;

  int (*dspqueue_create_)(int, uint32_t, uint32_t, uint32_t, void*, void*, void**) = nullptr;
  int (*dspqueue_close_)(void*) = nullptr;
  int (*dspqueue_export_)(void*, uint64_t*) = nullptr;
  int (*dspqueue_write_)(void*,
                         uint32_t,
                         uint32_t,
                         const FastRpcDspQueueBuffer*,
                         uint32_t,
                         const uint8_t*,
                         uint32_t) = nullptr;
  int (*dspqueue_read_)(void*,
                        uint32_t*,
                        uint32_t,
                        uint32_t*,
                        FastRpcDspQueueBuffer*,
                        uint32_t,
                        uint32_t*,
                        uint8_t*,
                        uint32_t) = nullptr;
};

}  // namespace litenpu::hexagon
