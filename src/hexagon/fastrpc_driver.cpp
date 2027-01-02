#include "hexagon/fastrpc_driver.hpp"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace litenpu::hexagon {

namespace {

constexpr int kRpcMemHeapIdSystem = 25;
constexpr uint32_t kRpcMemDefaultFlags = 1u;
constexpr uint32_t kDsprpcGetDspInfo = 1u;
constexpr uint32_t kArchVerAttr = 1u;
constexpr int kFastrpcMapFd = 2;
constexpr uint32_t kDspQueueTimeoutUs = 1000000u;

template <typename FnPtr>
bool ResolveSymbol(void* handle, const char* name, FnPtr& out) {
#if defined(_WIN32)
  out = reinterpret_cast<FnPtr>(::GetProcAddress(static_cast<HMODULE>(handle), name));
#else
  out = reinterpret_cast<FnPtr>(::dlsym(handle, name));
#endif
  return out != nullptr;
}

void* OpenSharedLib(const char* path) {
#if defined(_WIN32)
  return ::LoadLibraryA(path);
#else
  return ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

void CloseSharedLib(void* handle) {
  if (handle == nullptr) return;
#if defined(_WIN32)
  ::FreeLibrary(static_cast<HMODULE>(handle));
#else
  ::dlclose(handle);
#endif
}

}  // namespace

FastRpcDriver::~FastRpcDriver() {
  Close();
}

bool FastRpcDriver::TryOpen(uint32_t domain_id) {
  Close();

  const char* env_lib = std::getenv("LITENPU_CDSPRPC_LIB");
  const char* candidates[2] = {
      (env_lib != nullptr && env_lib[0] != '\0') ? env_lib : nullptr,
#if defined(_WIN32)
      "libcdsprpc.dll",
#else
      "libcdsprpc.so",
#endif
  };

  for (const char* candidate : candidates) {
    if (candidate == nullptr) continue;
    dl_handle_ = OpenSharedLib(candidate);
    if (dl_handle_ != nullptr) {
      loaded_lib_path_ = candidate;
      break;
    }
  }
  if (dl_handle_ == nullptr) {
    return false;
  }

  // Required symbols for FastRPC + rpcmem + dspqueue operation.
  const bool ok =
      ResolveSymbol(dl_handle_, "rpcmem_alloc", rpcmem_alloc_) &&
      ResolveSymbol(dl_handle_, "rpcmem_free", rpcmem_free_) &&
      ResolveSymbol(dl_handle_, "rpcmem_to_fd", rpcmem_to_fd_) &&
      ResolveSymbol(dl_handle_, "remote_handle64_open", remote_handle64_open_) &&
      ResolveSymbol(dl_handle_, "remote_handle64_close", remote_handle64_close_) &&
      ResolveSymbol(dl_handle_, "dspqueue_create", dspqueue_create_) &&
      ResolveSymbol(dl_handle_, "dspqueue_close", dspqueue_close_) &&
      ResolveSymbol(dl_handle_, "dspqueue_export", dspqueue_export_) &&
      ResolveSymbol(dl_handle_, "dspqueue_write", dspqueue_write_) &&
      ResolveSymbol(dl_handle_, "dspqueue_read", dspqueue_read_);

  if (!ok) {
    Close();
    return false;
  }

  // Optional lifecycle/mapping helpers.
  (void)ResolveSymbol(dl_handle_, "rpcmem_init", rpcmem_init_);
  (void)ResolveSymbol(dl_handle_, "rpcmem_deinit", rpcmem_deinit_);
  (void)ResolveSymbol(dl_handle_, "remote_session_control", remote_session_control_);
  (void)ResolveSymbol(dl_handle_, "fastrpc_mmap", fastrpc_mmap_);
  (void)ResolveSymbol(dl_handle_, "fastrpc_munmap", fastrpc_munmap_);

  if (rpcmem_init_ != nullptr) {
    rpcmem_init_();
  }

  domain_id_ = domain_id;

  // Query Hexagon HTP architecture version if supported.
  arch_version_ = 79u;
  if (remote_session_control_ != nullptr) {
    FastRpcDspCapability cap{};
    cap.domain = domain_id_;
    cap.attribute_id = kArchVerAttr;
    cap.capability = 0;
    if (remote_session_control_(kDsprpcGetDspInfo, &cap, sizeof(cap)) == 0 &&
        cap.capability > 0) {
      arch_version_ = cap.capability;
    }
  }

  const char* uri = "file:///liblitenpu_htp.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp";
  if (remote_handle64_open_(uri, &remote_handle_) != 0) {
    Close();
    return false;
  }

  if (dspqueue_create_(static_cast<int>(domain_id_),
                       0u,
                       64u * 1024u,
                       64u * 1024u,
                       nullptr,
                       nullptr,
                       &dsp_queue_) != 0 ||
      dsp_queue_ == nullptr) {
    Close();
    return false;
  }

  if (dspqueue_export_(dsp_queue_, &queue_id_) != 0) {
    Close();
    return false;
  }

  open_ = true;
  return true;
}

void FastRpcDriver::Close() {
  if (dsp_queue_ != nullptr && dspqueue_close_ != nullptr) {
    (void)dspqueue_close_(dsp_queue_);
    dsp_queue_ = nullptr;
  }
  if (remote_handle_ != 0 && remote_handle64_close_ != nullptr) {
    (void)remote_handle64_close_(remote_handle_);
    remote_handle_ = 0;
  }
  if (rpcmem_deinit_ != nullptr && dl_handle_ != nullptr) {
    rpcmem_deinit_();
  }
  if (dl_handle_ != nullptr) {
    CloseSharedLib(dl_handle_);
    dl_handle_ = nullptr;
  }
  open_ = false;
  queue_id_ = 0;
  arch_version_ = 0;
  loaded_lib_path_.clear();

  rpcmem_init_ = nullptr;
  rpcmem_deinit_ = nullptr;
  rpcmem_alloc_ = nullptr;
  rpcmem_free_ = nullptr;
  rpcmem_to_fd_ = nullptr;
  remote_handle64_open_ = nullptr;
  remote_handle64_close_ = nullptr;
  remote_session_control_ = nullptr;
  fastrpc_mmap_ = nullptr;
  fastrpc_munmap_ = nullptr;
  dspqueue_create_ = nullptr;
  dspqueue_close_ = nullptr;
  dspqueue_export_ = nullptr;
  dspqueue_write_ = nullptr;
  dspqueue_read_ = nullptr;
}

void* FastRpcDriver::RpcMemAlloc(size_t size, int32_t* out_fd) {
  if (!open_ || rpcmem_alloc_ == nullptr || rpcmem_to_fd_ == nullptr) {
    return nullptr;
  }
  if (size > static_cast<size_t>(INT32_MAX)) return nullptr;  // rpcmem_alloc takes an int
  const int alloc_size = static_cast<int>(size > 0 ? size : 1);
  void* ptr = rpcmem_alloc_(kRpcMemHeapIdSystem, kRpcMemDefaultFlags, alloc_size);
  if (ptr == nullptr) {
    return nullptr;
  }
  const int fd = rpcmem_to_fd_(ptr);
  if (out_fd != nullptr) {
    *out_fd = fd;
  }
  return ptr;
}

void FastRpcDriver::RpcMemFree(void* ptr) {
  if (ptr != nullptr && rpcmem_free_ != nullptr) {
    rpcmem_free_(ptr);
  }
}

bool FastRpcDriver::MapBuffer(int32_t fd, void* ptr, size_t size) {
  if (!open_ || fastrpc_mmap_ == nullptr) {
    return true;  // optional on implementations that auto-map via dspqueue buffers
  }
  return fastrpc_mmap_(static_cast<int>(domain_id_), fd, ptr, 0, size, kFastrpcMapFd) == 0;
}

void FastRpcDriver::UnmapBuffer(int32_t fd, void* ptr, size_t size) {
  if (open_ && fastrpc_munmap_ != nullptr && fd >= 0) {
    (void)fastrpc_munmap_(static_cast<int>(domain_id_), fd, ptr, size);
  }
}

bool FastRpcDriver::SubmitOpBatch(const HtpOpBatchReq& req,
                                  int32_t cmd_fd,
                                  void* cmd_ptr,
                                  size_t cmd_size,
                                  HtpOpBatchRsp& out_rsp) {
  if (!open_ || dsp_queue_ == nullptr || dspqueue_write_ == nullptr ||
      dspqueue_read_ == nullptr) {
    return false;
  }

  FastRpcDspQueueBuffer qbuf{};
  qbuf.fd = cmd_fd;
  qbuf.offset = 0;
  qbuf.size = static_cast<uint32_t>(cmd_size);
  qbuf.flags = 0;
  qbuf.ptr = cmd_ptr;

  const int wrc = dspqueue_write_(dsp_queue_,
                                  0u,
                                  1u,
                                  &qbuf,
                                  static_cast<uint32_t>(sizeof(req)),
                                  reinterpret_cast<const uint8_t*>(&req),
                                  kDspQueueTimeoutUs);
  if (wrc != 0) {
    return false;
  }

  uint32_t rflags = 0;
  uint32_t nbufs = 0;
  uint32_t msg_len = 0;
  std::memset(&out_rsp, 0, sizeof(out_rsp));
  const int rrc = dspqueue_read_(dsp_queue_,
                                 &rflags,
                                 0u,
                                 &nbufs,
                                 nullptr,
                                 static_cast<uint32_t>(sizeof(out_rsp)),
                                 &msg_len,
                                 reinterpret_cast<uint8_t*>(&out_rsp),
                                 kDspQueueTimeoutUs);
  return rrc == 0 && msg_len == sizeof(out_rsp);
}

}  // namespace litenpu::hexagon
