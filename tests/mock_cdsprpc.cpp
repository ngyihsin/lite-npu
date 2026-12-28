#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "hexagon/fastrpc_driver.hpp"
#include "hexagon/htp_simulator.hpp"
#include "litenpu/htp_protocol.h"

#if defined(_WIN32)
#define MOCK_EXPORT __declspec(dllexport)
#else
#define MOCK_EXPORT __attribute__((visibility("default")))
#endif

namespace {

litenpu::hexagon::HtpSimulator& GetSim() {
  static litenpu::hexagon::HtpSimulator sim;
  return sim;
}

struct MockQueue {
  std::mutex mutex;
  HtpOpBatchRsp last_rsp{};
  bool has_rsp = false;
};

}  // namespace

extern "C" {

MOCK_EXPORT void rpcmem_init(void) {}
MOCK_EXPORT void rpcmem_deinit(void) {}

MOCK_EXPORT void* rpcmem_alloc(int /*heapid*/, uint32_t /*flags*/, int size) {
  if (size <= 0) return nullptr;
  return GetSim().AllocRpcMem(static_cast<size_t>(size), nullptr);
}

MOCK_EXPORT void rpcmem_free(void* po) {
  GetSim().FreeRpcMem(po);
}

MOCK_EXPORT int rpcmem_to_fd(void* po) {
  return GetSim().LookupFd(po);
}

MOCK_EXPORT int remote_session_control(uint32_t req, void* data, uint32_t datalen) {
  if (req == 1u && data != nullptr &&
      datalen >= sizeof(litenpu::hexagon::FastRpcDspCapability)) {
    auto* cap = static_cast<litenpu::hexagon::FastRpcDspCapability*>(data);
    cap->capability = 81u;  // Pretend to be Hexagon v81 HTP over FastRPC
    return 0;
  }
  return -1;
}

MOCK_EXPORT int remote_handle64_open(const char* /*name*/, uint64_t* handle) {
  if (handle == nullptr) return -1;
  *handle = 0x1001ULL;
  return 0;
}

MOCK_EXPORT int remote_handle64_close(uint64_t /*handle*/) {
  return 0;
}

MOCK_EXPORT int fastrpc_mmap(int /*domain*/,
                             int fd,
                             void* addr,
                             int /*offset*/,
                             size_t length,
                             int /*flags*/) {
  return GetSim().MmapFd(fd, addr, length) ? 0 : -1;
}

MOCK_EXPORT int fastrpc_munmap(int /*domain*/, int fd, void* /*addr*/, size_t /*length*/) {
  GetSim().MunmapFd(fd);
  return 0;
}

MOCK_EXPORT int dspqueue_create(int /*domain*/,
                                uint32_t /*flags*/,
                                uint32_t /*req_queue_size*/,
                                uint32_t /*resp_queue_size*/,
                                void* /*cb*/,
                                void* /*ctx*/,
                                void** queue) {
  if (queue == nullptr) return -1;
  *queue = new MockQueue();
  return 0;
}

MOCK_EXPORT int dspqueue_close(void* queue) {
  delete static_cast<MockQueue*>(queue);
  return 0;
}

MOCK_EXPORT int dspqueue_export(void* queue, uint64_t* id) {
  if (queue == nullptr || id == nullptr) return -1;
  *id = 777ULL;
  return 0;
}

MOCK_EXPORT int dspqueue_write(void* queue,
                               uint32_t /*flags*/,
                               uint32_t num_buffers,
                               const litenpu::hexagon::FastRpcDspQueueBuffer* buffers,
                               uint32_t message_length,
                               const uint8_t* message,
                               uint32_t /*timeout_us*/) {
  if (queue == nullptr || num_buffers < 1 || buffers == nullptr ||
      message == nullptr || message_length != sizeof(HtpOpBatchReq)) {
    return -1;
  }
  HtpOpBatchReq req{};
  std::memcpy(&req, message, sizeof(req));

  auto* mq = static_cast<MockQueue*>(queue);
  std::lock_guard<std::mutex> lock(mq->mutex);
  (void)GetSim().ProcessOpBatch(req,
                                buffers[0].ptr,
                                buffers[0].size,
                                litenpu::HexagonPowerMode::Burst,
                                true,
                                mq->last_rsp);
  mq->has_rsp = true;
  return 0;
}

MOCK_EXPORT int dspqueue_read(void* queue,
                              uint32_t* flags,
                              uint32_t /*max_buffers*/,
                              uint32_t* num_buffers,
                              litenpu::hexagon::FastRpcDspQueueBuffer* /*buffers*/,
                              uint32_t max_message_length,
                              uint32_t* message_length,
                              uint8_t* message,
                              uint32_t /*timeout_us*/) {
  if (queue == nullptr || message == nullptr ||
      max_message_length < sizeof(HtpOpBatchRsp)) {
    return -1;
  }
  auto* mq = static_cast<MockQueue*>(queue);
  std::lock_guard<std::mutex> lock(mq->mutex);
  if (!mq->has_rsp) return -1;
  std::memcpy(message, &mq->last_rsp, sizeof(HtpOpBatchRsp));
  if (flags != nullptr) *flags = 0;
  if (num_buffers != nullptr) *num_buffers = 0;
  if (message_length != nullptr) *message_length = sizeof(HtpOpBatchRsp);
  mq->has_rsp = false;
  return 0;
}

}  // extern "C"
