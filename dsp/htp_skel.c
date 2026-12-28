/* Reference Hexagon DSP skeleton entry point consuming lite-npu HtpOpBatchReq packets.
 * Build with Qualcomm Hexagon SDK (HEXAGON_SDK_ROOT + HEXAGON_TOOLS_ROOT) for v73/v75/v79/v81/v85.
 */
#include "litenpu/htp_protocol.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__hexagon__)
#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_power.h"
#include "dspqueue.h"
#include "htp_iface.h"

int htp_iface_open(const char* uri, remote_handle64* handle) {
  (void)uri;
  if (!handle) {
    return AEE_EBADPARM;
  }
  *handle = 1;
  return AEE_SUCCESS;
}

int htp_iface_close(remote_handle64 handle) {
  (void)handle;
  return AEE_SUCCESS;
}

int htp_iface_hwinfo(remote_handle64 handle,
                     uint32_t* n_threads,
                     uint32_t* n_hvx,
                     uint32_t* n_hmx,
                     uint64_t* vtcm_size) {
  (void)handle;
  if (n_threads) *n_threads = 8;
  if (n_hvx) *n_hvx = 8;
  if (n_hmx) *n_hmx = 1;
  if (vtcm_size) *vtcm_size = 8ull * 1024ull * 1024ull;
  return AEE_SUCCESS;
}

int htp_iface_start(remote_handle64 handle,
                    uint32_t sess_id,
                    uint64_t dsp_queue_id,
                    uint32_t n_hvx,
                    uint32_t n_hmx,
                    uint64_t vtcm_size,
                    uint32_t power_mode) {
  (void)handle;
  (void)sess_id;
  (void)dsp_queue_id;
  (void)n_hvx;
  (void)n_hmx;
  (void)vtcm_size;
  (void)power_mode;
  /* Production DSP loop binds dspqueue_import(dsp_queue_id) and dispatches
   * HtpBufDesc/HtpTensorDesc/HtpOpDesc batches to HVX/HMX kernels.
   */
  return AEE_SUCCESS;
}

int htp_iface_stop(remote_handle64 handle) {
  (void)handle;
  return AEE_SUCCESS;
}

int htp_iface_mmap(remote_handle64 handle, uint32_t fd, uint64_t size) {
  (void)handle;
  (void)fd;
  (void)size;
  return AEE_SUCCESS;
}

int htp_iface_munmap(remote_handle64 handle, uint32_t fd) {
  (void)handle;
  (void)fd;
  return AEE_SUCCESS;
}
#endif
