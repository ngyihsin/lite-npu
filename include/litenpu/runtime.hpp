#pragma once

#include "litenpu.hpp"
#include "litenpu/abi_types.hpp"
#include "xpcom/com_ptr.hpp"
#include "xpcom/result.hpp"

#ifdef __cplusplus
extern "C" {
#endif

// Stable C-ABI bootstrap entry points exported by liblitenpu.
LITENPU_API xpcom::Result XPCOM_CALL litenpu_get_runtime(litenpu::IRuntime** out) noexcept;
LITENPU_API xpcom::Result XPCOM_CALL litenpu_shutdown_runtime() noexcept;

#ifdef __cplusplus
}  // extern "C"

namespace litenpu {

// Acquires an AddRef'd handle to the process-wide lite-npu IRuntime singleton.
inline xpcom::Result GetRuntime(IRuntime** out) noexcept {
  return litenpu_get_runtime(out);
}

// Shuts down the runtime singleton and releases backend plugins.
// Callers must drop all ComPtr handles obtained from plugins before calling this.
inline xpcom::Result ShutdownRuntime() noexcept {
  return litenpu_shutdown_runtime();
}

}  // namespace litenpu
#endif
