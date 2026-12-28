#pragma once

#include "litenpu.hpp"
#include "xpcom/result.hpp"

namespace litenpu::core {

xpcom::Result CreateCpuBackend(INpuBackend** out) noexcept;
xpcom::Result CreateModelLoader(IModelLoader** out) noexcept;

}  // namespace litenpu::core
