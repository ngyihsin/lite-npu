// Compiled with the ARMv8.2 dot-product extension; only called after a runtime CPU check.
#include "core/quant_int8_neon.hpp"

namespace litenpu::core {

float VecDotInt8NeonDotProd(DataType weight_type, const void* weight_row, const Int8Row& act,
                            size_t k_elems) noexcept {
  return VecDotInt8NeonImpl(weight_type, weight_row, act, k_elems);
}

void VecDotInt8PanelNeonDotProd(DataType weight_type, const void* weight_row, const Int8Panel& act, size_t k_elems,
                                float out[kInt8PanelRows]) noexcept {
  VecDotInt8PanelNeonImpl(weight_type, weight_row, act, k_elems, out);
}

}  // namespace litenpu::core
