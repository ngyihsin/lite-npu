#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "litenpu.hpp"
#include "litenpu/abi_types.hpp"
#include "xpcom/component_manager.hpp"
#include "xpcom/implements.hpp"

namespace litenpu::qhpi {

template <size_t N>
inline void CopyQhpiString(char (&dst)[N], xpcom::StringView src) noexcept {
  if constexpr (N == 0) {
    return;
  }
  const size_t n = std::min(src.length, N - 1u);
  for (size_t i = 0; i < n; ++i) {
    dst[i] = src.data[i];
  }
  dst[n] = '\0';
}

// Partitions `total_units` across `num_slices` in `granularity`-aligned chunks
// so cooperative/exclusive QHPI kernels divide work without overlap or gaps.
inline void ComputeSliceRange(uint64_t total_units,
                              uint32_t slice_index,
                              uint32_t num_slices,
                              uint32_t granularity,
                              uint64_t& out_begin,
                              uint64_t& out_end) noexcept {
  if (num_slices == 0 || slice_index >= num_slices || total_units == 0) {
    out_begin = 0;
    out_end = 0;
    return;
  }
  const uint64_t gran = (granularity == 0) ? 1u : static_cast<uint64_t>(granularity);
  const uint64_t groups = (total_units + gran - 1u) / gran;
  const uint64_t per_slice = groups / num_slices;
  const uint64_t rem = groups % num_slices;
  const uint64_t g_begin =
      static_cast<uint64_t>(slice_index) * per_slice + std::min<uint64_t>(slice_index, rem);
  const uint64_t g_count = per_slice + (slice_index < rem ? 1u : 0u);
  out_begin = std::min(g_begin * gran, total_units);
  out_end = std::min((g_begin + g_count) * gran, total_units);
}

// Optional CRTP base for QHPI custom kernels providing default Matches,
// LegalizeTileShape, and Precompute hooks.
template <typename Derived>
class QhpiKernelBase : public xpcom::Implements<Derived, IOpKernel> {
 public:
  XPCOM_METHOD_IMPL(bool) Matches(QhpiOpNodeView /*node*/) const override {
    return true;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LegalizeTileShape(QhpiOpNodeView /*node*/,
                                                     QhpiTileShape* /*inout_tile*/) const override {
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Precompute(QhpiOpNodeView /*node*/,
                                              xpcom::IBuffer** out_precomputed) const override {
    XPCOM_ENSURE_ARG_POINTER(out_precomputed);
    *out_precomputed = nullptr;
    return xpcom::Result::Ok;
  }
};

// CRTP base for QHPI custom operator packages exporting a set of IOpKernel instances.
template <typename Derived>
class QhpiOpPackageBase : public xpcom::Implements<Derived, IOpPackage> {
 public:
  QhpiOpPackageBase(xpcom::StringView package_name, xpcom::StringView version = "1.0.0") {
    CopyQhpiString(info_.package_name, package_name);
    CopyQhpiString(info_.version, version);
    info_.abi_version = kAbiVersion;
  }

  void RegisterKernel(xpcom::ComPtr<IOpKernel> kernel) {
    if (kernel) {
      kernels_.push_back(std::move(kernel));
      info_.kernel_count = static_cast<uint32_t>(kernels_.size());
    }
  }

  template <typename KernelClass, typename... Args>
  void RegisterKernel(Args&&... args) {
    RegisterKernel(xpcom::MakeComAs<IOpKernel, KernelClass>(std::forward<Args>(args)...));
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetPackageInfo(QhpiOpPackageInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    QhpiOpPackageInfo copy = info_;
    copy.kernel_count = static_cast<uint32_t>(kernels_.size());
    *out_info = copy;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetKernelCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = static_cast<uint32_t>(kernels_.size());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetKernelAt(uint32_t index,
                                               IOpKernel** out_kernel) const override {
    XPCOM_ENSURE_ARG_POINTER(out_kernel);
    *out_kernel = nullptr;
    if (index >= kernels_.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    xpcom::ComPtr<IOpKernel> copy = kernels_[index];
    *out_kernel = copy.Detach();
    return xpcom::Result::Ok;
  }

 private:
  QhpiOpPackageInfo info_{};
  std::vector<xpcom::ComPtr<IOpKernel>> kernels_;
};

}  // namespace litenpu::qhpi

// Convenience macro for exporting a QHPI IOpPackage from a dynamic .so/.dll plugin.
#define LITENPU_EXPORT_OP_PACKAGE(ModuleNameLiteral, CidLiteral, PackageImplClass, ContractIdLiteral) \
  XPCOM_BEGIN_MODULE(ModuleNameLiteral)                                                               \
    XPCOM_MODULE_CLASS(CidLiteral, PackageImplClass, ContractIdLiteral)                               \
  XPCOM_END_MODULE()
