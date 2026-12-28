#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "litenpu.hpp"
#include "litenpu/abi_types.hpp"
#include "xpcom/component_manager.hpp"
#include "xpcom/implements.hpp"
#include "xpcom/result.hpp"
#include "xpcom/slice.hpp"

namespace litenpu::qnn {

// Internal COM extension implemented by HexagonDeviceImpl so QnnGraphImpl can
// report custom QHPI kernel metrics into HexagonTelemetry without breaking ABI.
struct IHexagonMetricsSink : public xpcom::ISupports {
  XPCOM_DECLARE_INTERFACE(IHexagonMetricsSink,
                          xpcom::ISupports,
                          "8f10a100-9999-4000-8000-000000000001")

  XPCOM_METHOD(void) RecordCustomKernelExecution(uint32_t resource_type,
                                                 uint64_t cycles) = 0;
};

// Manages registered/dynamically-loaded QHPI IOpPackage plugins, profiles,
// QNN contexts, and Context Binary serialization for a backend (Hexagon or CPU).
class QnnBackendManager {
 public:
  QnnBackendManager() = default;
  ~QnnBackendManager();

  QnnBackendManager(const QnnBackendManager&) = delete;
  QnnBackendManager& operator=(const QnnBackendManager&) = delete;

  xpcom::Result RegisterOpPackage(IOpPackage* package);
  xpcom::Result LoadOpPackagePlugin(xpcom::StringView library_path,
                                    xpcom::StringView contract_id);
  xpcom::Result GetOpPackageCount(uint32_t* out_value) const;
  xpcom::Result GetOpPackageAt(uint32_t index, IOpPackage** out_package) const;

  xpcom::Result CreateProfile(QnnProfileLevel level, IQnnProfile** out_profile);
  xpcom::Result CreateContext(INpuDevice* device,
                              QnnContextConfig config,
                              IQnnContext** out_context);
  xpcom::Result CreateContextFromBinary(INpuDevice* device,
                                        QnnContextConfig config,
                                        xpcom::ByteSlice binary,
                                        IQnnContext** out_context);

  // Searches registered op packages in reverse registration order (newer overrides older).
  bool ResolveKernel(const std::string& package_name,
                     const std::string& op_type,
                     const QhpiOpNodeView& node_view,
                     xpcom::ComPtr<IOpKernel>& out_kernel,
                     QhpiKernelInfo& out_info) const;

  // Returns true if any registered package explicitly provides `op_type` for `package_name`.
  bool HasPackageOp(const std::string& package_name, const std::string& op_type) const;

 private:
  void EnsureComponentManagerLocked();

  mutable std::mutex mutex_;
  xpcom::ComPtr<xpcom::IComponentManager> op_pkg_cm_;
  std::vector<xpcom::ComPtr<IOpPackage>> packages_;
  std::vector<std::string> loaded_paths_;
};

}  // namespace litenpu::qnn
