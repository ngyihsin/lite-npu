#include "litenpu/runtime.hpp"

#include <mutex>
#include <new>
#include <vector>

#include "core/internal_factories.hpp"
#include "xpcom/component_manager.hpp"
#include "xpcom/implements.hpp"

namespace litenpu {

namespace {

class RuntimeImpl final : public xpcom::Implements<RuntimeImpl, IRuntime> {
 public:
  RuntimeImpl() {
    cm_ = xpcom::CreateComponentManager();
    xpcom::ComPtr<INpuBackend> cpu;
    if (xpcom::Succeeded(core::CreateCpuBackend(cpu.Put())) && cpu) {
      backends_.push_back(std::move(cpu));
    }
    (void)core::CreateModelLoader(model_loader_.Put());
  }

  ~RuntimeImpl() override {
    Shutdown();
  }

  void Shutdown() {
    std::vector<xpcom::ComPtr<INpuBackend>> to_drop;
    xpcom::ComPtr<IModelLoader> loader_to_drop;
    xpcom::ComPtr<xpcom::IComponentManager> cm_to_shutdown;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      to_drop.swap(backends_);
      loader_to_drop.Swap(model_loader_);
      cm_to_shutdown.Swap(cm_);
    }
    // Release plugin backend objects BEFORE unloading plugin .so libraries.
    to_drop.clear();
    loader_to_drop.Reset();
    if (cm_to_shutdown) {
      (void)cm_to_shutdown->Shutdown();
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LoadBackendPlugin(xpcom::StringView library_path) override {
    xpcom::ComPtr<xpcom::IComponentManager> cm;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cm = cm_;
    }
    if (!cm) {
      return xpcom::Result::ErrShutdown;
    }

    XPCOM_TRY(cm->LoadModule(library_path));

    // Check if the loaded plugin registered the Hexagon NPU backend contract ID.
    auto reg = cm.As<xpcom::IComponentRegistrar>();
    if (reg && reg->IsContractIdRegistered(kHexagonBackendContractId)) {
      xpcom::ComPtr<INpuBackend> hex_backend =
          xpcom::CreateInstance<INpuBackend>(cm.Get(), kHexagonBackendContractId);
      if (hex_backend) {
        (void)RegisterBackend(hex_backend.Get());
      }
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) RegisterBackend(INpuBackend* backend) override {
    XPCOM_ENSURE_ARG_POINTER(backend);
    BackendInfo incoming{};
    XPCOM_TRY(backend->GetBackendInfo(&incoming));

    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& existing : backends_) {
      if (xpcom::SameObject(existing.Get(), backend)) {
        return xpcom::Result::Ok;
      }
      BackendInfo info{};
      if (xpcom::Succeeded(existing->GetBackendInfo(&info)) && info.kind == incoming.kind &&
          incoming.kind == BackendKind::HexagonHtp) {
        // Replace previous Hexagon backend registration with the newly registered one.
        existing = backend;
        return xpcom::Result::Ok;
      }
    }
    backends_.emplace_back(backend);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetBackendCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    std::lock_guard<std::mutex> lock(mutex_);
    *out_value = static_cast<uint32_t>(backends_.size());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetBackendAt(uint32_t index,
                                                INpuBackend** out_backend) const override {
    XPCOM_ENSURE_ARG_POINTER(out_backend);
    *out_backend = nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    if (index >= backends_.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    xpcom::ComPtr<INpuBackend> copy = backends_[index];
    *out_backend = copy.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FindBackend(BackendKind kind,
                                               INpuBackend** out_backend) const override {
    XPCOM_ENSURE_ARG_POINTER(out_backend);
    *out_backend = nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& b : backends_) {
      BackendInfo info{};
      if (xpcom::Succeeded(b->GetBackendInfo(&info)) && info.kind == kind) {
        xpcom::ComPtr<INpuBackend> copy = b;
        *out_backend = copy.Detach();
        return xpcom::Result::Ok;
      }
    }
    return xpcom::Result::ErrNotFound;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateBestDevice(DeviceConfig config,
                                                    INpuDevice** out_device) override {
    XPCOM_ENSURE_ARG_POINTER(out_device);
    *out_device = nullptr;

    xpcom::ComPtr<INpuBackend> preferred;
    if (xpcom::Succeeded(FindBackend(BackendKind::HexagonHtp, preferred.Put())) && preferred) {
      if (xpcom::Succeeded(preferred->CreateDevice(config, out_device))) {
        return xpcom::Result::Ok;
      }
    }

    xpcom::ComPtr<INpuBackend> fallback;
    XPCOM_TRY(FindBackend(BackendKind::Cpu, fallback.Put()));
    return fallback->CreateDevice(config, out_device);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetModelLoader(IModelLoader** out_loader) override {
    XPCOM_ENSURE_ARG_POINTER(out_loader);
    *out_loader = nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!model_loader_) {
      return xpcom::Result::ErrShutdown;
    }
    xpcom::ComPtr<IModelLoader> copy = model_loader_;
    *out_loader = copy.Detach();
    return xpcom::Result::Ok;
  }

 private:
  mutable std::mutex mutex_;
  xpcom::ComPtr<xpcom::IComponentManager> cm_;
  std::vector<xpcom::ComPtr<INpuBackend>> backends_;
  xpcom::ComPtr<IModelLoader> model_loader_;
};

std::mutex& RuntimeMutex() {
  static std::mutex m;
  return m;
}

xpcom::ComPtr<RuntimeImpl>& RuntimeSlot() {
  static xpcom::ComPtr<RuntimeImpl> slot;
  return slot;
}

}  // namespace

}  // namespace litenpu

extern "C" {

xpcom::Result XPCOM_CALL litenpu_get_runtime(litenpu::IRuntime** out) noexcept {
  XPCOM_ENSURE_ARG_POINTER(out);
  *out = nullptr;
  try {
    std::lock_guard<std::mutex> lock(litenpu::RuntimeMutex());
    auto& slot = litenpu::RuntimeSlot();
    if (!slot) {
      slot = xpcom::MakeCom<litenpu::RuntimeImpl>();
    }
    xpcom::ComPtr<litenpu::IRuntime> rt = slot.As<litenpu::IRuntime>();
    *out = rt.Detach();
    return xpcom::Result::Ok;
  } catch (const std::bad_alloc&) {
    return xpcom::Result::ErrOutOfMemory;
  } catch (...) {
    return xpcom::Result::ErrFailure;
  }
}

xpcom::Result XPCOM_CALL litenpu_shutdown_runtime() noexcept {
  xpcom::ComPtr<litenpu::RuntimeImpl> rt;
  {
    std::lock_guard<std::mutex> lock(litenpu::RuntimeMutex());
    rt.Swap(litenpu::RuntimeSlot());
  }
  if (rt) {
    rt->Shutdown();
  }
  return xpcom::Result::Ok;
}

}  // extern "C"
