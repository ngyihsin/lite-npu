#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "litenpu/sdk.hpp"

namespace litenpu_test {

// A CPU device that stops making graphs after a while.
class FailingDevice : public xpcom::Implements<FailingDevice, litenpu::INpuDevice> {
 public:
  explicit FailingDevice(litenpu::INpuDevice* device) : device_(device) {}
  std::atomic<int> graphs_left{1000};

  XPCOM_METHOD_IMPL(xpcom::Result) GetDeviceInfo(litenpu::DeviceInfo* out_info) const override {
    return device_->GetDeviceInfo(out_info);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) AllocateBuffer(size_t byte_size, uint32_t flags,
                                                  litenpu::IDeviceBuffer** out_buffer) override {
    return device_->AllocateBuffer(byte_size, flags, out_buffer);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) CreateTensor(litenpu::TensorDesc desc, litenpu::IDeviceBuffer* buffer,
                                                litenpu::ITensor** out_tensor) override {
    return device_->CreateTensor(desc, buffer, out_tensor);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) CreateGraph(litenpu::IComputeGraph** out_graph) override {
    if (graphs_left == 0) return xpcom::Result::ErrFailure;
    --graphs_left;
    return device_->CreateGraph(out_graph);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) Synchronize() override { return device_->Synchronize(); }

 private:
  xpcom::ComPtr<litenpu::INpuDevice> device_;
};

}  // namespace litenpu_test
