#include "qnn/qnn_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <new>
#include <unordered_map>
#include <utility>

#include "litenpu/qhpi.hpp"
#include "xpcom/thread.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace litenpu::qnn {

namespace {

constexpr uint8_t kContextBinaryMagic[8] = {'L', 'N', 'Q', 'N', 'N', 'B', '0', '1'};
constexpr uint32_t kContextBinaryVersion = 1u;

bool IsBuiltinPackageName(const std::string& pkg) noexcept {
  return pkg.empty() || pkg == kBuiltinPackageName || pkg == kQtiAiswPackageName;
}

bool FindFloatParam(const std::vector<QnnParam>& params, const char* name, float& out) noexcept {
  for (const auto& p : params) {
    if (std::strcmp(p.name, name) == 0 && p.kind == QnnParamKind::ScalarF32) {
      out = p.f32_value;
      return true;
    }
  }
  return false;
}

bool FindI32Param(const std::vector<QnnParam>& params, const char* name, int32_t& out) noexcept {
  for (const auto& p : params) {
    if (std::strcmp(p.name, name) == 0) {
      if (p.kind == QnnParamKind::ScalarI32) {
        out = p.i32_value;
        return true;
      }
      if (p.kind == QnnParamKind::ScalarU32) {
        out = static_cast<int32_t>(p.u32_value);
        return true;
      }
      if (p.kind == QnnParamKind::ScalarBool) {
        out = p.bool_value ? 1 : 0;
        return true;
      }
    }
  }
  return false;
}

bool FindU32Param(const std::vector<QnnParam>& params, const char* name, uint32_t& out) noexcept {
  for (const auto& p : params) {
    if (std::strcmp(p.name, name) == 0) {
      if (p.kind == QnnParamKind::ScalarU32) {
        out = p.u32_value;
        return true;
      }
      if (p.kind == QnnParamKind::ScalarI32 && p.i32_value >= 0) {
        out = static_cast<uint32_t>(p.i32_value);
        return true;
      }
      if (p.kind == QnnParamKind::ScalarBool) {
        out = p.bool_value ? 1u : 0u;
        return true;
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Simple little-endian binary writer/reader for Context Binary serialization
// ---------------------------------------------------------------------------

class BinWriter {
 public:
  void WriteBytes(const void* data, size_t n) {
    if (n == 0) return;
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + n);
  }

  template <typename T>
  void Write(const T& v) {
    WriteBytes(&v, sizeof(T));
  }

  void WriteString(const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    Write(len);
    WriteBytes(s.data(), s.size());
  }

  void WriteBlob(const void* data, size_t len) {
    const uint64_t n = static_cast<uint64_t>(len);
    Write(n);
    WriteBytes(data, len);
  }

  const std::vector<uint8_t>& Data() const noexcept { return buf_; }

 private:
  std::vector<uint8_t> buf_;
};

class BinReader {
 public:
  BinReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  bool ReadBytes(void* out, size_t n) noexcept {
    if (n > size_ - pos_) return false;
    if (n > 0) {
      std::memcpy(out, data_ + pos_, n);
      pos_ += n;
    }
    return true;
  }

  template <typename T>
  bool Read(T& out) noexcept {
    return ReadBytes(&out, sizeof(T));
  }

  bool ReadString(std::string& out) {
    uint32_t len = 0;
    if (!Read(len) || len > size_ - pos_) return false;
    out.resize(len);
    if (len > 0) {
      std::memcpy(out.data(), data_ + pos_, len);
      pos_ += len;
    }
    return true;
  }

  bool ReadBlob(std::vector<uint8_t>& out) {
    uint64_t len = 0;
    if (!Read(len) || len > size_ - pos_) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0) {
      std::memcpy(out.data(), data_ + pos_, static_cast<size_t>(len));
      pos_ += static_cast<size_t>(len);
    }
    return true;
  }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_ = 0;
};

// ---------------------------------------------------------------------------
// QnnProfileImpl
// ---------------------------------------------------------------------------

class QnnProfileImpl final : public xpcom::Implements<QnnProfileImpl, IQnnProfile> {
 public:
  explicit QnnProfileImpl(QnnProfileLevel level) : level_(level) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetLevel(QnnProfileLevel* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = level_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Reset() override {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.clear();
    summary_ = QnnProfileSummary{};
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetSummary(QnnProfileSummary* out_summary) const override {
    XPCOM_ENSURE_ARG_POINTER(out_summary);
    std::lock_guard<std::mutex> lock(mutex_);
    *out_summary = summary_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetEventCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    std::lock_guard<std::mutex> lock(mutex_);
    *out_value = static_cast<uint32_t>(events_.size());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetEventAt(uint32_t index,
                                              QnnProfileEvent* out_event) const override {
    XPCOM_ENSURE_ARG_POINTER(out_event);
    std::lock_guard<std::mutex> lock(mutex_);
    if (index >= events_.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    *out_event = events_[index];
    return xpcom::Result::Ok;
  }

  void RecordFinalize(uint64_t usec, uint32_t fused_ops, uint32_t inplace_reused, const std::string& label) {
    if (level_ == QnnProfileLevel::Off) return;
    std::lock_guard<std::mutex> lock(mutex_);
    summary_.finalize_usec += usec;
    summary_.fused_ops += fused_ops;
    summary_.inplace_reused_tensors += inplace_reused;
    QnnProfileEvent ev{};
    ev.kind = QnnProfileEventKind::GraphFinalize;
    ev.duration_usec = usec;
    qhpi::CopyQhpiString(ev.label, label);
    events_.push_back(ev);
    summary_.total_events = static_cast<uint32_t>(events_.size());
  }

  void RecordSubEvent(QnnProfileEventKind kind,
                      const std::string& label,
                      uint64_t usec,
                      uint64_t cycles,
                      uint32_t slice_count,
                      uint32_t resource_type,
                      bool inplace) {
    if (level_ == QnnProfileLevel::Off) return;
    std::lock_guard<std::mutex> lock(mutex_);
    summary_.total_cycles += cycles;
    if (kind == QnnProfileEventKind::CustomQhpiKernel) {
      ++summary_.custom_kernel_invocations;
    } else if (kind == QnnProfileEventKind::BuiltinHtpBatch) {
      ++summary_.htp_batch_invocations;
    }
    if (level_ == QnnProfileLevel::Detailed) {
      QnnProfileEvent ev{};
      ev.kind = kind;
      ev.duration_usec = usec;
      ev.estimated_cycles = cycles;
      ev.slice_count = slice_count;
      ev.resource_type = resource_type;
      ev.used_inplace_buffer = inplace;
      qhpi::CopyQhpiString(ev.label, label);
      events_.push_back(ev);
      summary_.total_events = static_cast<uint32_t>(events_.size());
    }
  }

  void RecordExecute(uint64_t usec, const std::string& label) {
    if (level_ == QnnProfileLevel::Off) return;
    std::lock_guard<std::mutex> lock(mutex_);
    summary_.total_execute_usec += usec;
    QnnProfileEvent ev{};
    ev.kind = QnnProfileEventKind::GraphExecute;
    ev.duration_usec = usec;
    qhpi::CopyQhpiString(ev.label, label);
    events_.push_back(ev);
    summary_.total_events = static_cast<uint32_t>(events_.size());
  }

 private:
  QnnProfileLevel level_;
  mutable std::mutex mutex_;
  std::vector<QnnProfileEvent> events_;
  QnnProfileSummary summary_{};
};

// ---------------------------------------------------------------------------
// ImportedDmaBuffer (for IQnnContext::RegisterMemory)
// ---------------------------------------------------------------------------

class ImportedDmaBuffer final : public xpcom::Implements<ImportedDmaBuffer, IDeviceBuffer> {
 public:
  ImportedDmaBuffer(int32_t dma_fd, xpcom::ComPtr<IDeviceBuffer> inner, uint32_t flags)
      : dma_fd_(dma_fd), inner_(std::move(inner)), flags_(flags | kBufferZeroCopyRpcMem) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetByteSize(size_t* out_value) const override {
    return inner_->GetByteSize(out_value);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetFlags(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = flags_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetDmaFd(int32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = dma_fd_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Write(size_t offset, xpcom::ByteSlice data) override {
    return inner_->Write(offset, data);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Read(size_t offset,
                                        xpcom::MutableByteSlice out_data) const override {
    return inner_->Read(offset, out_data);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapReadOnly(void** out_ptr) const override {
    return inner_->MapReadOnly(out_ptr);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapMutable(void** out_ptr) override {
    return inner_->MapMutable(out_ptr);
  }

 private:
  int32_t dma_fd_;
  xpcom::ComPtr<IDeviceBuffer> inner_;
  uint32_t flags_;
};

// ---------------------------------------------------------------------------
// KernelExecContextImpl (per-slice QHPI runtime handle)
// ---------------------------------------------------------------------------

class KernelExecContextImpl final
    : public xpcom::Implements<KernelExecContextImpl, IKernelExecContext> {
 public:
  KernelExecContextImpl(uint32_t slice_index,
                        uint32_t num_slices,
                        QhpiResourceType resource_type,
                        const std::vector<QhpiTensorView>& inputs,
                        const std::vector<QhpiTensorView>& outputs,
                        const std::vector<QnnParam>& params,
                        xpcom::ByteSlice precomputed,
                        QhpiTileShape tile_shape,
                        size_t scratch_capacity,
                        std::mutex* srm_hmx_mutex)
      : slice_index_(slice_index),
        num_slices_(num_slices),
        resource_type_(resource_type),
        inputs_(inputs),
        outputs_(outputs),
        params_(params),
        precomputed_(precomputed),
        tile_shape_(tile_shape),
        scratch_(scratch_capacity, 0),
        srm_hmx_mutex_(srm_hmx_mutex) {}

  ~KernelExecContextImpl() override {
    if (hmx_locked_ && srm_hmx_mutex_ != nullptr) {
      srm_hmx_mutex_->unlock();
      hmx_locked_ = false;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetSliceIndex(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = slice_index_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetNumSlices(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = num_slices_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetInputCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = static_cast<uint32_t>(inputs_.size());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetOutputCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = static_cast<uint32_t>(outputs_.size());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetParamCount(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = static_cast<uint32_t>(params_.size());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetInput(uint32_t index,
                                            QhpiTensorView* out_view) const override {
    XPCOM_ENSURE_ARG_POINTER(out_view);
    if (index >= inputs_.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    *out_view = inputs_[index];
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetOutput(uint32_t index,
                                             QhpiTensorView* out_view) const override {
    XPCOM_ENSURE_ARG_POINTER(out_view);
    if (index >= outputs_.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    *out_view = outputs_[index];
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetParamAt(uint32_t index,
                                              QnnParam* out_param) const override {
    XPCOM_ENSURE_ARG_POINTER(out_param);
    if (index >= params_.size()) {
      return xpcom::Result::ErrOutOfRange;
    }
    *out_param = params_[index];
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FindParam(xpcom::StringView name,
                                             QnnParam* out_param) const override {
    XPCOM_ENSURE_ARG_POINTER(out_param);
    const std::string_view key = name.ToStd();
    for (const auto& p : params_) {
      if (key == p.name) {
        *out_param = p;
        return xpcom::Result::Ok;
      }
    }
    return xpcom::Result::ErrNotFound;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetPrecomputedData(xpcom::ByteSlice* out_data) const override {
    XPCOM_ENSURE_ARG_POINTER(out_data);
    *out_data = precomputed_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetTileShape(QhpiTileShape* out_tile) const override {
    XPCOM_ENSURE_ARG_POINTER(out_tile);
    *out_tile = tile_shape_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) AllocateScratch(size_t byte_size,
                                                   xpcom::MutableByteSlice* out_scratch) override {
    XPCOM_ENSURE_ARG_POINTER(out_scratch);
    *out_scratch = xpcom::MutableByteSlice{};
    const size_t aligned_offset = (scratch_offset_ + 63u) & ~size_t(63u);
    if (aligned_offset > scratch_.size() || byte_size > scratch_.size() - aligned_offset) {
      return xpcom::Result::ErrOutOfMemory;
    }
    uint8_t* ptr = scratch_.data() + aligned_offset;
    scratch_offset_ = aligned_offset + byte_size;
    *out_scratch = xpcom::MutableByteSlice(ptr, byte_size);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) AcquireExclusiveHmx() override {
    if (resource_type_ != QhpiResourceType::ExclusiveHtp || srm_hmx_mutex_ == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (!hmx_locked_) {
      srm_hmx_mutex_->lock();
      hmx_locked_ = true;
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) ReleaseExclusiveHmx() override {
    if (resource_type_ != QhpiResourceType::ExclusiveHtp || srm_hmx_mutex_ == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (hmx_locked_) {
      srm_hmx_mutex_->unlock();
      hmx_locked_ = false;
    }
    return xpcom::Result::Ok;
  }

 private:
  uint32_t slice_index_;
  uint32_t num_slices_;
  QhpiResourceType resource_type_;
  const std::vector<QhpiTensorView>& inputs_;
  const std::vector<QhpiTensorView>& outputs_;
  const std::vector<QnnParam>& params_;
  xpcom::ByteSlice precomputed_;
  QhpiTileShape tile_shape_;
  std::vector<uint8_t> scratch_;
  size_t scratch_offset_ = 0;
  std::mutex* srm_hmx_mutex_;
  bool hmx_locked_ = false;
};

// ---------------------------------------------------------------------------
// QnnGraphImpl
// ---------------------------------------------------------------------------

struct TensorRecord {
  std::string name;
  QnnTensorRole role = QnnTensorRole::Native;
  TensorDesc desc{};
  xpcom::ComPtr<ITensor> tensor;
  bool has_custom_mem = false;
  int32_t alias_of = -1;
  std::vector<uint8_t> static_bytes;
};

struct NodeRecord {
  std::string name;
  std::string package_name;
  std::string op_type;
  std::vector<QnnParam> params;
  std::vector<uint32_t> inputs;
  std::vector<uint32_t> outputs;

  bool is_custom = false;
  xpcom::ComPtr<IOpKernel> kernel;
  QhpiKernelInfo kernel_info{};
  QhpiTileShape tile_shape{};
  xpcom::ComPtr<xpcom::IBuffer> precomputed_buf;
  bool used_inplace_output = false;
};

class QnnGraphImpl final : public xpcom::Implements<QnnGraphImpl, IQnnGraph> {
 public:
  QnnGraphImpl(std::string name,
               const QnnBackendManager* backend_mgr,
               xpcom::ComPtr<INpuDevice> device,
               DeviceInfo device_info,
               QnnContextConfig config,
               std::vector<xpcom::ComPtr<xpcom::IThread>>* workers,
               std::mutex* srm_hmx_mutex)
      : name_(std::move(name)),
        backend_mgr_(backend_mgr),
        device_(std::move(device)),
        device_info_(device_info),
        config_(config),
        workers_(workers),
        srm_hmx_mutex_(srm_hmx_mutex) {
    metrics_sink_ = xpcom::QueryInterface<IHexagonMetricsSink>(device_);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetGraphName(xpcom::IBuffer** out_name) const override {
    XPCOM_ENSURE_ARG_POINTER(out_name);
    return xpcom::CreateStringBuffer(name_, out_name);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetIsFinalized(bool* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = finalized_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateTensor(xpcom::StringView name,
                                                QnnTensorRole role,
                                                TensorDesc desc,
                                                IDeviceBuffer* custom_mem,
                                                xpcom::ByteSlice static_data,
                                                ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    *out_tensor = nullptr;
    if (finalized_) {
      return xpcom::Result::ErrAlreadyInitialized;
    }
    if (name.Empty()) {
      return xpcom::Result::ErrInvalidArg;
    }
    const std::string tname = name.ToString();
    if (tensor_index_.find(tname) != tensor_index_.end()) {
      return xpcom::Result::ErrAlreadyExists;
    }

    const uint64_t byte_size = desc.ByteSize();
    xpcom::ComPtr<IDeviceBuffer> buf = custom_mem;
    const bool has_custom_mem = (custom_mem != nullptr);
    if (!buf) {
      uint32_t bflags = kBufferZeroCopyRpcMem;
      if (role == QnnTensorRole::Static) {
        bflags |= kBufferWeights;
      }
      XPCOM_TRY(device_->AllocateBuffer(static_cast<size_t>(byte_size), bflags, buf.Put()));
    }

    if (role == QnnTensorRole::Static) {
      desc.flags |= HTP_TENSOR_WEIGHT;
    }

    TensorRecord rec;
    rec.name = tname;
    rec.role = role;
    rec.desc = desc;
    rec.has_custom_mem = has_custom_mem;

    if (!static_data.Empty()) {
      if (static_data.data == nullptr || static_data.length != byte_size) {
        return xpcom::Result::ErrInvalidArg;
      }
      XPCOM_TRY(buf->Write(static_cast<size_t>(desc.byte_offset), static_data));
      rec.static_bytes.assign(static_data.data, static_data.data + static_data.length);
    }

    XPCOM_TRY(device_->CreateTensor(desc, buf.Get(), rec.tensor.Put()));

    const uint32_t idx = static_cast<uint32_t>(tensors_.size());
    tensor_ptr_index_[rec.tensor.Get()] = idx;
    tensor_index_[tname] = idx;
    tensors_.push_back(std::move(rec));

    xpcom::ComPtr<ITensor> copy = tensors_.back().tensor;
    *out_tensor = copy.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FindTensor(xpcom::StringView name,
                                              ITensor** out_tensor) const override {
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    *out_tensor = nullptr;
    auto it = tensor_index_.find(name.ToString());
    if (it == tensor_index_.end()) {
      return xpcom::Result::ErrNotFound;
    }
    xpcom::ComPtr<ITensor> copy = tensors_[it->second].tensor;
    *out_tensor = copy.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) AddNode(xpcom::StringView node_name,
                                           xpcom::StringView package_name,
                                           xpcom::StringView op_type,
                                           QnnParamSlice params,
                                           TensorArraySlice inputs,
                                           TensorArraySlice outputs) override {
    if (finalized_) {
      return xpcom::Result::ErrAlreadyInitialized;
    }
    if (op_type.Empty()) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (inputs.length > kQhpiMaxPorts || outputs.length > kQhpiMaxPorts) {
      return xpcom::Result::ErrOutOfRange;
    }

    NodeRecord nr;
    nr.name = node_name.Empty() ? op_type.ToString() : node_name.ToString();
    nr.package_name = package_name.ToString();
    nr.op_type = op_type.ToString();
    if (!params.Empty()) {
      if (params.data == nullptr) return xpcom::Result::ErrInvalidArg;
      nr.params.assign(params.data, params.data + params.length);
    }

    nr.inputs.reserve(inputs.length);
    for (size_t i = 0; i < inputs.length; ++i) {
      auto it = tensor_ptr_index_.find(inputs.data[i]);
      if (it == tensor_ptr_index_.end()) {
        return xpcom::Result::ErrInvalidArg;
      }
      nr.inputs.push_back(it->second);
    }

    nr.outputs.reserve(outputs.length);
    for (size_t i = 0; i < outputs.length; ++i) {
      auto it = tensor_ptr_index_.find(outputs.data[i]);
      if (it == tensor_ptr_index_.end()) {
        return xpcom::Result::ErrInvalidArg;
      }
      nr.outputs.push_back(it->second);
    }

    raw_nodes_.push_back(std::move(nr));
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Finalize(IQnnProfile* profile) override {
    if (finalized_) {
      return xpcom::Result::Ok;
    }
    const auto t0 = std::chrono::steady_clock::now();

    finalized_nodes_.clear();
    segments_.clear();
    fused_ops_ = 0;
    inplace_reused_tensors_ = 0;

    // Pass 1: Built-in Op Fusion (single-use Native RmsNorm+Mul -> RmsNormMul, SiLU+Mul -> SwiGlu)
    XPCOM_TRY(RunFusionPass());

    // Pass 2 & 3: Kernel resolution, QHPI tiling legalization, and Precompute()
    for (auto& node : finalized_nodes_) {
      QhpiOpNodeView node_view = BuildNodeView(node);
      if (backend_mgr_->ResolveKernel(
              node.package_name, node.op_type, node_view, node.kernel, node.kernel_info)) {
        node.is_custom = true;
        node.tile_shape = MakeDefaultTileShape(node_view);
        XPCOM_TRY(node.kernel->LegalizeTileShape(node_view, &node.tile_shape));
        if (node.kernel_info.supports_precomputation && !node.precomputed_buf) {
          XPCOM_TRY(node.kernel->Precompute(node_view, node.precomputed_buf.Put()));
        }
      } else if (IsBuiltinPackageName(node.package_name) && IsKnownBuiltinOp(node.op_type)) {
        node.is_custom = false;
      } else {
        return xpcom::Result::ErrNotFound;
      }
    }

    // Pass 4 & 5: Build interleaved built-in IComputeGraph segments & QHPI custom nodes,
    // applying opportunistic source_destructive in-place buffer reuse.
    XPCOM_TRY(BuildExecutionPlan(true));

    finalized_ = true;
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t usec = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());

    if (profile != nullptr) {
      static_cast<QnnProfileImpl*>(profile)->RecordFinalize(
          usec, fused_ops_, inplace_reused_tensors_, name_);
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Execute(QnnBindingSlice bindings,
                                           IQnnProfile* profile) override {
    if (!finalized_) {
      return xpcom::Result::ErrNotInitialized;
    }

    const auto exec_t0 = std::chrono::steady_clock::now();

    // Copy in AppWrite / AppReadWrite external bindings (if distinct buffer objects).
    struct CopyOutEntry {
      ITensor* dst = nullptr;
      ITensor* src = nullptr;
      std::vector<uint8_t> scratch;
    };
    std::vector<CopyOutEntry> copy_outs;

    for (size_t i = 0; i < bindings.length; ++i) {
      const QnnTensorBinding& b = bindings.data[i];
      if (b.tensor == nullptr || b.name.Empty()) {
        return xpcom::Result::ErrInvalidArg;
      }
      auto it = tensor_index_.find(b.name.ToString());
      if (it == tensor_index_.end()) {
        return xpcom::Result::ErrNotFound;
      }
      TensorRecord& rec = tensors_[it->second];
      const bool same = xpcom::SameObject(b.tensor, rec.tensor.Get());

      if (rec.role == QnnTensorRole::AppWrite || rec.role == QnnTensorRole::AppReadWrite) {
        if (!same) {
          std::vector<uint8_t> tmp(static_cast<size_t>(rec.desc.ByteSize()));
          XPCOM_TRY(b.tensor->ReadData(xpcom::MutableByteSlice(tmp.data(), tmp.size())));
          XPCOM_TRY(rec.tensor->WriteData(xpcom::ByteSlice(tmp.data(), tmp.size())));
        }
      }
      if (rec.role == QnnTensorRole::AppRead || rec.role == QnnTensorRole::AppReadWrite) {
        if (!same) {
          CopyOutEntry ce;
          ce.dst = b.tensor;
          ce.src = rec.tensor.Get();
          ce.scratch.resize(static_cast<size_t>(rec.desc.ByteSize()));
          copy_outs.push_back(std::move(ce));
        }
      }
    }

    auto* prof_impl = static_cast<QnnProfileImpl*>(profile);

    for (auto& seg : segments_) {
      if (seg.is_builtin) {
        const auto s0 = std::chrono::steady_clock::now();
        XPCOM_TRY(seg.builtin_graph->Compute());
        for (const auto& sc : seg.copy_outs) {
          std::vector<uint8_t> tmp(sc.byte_size);
          XPCOM_TRY(sc.src->ReadData(xpcom::MutableByteSlice(tmp.data(), tmp.size())));
          XPCOM_TRY(sc.dst->WriteData(xpcom::ByteSlice(tmp.data(), tmp.size())));
        }
        const auto s1 = std::chrono::steady_clock::now();
        const uint64_t usec = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(s1 - s0).count());
        GraphProfileStats gstats{};
        (void)seg.builtin_graph->GetProfileStats(&gstats);
        if (prof_impl != nullptr) {
          prof_impl->RecordSubEvent(QnnProfileEventKind::BuiltinHtpBatch,
                                    "builtin.htp_batch",
                                    usec,
                                    gstats.last_dsp_cycles,
                                    1u,
                                    static_cast<uint32_t>(QhpiResourceType::CooperativeHmx),
                                    false);
        }
      } else {
        NodeRecord& node = finalized_nodes_[seg.custom_node_index];
        uint32_t slices_used = 1u;
        uint64_t cycles = 0;
        const auto s0 = std::chrono::steady_clock::now();
        XPCOM_TRY(ExecuteCustomNode(node, slices_used, cycles));
        const auto s1 = std::chrono::steady_clock::now();
        const uint64_t usec = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(s1 - s0).count());
        if (metrics_sink_) {
          metrics_sink_->RecordCustomKernelExecution(
              static_cast<uint32_t>(node.kernel_info.resources), cycles);
        }
        if (prof_impl != nullptr) {
          const std::string label =
              node.kernel_info.kernel_name[0] != '\0' ? node.kernel_info.kernel_name : node.op_type;
          prof_impl->RecordSubEvent(QnnProfileEventKind::CustomQhpiKernel,
                                    label,
                                    usec,
                                    cycles,
                                    slices_used,
                                    static_cast<uint32_t>(node.kernel_info.resources),
                                    node.used_inplace_output);
        }
      }
    }

    // Copy out AppRead / AppReadWrite external bindings.
    for (auto& ce : copy_outs) {
      XPCOM_TRY(ce.src->ReadData(xpcom::MutableByteSlice(ce.scratch.data(), ce.scratch.size())));
      XPCOM_TRY(ce.dst->WriteData(xpcom::ByteSlice(ce.scratch.data(), ce.scratch.size())));
    }

    const auto exec_t1 = std::chrono::steady_clock::now();
    if (prof_impl != nullptr) {
      const uint64_t total_usec = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(exec_t1 - exec_t0).count());
      prof_impl->RecordExecute(total_usec, name_);
    }
    return xpcom::Result::Ok;
  }

  // ---- Serialization / Deserialization helpers for QnnContextImpl ----

  bool IsFinalizedFlag() const noexcept { return finalized_; }

  uint32_t StaticTensorCount() const noexcept {
    uint32_t count = 0;
    for (const auto& t : tensors_) {
      if (t.role == QnnTensorRole::Static) ++count;
    }
    return count;
  }

  xpcom::Result Serialize(BinWriter& w) const {
    if (!finalized_) {
      return xpcom::Result::ErrNotInitialized;
    }
    w.WriteString(name_);
    w.Write<uint32_t>(fused_ops_);
    w.Write<uint32_t>(inplace_reused_tensors_);

    w.Write<uint32_t>(static_cast<uint32_t>(tensors_.size()));
    for (const auto& t : tensors_) {
      w.WriteString(t.name);
      w.Write<uint32_t>(static_cast<uint32_t>(t.role));
      w.Write(t.desc);
      w.Write<int32_t>(t.alias_of);
      if (t.role == QnnTensorRole::Static) {
        if (!t.static_bytes.empty()) {
          w.WriteBlob(t.static_bytes.data(), t.static_bytes.size());
        } else {
          std::vector<uint8_t> tmp(static_cast<size_t>(t.desc.ByteSize()));
          XPCOM_TRY(t.tensor->ReadData(xpcom::MutableByteSlice(tmp.data(), tmp.size())));
          w.WriteBlob(tmp.data(), tmp.size());
        }
      } else {
        w.WriteBlob(nullptr, 0);
      }
    }

    w.Write<uint32_t>(static_cast<uint32_t>(finalized_nodes_.size()));
    for (const auto& n : finalized_nodes_) {
      w.WriteString(n.name);
      w.WriteString(n.package_name);
      w.WriteString(n.op_type);
      w.Write<uint8_t>(n.is_custom ? 1u : 0u);
      w.Write<uint8_t>(n.used_inplace_output ? 1u : 0u);
      w.Write(n.tile_shape);

      w.Write<uint32_t>(static_cast<uint32_t>(n.params.size()));
      for (const auto& p : n.params) w.Write(p);

      w.Write<uint32_t>(static_cast<uint32_t>(n.inputs.size()));
      for (uint32_t idx : n.inputs) w.Write(idx);

      w.Write<uint32_t>(static_cast<uint32_t>(n.outputs.size()));
      for (uint32_t idx : n.outputs) w.Write(idx);

      if (n.precomputed_buf) {
        w.WriteBlob(n.precomputed_buf->Data(), n.precomputed_buf->Size());
      } else {
        w.WriteBlob(nullptr, 0);
      }
    }
    return xpcom::Result::Ok;
  }

  xpcom::Result DeserializeAndFinalize(BinReader& r) {
    if (!r.ReadString(name_) || !r.Read(fused_ops_) || !r.Read(inplace_reused_tensors_)) {
      return xpcom::Result::ErrInvalidArg;
    }

    uint32_t n_tensors = 0;
    if (!r.Read(n_tensors)) return xpcom::Result::ErrInvalidArg;
    tensors_.clear();
    tensor_index_.clear();
    tensor_ptr_index_.clear();
    tensors_.reserve(n_tensors);

    for (uint32_t i = 0; i < n_tensors; ++i) {
      std::string tname;
      uint32_t role_u32 = 0;
      TensorDesc desc{};
      int32_t alias_of = -1;
      std::vector<uint8_t> blob;
      if (!r.ReadString(tname) || !r.Read(role_u32) || !r.Read(desc) || !r.Read(alias_of) ||
          !r.ReadBlob(blob)) {
        return xpcom::Result::ErrInvalidArg;
      }

      TensorRecord rec;
      rec.name = tname;
      rec.role = static_cast<QnnTensorRole>(role_u32);
      rec.desc = desc;
      rec.alias_of = alias_of;

      if (alias_of >= 0 && static_cast<uint32_t>(alias_of) < tensors_.size()) {
        xpcom::ComPtr<IDeviceBuffer> shared_buf;
        XPCOM_TRY(tensors_[static_cast<size_t>(alias_of)].tensor->GetBuffer(shared_buf.Put()));
        TensorDesc base_desc{};
        XPCOM_TRY(tensors_[static_cast<size_t>(alias_of)].tensor->GetDesc(&base_desc));
        rec.desc.byte_offset = base_desc.byte_offset;
        XPCOM_TRY(device_->CreateTensor(rec.desc, shared_buf.Get(), rec.tensor.Put()));
      } else {
        uint32_t bflags = kBufferZeroCopyRpcMem;
        if (rec.role == QnnTensorRole::Static) bflags |= kBufferWeights;
        xpcom::ComPtr<IDeviceBuffer> buf;
        XPCOM_TRY(device_->AllocateBuffer(static_cast<size_t>(desc.ByteSize()), bflags, buf.Put()));
        if (!blob.empty()) {
          XPCOM_TRY(buf->Write(0, xpcom::ByteSlice(blob.data(), blob.size())));
          rec.static_bytes = std::move(blob);
        }
        XPCOM_TRY(device_->CreateTensor(rec.desc, buf.Get(), rec.tensor.Put()));
      }

      tensor_index_[tname] = i;
      tensor_ptr_index_[rec.tensor.Get()] = i;
      tensors_.push_back(std::move(rec));
    }

    uint32_t n_nodes = 0;
    if (!r.Read(n_nodes)) return xpcom::Result::ErrInvalidArg;
    finalized_nodes_.clear();
    finalized_nodes_.reserve(n_nodes);

    for (uint32_t i = 0; i < n_nodes; ++i) {
      NodeRecord n;
      uint8_t is_custom = 0;
      uint8_t inplace = 0;
      if (!r.ReadString(n.name) || !r.ReadString(n.package_name) || !r.ReadString(n.op_type) ||
          !r.Read(is_custom) || !r.Read(inplace) || !r.Read(n.tile_shape)) {
        return xpcom::Result::ErrInvalidArg;
      }
      n.is_custom = (is_custom != 0);
      n.used_inplace_output = (inplace != 0);

      uint32_t n_params = 0;
      if (!r.Read(n_params)) return xpcom::Result::ErrInvalidArg;
      n.params.resize(n_params);
      for (uint32_t p = 0; p < n_params; ++p) {
        if (!r.Read(n.params[p])) return xpcom::Result::ErrInvalidArg;
      }

      uint32_t n_in = 0;
      if (!r.Read(n_in)) return xpcom::Result::ErrInvalidArg;
      n.inputs.resize(n_in);
      for (uint32_t k = 0; k < n_in; ++k) {
        if (!r.Read(n.inputs[k]) || n.inputs[k] >= tensors_.size()) {
          return xpcom::Result::ErrInvalidArg;
        }
      }

      uint32_t n_out = 0;
      if (!r.Read(n_out)) return xpcom::Result::ErrInvalidArg;
      n.outputs.resize(n_out);
      for (uint32_t k = 0; k < n_out; ++k) {
        if (!r.Read(n.outputs[k]) || n.outputs[k] >= tensors_.size()) {
          return xpcom::Result::ErrInvalidArg;
        }
      }

      std::vector<uint8_t> precomp;
      if (!r.ReadBlob(precomp)) return xpcom::Result::ErrInvalidArg;
      if (!precomp.empty()) {
        XPCOM_TRY(xpcom::CreateBuffer(xpcom::ByteSlice(precomp.data(), precomp.size()),
                                      n.precomputed_buf.Put()));
      }

      if (n.is_custom) {
        QhpiOpNodeView nv = BuildNodeView(n);
        if (!backend_mgr_->ResolveKernel(
                n.package_name, n.op_type, nv, n.kernel, n.kernel_info)) {
          return xpcom::Result::ErrNotFound;
        }
        // NOTE: Intentionally do NOT call n.kernel->Precompute() here —
        // precomputed_buf was restored directly from the Context Binary!
      } else if (!IsKnownBuiltinOp(n.op_type)) {
        return xpcom::Result::ErrNotFound;
      }

      finalized_nodes_.push_back(std::move(n));
    }

    // Build execution segments WITHOUT mutating already-restored alias_of flags.
    XPCOM_TRY(BuildExecutionPlan(false));
    finalized_ = true;
    return xpcom::Result::Ok;
  }

 private:
  struct SegmentCopy {
    xpcom::ComPtr<ITensor> src;
    xpcom::ComPtr<ITensor> dst;
    size_t byte_size = 0;
  };

  struct Segment {
    bool is_builtin = false;
    xpcom::ComPtr<IComputeGraph> builtin_graph;
    std::vector<SegmentCopy> copy_outs;
    size_t custom_node_index = 0;
  };

  static bool IsKnownBuiltinOp(const std::string& op) noexcept {
    return op == "Add" || op == "Mul" || op == "Scale" || op == "GetRows" ||
           op == "SetRows" || op == "RmsNorm" || op == "RmsNormMul" || op == "SiLU" ||
           op == "SwiGlu" || op == "MatMul" || op == "MulMat" || op == "RoPE" ||
           op == "Softmax" || op == "FlashAttention";
  }

  bool CanFuseBuiltinPair(const NodeRecord& cur, const NodeRecord& nxt) const {
    if (!IsBuiltinPackageName(cur.package_name) || !IsBuiltinPackageName(nxt.package_name)) {
      return false;
    }
    if (backend_mgr_->HasPackageOp(cur.package_name, cur.op_type) ||
        backend_mgr_->HasPackageOp(nxt.package_name, nxt.op_type)) {
      return false;
    }
    return true;
  }

  xpcom::Result RunFusionPass() {
    std::vector<uint32_t> use_count(tensors_.size(), 0);
    for (const auto& n : raw_nodes_) {
      for (uint32_t idx : n.inputs) {
        if (idx < use_count.size()) ++use_count[idx];
      }
    }

    finalized_nodes_.reserve(raw_nodes_.size());
    for (size_t i = 0; i < raw_nodes_.size(); ++i) {
      const NodeRecord& cur = raw_nodes_[i];
      if (config_.enable_fusion && i + 1 < raw_nodes_.size()) {
        const NodeRecord& nxt = raw_nodes_[i + 1];
        if (CanFuseBuiltinPair(cur, nxt) && cur.outputs.size() == 1 && nxt.outputs.size() == 1 &&
            nxt.inputs.size() == 2) {
          const uint32_t mid = cur.outputs[0];
          const bool single_use_native =
              tensors_[mid].role == QnnTensorRole::Native && use_count[mid] == 1;
          const bool consumed_by_nxt = (nxt.inputs[0] == mid || nxt.inputs[1] == mid);

          if (single_use_native && consumed_by_nxt && nxt.op_type == "Mul") {
            const uint32_t other = (nxt.inputs[0] == mid) ? nxt.inputs[1] : nxt.inputs[0];
            // Mul takes its shape from the first input and repeats the second one. SwiGlu does not repeat.
            const bool same_shape = std::equal(tensors_[mid].desc.ne, tensors_[mid].desc.ne + 4, tensors_[other].desc.ne);
            if (cur.op_type == "RmsNorm" && cur.inputs.size() == 1 && (nxt.inputs[0] == mid || same_shape)) {
              NodeRecord fused;
              fused.name = cur.name + "+" + nxt.name;
              fused.package_name = kBuiltinPackageName;
              fused.op_type = "RmsNormMul";
              fused.params = cur.params;
              fused.inputs = {cur.inputs[0], other};
              fused.outputs = nxt.outputs;
              finalized_nodes_.push_back(std::move(fused));
              ++fused_ops_;
              ++i;
              continue;
            }
            if (cur.op_type == "SiLU" && cur.inputs.size() == 1 && same_shape &&
                tensors_[other].desc.dtype == DataType::F32) {
              NodeRecord fused;
              fused.name = cur.name + "+" + nxt.name;
              fused.package_name = kBuiltinPackageName;
              fused.op_type = "SwiGlu";
              fused.inputs = {cur.inputs[0], other};
              fused.outputs = nxt.outputs;
              finalized_nodes_.push_back(std::move(fused));
              ++fused_ops_;
              ++i;
              continue;
            }
          }
        }
      }
      finalized_nodes_.push_back(cur);
    }
    return xpcom::Result::Ok;
  }

  QhpiOpNodeView BuildNodeView(const NodeRecord& n) const noexcept {
    QhpiOpNodeView v{};
    v.target_backend = device_info_.kind;
    v.arch_version = device_info_.arch_version;
    v.num_inputs = static_cast<uint32_t>(std::min<size_t>(n.inputs.size(), kQhpiMaxPorts));
    v.num_outputs = static_cast<uint32_t>(std::min<size_t>(n.outputs.size(), kQhpiMaxPorts));
    for (uint32_t i = 0; i < v.num_inputs; ++i) {
      v.inputs[i] = tensors_[n.inputs[i]].desc;
    }
    for (uint32_t i = 0; i < v.num_outputs; ++i) {
      v.outputs[i] = tensors_[n.outputs[i]].desc;
    }
    v.params = QnnParamSlice(n.params.data(), n.params.size());
    return v;
  }

  static QhpiTileShape MakeDefaultTileShape(const QhpiOpNodeView& nv) noexcept {
    QhpiTileShape ts{};
    if (nv.num_outputs > 0) {
      const TensorDesc& od = nv.outputs[0];
      for (int d = 0; d < 4; ++d) {
        ts.tile_ne[d] = od.ne[d];
      }
      ts.split_dim = (od.rank >= 2 && od.ne[1] > 1) ? 1u : 0u;
    }
    ts.min_granularity = 1u;
    return ts;
  }

  xpcom::Result AppendBuiltinOp(IComputeGraph* g,
                                const NodeRecord& n,
                                std::vector<SegmentCopy>& copy_outs) {
    auto t = [&](size_t idx) -> ITensor* { return tensors_[n.inputs[idx]].tensor.Get(); };
    xpcom::ComPtr<ITensor> out_t;

    if (n.op_type == "Add") {
      if (n.inputs.size() < 2 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(g->Add(t(0), t(1), out_t.Put()));
    } else if (n.op_type == "Mul") {
      if (n.inputs.size() < 2 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(g->Mul(t(0), t(1), out_t.Put()));
    } else if (n.op_type == "Scale") {
      if (n.inputs.size() < 1 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      float factor = 1.0f;
      (void)FindFloatParam(n.params, "factor", factor);
      XPCOM_TRY(g->Scale(t(0), factor, out_t.Put()));
    } else if (n.op_type == "GetRows") {
      if (n.inputs.size() < 2 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(g->GetRows(t(0), t(1), out_t.Put()));
    } else if (n.op_type == "SetRows") {
      if (n.inputs.size() < 2) return xpcom::Result::ErrInvalidArg;
      int32_t start_row = 0;
      (void)FindI32Param(n.params, "start_row", start_row);
      return g->SetRows(t(0), t(1), start_row);
    } else if (n.op_type == "RmsNorm") {
      if (n.inputs.size() < 1 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      float eps = 1e-5f;
      (void)FindFloatParam(n.params, "eps", eps);
      XPCOM_TRY(g->RmsNorm(t(0), eps, out_t.Put()));
    } else if (n.op_type == "RmsNormMul") {
      if (n.inputs.size() < 2 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      float eps = 1e-5f;
      (void)FindFloatParam(n.params, "eps", eps);
      xpcom::ComPtr<ITensor> mid;
      XPCOM_TRY(g->RmsNorm(t(0), eps, mid.Put()));
      XPCOM_TRY(g->Mul(mid.Get(), t(1), out_t.Put()));
    } else if (n.op_type == "SiLU") {
      if (n.inputs.size() < 1 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(g->SiLU(t(0), out_t.Put()));
    } else if (n.op_type == "SwiGlu") {
      if (n.inputs.size() < 2 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(g->SwiGlu(t(0), t(1), out_t.Put()));
    } else if (n.op_type == "MatMul" || n.op_type == "MulMat") {
      if (n.inputs.size() < 2 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(g->MulMat(t(0), t(1), out_t.Put()));
    } else if (n.op_type == "RoPE") {
      if (n.inputs.size() < 1 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      RoPEParams rp{};
      (void)FindI32Param(n.params, "start_pos", rp.start_pos);
      (void)FindFloatParam(n.params, "freq_base", rp.freq_base);
      (void)FindFloatParam(n.params, "freq_scale", rp.freq_scale);
      (void)FindU32Param(n.params, "n_dims", rp.n_dims);
      XPCOM_TRY(g->RoPE(t(0), rp, out_t.Put()));
    } else if (n.op_type == "Softmax") {
      if (n.inputs.size() < 1 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      XPCOM_TRY(g->Softmax(t(0), out_t.Put()));
    } else if (n.op_type == "FlashAttention") {
      if (n.inputs.size() < 3 || n.outputs.size() < 1) return xpcom::Result::ErrInvalidArg;
      FlashAttnParams fa{};
      (void)FindI32Param(n.params, "start_pos", fa.start_pos);
      (void)FindI32Param(n.params, "kv_len", fa.kv_len);
      (void)FindFloatParam(n.params, "scale", fa.scale);
      (void)FindU32Param(n.params, "causal", fa.causal);
      XPCOM_TRY(g->FlashAttention(t(0), t(1), t(2), fa, out_t.Put()));
    } else {
      return xpcom::Result::ErrNotFound;
    }

    if (out_t && !n.outputs.empty()) {
      const uint32_t out_idx = n.outputs[0];
      TensorRecord& out_rec = tensors_[out_idx];
      const bool preserve_handle =
          out_rec.has_custom_mem || out_rec.alias_of >= 0 ||
          out_rec.role == QnnTensorRole::AppRead ||
          out_rec.role == QnnTensorRole::AppReadWrite;
      if (preserve_handle) {
        copy_outs.push_back(SegmentCopy{out_t, out_rec.tensor,
                                        static_cast<size_t>(out_rec.desc.ByteSize())});
      } else {
        out_rec.tensor = out_t;
        XPCOM_TRY(out_t->GetDesc(&out_rec.desc));
        tensor_ptr_index_[out_t.Get()] = out_idx;

        // Propagate buffer rebind to any tensors previously restored with alias_of == out_idx.
        xpcom::ComPtr<IDeviceBuffer> shared_buf;
        for (size_t k = 0; k < tensors_.size(); ++k) {
          if (tensors_[k].alias_of == static_cast<int32_t>(out_idx)) {
            if (!shared_buf) {
              XPCOM_TRY(out_t->GetBuffer(shared_buf.Put()));
            }
            tensors_[k].desc.byte_offset = out_rec.desc.byte_offset;
            xpcom::ComPtr<ITensor> rebound;
            XPCOM_TRY(device_->CreateTensor(tensors_[k].desc, shared_buf.Get(), rebound.Put()));
            tensors_[k].tensor = rebound;
            tensor_ptr_index_[rebound.Get()] = static_cast<uint32_t>(k);
          }
        }
      }
    }
    return xpcom::Result::Ok;
  }

  xpcom::Result BuildExecutionPlan(bool compute_inplace_aliasing) {
    segments_.clear();

    std::vector<int32_t> last_use(tensors_.size(), -1);
    for (size_t ni = 0; ni < finalized_nodes_.size(); ++ni) {
      for (uint32_t ti : finalized_nodes_[ni].inputs) {
        if (ti < last_use.size()) {
          last_use[ti] = static_cast<int32_t>(ni);
        }
      }
    }

    xpcom::ComPtr<IComputeGraph> cur_builtin;
    std::vector<SegmentCopy> cur_copy_outs;
    auto flush_builtin = [&]() -> xpcom::Result {
      if (cur_builtin) {
        XPCOM_TRY(cur_builtin->Compile());
        Segment seg;
        seg.is_builtin = true;
        seg.builtin_graph = std::move(cur_builtin);
        seg.copy_outs = std::move(cur_copy_outs);
        cur_copy_outs.clear();
        segments_.push_back(std::move(seg));
      }
      return xpcom::Result::Ok;
    };

    for (size_t ni = 0; ni < finalized_nodes_.size(); ++ni) {
      NodeRecord& node = finalized_nodes_[ni];
      if (!node.is_custom) {
        if (!cur_builtin) {
          XPCOM_TRY(device_->CreateGraph(cur_builtin.Put()));
        }
        XPCOM_TRY(AppendBuiltinOp(cur_builtin.Get(), node, cur_copy_outs));
      } else {
        XPCOM_TRY(flush_builtin());

        // Opportunistic QHPI source_destructive in-place buffer reuse.
        if (compute_inplace_aliasing && config_.enable_source_destructive_reuse &&
            node.kernel_info.source_destructive && !node.inputs.empty() && !node.outputs.empty()) {
          const uint32_t in_ti = node.inputs[0];
          const uint32_t out_ti = node.outputs[0];
          TensorRecord& in_rec = tensors_[in_ti];
          TensorRecord& out_rec = tensors_[out_ti];

          bool aliased_elsewhere = false;
          for (size_t k = 1; k < node.inputs.size(); ++k) {
            if (node.inputs[k] == in_ti) aliased_elsewhere = true;
          }

          if (!aliased_elsewhere && in_ti != out_ti && !out_rec.has_custom_mem &&
              in_rec.role == QnnTensorRole::Native && out_rec.role == QnnTensorRole::Native &&
              last_use[in_ti] == static_cast<int32_t>(ni) &&
              in_rec.desc.dtype == out_rec.desc.dtype &&
              in_rec.desc.ByteSize() == out_rec.desc.ByteSize()) {
            xpcom::ComPtr<IDeviceBuffer> shared_buf;
            XPCOM_TRY(in_rec.tensor->GetBuffer(shared_buf.Put()));
            TensorDesc new_desc = out_rec.desc;
            new_desc.byte_offset = in_rec.desc.byte_offset;
            xpcom::ComPtr<ITensor> aliased_tensor;
            XPCOM_TRY(device_->CreateTensor(new_desc, shared_buf.Get(), aliased_tensor.Put()));
            out_rec.tensor = std::move(aliased_tensor);
            out_rec.desc = new_desc;
            out_rec.alias_of = static_cast<int32_t>(in_ti);
            node.used_inplace_output = true;
            ++inplace_reused_tensors_;
          }
        }

        Segment seg;
        seg.is_builtin = false;
        seg.custom_node_index = ni;
        segments_.push_back(std::move(seg));
      }
    }

    XPCOM_TRY(flush_builtin());
    return xpcom::Result::Ok;
  }

  xpcom::Result FillTensorView(uint32_t tensor_idx, QhpiTensorView& out) const {
    const TensorRecord& rec = tensors_[tensor_idx];
    xpcom::ComPtr<IDeviceBuffer> buf;
    XPCOM_TRY(rec.tensor->GetBuffer(buf.Put()));
    void* ptr = nullptr;
    XPCOM_TRY(buf->MapMutable(&ptr));
    int32_t fd = -1;
    (void)buf->GetDmaFd(&fd);

    out = QhpiTensorView{};
    out.data = (ptr != nullptr) ? (static_cast<uint8_t*>(ptr) + rec.desc.byte_offset) : nullptr;
    out.byte_size = rec.desc.ByteSize();
    out.dtype = rec.desc.dtype;
    out.rank = rec.desc.rank;
    for (int d = 0; d < 4; ++d) {
      out.ne[d] = rec.desc.ne[d];
      out.nb[d] = rec.desc.nb[d];
    }
    out.dma_fd = fd;
    return xpcom::Result::Ok;
  }

  xpcom::Result ExecuteCustomNode(const NodeRecord& node,
                                  uint32_t& out_slices_used,
                                  uint64_t& out_cycles) {
    std::vector<QhpiTensorView> in_views(node.inputs.size());
    std::vector<QhpiTensorView> out_views(node.outputs.size());
    for (size_t i = 0; i < node.inputs.size(); ++i) {
      XPCOM_TRY(FillTensorView(node.inputs[i], in_views[i]));
    }
    for (size_t i = 0; i < node.outputs.size(); ++i) {
      XPCOM_TRY(FillTensorView(node.outputs[i], out_views[i]));
    }

    xpcom::ByteSlice precomp{};
    if (node.precomputed_buf) {
      precomp = node.precomputed_buf->AsByteSlice();
    }

    const QhpiResourceType res_type = node.kernel_info.resources;
    uint32_t num_slices = 1u;
    if ((res_type == QhpiResourceType::CooperativeHvx ||
         res_type == QhpiResourceType::ExclusiveHtp) &&
        workers_ != nullptr && !workers_->empty()) {
      const uint32_t max_slices = static_cast<uint32_t>(workers_->size()) + 1u;
      uint64_t total_units = 1u;
      if (!out_views.empty()) {
        const uint32_t dim = std::min<uint32_t>(node.tile_shape.split_dim, 3u);
        total_units = std::max<uint64_t>(out_views[0].ne[dim], 1u);
      }
      const uint64_t gran =
          (node.tile_shape.min_granularity > 0) ? node.tile_shape.min_granularity : 1u;
      const uint64_t max_useful = std::max<uint64_t>(1u, (total_units + gran - 1u) / gran);
      num_slices = static_cast<uint32_t>(std::min<uint64_t>(max_slices, max_useful));
    }

    const size_t scratch_cap = static_cast<size_t>(config_.vtcm_scratch_bytes);
    auto run_slice = [&](uint32_t slice_idx) -> xpcom::Result {
      auto ctx = xpcom::MakeComAs<IKernelExecContext, KernelExecContextImpl>(
          slice_idx,
          num_slices,
          res_type,
          in_views,
          out_views,
          node.params,
          precomp,
          node.tile_shape,
          scratch_cap,
          srm_hmx_mutex_);
      return node.kernel->Execute(ctx.Get());
    };

    if (num_slices == 1u) {
      XPCOM_TRY(run_slice(0u));
    } else {
      std::mutex done_mu;
      std::condition_variable done_cv;
      uint32_t remaining = num_slices - 1u;
      std::atomic<int32_t> first_err{static_cast<int32_t>(xpcom::Result::Ok)};

      for (uint32_t s = 1u; s < num_slices; ++s) {
        xpcom::IThread* worker = (*workers_)[static_cast<size_t>(s - 1u)].Get();
        const xpcom::Result dr = xpcom::Dispatch(worker, [&, s]() {
          const xpcom::Result r = run_slice(s);
          if (xpcom::Failed(r)) {
            int32_t expected = static_cast<int32_t>(xpcom::Result::Ok);
            first_err.compare_exchange_strong(expected, static_cast<int32_t>(r));
          }
          std::lock_guard<std::mutex> lock(done_mu);
          if (--remaining == 0u) {
            done_cv.notify_one();
          }
        });
        if (xpcom::Failed(dr)) {
          // Run inline if worker dispatch failed so we never deadlock on latch.
          const xpcom::Result r = run_slice(s);
          if (xpcom::Failed(r)) {
            int32_t expected = static_cast<int32_t>(xpcom::Result::Ok);
            first_err.compare_exchange_strong(expected, static_cast<int32_t>(r));
          }
          std::lock_guard<std::mutex> lock(done_mu);
          if (--remaining == 0u) {
            done_cv.notify_one();
          }
        }
      }

      const xpcom::Result r0 = run_slice(0u);
      if (xpcom::Failed(r0)) {
        int32_t expected = static_cast<int32_t>(xpcom::Result::Ok);
        first_err.compare_exchange_strong(expected, static_cast<int32_t>(r0));
      }

      {
        std::unique_lock<std::mutex> lock(done_mu);
        done_cv.wait(lock, [&]() { return remaining == 0u; });
      }

      const auto res = static_cast<xpcom::Result>(first_err.load());
      if (xpcom::Failed(res)) {
        return res;
      }
    }

    out_slices_used = num_slices;
    uint64_t work = 64u;
    if (!out_views.empty()) {
      work = out_views[0].ne[0] * out_views[0].ne[1] * out_views[0].ne[2] * out_views[0].ne[3];
    }
    const bool uses_hmx =
        (res_type == QhpiResourceType::CooperativeHmx || res_type == QhpiResourceType::ExclusiveHtp);
    out_cycles = uses_hmx ? (work / 32u + 160u) : (work / (16u * num_slices) + 96u);
    return xpcom::Result::Ok;
  }

  std::string name_;
  const QnnBackendManager* backend_mgr_;
  xpcom::ComPtr<INpuDevice> device_;
  xpcom::ComPtr<IHexagonMetricsSink> metrics_sink_;
  DeviceInfo device_info_{};
  QnnContextConfig config_{};
  std::vector<xpcom::ComPtr<xpcom::IThread>>* workers_;
  std::mutex* srm_hmx_mutex_;

  std::vector<TensorRecord> tensors_;
  std::unordered_map<std::string, uint32_t> tensor_index_;
  std::unordered_map<ITensor*, uint32_t> tensor_ptr_index_;
  std::vector<NodeRecord> raw_nodes_;
  std::vector<NodeRecord> finalized_nodes_;
  std::vector<Segment> segments_;

  bool finalized_ = false;
  uint32_t fused_ops_ = 0;
  uint32_t inplace_reused_tensors_ = 0;
};

// ---------------------------------------------------------------------------
// QnnContextImpl
// ---------------------------------------------------------------------------

class QnnContextImpl final : public xpcom::Implements<QnnContextImpl, IQnnContext> {
 public:
  QnnContextImpl(const QnnBackendManager* backend_mgr,
                 xpcom::ComPtr<INpuDevice> device,
                 QnnContextConfig config,
                 bool loaded_from_binary)
      : backend_mgr_(backend_mgr),
        device_(std::move(device)),
        config_(config),
        loaded_from_binary_(loaded_from_binary) {
    (void)device_->GetDeviceInfo(&device_info_);
    uint32_t target_slices = config_.worker_slices;
    if (target_slices == 0) {
      target_slices = (device_info_.kind == BackendKind::HexagonHtp) ? 4u : 1u;
    }
    if (target_slices > 1u) {
      workers_.reserve(target_slices - 1u);
      for (uint32_t i = 1u; i < target_slices; ++i) {
        auto t = xpcom::CreateThread("qhpi-slice");
        if (t) {
          workers_.push_back(std::move(t));
        }
      }
    }
  }

  ~QnnContextImpl() override {
    graphs_.clear();
    graph_map_.clear();
    for (auto& w : workers_) {
      if (w) {
        (void)w->Shutdown();
      }
    }
    workers_.clear();
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetContextInfo(QnnContextInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    std::lock_guard<std::mutex> lock(mutex_);
    QnnContextInfo info{};
    info.backend_kind = device_info_.kind;
    info.arch_version = device_info_.arch_version;
    info.graph_count = static_cast<uint32_t>(graphs_.size());
    uint32_t statics = 0;
    for (const auto& g : graphs_) {
      statics += g->StaticTensorCount();
    }
    info.static_tensor_count = statics;
    info.loaded_from_binary = loaded_from_binary_;
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetDevice(INpuDevice** out_device) const override {
    XPCOM_ENSURE_ARG_POINTER(out_device);
    xpcom::ComPtr<INpuDevice> copy = device_;
    *out_device = copy.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) RegisterMemory(int32_t dma_fd,
                                                  size_t byte_size,
                                                  uint32_t flags,
                                                  IDeviceBuffer** out_buffer) override {
    XPCOM_ENSURE_ARG_POINTER(out_buffer);
    *out_buffer = nullptr;
    if (dma_fd < 0) {
      return xpcom::Result::ErrInvalidArg;
    }
    xpcom::ComPtr<IDeviceBuffer> backing;
    XPCOM_TRY(device_->AllocateBuffer(byte_size, flags | kBufferZeroCopyRpcMem, backing.Put()));
    auto wrapped =
        xpcom::MakeComAs<IDeviceBuffer, ImportedDmaBuffer>(dma_fd, std::move(backing), flags);
    *out_buffer = wrapped.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateGraph(xpcom::StringView graph_name,
                                               IQnnGraph** out_graph) override {
    XPCOM_ENSURE_ARG_POINTER(out_graph);
    *out_graph = nullptr;
    if (graph_name.Empty()) {
      return xpcom::Result::ErrInvalidArg;
    }
    const std::string name = graph_name.ToString();
    std::lock_guard<std::mutex> lock(mutex_);
    if (graph_map_.find(name) != graph_map_.end()) {
      return xpcom::Result::ErrAlreadyExists;
    }
    auto g = xpcom::MakeCom<QnnGraphImpl>(
        name, backend_mgr_, device_, device_info_, config_, &workers_, &srm_hmx_mutex_);
    graph_map_[name] = graphs_.size();
    graphs_.push_back(g);
    return g->QueryInterface(xpcom::InterfaceId<IQnnGraph>(),
                             reinterpret_cast<void**>(out_graph));
  }

  XPCOM_METHOD_IMPL(xpcom::Result) RetrieveGraph(xpcom::StringView graph_name,
                                                 IQnnGraph** out_graph) const override {
    XPCOM_ENSURE_ARG_POINTER(out_graph);
    *out_graph = nullptr;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = graph_map_.find(graph_name.ToString());
    if (it == graph_map_.end()) {
      return xpcom::Result::ErrNotFound;
    }
    return graphs_[it->second]->QueryInterface(xpcom::InterfaceId<IQnnGraph>(),
                                               reinterpret_cast<void**>(out_graph));
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetBinary(xpcom::IBuffer** out_binary) const override {
    XPCOM_ENSURE_ARG_POINTER(out_binary);
    *out_binary = nullptr;
    std::lock_guard<std::mutex> lock(mutex_);

    for (const auto& g : graphs_) {
      if (!g->IsFinalizedFlag()) {
        return xpcom::Result::ErrNotInitialized;
      }
    }

    BinWriter w;
    w.WriteBytes(kContextBinaryMagic, sizeof(kContextBinaryMagic));
    w.Write<uint32_t>(kContextBinaryVersion);
    w.Write<uint32_t>(static_cast<uint32_t>(device_info_.kind));
    w.Write<uint32_t>(device_info_.arch_version);
    w.Write<uint32_t>(static_cast<uint32_t>(graphs_.size()));

    for (const auto& g : graphs_) {
      XPCOM_TRY(g->Serialize(w));
    }

    return xpcom::CreateBuffer(xpcom::ByteSlice(w.Data().data(), w.Data().size()), out_binary);
  }

  xpcom::Result RestoreFromBinary(xpcom::ByteSlice binary) {
    if (binary.data == nullptr || binary.length < sizeof(kContextBinaryMagic) + 16) {
      return xpcom::Result::ErrInvalidArg;
    }
    BinReader r(binary.data, binary.length);
    uint8_t magic[sizeof(kContextBinaryMagic)]{};
    uint32_t version = 0;
    uint32_t kind = 0;
    uint32_t arch = 0;
    uint32_t n_graphs = 0;
    if (!r.ReadBytes(magic, sizeof(magic)) ||
        std::memcmp(magic, kContextBinaryMagic, sizeof(magic)) != 0 ||
        !r.Read(version) || version != kContextBinaryVersion ||
        !r.Read(kind) || !r.Read(arch) || !r.Read(n_graphs)) {
      return xpcom::Result::ErrInvalidArg;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    for (uint32_t i = 0; i < n_graphs; ++i) {
      auto g = xpcom::MakeCom<QnnGraphImpl>(
          "", backend_mgr_, device_, device_info_, config_, &workers_, &srm_hmx_mutex_);
      XPCOM_TRY(g->DeserializeAndFinalize(r));
      xpcom::ComPtr<xpcom::IBuffer> gname_buf;
      XPCOM_TRY(g->GetGraphName(gname_buf.Put()));
      graph_map_[gname_buf->ToString()] = graphs_.size();
      graphs_.push_back(std::move(g));
    }
    return xpcom::Result::Ok;
  }

 private:
  const QnnBackendManager* backend_mgr_;
  xpcom::ComPtr<INpuDevice> device_;
  DeviceInfo device_info_{};
  QnnContextConfig config_{};
  bool loaded_from_binary_ = false;
  std::vector<xpcom::ComPtr<xpcom::IThread>> workers_;
  std::mutex srm_hmx_mutex_;
  mutable std::mutex mutex_;
  std::vector<xpcom::ComPtr<QnnGraphImpl>> graphs_;
  std::unordered_map<std::string, size_t> graph_map_;
};

}  // namespace

// ---------------------------------------------------------------------------
// QnnBackendManager
// ---------------------------------------------------------------------------

QnnBackendManager::~QnnBackendManager() {
  std::vector<xpcom::ComPtr<IOpPackage>> pkgs_to_drop;
  xpcom::ComPtr<xpcom::IComponentManager> cm_to_shutdown;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    pkgs_to_drop.swap(packages_);
    cm_to_shutdown.Swap(op_pkg_cm_);
  }
  // Release all plugin IOpPackage/IOpKernel handles BEFORE dlclosing plugin libraries.
  pkgs_to_drop.clear();
  if (cm_to_shutdown) {
    (void)cm_to_shutdown->Shutdown();
  }
}

void QnnBackendManager::EnsureComponentManagerLocked() {
  if (!op_pkg_cm_) {
    op_pkg_cm_ = xpcom::CreateComponentManager();
  }
}

xpcom::Result QnnBackendManager::RegisterOpPackage(IOpPackage* package) {
  XPCOM_ENSURE_ARG_POINTER(package);
  QhpiOpPackageInfo info{};
  XPCOM_TRY(package->GetPackageInfo(&info));
  if (info.abi_version != kAbiVersion) {
    return xpcom::Result::ErrAbiMismatch;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& existing : packages_) {
    if (xpcom::SameObject(existing.Get(), package)) {
      return xpcom::Result::Ok;
    }
  }
  packages_.emplace_back(package);
  return xpcom::Result::Ok;
}

xpcom::Result QnnBackendManager::LoadOpPackagePlugin(xpcom::StringView library_path,
                                                     xpcom::StringView contract_id) {
  if (library_path.Empty()) {
    return xpcom::Result::ErrInvalidArg;
  }
  const std::string path = library_path.ToString();

  xpcom::ComPtr<xpcom::IComponentManager> cm;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    EnsureComponentManagerLocked();
    cm = op_pkg_cm_;
  }
  if (!cm) {
    return xpcom::Result::ErrOutOfMemory;
  }

  XPCOM_TRY(cm->LoadModule(library_path));

  if (!contract_id.Empty()) {
    xpcom::ComPtr<IOpPackage> pkg = xpcom::CreateInstance<IOpPackage>(cm.Get(), contract_id);
    if (!pkg) {
      return xpcom::Result::ErrNoInterface;
    }
    return RegisterOpPackage(pkg.Get());
  }

  // Auto-discover all IOpPackage entries exported by the module descriptor.
  uint32_t discovered = 0;
#if defined(_WIN32)
  HMODULE handle = ::GetModuleHandleA(path.c_str());
  if (handle == nullptr) {
    return xpcom::Result::ErrModuleLoadFailed;
  }
  auto get_desc = reinterpret_cast<xpcom::GetModuleDescriptorFn>(
      ::GetProcAddress(handle, xpcom::kModuleEntrySymbol));
#else
  void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return xpcom::Result::ErrModuleLoadFailed;
  }
  auto get_desc = reinterpret_cast<xpcom::GetModuleDescriptorFn>(
      ::dlsym(handle, xpcom::kModuleEntrySymbol));
#endif

  if (get_desc != nullptr) {
    const xpcom::ModuleDescriptor* desc = get_desc();
    if (desc != nullptr && desc->entries != nullptr) {
      for (size_t i = 0; i < desc->entry_count; ++i) {
        const xpcom::CID& cid = desc->entries[i].cid;
        if (cid.IsNull()) continue;
        xpcom::ComPtr<IOpPackage> pkg = xpcom::CreateInstance<IOpPackage>(cm.Get(), cid);
        if (pkg && xpcom::Succeeded(RegisterOpPackage(pkg.Get()))) {
          ++discovered;
        }
      }
    }
  }

#if !defined(_WIN32)
  // Drop temporary handle ref acquired above; cm owns the module lifetime.
  ::dlclose(handle);
#endif

  return discovered > 0 ? xpcom::Result::Ok : xpcom::Result::ErrNoInterface;
}

xpcom::Result QnnBackendManager::GetOpPackageCount(uint32_t* out_value) const {
  XPCOM_ENSURE_ARG_POINTER(out_value);
  std::lock_guard<std::mutex> lock(mutex_);
  *out_value = static_cast<uint32_t>(packages_.size());
  return xpcom::Result::Ok;
}

xpcom::Result QnnBackendManager::GetOpPackageAt(uint32_t index,
                                                IOpPackage** out_package) const {
  XPCOM_ENSURE_ARG_POINTER(out_package);
  *out_package = nullptr;
  std::lock_guard<std::mutex> lock(mutex_);
  if (index >= packages_.size()) {
    return xpcom::Result::ErrOutOfRange;
  }
  xpcom::ComPtr<IOpPackage> copy = packages_[index];
  *out_package = copy.Detach();
  return xpcom::Result::Ok;
}

xpcom::Result QnnBackendManager::CreateProfile(QnnProfileLevel level,
                                               IQnnProfile** out_profile) {
  XPCOM_ENSURE_ARG_POINTER(out_profile);
  *out_profile = nullptr;
  try {
    auto p = xpcom::MakeComAs<IQnnProfile, QnnProfileImpl>(level);
    *out_profile = p.Detach();
    return xpcom::Result::Ok;
  } catch (const std::bad_alloc&) {
    return xpcom::Result::ErrOutOfMemory;
  }
}

xpcom::Result QnnBackendManager::CreateContext(INpuDevice* device,
                                               QnnContextConfig config,
                                               IQnnContext** out_context) {
  XPCOM_ENSURE_ARG_POINTER(device);
  XPCOM_ENSURE_ARG_POINTER(out_context);
  *out_context = nullptr;
  try {
    auto ctx = xpcom::MakeComAs<IQnnContext, QnnContextImpl>(
        this, xpcom::ComPtr<INpuDevice>(device), config, false);
    *out_context = ctx.Detach();
    return xpcom::Result::Ok;
  } catch (const std::bad_alloc&) {
    return xpcom::Result::ErrOutOfMemory;
  }
}

xpcom::Result QnnBackendManager::CreateContextFromBinary(INpuDevice* device,
                                                         QnnContextConfig config,
                                                         xpcom::ByteSlice binary,
                                                         IQnnContext** out_context) {
  XPCOM_ENSURE_ARG_POINTER(device);
  XPCOM_ENSURE_ARG_POINTER(out_context);
  *out_context = nullptr;
  try {
    auto ctx = xpcom::MakeCom<QnnContextImpl>(
        this, xpcom::ComPtr<INpuDevice>(device), config, true);
    XPCOM_TRY(ctx->RestoreFromBinary(binary));
    return ctx->QueryInterface(xpcom::InterfaceId<IQnnContext>(),
                               reinterpret_cast<void**>(out_context));
  } catch (const std::bad_alloc&) {
    return xpcom::Result::ErrOutOfMemory;
  }
}

bool QnnBackendManager::HasPackageOp(const std::string& package_name,
                                     const std::string& op_type) const {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = packages_.rbegin(); it != packages_.rend(); ++it) {
    QhpiOpPackageInfo pinfo{};
    if (xpcom::Failed((*it)->GetPackageInfo(&pinfo))) continue;
    if (package_name != pinfo.package_name) continue;
    uint32_t kcount = 0;
    if (xpcom::Failed((*it)->GetKernelCount(&kcount))) continue;
    for (uint32_t ki = 0; ki < kcount; ++ki) {
      xpcom::ComPtr<IOpKernel> k;
      if (xpcom::Failed((*it)->GetKernelAt(ki, k.Put())) || !k) continue;
      QhpiKernelInfo kinfo{};
      if (xpcom::Succeeded(k->GetKernelInfo(&kinfo)) && op_type == kinfo.op_type) {
        return true;
      }
    }
  }
  return false;
}

bool QnnBackendManager::ResolveKernel(const std::string& package_name,
                                      const std::string& op_type,
                                      const QhpiOpNodeView& node_view,
                                      xpcom::ComPtr<IOpKernel>& out_kernel,
                                      QhpiKernelInfo& out_info) const {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = packages_.rbegin(); it != packages_.rend(); ++it) {
    QhpiOpPackageInfo pinfo{};
    if (xpcom::Failed((*it)->GetPackageInfo(&pinfo))) continue;
    if (!package_name.empty() && package_name != pinfo.package_name) continue;

    uint32_t kcount = 0;
    if (xpcom::Failed((*it)->GetKernelCount(&kcount))) continue;
    for (uint32_t ki = 0; ki < kcount; ++ki) {
      xpcom::ComPtr<IOpKernel> k;
      if (xpcom::Failed((*it)->GetKernelAt(ki, k.Put())) || !k) continue;
      QhpiKernelInfo kinfo{};
      if (xpcom::Failed(k->GetKernelInfo(&kinfo))) continue;
      if (op_type != kinfo.op_type) continue;
      if (kinfo.num_inputs != node_view.num_inputs ||
          kinfo.num_outputs != node_view.num_outputs) {
        continue;
      }
      bool types_match = true;
      for (uint32_t p = 0; p < kinfo.num_inputs; ++p) {
        if (kinfo.input_types[p] != kQhpiAnyDataType &&
            kinfo.input_types[p] != static_cast<uint32_t>(node_view.inputs[p].dtype)) {
          types_match = false;
          break;
        }
      }
      for (uint32_t p = 0; p < kinfo.num_outputs && types_match; ++p) {
        if (kinfo.output_types[p] != kQhpiAnyDataType &&
            kinfo.output_types[p] != static_cast<uint32_t>(node_view.outputs[p].dtype)) {
          types_match = false;
          break;
        }
      }
      if (!types_match) continue;
      if (!k->Matches(node_view)) continue;

      out_kernel = std::move(k);
      out_info = kinfo;
      return true;
    }
  }
  return false;
}

}  // namespace litenpu::qnn
