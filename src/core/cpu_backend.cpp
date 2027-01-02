#include "core/internal_factories.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#include "core/cpu_kernels.hpp"
#include "core/biased_attention_graph.hpp"
#include "core/graph_memory.hpp"
#include "core/recurrent_graph.hpp"
#include "core/thread_pool.hpp"
#include "qnn/qnn_engine.hpp"
#include "xpcom/implements.hpp"

namespace litenpu::core {

namespace {

void CopyCString(char* dst, size_t dst_size, const char* src) noexcept {
  if (dst_size == 0) return;
  const size_t len = (src != nullptr) ? std::strlen(src) : 0;
  const size_t n = (len < dst_size - 1) ? len : (dst_size - 1);
  if (n > 0) {
    std::memcpy(dst, src, n);
  }
  dst[n] = '\0';
}

// The number of references to an object.
uint32_t CountReferences(xpcom::ISupports* object) noexcept {
  object->AddRef();
  return object->Release();
}

class CpuBuffer final : public xpcom::Implements<CpuBuffer, IDeviceBuffer> {
 public:
  struct Later {};  // allocates the memory when it is needed

  CpuBuffer(size_t byte_size, uint32_t flags) : CpuBuffer(byte_size, flags, Later{}) { (void)Memory(); }
  CpuBuffer(size_t byte_size, uint32_t flags, Later) : size_(byte_size), flags_(flags | kBufferHostVisible) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetByteSize(size_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = size_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetFlags(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = flags_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetDmaFd(int32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = -1;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Write(size_t offset, xpcom::ByteSlice data) override {
    if (offset > size_ || data.length > size_ - offset) {
      return xpcom::Result::ErrOutOfRange;
    }
    if (data.length > 0 && data.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    void* memory = nullptr;
    XPCOM_TRY(Map(&memory));
    if (data.length > 0) {
      std::memcpy(static_cast<uint8_t*>(memory) + offset, data.data, data.length);
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Read(size_t offset,
                                        xpcom::MutableByteSlice out_data) const override {
    if (offset > size_ || out_data.length > size_ - offset) {
      return xpcom::Result::ErrOutOfRange;
    }
    if (out_data.length > 0 && out_data.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (out_data.length > 0) {
      const uint8_t* memory = memory_.load(std::memory_order_acquire);
      if (memory != nullptr) {
        std::memcpy(out_data.data, memory + offset, out_data.length);
      } else {
        std::memset(out_data.data, 0, out_data.length);
      }
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapReadOnly(void** out_ptr) const override { return Map(out_ptr); }
  XPCOM_METHOD_IMPL(xpcom::Result) MapMutable(void** out_ptr) override { return Map(out_ptr); }

  // For the graph. The memory of this buffer, which starts as zeros. Throws std::bad_alloc.
  uint8_t* Memory() const {
    uint8_t* memory = memory_.load(std::memory_order_acquire);
    if (memory != nullptr || size_ == 0u) return memory;
    const std::lock_guard<std::mutex> lock(mutex_);
    if (data_.empty()) {
      if (size_ > data_.max_size()) throw std::bad_alloc();
      data_.assign(size_, 0);
      memory_.store(data_.data(), std::memory_order_release);
    }
    return data_.data();
  }

  // For the graph. True if someone may have a pointer to the memory, or has written to it.
  bool IsExposed() const noexcept { return exposed_.load(std::memory_order_acquire); }

 private:
  xpcom::Result Map(void** out_ptr) const {
    XPCOM_ENSURE_ARG_POINTER(out_ptr);
    *out_ptr = nullptr;
    try {
      *out_ptr = Memory();
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    }
    exposed_.store(true, std::memory_order_release);
    return xpcom::Result::Ok;
  }

  size_t size_;
  uint32_t flags_;
  mutable std::mutex mutex_;  // for data_ until memory_ is set
  mutable std::vector<uint8_t> data_;
  mutable std::atomic<uint8_t*> memory_{nullptr};
  mutable std::atomic<bool> exposed_{false};
};

// Part of someone else's memory, such as a mapped model file. Read-only.
class CpuWrappedBuffer final : public xpcom::Implements<CpuWrappedBuffer, IDeviceBuffer> {
 public:
  CpuWrappedBuffer(xpcom::ComPtr<xpcom::IBuffer> owner, const uint8_t* data, size_t size, uint32_t flags)
      : owner_(std::move(owner)), data_(data), size_(size), flags_(flags | kBufferHostVisible) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetByteSize(size_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = size_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetFlags(uint32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = flags_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetDmaFd(int32_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = -1;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Write(size_t, xpcom::ByteSlice) override {
    return xpcom::Result::ErrNotImplemented;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Read(size_t offset, xpcom::MutableByteSlice out_data) const override {
    if (offset > size_ || out_data.length > size_ - offset) return xpcom::Result::ErrOutOfRange;
    if (out_data.length > 0 && out_data.data == nullptr) return xpcom::Result::ErrInvalidArg;
    if (out_data.length > 0) std::memcpy(out_data.data, data_ + offset, out_data.length);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapReadOnly(void** out_ptr) const override {
    XPCOM_ENSURE_ARG_POINTER(out_ptr);
    *out_ptr = const_cast<uint8_t*>(data_);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapMutable(void** out_ptr) override {
    XPCOM_ENSURE_ARG_POINTER(out_ptr);
    *out_ptr = nullptr;
    return xpcom::Result::ErrNotImplemented;
  }

 private:
  xpcom::ComPtr<xpcom::IBuffer> owner_;
  const uint8_t* data_;
  size_t size_;
  uint32_t flags_;
};

class CpuTensor final : public xpcom::Implements<CpuTensor, ITensor> {
 public:
  CpuTensor(TensorDesc desc, xpcom::ComPtr<IDeviceBuffer> buf)
      : desc_(desc), buffer_(std::move(buf)) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetDesc(TensorDesc* out_desc) const override {
    XPCOM_ENSURE_ARG_POINTER(out_desc);
    *out_desc = desc_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetBuffer(IDeviceBuffer** out_buffer) const override {
    XPCOM_ENSURE_ARG_POINTER(out_buffer);
    xpcom::ComPtr<IDeviceBuffer> copy = buffer_;
    *out_buffer = copy.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) WriteData(xpcom::ByteSlice data) override {
    if (data.length != desc_.ByteSize()) {
      return xpcom::Result::ErrInvalidArg;
    }
    return buffer_->Write(static_cast<size_t>(desc_.byte_offset), data);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) ReadData(xpcom::MutableByteSlice out_data) const override {
    if (out_data.length != desc_.ByteSize()) {
      return xpcom::Result::ErrInvalidArg;
    }
    return buffer_->Read(static_cast<size_t>(desc_.byte_offset), out_data);
  }

  const TensorDesc& Desc() const noexcept { return desc_; }
  IDeviceBuffer* Buffer() const noexcept { return buffer_.Get(); }

 private:
  TensorDesc desc_;
  xpcom::ComPtr<IDeviceBuffer> buffer_;
};

class CpuComputeGraph final
    : public xpcom::Implements<CpuComputeGraph, IComputeGraph, IRoPEFreqExt, IAttentionExt, IBatchGraphExt, IEncoderGraphExt,
                               IDecoderGraphExt, IUnaryGraphExt, IExpertGraphExt, IRowGraphExt,
                               IRecurrentGraphExt, IBiasedAttentionExt> {
 public:
  CpuComputeGraph(xpcom::ComPtr<INpuDevice> device, ThreadPool* pool)
      : device_(std::move(device)), pool_(pool) {}

  XPCOM_METHOD_IMPL(xpcom::Result) CreateNodeTensor(TensorDesc desc,
                                                    ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    *out_tensor = nullptr;
    xpcom::ComPtr<IDeviceBuffer> buf;
    XPCOM_TRY(device_->AllocateBuffer(static_cast<size_t>(desc.ByteSize()), kBufferNone, buf.Put()));
    return device_->CreateTensor(desc, buf.Get(), out_tensor);
  }

  // Also for recurrent_graph.hpp and biased_attention_graph.hpp. A tensor that the next operation computes. It gets its
  // memory in Compute, which can use the same memory for several results.
  xpcom::Result CreateResult(TensorDesc desc, ITensor** out_tensor) {
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    *out_tensor = nullptr;
    const uint64_t byte_size = desc.ByteSize();
    if (byte_size > static_cast<uint64_t>(PTRDIFF_MAX)) return xpcom::Result::ErrOutOfMemory;
    try {
      auto buffer = xpcom::MakeCom<CpuBuffer>(static_cast<size_t>(byte_size), kBufferNone, CpuBuffer::Later{});
      XPCOM_TRY(device_->CreateTensor(desc, buffer.Get(), out_tensor));
      results_.push_back(std::move(buffer));
    } catch (const std::bad_alloc&) {
      if (*out_tensor != nullptr) (*out_tensor)->Release();
      *out_tensor = nullptr;
      return xpcom::Result::ErrOutOfMemory;
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetRows(ITensor* weights,
                                           ITensor* indices,
                                           ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(weights);
    XPCOM_ENSURE_ARG_POINTER(indices);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc wd{}, id{};
    XPCOM_TRY(weights->GetDesc(&wd));
    XPCOM_TRY(indices->GetDesc(&id));
    TensorDesc od = TensorDesc::Make2D(DataType::F32, wd.ne[0], id.ne[0]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOp(HTP_OP_GET_ROWS, {weights, indices}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SetRows(ITensor* dst_cache,
                                           ITensor* src_rows,
                                           int32_t start_row) override {
    XPCOM_ENSURE_ARG_POINTER(dst_cache);
    XPCOM_ENSURE_ARG_POINTER(src_rows);
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_SET_ROWS;
    desc.params[0] = start_row;
    RecordOpWithDesc(desc, {dst_cache, src_rows}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Add(ITensor* a, ITensor* b, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(a);
    XPCOM_ENSURE_ARG_POINTER(b);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc ad{};
    XPCOM_TRY(a->GetDesc(&ad));
    TensorDesc od = TensorDesc::Make(DataType::F32, ad.rank, ad.ne[0], ad.ne[1], ad.ne[2], ad.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOp(HTP_OP_ADD, {a, b}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Mul(ITensor* a, ITensor* b, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(a);
    XPCOM_ENSURE_ARG_POINTER(b);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc ad{};
    XPCOM_TRY(a->GetDesc(&ad));
    TensorDesc od = TensorDesc::Make(DataType::F32, ad.rank, ad.ne[0], ad.ne[1], ad.ne[2], ad.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOp(HTP_OP_MUL, {a, b}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Scale(ITensor* a, float factor, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(a);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc ad{};
    XPCOM_TRY(a->GetDesc(&ad));
    TensorDesc od = TensorDesc::Make(DataType::F32, ad.rank, ad.ne[0], ad.ne[1], ad.ne[2], ad.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_SCALE;
    desc.params[0] = PackFloatParam(factor);
    RecordOpWithDesc(desc, {a}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) RmsNorm(ITensor* x, float eps, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_RMS_NORM;
    desc.params[0] = PackFloatParam(eps);
    RecordOpWithDesc(desc, {x}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LayerNorm(ITensor* x, float eps, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_LAYER_NORM;
    desc.params[0] = PackFloatParam(eps);
    RecordOpWithDesc(desc, {x}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GELU(ITensor* x, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_UNARY_GELU;
    RecordOpWithDesc(desc, {x}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Unary(UnaryOp op, ITensor* x, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    HtpOpDesc desc{};
    switch (op) {
      case UnaryOp::SiLU: return SiLU(x, out_tensor);
      case UnaryOp::Gelu: return GELU(x, out_tensor);
      case UnaryOp::Tanh: return Tanh(x, out_tensor);
      case UnaryOp::GeluErf: desc.opcode = HTP_OP_UNARY_GELU_ERF; break;
      case UnaryOp::Sigmoid: desc.opcode = HTP_OP_UNARY_SIGMOID; break;
      case UnaryOp::QuickGelu: desc.opcode = HTP_OP_UNARY_QUICK_GELU; break;
      case UnaryOp::Relu: desc.opcode = HTP_OP_UNARY_RELU; break;
      case UnaryOp::Exp: desc.opcode = HTP_OP_UNARY_EXP; break;
      default: return xpcom::Result::ErrNotImplemented;
    }
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOpWithDesc(desc, {x}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SelectExperts(ITensor* scores,
                                                 SelectExpertsParams* params,
                                                 ITensor** out_ids,
                                                 ITensor** out_weights) override {
    XPCOM_ENSURE_ARG_POINTER(scores);
    XPCOM_ENSURE_ARG_POINTER(params);
    XPCOM_ENSURE_ARG_POINTER(out_ids);
    XPCOM_ENSURE_ARG_POINTER(out_weights);
    if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    SelectExpertsParams p{};
    std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    if (p.gating > ExpertGating::SelectedSoftmax) return xpcom::Result::ErrNotImplemented;
    TensorDesc sd{};
    XPCOM_TRY(scores->GetDesc(&sd));
    const uint64_t n_experts = sd.ne[0];
    if (p.n_selected == 0u || p.n_selected > n_experts) return xpcom::Result::ErrInvalidArg;
    if (p.n_groups > 1u && (n_experts % p.n_groups != 0u || p.n_groups_used > p.n_groups ||
                            p.n_selected > n_experts / p.n_groups * p.n_groups_used)) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (p.bias != nullptr) {
      TensorDesc bd{};
      XPCOM_TRY(p.bias->GetDesc(&bd));
      if (bd.dtype != DataType::F32 || bd.ElementCount() != n_experts) return xpcom::Result::ErrInvalidArg;
    }
    xpcom::ComPtr<ITensor> ids;
    xpcom::ComPtr<ITensor> weights;
    XPCOM_TRY(CreateResult(TensorDesc::Make2D(DataType::I32, p.n_selected, sd.ne[1]), ids.Put()));
    XPCOM_TRY(CreateResult(TensorDesc::Make2D(DataType::F32, p.n_selected, sd.ne[1]), weights.Put()));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_SELECT_EXPERTS;
    desc.params[0] = static_cast<int32_t>(p.gating);
    desc.params[1] = p.normalize != 0u ? 1 : 0;
    desc.params[2] = PackFloatParam(p.scale);
    desc.params[3] = static_cast<int32_t>(p.n_groups);
    desc.params[4] = static_cast<int32_t>(p.n_groups_used);
    if (p.bias != nullptr) {
      RecordOpWithDesc(desc, {scores, p.bias}, {ids.Get(), weights.Get()});
    } else {
      RecordOpWithDesc(desc, {scores}, {ids.Get(), weights.Get()});
    }
    *out_ids = ids.Detach();
    *out_weights = weights.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MulMatId(ITensor* weights,
                                            ITensor* x,
                                            ITensor* ids,
                                            ITensor** out_tensor) override {
    for (ITensor* t : {weights, x, ids}) XPCOM_ENSURE_ARG_POINTER(t);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc wd{}, xd{}, id{};
    XPCOM_TRY(weights->GetDesc(&wd));
    XPCOM_TRY(x->GetDesc(&xd));
    XPCOM_TRY(ids->GetDesc(&id));
    if (wd.ne[0] != xd.ne[0] || (xd.ne[1] != 1u && xd.ne[1] != id.ne[0]) || xd.ne[2] != id.ne[1]) {
      return xpcom::Result::ErrInvalidArg;
    }
    XPCOM_TRY(CreateResult(TensorDesc::Make(DataType::F32, 3, wd.ne[1], id.ne[0], id.ne[1], 1), out_tensor));
    RecordOp(HTP_OP_MUL_MAT_ID, {weights, x, ids}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SumExperts(ITensor* x, ITensor* weights, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(weights);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{}, wd{};
    XPCOM_TRY(x->GetDesc(&xd));
    XPCOM_TRY(weights->GetDesc(&wd));
    if (wd.ne[0] != xd.ne[1] || wd.ne[1] != xd.ne[2]) return xpcom::Result::ErrInvalidArg;
    XPCOM_TRY(CreateResult(TensorDesc::Make2D(DataType::F32, xd.ne[0], xd.ne[2]), out_tensor));
    RecordOp(HTP_OP_SUM_EXPERTS, {x, weights}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SliceRows(ITensor* x,
                                             uint32_t first,
                                             uint32_t count,
                                             ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    if (xd.dtype != DataType::F32 || count == 0u || uint64_t{first} + count > xd.ne[0]) return xpcom::Result::ErrInvalidArg;
    XPCOM_TRY(CreateResult(TensorDesc::Make(DataType::F32, xd.rank, count, xd.ne[1], xd.ne[2], xd.ne[3]), out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_SLICE_ROWS;
    desc.params[0] = static_cast<int32_t>(first);
    RecordOpWithDesc(desc, {x}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) JoinRows(ITensor* a, ITensor* b, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(a);
    XPCOM_ENSURE_ARG_POINTER(b);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc ad{}, bd{};
    XPCOM_TRY(a->GetDesc(&ad));
    XPCOM_TRY(b->GetDesc(&bd));
    if (ad.dtype != DataType::F32 || bd.dtype != DataType::F32) return xpcom::Result::ErrInvalidArg;
    for (int i = 1; i < 4; ++i) {
      if (ad.ne[i] != bd.ne[i]) return xpcom::Result::ErrInvalidArg;
    }
    XPCOM_TRY(CreateResult(
        TensorDesc::Make(DataType::F32, ad.rank, ad.ne[0] + bd.ne[0], ad.ne[1], ad.ne[2], ad.ne[3]), out_tensor));
    RecordOp(HTP_OP_JOIN_ROWS, {a, b}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CausalConv(ITensor* x,
                                              ITensor* kernel,
                                              SequenceStateParams* state,
                                              ITensor** out_tensor) override {
    return AddCausalConv(*this, x, kernel, state, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SelectiveScan(ITensor* x,
                                                 ITensor* step,
                                                 ITensor* a,
                                                 ITensor* b,
                                                 ITensor* c,
                                                 SequenceStateParams* state,
                                                 ITensor** out_tensor) override {
    return AddSelectiveScan(*this, x, step, a, b, c, state, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Rwkv7Scan(ITensor* r,
                                             ITensor* w,
                                             ITensor* k,
                                             ITensor* v,
                                             ITensor* a,
                                             ITensor* b,
                                             SequenceStateParams* state,
                                             ITensor** out_tensor) override {
    return AddRwkv7Scan(*this, r, w, k, v, a, b, state, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SumRows(ITensor* x, ITensor** out_tensor) override {
    return AddSumRows(*this, x, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Clamp(ITensor* x, float lowest, float highest, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    if (!(lowest <= highest)) return xpcom::Result::ErrInvalidArg;
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_CLAMP;
    desc.params[0] = PackFloatParam(lowest);
    desc.params[1] = PackFloatParam(highest);
    RecordOpWithDesc(desc, {x}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Tanh(ITensor* x, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_UNARY_TANH;
    RecordOpWithDesc(desc, {x}, {*out_tensor});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SiLU(ITensor* x, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOp(HTP_OP_UNARY_SILU, {x}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SwiGlu(ITensor* gate,
                                          ITensor* up,
                                          ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(gate);
    XPCOM_ENSURE_ARG_POINTER(up);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc gd{};
    XPCOM_TRY(gate->GetDesc(&gd));
    TensorDesc od = TensorDesc::Make(DataType::F32, gd.rank, gd.ne[0], gd.ne[1], gd.ne[2], gd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOp(HTP_OP_GLU_SWIGLU, {gate, up}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MulMat(ITensor* weights,
                                          ITensor* activations,
                                          ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(weights);
    XPCOM_ENSURE_ARG_POINTER(activations);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc wd{}, ad{};
    XPCOM_TRY(weights->GetDesc(&wd));
    XPCOM_TRY(activations->GetDesc(&ad));
    if (wd.ne[0] != ad.ne[0]) {
      return xpcom::Result::ErrInvalidArg;
    }
    TensorDesc od = TensorDesc::Make2D(DataType::F32, wd.ne[1], ad.ne[1] * ad.ne[2] * ad.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOp(HTP_OP_MUL_MAT, {weights, activations}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) RoPE(ITensor* x,
                                        RoPEParams params,
                                        ITensor** out_tensor) override {
    return RoPEWithFreqs(x, nullptr, params, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) RoPEWithFreqs(ITensor* x,
                                                 ITensor* freq_factors,
                                                 RoPEParams params,
                                                 ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_ROPE;
    desc.params[0] = params.start_pos;
    desc.params[1] = PackFloatParam(params.freq_base);
    desc.params[2] = PackFloatParam(params.freq_scale);
    desc.params[3] = static_cast<int32_t>(params.Dims());
    desc.params[4] = params.IsNeox() ? 1 : 0;
    if (freq_factors != nullptr) {
      RecordOpWithDesc(desc, {x, freq_factors}, {*out_tensor});
    } else {
      RecordOpWithDesc(desc, {x}, {*out_tensor});
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) RoPEWithPositions(ITensor* x,
                                                     ITensor* positions,
                                                     ITensor* freq_factors,
                                                     RoPEParams params,
                                                     ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(positions);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_ROPE_POS;
    desc.params[1] = PackFloatParam(params.freq_base);
    desc.params[2] = PackFloatParam(params.freq_scale);
    desc.params[3] = static_cast<int32_t>(params.Dims());
    desc.params[4] = params.IsNeox() ? 1 : 0;
    if (freq_factors != nullptr) {
      RecordOpWithDesc(desc, {x, positions, freq_factors}, {*out_tensor});
    } else {
      RecordOpWithDesc(desc, {x, positions}, {*out_tensor});
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Softmax(ITensor* x, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(x);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc xd{};
    XPCOM_TRY(x->GetDesc(&xd));
    TensorDesc od = TensorDesc::Make(DataType::F32, xd.rank, xd.ne[0], xd.ne[1], xd.ne[2], xd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    RecordOp(HTP_OP_SOFTMAX, {x}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FlashAttention(ITensor* q,
                                                  ITensor* k_cache,
                                                  ITensor* v_cache,
                                                  FlashAttnParams params,
                                                  ITensor** out_tensor) override {
    FlashAttnExParams p{};
    p.start_pos = params.start_pos;
    p.kv_len = params.kv_len;
    p.scale = params.scale;
    p.causal = params.causal;
    return FlashAttentionEx(q, k_cache, v_cache, &p, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FlashAttentionEx(ITensor* q,
                                                    ITensor* k_cache,
                                                    ITensor* v_cache,
                                                    FlashAttnExParams* params,
                                                    ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(q);
    XPCOM_ENSURE_ARG_POINTER(k_cache);
    XPCOM_ENSURE_ARG_POINTER(v_cache);
    XPCOM_ENSURE_ARG_POINTER(params);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    FlashAttnExParams p{};
    std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    TensorDesc qd{}, vd{};
    XPCOM_TRY(q->GetDesc(&qd));
    XPCOM_TRY(v_cache->GetDesc(&vd));
    TensorDesc od = TensorDesc::Make(DataType::F32, qd.rank, vd.ne[0], qd.ne[1], qd.ne[2], qd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_FLASH_ATTN;
    desc.params[0] = p.start_pos;
    desc.params[1] = p.kv_len;
    desc.params[2] = PackFloatParam(p.scale);
    desc.params[3] = static_cast<int32_t>(p.causal);
    desc.params[4] = static_cast<int32_t>(std::min<uint32_t>(p.window, INT32_MAX));
    desc.params[5] = PackFloatParam(p.soft_cap);
    if (p.sinks != nullptr) {
      RecordOpWithDesc(desc, {q, k_cache, v_cache, p.sinks}, {*out_tensor});
    } else {
      RecordOpWithDesc(desc, {q, k_cache, v_cache}, {*out_tensor});
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FlashAttentionRuns(ITensor* q,
                                                      ITensor* k_cache,
                                                      ITensor* v_cache,
                                                      ITensor* runs,
                                                      ITensor* rows,
                                                      float scale,
                                                      ITensor** out_tensor) override {
    FlashAttnRunsParams p{};
    p.scale = scale;
    return FlashAttentionRunsEx(q, k_cache, v_cache, runs, rows, &p, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FlashAttentionRunsEx(ITensor* q,
                                                        ITensor* k_cache,
                                                        ITensor* v_cache,
                                                        ITensor* runs,
                                                        ITensor* rows,
                                                        FlashAttnRunsParams* params,
                                                        ITensor** out_tensor) override {
    for (ITensor* t : {q, k_cache, v_cache, runs, rows}) XPCOM_ENSURE_ARG_POINTER(t);
    XPCOM_ENSURE_ARG_POINTER(params);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    FlashAttnRunsParams p{};
    std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    TensorDesc qd{}, vd{};
    XPCOM_TRY(q->GetDesc(&qd));
    XPCOM_TRY(v_cache->GetDesc(&vd));
    TensorDesc od = TensorDesc::Make(DataType::F32, qd.rank, vd.ne[0], qd.ne[1], qd.ne[2], qd.ne[3]);
    XPCOM_TRY(CreateResult(od, out_tensor));
    HtpOpDesc desc{};
    desc.opcode = HTP_OP_FLASH_ATTN_RUNS;
    desc.params[0] = PackFloatParam(p.scale);
    desc.params[1] = PackFloatParam(p.soft_cap);
    if (p.sinks != nullptr) {
      RecordOpWithDesc(desc, {q, k_cache, v_cache, runs, rows, p.sinks}, {*out_tensor});
    } else {
      RecordOpWithDesc(desc, {q, k_cache, v_cache, runs, rows}, {*out_tensor});
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) FlashAttentionAlibi(ITensor* q,
                                                       ITensor* k_cache,
                                                       ITensor* v_cache,
                                                       ITensor* runs,
                                                       ITensor* rows,
                                                       ITensor* positions,
                                                       AlibiParams* params,
                                                       ITensor** out_tensor) override {
    return AddFlashAttentionAlibi(*this, q, k_cache, v_cache, runs, rows, positions, params, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Compile() override {
    stats_.raw_node_count = static_cast<uint32_t>(nodes_.size());
    stats_.compiled_op_count = static_cast<uint32_t>(nodes_.size());
    stats_.fused_node_count = 0;
    compiled_ = true;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Compute() override {
    if (!compiled_) {
      XPCOM_TRY(Compile());
    }
    const auto t0 = std::chrono::steady_clock::now();

    // All memory is there before the first operation changes a cache or the state of a sequence.
    XPCOM_TRY(AssignMemory());
    for (size_t n = 0, operand = 0; n < nodes_.size(); ++n) {
      const Node& node = nodes_[n];
      KernelTensorView src_views[HTP_MAX_OP_INPUTS]{};
      KernelTensorView dst_views[HTP_MAX_OP_OUTPUTS]{};

      for (size_t i = 0; i < node.srcs.size(); ++i) {
        // SetRows writes to its first input.
        const bool writable = node.desc.opcode == HTP_OP_SET_ROWS && i == 0u;
        XPCOM_TRY(MakeView(node.srcs[i].Get(), writable, operand_memory_[operand++], src_views[i]));
      }
      for (size_t i = 0; i < node.dsts.size(); ++i) {
        XPCOM_TRY(MakeView(node.dsts[i].Get(), true, operand_memory_[operand++], dst_views[i]));
      }

      FillUnused(n, &MemoryUse::first_use);
      const HtpStatus st = ExecuteHtpOp(node.desc,
                                        src_views,
                                        static_cast<uint32_t>(node.srcs.size()),
                                        dst_views,
                                        static_cast<uint32_t>(node.dsts.size()),
                                        pool_);
      if (st != HTP_STATUS_OK) {
        return xpcom::Result::ErrFailure;
      }
      FillUnused(n, &MemoryUse::last_use);
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats_.last_exec_usec = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    stats_.last_dsp_cycles = 0;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetProfileStats(GraphProfileStats* out_stats) const override {
    XPCOM_ENSURE_ARG_POINTER(out_stats);
    *out_stats = stats_;
    return xpcom::Result::Ok;
  }

 private:
  struct Node {
    HtpOpDesc desc{};
    std::vector<xpcom::ComPtr<ITensor>> srcs;
    std::vector<xpcom::ComPtr<ITensor>> dsts;
  };

 public:
  // Also for recurrent_graph.hpp.
  void RecordOp(HtpOpCode code,
                std::initializer_list<ITensor*> srcs,
                std::initializer_list<ITensor*> dsts,
                std::initializer_list<int32_t> params) {
    HtpOpDesc d{};
    d.opcode = static_cast<uint32_t>(code);
    size_t idx = 0;
    for (int32_t p : params) {
      if (idx < HTP_MAX_OP_PARAMS) d.params[idx++] = p;
    }
    RecordOpWithDesc(d, srcs, dsts);
  }

 private:
  void RecordOpWithDesc(const HtpOpDesc& d,
                        std::initializer_list<ITensor*> srcs,
                        std::initializer_list<ITensor*> dsts) {
    Node n;
    n.desc = d;
    for (ITensor* t : srcs) n.srcs.emplace_back(t);
    for (ITensor* t : dsts) n.dsts.emplace_back(t);
    nodes_.push_back(std::move(n));
    compiled_ = false;
  }

  // memory is that of the buffer, if the graph knows it.
  static xpcom::Result MakeView(ITensor* t, bool writable, uint8_t* memory, KernelTensorView& out) {
    TensorDesc desc{};
    XPCOM_TRY(t->GetDesc(&desc));
    if (memory == nullptr) {
      xpcom::ComPtr<IDeviceBuffer> buf;
      XPCOM_TRY(t->GetBuffer(buf.Put()));
      void* ptr = nullptr;
      XPCOM_TRY(writable ? buf->MapMutable(&ptr) : buf->MapReadOnly(&ptr));
      memory = static_cast<uint8_t*>(ptr);
    }
    out = KernelTensorView::FromDesc(memory != nullptr ? (memory + desc.byte_offset) : nullptr, desc);
    return xpcom::Result::Ok;
  }

  // Sets operand_memory_. Results that only this graph can read share memory, and the others get their own.
  xpcom::Result AssignMemory() noexcept {
    try {
      return PlanMemory();
    } catch (const std::exception&) {
      return xpcom::Result::ErrOutOfMemory;
    }
  }

  xpcom::Result PlanMemory() {
    constexpr size_t kNone = SIZE_MAX;
    struct Place {
      MemoryUse use;
      uint32_t n_tensors = 0;  // of the graph, on this buffer
      bool used = false;
      bool shared = true;
      uint8_t* memory = nullptr;
    };
    struct TensorUse {
      uint32_t n_references = 0;  // from the operations
      size_t result = SIZE_MAX;
    };
    std::vector<Place> results(results_.size());
    std::unordered_map<const IDeviceBuffer*, size_t> index_of;
    index_of.reserve(results_.size());
    for (size_t r = 0; r < results_.size(); ++r) {
      size_t byte_size = 0;
      XPCOM_TRY(results_[r]->GetByteSize(&byte_size));
      results[r].use.byte_size = byte_size;
      index_of.emplace(results_[r].Get(), r);
    }

    std::unordered_map<ITensor*, TensorUse> tensors;
    tensors.reserve(results_.size() * 2u);
    std::vector<size_t> operand_results;
    for (size_t n = 0; n < nodes_.size(); ++n) {
      for (const auto* list : {&nodes_[n].srcs, &nodes_[n].dsts}) {
        for (const auto& tensor : *list) {
          const auto [at, is_new] = tensors.try_emplace(tensor.Get());
          TensorUse& t = at->second;
          ++t.n_references;
          if (is_new) {
            xpcom::ComPtr<IDeviceBuffer> buffer;
            XPCOM_TRY(tensor->GetBuffer(buffer.Put()));
            if (const auto found = index_of.find(buffer.Get()); found != index_of.end()) {
              t.result = found->second;
              ++results[t.result].n_tensors;
            }
          }
          operand_results.push_back(t.result);
          if (t.result == kNone) continue;
          Place& r = results[t.result];
          if (!r.used) r.use.first_use = n;
          r.used = true;
          r.use.last_use = n;
        }
      }
    }
    // Nobody can get a tensor from a graph, so nobody can gain a reference after this.
    for (const auto& [tensor, t] : tensors) {
      if (t.result != kNone && CountReferences(tensor) != t.n_references) results[t.result].shared = false;
    }
    shared_.clear();
    std::vector<size_t> shared_results;
    for (size_t r = 0; r < results.size(); ++r) {
      if (!results[r].used) continue;
      if (results[r].shared && !results_[r]->IsExposed() &&
          CountReferences(results_[r].Get()) == results[r].n_tensors + 1u) {
        shared_.push_back(results[r].use);
        shared_results.push_back(r);
      } else {
        results[r].memory = results_[r]->Memory();
      }
    }
    const size_t byte_size = PlaceMemory(shared_);
    if (byte_size > arena_size_) {
      arena_.reset();
      arena_size_ = 0;
      arena_.reset(new uint8_t[byte_size]);
      arena_size_ = byte_size;
    }
    for (size_t i = 0; i < shared_.size(); ++i) results[shared_results[i]].memory = arena_.get() + shared_[i].offset;
    operand_memory_.resize(operand_results.size());
    for (size_t i = 0; i < operand_results.size(); ++i) {
      operand_memory_[i] = operand_results[i] != kNone ? results[operand_results[i]].memory : nullptr;
    }
    return xpcom::Result::Ok;
  }

  // For tests: fills shared memory with NaN before its first and after its last use. Errors in the plan, and operations
  // that do not write all of their result, then change what the graph computes.
  void FillUnused(size_t node, size_t MemoryUse::*when) noexcept {
    static const bool enabled = [] {
      const char* env = std::getenv("LITENPU_FILL_UNUSED_MEMORY");
      return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    if (!enabled) return;
    for (const MemoryUse& use : shared_) {
      if (use.*when == node && use.byte_size != 0u) std::memset(arena_.get() + use.offset, 0xff, use.byte_size);
    }
  }

  xpcom::ComPtr<INpuDevice> device_;
  ThreadPool* pool_ = nullptr;
  std::vector<Node> nodes_;
  std::vector<xpcom::ComPtr<CpuBuffer>> results_;  // the buffers from CreateResult
  // From AssignMemory:
  std::vector<MemoryUse> shared_;        // the places in the arena
  std::vector<uint8_t*> operand_memory_;  // for each input and output of each operation, or null for the buffer's own
  std::unique_ptr<uint8_t[]> arena_;
  size_t arena_size_ = 0;
  bool compiled_ = false;
  GraphProfileStats stats_{};
};

class CpuDevice final : public xpcom::Implements<CpuDevice, INpuDevice, IHostMemoryExt> {
 public:
  explicit CpuDevice(uint32_t num_threads = 0) : pool_(num_threads) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetDeviceInfo(DeviceInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    DeviceInfo info{};
    info.kind = BackendKind::Cpu;
    info.arch_version = 0;
    info.hvx_count = 0;
    info.hmx_count = 0;
    info.vtcm_size_bytes = 0;
    info.using_hardware_fastrpc = false;
    info.zero_copy_rpcmem = false;
    CopyCString(info.name, sizeof(info.name), "CPU Reference Fallback");
    CopyCString(info.dsp_domain, sizeof(info.dsp_domain), "host");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) AllocateBuffer(size_t byte_size,
                                                  uint32_t flags,
                                                  IDeviceBuffer** out_buffer) override {
    XPCOM_ENSURE_ARG_POINTER(out_buffer);
    *out_buffer = nullptr;
    try {
      auto buf = xpcom::MakeComAs<IDeviceBuffer, CpuBuffer>(byte_size, flags);
      *out_buffer = buf.Detach();
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateTensor(TensorDesc desc,
                                                IDeviceBuffer* backing_buffer,
                                                ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(backing_buffer);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    *out_tensor = nullptr;
    size_t buf_size = 0;
    XPCOM_TRY(backing_buffer->GetByteSize(&buf_size));
    const uint64_t need = desc.ByteSize();
    if (desc.byte_offset > buf_size || need > buf_size - desc.byte_offset) {
      return xpcom::Result::ErrOutOfRange;
    }
    auto t = xpcom::MakeComAs<ITensor, CpuTensor>(desc, xpcom::ComPtr<IDeviceBuffer>(backing_buffer));
    *out_tensor = t.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateGraph(IComputeGraph** out_graph) override {
    XPCOM_ENSURE_ARG_POINTER(out_graph);
    *out_graph = nullptr;
    auto g = xpcom::MakeComAs<IComputeGraph, CpuComputeGraph>(
        xpcom::ComPtr<INpuDevice>(this), &pool_);
    *out_graph = g.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Synchronize() override { return xpcom::Result::Ok; }

  // ---- IHostMemoryExt ----

  XPCOM_METHOD_IMPL(xpcom::Result) WrapMemory(xpcom::IBuffer* memory,
                                              WrapMemoryParams* params,
                                              IDeviceBuffer** out_buffer) override {
    XPCOM_ENSURE_ARG_POINTER(out_buffer);
    *out_buffer = nullptr;
    XPCOM_ENSURE_ARG_POINTER(memory);
    XPCOM_ENSURE_ARG_POINTER(params);
    if (params->struct_size < sizeof(uint32_t)) return xpcom::Result::ErrInvalidArg;
    WrapMemoryParams p{};
    std::memcpy(&p, params, std::min<size_t>(params->struct_size, sizeof(p)));
    const uint64_t available = memory->Size();
    if (p.byte_offset > available || p.byte_size > available - p.byte_offset) return xpcom::Result::ErrOutOfRange;
    if (memory->Data() == nullptr) return xpcom::Result::ErrInvalidArg;
    try {
      auto buf = xpcom::MakeComAs<IDeviceBuffer, CpuWrappedBuffer>(
          xpcom::ComPtr<xpcom::IBuffer>(memory), memory->Data() + static_cast<size_t>(p.byte_offset),
          static_cast<size_t>(p.byte_size), p.flags);
      *out_buffer = buf.Detach();
      return xpcom::Result::Ok;
    } catch (const std::bad_alloc&) {
      return xpcom::Result::ErrOutOfMemory;
    }
  }

 private:
  ThreadPool pool_;
};

class CpuBackend final : public xpcom::Implements<CpuBackend, INpuBackend, IQnnBackend> {
 public:
  XPCOM_METHOD_IMPL(xpcom::Result) GetBackendInfo(BackendInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    BackendInfo info{};
    info.kind = BackendKind::Cpu;
    info.abi_version = kAbiVersion;
    info.hardware_available = true;
    info.simulator_available = true;
    CopyCString(info.name, sizeof(info.name), "litenpu-cpu");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateDevice(DeviceConfig config,
                                                INpuDevice** out_device) override {
    XPCOM_ENSURE_ARG_POINTER(out_device);
    *out_device = nullptr;
    auto dev = xpcom::MakeComAs<INpuDevice, CpuDevice>(config.hvx_threads);
    *out_device = dev.Detach();
    return xpcom::Result::Ok;
  }

  // ---- IQnnBackend ----

  XPCOM_METHOD_IMPL(xpcom::Result) RegisterOpPackage(IOpPackage* package) override {
    return qnn_mgr_.RegisterOpPackage(package);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LoadOpPackagePlugin(xpcom::StringView library_path,
                                                       xpcom::StringView contract_id) override {
    return qnn_mgr_.LoadOpPackagePlugin(library_path, contract_id);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetOpPackageCount(uint32_t* out_value) const override {
    return qnn_mgr_.GetOpPackageCount(out_value);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetOpPackageAt(uint32_t index,
                                                  IOpPackage** out_package) const override {
    return qnn_mgr_.GetOpPackageAt(index, out_package);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateProfile(QnnProfileLevel level,
                                                 IQnnProfile** out_profile) override {
    return qnn_mgr_.CreateProfile(level, out_profile);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateContext(INpuDevice* device,
                                                 QnnContextConfig config,
                                                 IQnnContext** out_context) override {
    return qnn_mgr_.CreateContext(device, config, out_context);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateContextFromBinary(INpuDevice* device,
                                                           QnnContextConfig config,
                                                           xpcom::ByteSlice binary,
                                                           IQnnContext** out_context) override {
    return qnn_mgr_.CreateContextFromBinary(device, config, binary, out_context);
  }

 private:
  qnn::QnnBackendManager qnn_mgr_;
};

}  // namespace

xpcom::Result CreateCpuBackend(INpuBackend** out) noexcept {
  XPCOM_ENSURE_ARG_POINTER(out);
  *out = nullptr;
  try {
    auto b = xpcom::MakeCom<CpuBackend>();
    return b->QueryInterface(xpcom::InterfaceId<INpuBackend>(), reinterpret_cast<void**>(out));
  } catch (const std::bad_alloc&) {
    return xpcom::Result::ErrOutOfMemory;
  }
}

}  // namespace litenpu::core
