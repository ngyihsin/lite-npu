#include "core/internal_factories.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <vector>

#include "core/cpu_kernels.hpp"
#include "core/biased_attention_graph.hpp"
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

class CpuBuffer final : public xpcom::Implements<CpuBuffer, IDeviceBuffer> {
 public:
  CpuBuffer(size_t byte_size, uint32_t flags)
      : data_(byte_size, 0), flags_(flags | kBufferHostVisible) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetByteSize(size_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = data_.size();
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
    if (offset > data_.size() || data.length > data_.size() - offset) {
      return xpcom::Result::ErrOutOfRange;
    }
    if (data.length > 0 && data.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (data.length > 0) {
      std::memcpy(data_.data() + offset, data.data, data.length);
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Read(size_t offset,
                                        xpcom::MutableByteSlice out_data) const override {
    if (offset > data_.size() || out_data.length > data_.size() - offset) {
      return xpcom::Result::ErrOutOfRange;
    }
    if (out_data.length > 0 && out_data.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (out_data.length > 0) {
      std::memcpy(out_data.data, data_.data() + offset, out_data.length);
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapReadOnly(void** out_ptr) const override {
    XPCOM_ENSURE_ARG_POINTER(out_ptr);
    *out_ptr = data_.empty() ? nullptr : const_cast<uint8_t*>(data_.data());
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapMutable(void** out_ptr) override {
    XPCOM_ENSURE_ARG_POINTER(out_ptr);
    *out_ptr = data_.empty() ? nullptr : data_.data();
    return xpcom::Result::Ok;
  }

  uint8_t* RawPtr() noexcept { return data_.empty() ? nullptr : data_.data(); }

 private:
  std::vector<uint8_t> data_;
  uint32_t flags_;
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
    RecordOp(HTP_OP_MUL, {a, b}, {*out_tensor}, {});
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Scale(ITensor* a, float factor, ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(a);
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    TensorDesc ad{};
    XPCOM_TRY(a->GetDesc(&ad));
    TensorDesc od = TensorDesc::Make(DataType::F32, ad.rank, ad.ne[0], ad.ne[1], ad.ne[2], ad.ne[3]);
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(TensorDesc::Make2D(DataType::I32, p.n_selected, sd.ne[1]), ids.Put()));
    XPCOM_TRY(CreateNodeTensor(TensorDesc::Make2D(DataType::F32, p.n_selected, sd.ne[1]), weights.Put()));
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
    XPCOM_TRY(CreateNodeTensor(TensorDesc::Make(DataType::F32, 3, wd.ne[1], id.ne[0], id.ne[1], 1), out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(TensorDesc::Make2D(DataType::F32, xd.ne[0], xd.ne[2]), out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(TensorDesc::Make(DataType::F32, xd.rank, count, xd.ne[1], xd.ne[2], xd.ne[3]), out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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
    XPCOM_TRY(CreateNodeTensor(od, out_tensor));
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

    for (const auto& node : nodes_) {
      KernelTensorView src_views[HTP_MAX_OP_INPUTS]{};
      KernelTensorView dst_views[HTP_MAX_OP_OUTPUTS]{};

      for (size_t i = 0; i < node.srcs.size(); ++i) {
        // SetRows writes to its first input.
        const bool writable = node.desc.opcode == HTP_OP_SET_ROWS && i == 0u;
        XPCOM_TRY(MakeView(node.srcs[i].Get(), writable, src_views[i]));
      }
      for (size_t i = 0; i < node.dsts.size(); ++i) {
        XPCOM_TRY(MakeView(node.dsts[i].Get(), true, dst_views[i]));
      }

      const HtpStatus st = ExecuteHtpOp(node.desc,
                                        src_views,
                                        static_cast<uint32_t>(node.srcs.size()),
                                        dst_views,
                                        static_cast<uint32_t>(node.dsts.size()),
                                        pool_);
      if (st != HTP_STATUS_OK) {
        return xpcom::Result::ErrFailure;
      }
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

  static xpcom::Result MakeView(ITensor* t, bool writable, KernelTensorView& out) {
    TensorDesc desc{};
    XPCOM_TRY(t->GetDesc(&desc));
    xpcom::ComPtr<IDeviceBuffer> buf;
    XPCOM_TRY(t->GetBuffer(buf.Put()));
    void* ptr = nullptr;
    XPCOM_TRY(writable ? buf->MapMutable(&ptr) : buf->MapReadOnly(&ptr));
    auto* base = static_cast<uint8_t*>(ptr);
    out = KernelTensorView::FromDesc(base != nullptr ? (base + desc.byte_offset) : nullptr, desc);
    return xpcom::Result::Ok;
  }

  xpcom::ComPtr<INpuDevice> device_;
  ThreadPool* pool_ = nullptr;
  std::vector<Node> nodes_;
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
