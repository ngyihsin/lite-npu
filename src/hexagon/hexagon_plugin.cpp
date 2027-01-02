#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#include "core/cpu_kernels.hpp"
#include "core/biased_attention_graph.hpp"
#include "core/recurrent_graph.hpp"
#include "core/result_memory.hpp"
#include "hexagon/fastrpc_driver.hpp"
#include "hexagon/htp_simulator.hpp"
#include "litenpu.hpp"
#include "litenpu/abi_types.hpp"
#include "litenpu/htp_protocol.h"
#include "qnn/qnn_engine.hpp"
#include "xpcom/component_manager.hpp"
#include "xpcom/implements.hpp"

namespace {

using namespace litenpu;

void CopyCString(char* dst, size_t dst_size, const char* src) noexcept {
  if (dst_size == 0) return;
  const size_t len = (src != nullptr) ? std::strlen(src) : 0;
  const size_t n = (len < dst_size - 1) ? len : (dst_size - 1);
  if (n > 0) {
    std::memcpy(dst, src, n);
  }
  dst[n] = '\0';
}

struct HexagonSession {
  hexagon::FastRpcDriver fastrpc;
  hexagon::HtpSimulator simulator;
  bool use_hardware = false;

  uint32_t arch_version = 79u;
  uint32_t hvx_count = 8u;
  uint32_t hmx_count = 1u;
  uint64_t vtcm_size_bytes = 8ull * 1024ull * 1024ull;

  std::atomic<HexagonPowerMode> power_mode{HexagonPowerMode::Burst};
  std::atomic<bool> enable_fusion{true};
  std::atomic<bool> enable_weight_tiling{true};
  std::atomic<bool> enable_hmx{true};

  std::atomic<uint64_t> next_seq{1};
  std::atomic<uint64_t> rpcmem_allocated_bytes{0};
  std::atomic<uint64_t> rpcmem_pinned_buffers{0};
  std::atomic<uint64_t> total_opbatches{0};
  std::atomic<uint64_t> total_ops_executed{0};
  std::atomic<uint64_t> total_ops_fused{0};
  std::atomic<uint64_t> total_hmx_ops{0};
  std::atomic<uint64_t> total_hvx_ops{0};
  std::atomic<uint64_t> total_dsp_cycles{0};

  std::mutex submit_mutex;

  void* AllocRpcMem(size_t size, int32_t* out_fd) {
    const size_t alloc_size = (size > 0) ? size : 64u;
    void* ptr = nullptr;
    int32_t fd = -1;
    if (use_hardware) {
      ptr = fastrpc.RpcMemAlloc(alloc_size, &fd);
      if (ptr != nullptr && fd >= 0) {
        (void)fastrpc.MapBuffer(fd, ptr, alloc_size);
      }
    } else {
      ptr = simulator.AllocRpcMem(alloc_size, &fd);
    }
    if (ptr != nullptr) {
      rpcmem_allocated_bytes.fetch_add(alloc_size, std::memory_order_relaxed);
      rpcmem_pinned_buffers.fetch_add(1, std::memory_order_relaxed);
    }
    if (out_fd != nullptr) {
      *out_fd = fd;
    }
    return ptr;
  }

  void FreeRpcMem(void* ptr, size_t size, int32_t fd) {
    if (ptr == nullptr) return;
    const size_t alloc_size = (size > 0) ? size : 64u;
    if (use_hardware) {
      if (fd >= 0) {
        fastrpc.UnmapBuffer(fd, ptr, alloc_size);
      }
      fastrpc.RpcMemFree(ptr);
    } else {
      simulator.FreeRpcMem(ptr);
    }
    rpcmem_allocated_bytes.fetch_sub(alloc_size, std::memory_order_relaxed);
    rpcmem_pinned_buffers.fetch_sub(1, std::memory_order_relaxed);
  }

  HtpStatus SubmitBatch(const HtpOpBatchReq& req,
                        int32_t cmd_fd,
                        void* cmd_ptr,
                        size_t cmd_size,
                        uint32_t fused_count,
                        HtpOpBatchRsp& out_rsp) {
    std::lock_guard<std::mutex> lock(submit_mutex);
    HtpStatus status = HTP_STATUS_INTERNAL_ERR;
    if (use_hardware) {
      if (fastrpc.SubmitOpBatch(req, cmd_fd, cmd_ptr, cmd_size, out_rsp)) {
        status = static_cast<HtpStatus>(out_rsp.status);
      }
    } else {
      status = simulator.ProcessOpBatch(req,
                                        cmd_ptr,
                                        cmd_size,
                                        power_mode.load(std::memory_order_relaxed),
                                        enable_hmx.load(std::memory_order_relaxed),
                                        out_rsp);
    }

    if (status == HTP_STATUS_OK) {
      total_opbatches.fetch_add(1, std::memory_order_relaxed);
      total_ops_executed.fetch_add(req.n_ops, std::memory_order_relaxed);
      total_ops_fused.fetch_add(fused_count, std::memory_order_relaxed);
      total_dsp_cycles.fetch_add(out_rsp.total_cycles, std::memory_order_relaxed);

      const size_t prof_offset =
          static_cast<size_t>(req.n_bufs) * sizeof(HtpBufDesc) +
          static_cast<size_t>(req.n_tensors) * sizeof(HtpTensorDesc) +
          static_cast<size_t>(req.n_ops) * sizeof(HtpOpDesc);
      const size_t prof_bytes = static_cast<size_t>(req.n_ops) * sizeof(HtpProfDesc);
      if (cmd_ptr != nullptr && prof_offset + prof_bytes <= cmd_size) {
        const auto* profs =
            reinterpret_cast<const HtpProfDesc*>(static_cast<const uint8_t*>(cmd_ptr) + prof_offset);
        uint64_t hmx_ops = 0;
        uint64_t hvx_ops = 0;
        for (uint32_t i = 0; i < req.n_ops; ++i) {
          hmx_ops += profs[i].used_hmx;
          hvx_ops += profs[i].used_hvx;
        }
        total_hmx_ops.fetch_add(hmx_ops, std::memory_order_relaxed);
        total_hvx_ops.fetch_add(hvx_ops, std::memory_order_relaxed);
      }
    }
    return status;
  }

  ~HexagonSession() {
    if (use_hardware) {
      fastrpc.Close();
    }
  }
};

class HexagonBuffer final : public xpcom::Implements<HexagonBuffer, IDeviceBuffer> {
 public:
  // Allocates nothing yet: that is done by the first call of Memory, or when someone writes or maps the buffer.
  HexagonBuffer(std::shared_ptr<HexagonSession> session, size_t byte_size, uint32_t flags)
      : session_(std::move(session)),
        byte_size_(byte_size),
        flags_(flags | kBufferZeroCopyRpcMem | kBufferHostVisible) {}

  ~HexagonBuffer() override {
    if (void* memory = memory_.load(std::memory_order_acquire)) session_->FreeRpcMem(memory, byte_size_, fd_);
  }

  // For the graph. The memory of this buffer, or null if there is not enough.
  void* Memory() const {
    void* memory = memory_.load(std::memory_order_acquire);
    if (memory != nullptr) return memory;
    const std::lock_guard<std::mutex> lock(mutex_);
    memory = memory_.load(std::memory_order_relaxed);
    if (memory == nullptr) {
      memory = session_->AllocRpcMem(byte_size_, &fd_);
      memory_.store(memory, std::memory_order_release);
    }
    return memory;
  }
  // For the graph, after Memory.
  int32_t Fd() const noexcept { return fd_; }
  // For the graph. True if someone may have a pointer or a descriptor of the memory, or has written to it.
  bool IsExposed() const noexcept { return exposed_.load(std::memory_order_acquire); }

  XPCOM_METHOD_IMPL(xpcom::Result) GetByteSize(size_t* out_value) const override {
    XPCOM_ENSURE_ARG_POINTER(out_value);
    *out_value = byte_size_;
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
    void* memory = nullptr;
    XPCOM_TRY(Map(&memory));
    *out_value = fd_;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Write(size_t offset, xpcom::ByteSlice data) override {
    if (offset > byte_size_ || data.length > byte_size_ - offset) {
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
    if (offset > byte_size_ || out_data.length > byte_size_ - offset) {
      return xpcom::Result::ErrOutOfRange;
    }
    if (out_data.length > 0 && out_data.data == nullptr) {
      return xpcom::Result::ErrInvalidArg;
    }
    if (out_data.length > 0) {
      const void* memory = memory_.load(std::memory_order_acquire);
      if (memory != nullptr) {
        std::memcpy(out_data.data, static_cast<const uint8_t*>(memory) + offset, out_data.length);
      } else {
        std::memset(out_data.data, 0, out_data.length);
      }
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) MapReadOnly(void** out_ptr) const override { return Map(out_ptr); }
  XPCOM_METHOD_IMPL(xpcom::Result) MapMutable(void** out_ptr) override { return Map(out_ptr); }

 private:
  xpcom::Result Map(void** out_ptr) const {
    XPCOM_ENSURE_ARG_POINTER(out_ptr);
    *out_ptr = Memory();
    if (*out_ptr == nullptr) return xpcom::Result::ErrOutOfMemory;
    exposed_.store(true, std::memory_order_release);
    return xpcom::Result::Ok;
  }

  std::shared_ptr<HexagonSession> session_;
  size_t byte_size_ = 0;
  uint32_t flags_ = 0;
  mutable std::mutex mutex_;  // for the allocation
  mutable std::atomic<void*> memory_{nullptr};
  mutable int32_t fd_ = -1;
  mutable std::atomic<bool> exposed_{false};
};

class HexagonTensor final : public xpcom::Implements<HexagonTensor, ITensor> {
 public:
  HexagonTensor(TensorDesc desc, xpcom::ComPtr<IDeviceBuffer> buf)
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

 private:
  TensorDesc desc_;
  xpcom::ComPtr<IDeviceBuffer> buffer_;
};

class HexagonComputeGraph final
    : public xpcom::Implements<HexagonComputeGraph, IComputeGraph, IRoPEFreqExt, IAttentionExt, IBatchGraphExt, IEncoderGraphExt,
                               IDecoderGraphExt, IUnaryGraphExt, IExpertGraphExt, IRowGraphExt,
                               IRecurrentGraphExt, IBiasedAttentionExt> {
 public:
  HexagonComputeGraph(xpcom::ComPtr<INpuDevice> device,
                      std::shared_ptr<HexagonSession> session)
      : device_(std::move(device)), session_(std::move(session)) {}

  ~HexagonComputeGraph() override {
    ReleaseCmdBuffer();
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateNodeTensor(TensorDesc desc,
                                                    ITensor** out_tensor) override {
    XPCOM_ENSURE_ARG_POINTER(out_tensor);
    *out_tensor = nullptr;
    xpcom::ComPtr<IDeviceBuffer> buf;
    XPCOM_TRY(device_->AllocateBuffer(
        static_cast<size_t>(desc.ByteSize()), kBufferZeroCopyRpcMem, buf.Put()));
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
      auto buffer = xpcom::MakeCom<HexagonBuffer>(session_, static_cast<size_t>(byte_size), kBufferNone);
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
    desc.params[0] = core::PackFloatParam(factor);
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
    desc.params[0] = core::PackFloatParam(eps);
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
    desc.params[0] = core::PackFloatParam(eps);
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
    desc.params[2] = core::PackFloatParam(p.scale);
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
    return core::AddCausalConv(*this, x, kernel, state, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SelectiveScan(ITensor* x,
                                                 ITensor* step,
                                                 ITensor* a,
                                                 ITensor* b,
                                                 ITensor* c,
                                                 SequenceStateParams* state,
                                                 ITensor** out_tensor) override {
    return core::AddSelectiveScan(*this, x, step, a, b, c, state, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Rwkv7Scan(ITensor* r,
                                             ITensor* w,
                                             ITensor* k,
                                             ITensor* v,
                                             ITensor* a,
                                             ITensor* b,
                                             SequenceStateParams* state,
                                             ITensor** out_tensor) override {
    return core::AddRwkv7Scan(*this, r, w, k, v, a, b, state, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SumRows(ITensor* x, ITensor** out_tensor) override {
    return core::AddSumRows(*this, x, out_tensor);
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
    desc.params[0] = core::PackFloatParam(lowest);
    desc.params[1] = core::PackFloatParam(highest);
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
    desc.params[1] = core::PackFloatParam(params.freq_base);
    desc.params[2] = core::PackFloatParam(params.freq_scale);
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
    desc.params[1] = core::PackFloatParam(params.freq_base);
    desc.params[2] = core::PackFloatParam(params.freq_scale);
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
    desc.params[2] = core::PackFloatParam(p.scale);
    desc.params[3] = static_cast<int32_t>(p.causal);
    desc.params[4] = static_cast<int32_t>(std::min<uint32_t>(p.window, INT32_MAX));
    desc.params[5] = core::PackFloatParam(p.soft_cap);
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
    desc.params[0] = core::PackFloatParam(p.scale);
    desc.params[1] = core::PackFloatParam(p.soft_cap);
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
    return core::AddFlashAttentionAlibi(*this, q, k_cache, v_cache, runs, rows, positions, params, out_tensor);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Compile() override {
    try {
      return FuseNodes();
    } catch (const std::exception&) {
      return xpcom::Result::ErrOutOfMemory;
    }
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Compute() override {
    if (!compiled_) {
      XPCOM_TRY(Compile());
    }
    if (!placed_) {
      XPCOM_TRY(PlaceTensors());
    }
    if (shared_memory_ && core::FillsUnusedMemory()) std::memset(shared_memory_->Memory(), 0xff, shared_size_);

    HtpOpBatchReq req{};
    req.seq = session_->next_seq.fetch_add(1, std::memory_order_relaxed);
    req.n_bufs = static_cast<uint32_t>(compiled_bufs_.size());
    req.n_tensors = static_cast<uint32_t>(compiled_tensors_.size());
    req.n_ops = static_cast<uint32_t>(compiled_ops_.size());
    req.profiler_mode = HTP_PROF_BASIC;

    HtpOpBatchRsp rsp{};
    const auto t0 = std::chrono::steady_clock::now();
    HtpStatus st = HTP_STATUS_INTERNAL_ERR;
    try {
      st = session_->SubmitBatch(req, cmd_buf_fd_, cmd_buf_ptr_, cmd_buf_size_, stats_.fused_node_count, rsp);
    } catch (const std::bad_alloc&) {  // from the simulator, before the first operation
      return xpcom::Result::ErrOutOfMemory;
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (st != HTP_STATUS_OK) {
      return xpcom::Result::ErrFailure;
    }

    stats_.last_dsp_cycles = rsp.total_cycles;
    stats_.last_exec_usec = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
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

  static ITensor* OtherInput(const Node& node, const ITensor* input) {
    return node.srcs[node.srcs[0].Get() == input ? 1u : 0u].Get();
  }

  // True if all values of a tensor follow each other, as F32.
  static bool IsPlainF32(const TensorDesc& d) {
    const TensorDesc plain = TensorDesc::Make(DataType::F32, d.rank, d.ne[0], d.ne[1], d.ne[2], d.ne[3]);
    return d.dtype == DataType::F32 && std::equal(plain.nb, plain.nb + 4, d.nb);
  }
  static bool HasSameShape(const TensorDesc& a, const TensorDesc& b) { return std::equal(a.ne, a.ne + 4, b.ne); }

  // Mul takes its shape from the first input and repeats the second one, but the fused operations do not. They write as
  // much as x has, read one row of gamma, and read as much of up as they write.
  static bool CanFuseNorm(ITensor* x, ITensor* gamma, ITensor* out) {
    TensorDesc xd{}, gd{}, od{};
    return xpcom::Succeeded(x->GetDesc(&xd)) && xpcom::Succeeded(gamma->GetDesc(&gd)) &&
           xpcom::Succeeded(out->GetDesc(&od)) && IsPlainF32(gd) && gd.ne[0] == xd.ne[0] &&
           gd.ElementCount() == gd.ne[0] && HasSameShape(xd, od);
  }
  static bool CanFuseSwiGlu(ITensor* gate, ITensor* up, ITensor* out) {
    TensorDesc gd{}, ud{}, od{};
    return xpcom::Succeeded(gate->GetDesc(&gd)) && xpcom::Succeeded(up->GetDesc(&ud)) &&
           xpcom::Succeeded(out->GetDesc(&od)) && IsPlainF32(gd) && IsPlainF32(ud) && HasSameShape(gd, ud) &&
           HasSameShape(gd, od);
  }

  // Sets lowered_.
  xpcom::Result FuseNodes() {
    const bool do_fuse = session_->enable_fusion.load(std::memory_order_relaxed);
    do_tile_ = session_->enable_weight_tiling.load(std::memory_order_relaxed);
    const bool do_hmx = session_->enable_hmx.load(std::memory_order_relaxed);

    // A result between two operations can only go if nothing else uses it: also not through another tensor on the same
    // buffer, or as the state of a recurrent operation, which is an output.
    std::unordered_map<IDeviceBuffer*, uint32_t> use_count;
    for (const auto& node : nodes_) {
      for (const auto* operands : {&node.srcs, &node.dsts}) {
        for (const auto& t : *operands) {
          xpcom::ComPtr<IDeviceBuffer> buffer;
          XPCOM_TRY(t->GetBuffer(buffer.Put()));
          ++use_count[buffer.Get()];
        }
      }
    }
    auto only_between = [&](ITensor* t) {
      xpcom::ComPtr<IDeviceBuffer> buffer;
      return xpcom::Succeeded(t->GetBuffer(buffer.Put())) && use_count[buffer.Get()] == 2u;
    };

    // Fusion lowering pass (mirrors ggml-hexagon htp-fusion.cpp).
    std::vector<Node> lowered;
    lowered.reserve(nodes_.size());
    uint32_t fused_count = 0;

    for (size_t i = 0; i < nodes_.size(); ++i) {
      const Node& cur = nodes_[i];
      if (do_fuse && i + 1 < nodes_.size()) {
        const Node& nxt = nodes_[i + 1];

        // Fuse RmsNorm(x, eps)->t + Mul(t, gamma)->y  ==>  RMS_NORM_MUL(x, gamma, eps)->y
        if (cur.desc.opcode == HTP_OP_RMS_NORM && nxt.desc.opcode == HTP_OP_MUL &&
            cur.dsts.size() == 1 && nxt.srcs.size() == 2 && nxt.dsts.size() == 1) {
          ITensor* mid = cur.dsts[0].Get();
          if (only_between(mid) && (nxt.srcs[0].Get() == mid || nxt.srcs[1].Get() == mid) &&
              CanFuseNorm(cur.srcs[0].Get(), OtherInput(nxt, mid), nxt.dsts[0].Get())) {
            ITensor* gamma = OtherInput(nxt, mid);
            Node fused;
            fused.desc = cur.desc;
            fused.desc.opcode = HTP_OP_RMS_NORM_MUL;
            fused.desc.flags |= HTP_OPFLAG_FUSED | HTP_OPFLAG_USE_HVX;
            fused.srcs.push_back(cur.srcs[0]);
            fused.srcs.emplace_back(gamma);
            fused.dsts.push_back(nxt.dsts[0]);
            lowered.push_back(std::move(fused));
            ++fused_count;
            ++i;
            continue;
          }
        }

        // Fuse SiLU(gate)->t + Mul(t, up)->y  ==>  GLU_SWIGLU(gate, up)->y
        if (cur.desc.opcode == HTP_OP_UNARY_SILU && nxt.desc.opcode == HTP_OP_MUL &&
            cur.dsts.size() == 1 && nxt.srcs.size() == 2 && nxt.dsts.size() == 1) {
          ITensor* mid = cur.dsts[0].Get();
          if (only_between(mid) && (nxt.srcs[0].Get() == mid || nxt.srcs[1].Get() == mid) &&
              CanFuseSwiGlu(cur.srcs[0].Get(), OtherInput(nxt, mid), nxt.dsts[0].Get())) {
            ITensor* up = OtherInput(nxt, mid);
            Node fused;
            fused.desc.opcode = HTP_OP_GLU_SWIGLU;
            fused.desc.flags |= HTP_OPFLAG_FUSED | HTP_OPFLAG_USE_HVX;
            fused.srcs.push_back(cur.srcs[0]);
            fused.srcs.emplace_back(up);
            fused.dsts.push_back(nxt.dsts[0]);
            lowered.push_back(std::move(fused));
            ++fused_count;
            ++i;
            continue;
          }
        }
      }

      Node copy = cur;
      if (do_hmx &&
          (copy.desc.opcode == HTP_OP_MUL_MAT || copy.desc.opcode == HTP_OP_MUL_MAT_ID ||
           copy.desc.opcode == HTP_OP_FLASH_ATTN ||
           copy.desc.opcode == HTP_OP_FLASH_ATTN_RUNS || copy.desc.opcode == HTP_OP_FLASH_ATTN_ALIBI)) {
        copy.desc.flags |= HTP_OPFLAG_USE_HMX;
      } else if (copy.desc.opcode != HTP_OP_NOP) {
        copy.desc.flags |= HTP_OPFLAG_USE_HVX;
      }
      lowered.push_back(std::move(copy));
    }

    stats_.raw_node_count = static_cast<uint32_t>(nodes_.size());
    stats_.compiled_op_count = static_cast<uint32_t>(lowered.size());
    stats_.fused_node_count = fused_count;
    lowered_ = std::move(lowered);
    placed_ = false;
    compiled_ = true;
    return xpcom::Result::Ok;
  }

  // Gives the results their memory, and writes the command buffer. Results that only this graph can read share memory.
  // Not in Compile, because the application often still has the tensors then. Once is enough: nobody can get a tensor
  // from a graph, so nobody can gain a reference later.
  xpcom::Result PlaceTensors() noexcept {
    try {
      XPCOM_TRY(BuildTables());
      XPCOM_TRY(WriteCmdBuffer());
    } catch (const std::exception&) {
      return xpcom::Result::ErrOutOfMemory;
    }
    placed_ = true;
    return xpcom::Result::Ok;
  }

  xpcom::Result BuildTables() {
    compiled_bufs_.clear();
    compiled_tensors_.clear();
    compiled_ops_.clear();
    other_buffers_.clear();

    core::ResultPlan plan;
    XPCOM_TRY(core::PlanResults(lowered_, nodes_, results_, plan));
    if (plan.shared_size > shared_size_) {
      shared_memory_ = nullptr;
      shared_size_ = 0;
      auto memory = xpcom::MakeCom<HexagonBuffer>(session_, plan.shared_size, kBufferNone);
      if (memory->Memory() == nullptr) return xpcom::Result::ErrOutOfMemory;
      shared_memory_ = std::move(memory);
      shared_size_ = plan.shared_size;
    }

    // Deduplicated HtpBufDesc[] and HtpTensorDesc[] tables.
    std::unordered_map<IDeviceBuffer*, uint16_t> buf_map;
    std::unordered_map<ITensor*, uint16_t> tensor_map;

    auto add_buffer = [&](IDeviceBuffer* key, void* memory, size_t size, uint32_t flags, int32_t fd, uint16_t& out) {
      if (compiled_bufs_.size() > UINT16_MAX) return xpcom::Result::ErrOutOfRange;
      HtpBufDesc bd{};
      bd.base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(memory));
      bd.size = static_cast<uint64_t>(size);
      bd.flags = (flags & kBufferWeights) ? HTP_BUF_WEIGHTS : HTP_BUF_NONE;
      bd.fd = fd;
      out = static_cast<uint16_t>(compiled_bufs_.size());
      compiled_bufs_.push_back(bd);
      buf_map[key] = out;
      return xpcom::Result::Ok;
    };

    // result is the index in results_, or kNone.
    auto register_tensor = [&](ITensor* t, size_t result, uint16_t& out_ti) -> xpcom::Result {
      auto it = tensor_map.find(t);
      if (it != tensor_map.end()) {
        out_ti = it->second;
        return xpcom::Result::Ok;
      }
      if (compiled_tensors_.size() >= HTP_INVALID_TENSOR_INDEX) {
        return xpcom::Result::ErrOutOfRange;
      }

      TensorDesc td{};
      XPCOM_TRY(t->GetDesc(&td));
      xpcom::ComPtr<IDeviceBuffer> buf;
      HexagonBuffer* own = nullptr;  // without MapMutable, which would mark it as used by someone else
      uint64_t offset = td.byte_offset;
      if (result == core::ResultPlan::kNone) {
        XPCOM_TRY(t->GetBuffer(buf.Put()));
        other_buffers_.push_back(buf);
      } else if (plan.results[result].shared) {
        own = shared_memory_.Get();
        offset += plan.results[result].use.offset;
      } else {
        own = results_[result].Get();
      }

      uint16_t bi = 0;
      IDeviceBuffer* key = own != nullptr ? own : buf.Get();
      auto bit = buf_map.find(key);
      if (bit != buf_map.end()) {
        bi = bit->second;
      } else {
        size_t bsize = 0;
        uint32_t bflags = 0;
        int32_t fd = -1;
        void* ptr = nullptr;
        XPCOM_TRY(key->GetByteSize(&bsize));
        XPCOM_TRY(key->GetFlags(&bflags));
        if (own != nullptr) {
          ptr = own->Memory();
          if (ptr == nullptr) return xpcom::Result::ErrOutOfMemory;
          fd = own->Fd();
        } else {
          XPCOM_TRY(key->GetDmaFd(&fd));
          XPCOM_TRY(key->MapMutable(&ptr));
        }
        XPCOM_TRY(add_buffer(key, ptr, bsize, bflags, fd, bi));
      }

      HtpTensorDesc htd{};
      htd.data_offset = offset;
      htd.size_bytes = static_cast<uint32_t>(td.ByteSize());
      htd.flags = td.flags;
      if (do_tile_ && (td.flags & HTP_TENSOR_WEIGHT) != 0) {
        htd.flags |= HTP_TENSOR_TILED;
      }
      htd.type = static_cast<uint32_t>(td.dtype);
      htd.buf_index = bi;
      htd.tensor_index = static_cast<uint16_t>(compiled_tensors_.size());
      for (int d = 0; d < 4; ++d) {
        htd.ne[d] = static_cast<uint32_t>(td.ne[d]);
        htd.nb[d] = static_cast<uint32_t>(td.nb[d]);
      }

      out_ti = htd.tensor_index;
      compiled_tensors_.push_back(htd);
      tensor_map[t] = out_ti;
      return xpcom::Result::Ok;
    };

    size_t operand = 0;
    for (const auto& node : lowered_) {
      HtpOpDesc op = node.desc;
      for (size_t s = 0; s < HTP_MAX_OP_INPUTS; ++s) op.src[s] = HTP_INVALID_TENSOR_INDEX;
      for (size_t d = 0; d < HTP_MAX_OP_OUTPUTS; ++d) op.dst[d] = HTP_INVALID_TENSOR_INDEX;

      for (size_t s = 0; s < node.srcs.size() && s < HTP_MAX_OP_INPUTS; ++s) {
        XPCOM_TRY(register_tensor(node.srcs[s].Get(), plan.operands[operand + s], op.src[s]));
      }
      operand += node.srcs.size();
      for (size_t d = 0; d < node.dsts.size() && d < HTP_MAX_OP_OUTPUTS; ++d) {
        XPCOM_TRY(register_tensor(node.dsts[d].Get(), plan.operands[operand + d], op.dst[d]));
        compiled_tensors_[op.dst[d]].flags |= HTP_TENSOR_OUTPUT;
      }
      operand += node.dsts.size();
      compiled_ops_.push_back(op);
    }
    return xpcom::Result::Ok;
  }

  xpcom::Result WriteCmdBuffer() {
    ReleaseCmdBuffer();
    // Serialize into a single rpcmem command buffer for zero-copy dspqueue submission.
    const size_t b_bytes = compiled_bufs_.size() * sizeof(HtpBufDesc);
    const size_t t_bytes = compiled_tensors_.size() * sizeof(HtpTensorDesc);
    const size_t o_bytes = compiled_ops_.size() * sizeof(HtpOpDesc);
    const size_t p_bytes = compiled_ops_.size() * sizeof(HtpProfDesc);
    cmd_buf_size_ = b_bytes + t_bytes + o_bytes + p_bytes;
    if (cmd_buf_size_ == 0) {
      cmd_buf_size_ = 64u;
    }

    cmd_buf_ptr_ = session_->AllocRpcMem(cmd_buf_size_, &cmd_buf_fd_);
    if (cmd_buf_ptr_ == nullptr) {
      cmd_buf_size_ = 0;
      return xpcom::Result::ErrOutOfMemory;
    }

    auto* dst = static_cast<uint8_t*>(cmd_buf_ptr_);
    if (b_bytes > 0) {
      std::memcpy(dst, compiled_bufs_.data(), b_bytes);
      dst += b_bytes;
    }
    if (t_bytes > 0) {
      std::memcpy(dst, compiled_tensors_.data(), t_bytes);
      dst += t_bytes;
    }
    if (o_bytes > 0) {
      std::memcpy(dst, compiled_ops_.data(), o_bytes);
      dst += o_bytes;
    }
    if (p_bytes > 0) {
      std::memset(dst, 0, p_bytes);
    }
    return xpcom::Result::Ok;
  }

  void ReleaseCmdBuffer() {
    if (cmd_buf_ptr_ != nullptr && session_) {
      session_->FreeRpcMem(cmd_buf_ptr_, cmd_buf_size_, cmd_buf_fd_);
      cmd_buf_ptr_ = nullptr;
      cmd_buf_size_ = 0;
      cmd_buf_fd_ = -1;
    }
  }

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

  xpcom::ComPtr<INpuDevice> device_;
  std::shared_ptr<HexagonSession> session_;
  std::vector<Node> nodes_;

  std::vector<HtpBufDesc> compiled_bufs_;
  std::vector<HtpTensorDesc> compiled_tensors_;
  std::vector<HtpOpDesc> compiled_ops_;
  std::vector<Node> lowered_;  // from Compile: the operations that run
  std::vector<xpcom::ComPtr<HexagonBuffer>> results_;  // the buffers from CreateResult
  xpcom::ComPtr<HexagonBuffer> shared_memory_;
  size_t shared_size_ = 0;
  std::vector<xpcom::ComPtr<IDeviceBuffer>> other_buffers_;  // tensors of an application may not keep their buffer
  bool do_tile_ = false;

  void* cmd_buf_ptr_ = nullptr;
  size_t cmd_buf_size_ = 0;
  int32_t cmd_buf_fd_ = -1;

  bool compiled_ = false;
  bool placed_ = false;  // after Compile
  GraphProfileStats stats_{};
};

class HexagonDeviceImpl final
    : public xpcom::Implements<HexagonDeviceImpl,
                               INpuDevice,
                               IHexagonDevice,
                               qnn::IHexagonMetricsSink> {
 public:
  explicit HexagonDeviceImpl(std::shared_ptr<HexagonSession> session)
      : session_(std::move(session)) {}

  // ---- INpuDevice ----

  XPCOM_METHOD_IMPL(xpcom::Result) GetDeviceInfo(DeviceInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    DeviceInfo info{};
    info.kind = BackendKind::HexagonHtp;
    info.arch_version = session_->arch_version;
    info.hvx_count = session_->hvx_count;
    info.hmx_count = session_->hmx_count;
    info.vtcm_size_bytes = session_->vtcm_size_bytes;
    info.using_hardware_fastrpc = session_->use_hardware;
    info.zero_copy_rpcmem = true;
    CopyCString(info.name,
                sizeof(info.name),
                session_->use_hardware ? "Qualcomm Hexagon HTP (FastRPC)"
                                       : "Qualcomm Hexagon HTP (Simulator)");
    CopyCString(info.dsp_domain, sizeof(info.dsp_domain), "cdsp");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) AllocateBuffer(size_t byte_size,
                                                  uint32_t flags,
                                                  IDeviceBuffer** out_buffer) override {
    XPCOM_ENSURE_ARG_POINTER(out_buffer);
    *out_buffer = nullptr;
    try {
      auto buf = xpcom::MakeCom<HexagonBuffer>(session_, byte_size, flags);
      if (buf->Memory() == nullptr) {
        return xpcom::Result::ErrOutOfMemory;
      }
      return buf->QueryInterface(xpcom::InterfaceId<IDeviceBuffer>(),
                                 reinterpret_cast<void**>(out_buffer));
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
    uint32_t bflags = 0;
    XPCOM_TRY(backing_buffer->GetByteSize(&buf_size));
    XPCOM_TRY(backing_buffer->GetFlags(&bflags));
    const uint64_t need = desc.ByteSize();
    if (desc.byte_offset > buf_size || need > buf_size - desc.byte_offset) {
      return xpcom::Result::ErrOutOfRange;
    }
    if ((bflags & kBufferWeights) != 0) {
      desc.flags |= HTP_TENSOR_WEIGHT;
    }
    auto t = xpcom::MakeComAs<ITensor, HexagonTensor>(
        desc, xpcom::ComPtr<IDeviceBuffer>(backing_buffer));
    *out_tensor = t.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateGraph(IComputeGraph** out_graph) override {
    XPCOM_ENSURE_ARG_POINTER(out_graph);
    *out_graph = nullptr;
    xpcom::ComPtr<INpuDevice> self_dev(static_cast<INpuDevice*>(this));
    auto g = xpcom::MakeComAs<IComputeGraph, HexagonComputeGraph>(self_dev, session_);
    *out_graph = g.Detach();
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Synchronize() override { return xpcom::Result::Ok; }

  // ---- IHexagonDevice ----

  XPCOM_METHOD_IMPL(xpcom::Result) SetPowerMode(HexagonPowerMode mode) override {
    session_->power_mode.store(mode, std::memory_order_relaxed);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetPowerMode(HexagonPowerMode* out_mode) const override {
    XPCOM_ENSURE_ARG_POINTER(out_mode);
    *out_mode = session_->power_mode.load(std::memory_order_relaxed);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) SetExecutionOptions(bool enable_fusion,
                                                       bool enable_weight_tiling,
                                                       bool enable_hmx) override {
    session_->enable_fusion.store(enable_fusion, std::memory_order_relaxed);
    session_->enable_weight_tiling.store(enable_weight_tiling, std::memory_order_relaxed);
    session_->enable_hmx.store(enable_hmx, std::memory_order_relaxed);
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) GetTelemetry(HexagonTelemetry* out_telemetry) const override {
    XPCOM_ENSURE_ARG_POINTER(out_telemetry);
    HexagonTelemetry t{};
    t.arch_version = session_->arch_version;
    t.active_transport = session_->use_hardware ? HexagonTransportMode::HardwareFastRpc
                                                : HexagonTransportMode::Simulator;
    t.power_mode = session_->power_mode.load(std::memory_order_relaxed);
    t.rpcmem_allocated_bytes = session_->rpcmem_allocated_bytes.load(std::memory_order_relaxed);
    t.rpcmem_pinned_buffers = session_->rpcmem_pinned_buffers.load(std::memory_order_relaxed);
    t.total_opbatches = session_->total_opbatches.load(std::memory_order_relaxed);
    t.total_ops_executed = session_->total_ops_executed.load(std::memory_order_relaxed);
    t.total_ops_fused = session_->total_ops_fused.load(std::memory_order_relaxed);
    t.total_hmx_ops = session_->total_hmx_ops.load(std::memory_order_relaxed);
    t.total_hvx_ops = session_->total_hvx_ops.load(std::memory_order_relaxed);
    t.total_dsp_cycles = session_->total_dsp_cycles.load(std::memory_order_relaxed);
    *out_telemetry = t;
    return xpcom::Result::Ok;
  }

  // ---- qnn::IHexagonMetricsSink ----

  XPCOM_METHOD_IMPL(void) RecordCustomKernelExecution(uint32_t resource_type,
                                                      uint64_t cycles) override {
    session_->total_ops_executed.fetch_add(1, std::memory_order_relaxed);
    session_->total_dsp_cycles.fetch_add(cycles, std::memory_order_relaxed);
    const auto rt = static_cast<QhpiResourceType>(resource_type);
    if (rt == QhpiResourceType::CooperativeHmx || rt == QhpiResourceType::ExclusiveHtp) {
      session_->total_hmx_ops.fetch_add(1, std::memory_order_relaxed);
    } else if (rt == QhpiResourceType::CooperativeHvx) {
      session_->total_hvx_ops.fetch_add(1, std::memory_order_relaxed);
    }
  }

 private:
  std::shared_ptr<HexagonSession> session_;
};

class HexagonBackendImpl final
    : public xpcom::Implements<HexagonBackendImpl, INpuBackend, IQnnBackend> {
 public:
  XPCOM_METHOD_IMPL(xpcom::Result) GetBackendInfo(BackendInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    hexagon::FastRpcDriver probe;
    const bool hw_avail = probe.TryOpen();
    probe.Close();

    BackendInfo info{};
    info.kind = BackendKind::HexagonHtp;
    info.abi_version = kAbiVersion;
    info.hardware_available = hw_avail;
    info.simulator_available = true;
    CopyCString(info.name, sizeof(info.name), "litenpu-hexagon-htp");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) CreateDevice(DeviceConfig config,
                                                INpuDevice** out_device) override {
    XPCOM_ENSURE_ARG_POINTER(out_device);
    *out_device = nullptr;

    auto session = std::make_shared<HexagonSession>();
    session->power_mode.store(config.power_mode, std::memory_order_relaxed);
    session->enable_fusion.store(config.enable_fusion, std::memory_order_relaxed);
    session->enable_weight_tiling.store(config.enable_weight_tiling, std::memory_order_relaxed);
    session->enable_hmx.store(config.enable_hmx, std::memory_order_relaxed);

    if (config.transport == HexagonTransportMode::HardwareFastRpc) {
      if (!session->fastrpc.TryOpen()) {
        return xpcom::Result::ErrNotFound;
      }
      session->use_hardware = true;
      session->arch_version = session->fastrpc.ArchVersion();
    } else if (config.transport == HexagonTransportMode::Auto) {
      if (session->fastrpc.TryOpen()) {
        session->use_hardware = true;
        session->arch_version = session->fastrpc.ArchVersion();
      } else {
        session->use_hardware = false;
        session->arch_version = session->simulator.ArchVersion();
      }
    } else {
      session->use_hardware = false;
      session->arch_version = session->simulator.ArchVersion();
    }

    if (config.vtcm_size_bytes > 0) {
      session->vtcm_size_bytes = config.vtcm_size_bytes;
    } else {
      session->vtcm_size_bytes = session->simulator.VtcmSizeBytes();
    }
    session->simulator.SetNumThreads(config.hvx_threads);
    session->hvx_count = (config.hvx_threads > 0) ? config.hvx_threads : session->simulator.HvxCount();
    session->hmx_count = config.enable_hmx ? session->simulator.HmxCount() : 0u;

    auto dev = xpcom::MakeCom<HexagonDeviceImpl>(std::move(session));
    return dev->QueryInterface(xpcom::InterfaceId<INpuDevice>(),
                               reinterpret_cast<void**>(out_device));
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

XPCOM_BEGIN_MODULE("litenpu.hexagon")
  XPCOM_MODULE_CLASS("7f3a9c10-5b24-4e8a-9c11-0242ac120002",
                     HexagonBackendImpl,
                     "@litenpu/backend/hexagon;1")
XPCOM_END_MODULE()
