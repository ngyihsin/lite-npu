#include <cmath>
#include <cstdint>
#include <cstring>

#include "core/quant.hpp"
#include "litenpu/qhpi.hpp"
#include "xpcom/slice.hpp"

namespace {

using namespace litenpu;
using namespace litenpu::qhpi;

struct RmsNormSiLUPrecompute {
  uint32_t magic = 0x524D5353u;  // "RMSS"
  float eps = 1e-5f;
  uint32_t cols = 0;
  uint32_t rows = 0;
};

// 1. Cooperative HVX kernel with precomputation, scratch buffer allocation, and multi-slice tiling.
//    Computes: y = SiLU(RMSNorm(x, eps) * gamma)
class FusedRmsNormSiLUKernel final : public QhpiKernelBase<FusedRmsNormSiLUKernel> {
 public:
  XPCOM_METHOD_IMPL(xpcom::Result) GetKernelInfo(QhpiKernelInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    QhpiKernelInfo info{};
    info.resources = QhpiResourceType::CooperativeHvx;
    info.num_inputs = 2;
    info.num_outputs = 1;
    info.input_types[0] = static_cast<uint32_t>(DataType::F32);
    info.input_types[1] = static_cast<uint32_t>(DataType::F32);
    info.output_types[0] = static_cast<uint32_t>(DataType::F32);
    info.source_destructive = false;
    info.supports_precomputation = true;
    CopyQhpiString(info.op_type, "FusedRmsNormSiLU");
    CopyQhpiString(info.kernel_name, "acme.hexagon.ops::FusedRmsNormSiLU_HVX");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) LegalizeTileShape(QhpiOpNodeView node,
                                                     QhpiTileShape* inout_tile) const override {
    XPCOM_ENSURE_ARG_POINTER(inout_tile);
    if (node.num_outputs > 0) {
      inout_tile->split_dim = 1u;  // split across rows
      inout_tile->min_granularity = 1u;
    }
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Precompute(QhpiOpNodeView node,
                                              xpcom::IBuffer** out_precomputed) const override {
    XPCOM_ENSURE_ARG_POINTER(out_precomputed);
    RmsNormSiLUPrecompute pc{};
    if (node.num_inputs > 0) {
      pc.cols = static_cast<uint32_t>(node.inputs[0].ne[0]);
      pc.rows = static_cast<uint32_t>(node.inputs[0].ne[1]);
    }
    if (node.params.data != nullptr) {
      for (size_t i = 0; i < node.params.length; ++i) {
        if (std::strcmp(node.params.data[i].name, "eps") == 0 &&
            node.params.data[i].kind == QnnParamKind::ScalarF32) {
          pc.eps = node.params.data[i].f32_value;
        }
      }
    }
    return xpcom::CreateBuffer(
        xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(&pc), sizeof(pc)), out_precomputed);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Execute(IKernelExecContext* ctx) override {
    XPCOM_ENSURE_ARG_POINTER(ctx);
    QhpiTensorView x{}, gamma{}, y{};
    XPCOM_TRY(ctx->GetInput(0, &x));
    XPCOM_TRY(ctx->GetInput(1, &gamma));
    XPCOM_TRY(ctx->GetOutput(0, &y));

    xpcom::ByteSlice precomp{};
    XPCOM_TRY(ctx->GetPrecomputedData(&precomp));
    if (precomp.data == nullptr || precomp.length < sizeof(RmsNormSiLUPrecompute)) {
      return xpcom::Result::ErrNotInitialized;
    }
    RmsNormSiLUPrecompute pc{};
    std::memcpy(&pc, precomp.data, sizeof(pc));
    if (pc.magic != 0x524D5353u) {
      return xpcom::Result::ErrAbiMismatch;
    }

    uint32_t slice_idx = 0;
    uint32_t num_slices = 1;
    XPCOM_TRY(ctx->GetSliceIndex(&slice_idx));
    XPCOM_TRY(ctx->GetNumSlices(&num_slices));

    const uint64_t cols = x.ne[0];
    const uint64_t rows = x.ne[1] * x.ne[2] * x.ne[3];
    uint64_t r_begin = 0;
    uint64_t r_end = 0;
    ComputeSliceRange(rows, slice_idx, num_slices, 1u, r_begin, r_end);
    if (r_begin >= r_end) {
      return xpcom::Result::Ok;
    }

    // Use VTCM-like per-slice scratch buffer for normalized intermediate row.
    xpcom::MutableByteSlice scratch{};
    XPCOM_TRY(ctx->AllocateScratch(static_cast<size_t>(cols * sizeof(float)), &scratch));
    auto* norm_row = reinterpret_cast<float*>(scratch.data);

    const auto* px = static_cast<const float*>(x.data);
    const auto* pg = static_cast<const float*>(gamma.data);
    auto* py = static_cast<float*>(y.data);

    for (uint64_t r = r_begin; r < r_end; ++r) {
      const float* xr = px + r * cols;
      float* yr = py + r * cols;
      double ss = 0.0;
      for (uint64_t c = 0; c < cols; ++c) {
        const double v = static_cast<double>(xr[c]);
        ss += v * v;
      }
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(cols)) + pc.eps);
      for (uint64_t c = 0; c < cols; ++c) {
        norm_row[c] = xr[c] * inv_rms * pg[c % gamma.ne[0]];
      }
      for (uint64_t c = 0; c < cols; ++c) {
        const float v = norm_row[c];
        yr[c] = v / (1.0f + std::exp(-v));
      }
    }
    return xpcom::Result::Ok;
  }
};

// 2. Cooperative HVX kernel with source_destructive = true for in-place buffer reuse.
//    Computes: out[i] = x[i] * scale + residual[i]
class InPlaceResidualScaleKernel final : public QhpiKernelBase<InPlaceResidualScaleKernel> {
 public:
  XPCOM_METHOD_IMPL(xpcom::Result) GetKernelInfo(QhpiKernelInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    QhpiKernelInfo info{};
    info.resources = QhpiResourceType::CooperativeHvx;
    info.num_inputs = 2;
    info.num_outputs = 1;
    info.input_types[0] = static_cast<uint32_t>(DataType::F32);
    info.input_types[1] = static_cast<uint32_t>(DataType::F32);
    info.output_types[0] = static_cast<uint32_t>(DataType::F32);
    info.source_destructive = true;
    info.supports_precomputation = false;
    CopyQhpiString(info.op_type, "InPlaceResidualScale");
    CopyQhpiString(info.kernel_name, "acme.hexagon.ops::InPlaceResidualScale_HVX");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Execute(IKernelExecContext* ctx) override {
    XPCOM_ENSURE_ARG_POINTER(ctx);
    QhpiTensorView x{}, residual{}, out{};
    XPCOM_TRY(ctx->GetInput(0, &x));
    XPCOM_TRY(ctx->GetInput(1, &residual));
    XPCOM_TRY(ctx->GetOutput(0, &out));

    float scale = 1.0f;
    QnnParam p{};
    if (xpcom::Succeeded(ctx->FindParam("scale", &p)) && p.kind == QnnParamKind::ScalarF32) {
      scale = p.f32_value;
    }

    uint32_t slice_idx = 0;
    uint32_t num_slices = 1;
    XPCOM_TRY(ctx->GetSliceIndex(&slice_idx));
    XPCOM_TRY(ctx->GetNumSlices(&num_slices));

    const uint64_t total = out.ne[0] * out.ne[1] * out.ne[2] * out.ne[3];
    uint64_t begin = 0;
    uint64_t end = 0;
    ComputeSliceRange(total, slice_idx, num_slices, 1u, begin, end);

    const auto* px = static_cast<const float*>(x.data);
    const auto* pr = static_cast<const float*>(residual.data);
    auto* po = static_cast<float*>(out.data);
    const uint64_t res_total = residual.ne[0] * residual.ne[1] * residual.ne[2] * residual.ne[3];

    for (uint64_t i = begin; i < end; ++i) {
      const float xv = px[i];  // read before writing in case po == px
      po[i] = xv * scale + pr[i % res_total];
    }
    return xpcom::Result::Ok;
  }
};

// 3. Exclusive HTP macrokernel (acquires SRM HMX mutex) for quantized linear projection.
//    Matches only when K (inputs[0].ne[0]) is a multiple of 32.
class ExclusiveQuantLinearKernel final : public QhpiKernelBase<ExclusiveQuantLinearKernel> {
 public:
  XPCOM_METHOD_IMPL(xpcom::Result) GetKernelInfo(QhpiKernelInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    QhpiKernelInfo info{};
    info.resources = QhpiResourceType::ExclusiveHtp;
    info.num_inputs = 2;
    info.num_outputs = 1;
    info.input_types[0] = kQhpiAnyDataType;  // Q4_0 / Q8_0 / F16 / F32
    info.input_types[1] = static_cast<uint32_t>(DataType::F32);
    info.output_types[0] = static_cast<uint32_t>(DataType::F32);
    info.source_destructive = false;
    info.supports_precomputation = false;
    CopyQhpiString(info.op_type, "ExclusiveQuantLinear");
    CopyQhpiString(info.kernel_name, "acme.hexagon.ops::ExclusiveQuantLinear_HMX");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(bool) Matches(QhpiOpNodeView node) const override {
    if (node.num_inputs < 2 || node.num_outputs < 1) {
      return false;
    }
    const DataType wt = node.inputs[0].dtype;
    if (wt != DataType::Q4_0 && wt != DataType::Q8_0 && wt != DataType::F16 &&
        wt != DataType::F32) {
      return false;
    }
    return (node.inputs[0].ne[0] % 32u) == 0u;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Execute(IKernelExecContext* ctx) override {
    XPCOM_ENSURE_ARG_POINTER(ctx);
    XPCOM_TRY(ctx->AcquireExclusiveHmx());

    QhpiTensorView w{}, x{}, y{};
    xpcom::Result hr = ctx->GetInput(0, &w);
    if (xpcom::Succeeded(hr)) hr = ctx->GetInput(1, &x);
    if (xpcom::Succeeded(hr)) hr = ctx->GetOutput(0, &y);
    if (xpcom::Failed(hr)) {
      (void)ctx->ReleaseExclusiveHmx();
      return hr;
    }

    uint32_t slice_idx = 0;
    uint32_t num_slices = 1;
    (void)ctx->GetSliceIndex(&slice_idx);
    (void)ctx->GetNumSlices(&num_slices);

    const uint64_t k = w.ne[0];
    const uint64_t n = w.ne[1];
    const uint64_t m = x.ne[1] * x.ne[2] * x.ne[3];

    uint64_t n_begin = 0;
    uint64_t n_end = 0;
    ComputeSliceRange(n, slice_idx, num_slices, 1u, n_begin, n_end);

    const auto* wb = static_cast<const uint8_t*>(w.data);
    const auto* xf = static_cast<const float*>(x.data);
    auto* yf = static_cast<float*>(y.data);

    for (uint64_t row_m = 0; row_m < m; ++row_m) {
      const float* xr = xf + row_m * k;
      float* yr = yf + row_m * n;
      for (uint64_t row_n = n_begin; row_n < n_end; ++row_n) {
        const uint8_t* wr = wb + row_n * w.nb[1];
        yr[row_n] = core::VecDotToF32(w.dtype, wr, xr, static_cast<size_t>(k));
      }
    }

    return ctx->ReleaseExclusiveHmx();
  }
};

class AcmeHexagonOpPackage final : public QhpiOpPackageBase<AcmeHexagonOpPackage> {
 public:
  AcmeHexagonOpPackage() : QhpiOpPackageBase("acme.hexagon.ops", "1.0.0") {
    RegisterKernel<FusedRmsNormSiLUKernel>();
    RegisterKernel<InPlaceResidualScaleKernel>();
    RegisterKernel<ExclusiveQuantLinearKernel>();
  }
};

}  // namespace

LITENPU_EXPORT_OP_PACKAGE("acme.hexagon.ops",
                          "9a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
                          AcmeHexagonOpPackage,
                          "@acme/qhpi-ops;1")
