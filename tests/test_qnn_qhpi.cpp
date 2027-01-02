#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/quant.hpp"
#include "litenpu/qhpi.hpp"
#include "litenpu/sdk.hpp"
#include "test_harness.hpp"

using namespace litenpu;

namespace {

xpcom::ByteSlice AsBytes(const std::vector<float>& v) {
  return xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(float));
}

xpcom::MutableByteSlice AsMutBytes(std::vector<float>& v) {
  return xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(v.data()), v.size() * sizeof(float));
}

// Helper kernel used for predicate matching and SRM HMX enforcement tests.
class MockExclusiveKernel final : public qhpi::QhpiKernelBase<MockExclusiveKernel> {
 public:
  MockExclusiveKernel(std::atomic<int>* hit_count, std::atomic<int>* precompute_count)
      : hits_(hit_count), precomp_(precompute_count) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetKernelInfo(QhpiKernelInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    QhpiKernelInfo info{};
    info.resources = QhpiResourceType::ExclusiveHtp;
    info.num_inputs = 1;
    info.num_outputs = 1;
    info.input_types[0] = static_cast<uint32_t>(DataType::F32);
    info.output_types[0] = static_cast<uint32_t>(DataType::F32);
    info.supports_precomputation = (precomp_ != nullptr);
    qhpi::CopyQhpiString(info.op_type, "CustomOp");
    qhpi::CopyQhpiString(info.kernel_name, "test.pkg::CustomOp_Exclusive");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(bool) Matches(QhpiOpNodeView node) const override {
    return node.num_inputs == 1 && (node.inputs[0].ne[0] % 32u) == 0u;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Precompute(QhpiOpNodeView node,
                                              xpcom::IBuffer** out_precomputed) const override {
    XPCOM_ENSURE_ARG_POINTER(out_precomputed);
    if (precomp_ != nullptr) {
      precomp_->fetch_add(1, std::memory_order_relaxed);
    }
    const float bias = (node.num_inputs > 0) ? 2.5f : 0.0f;
    return xpcom::CreateBuffer(
        xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(&bias), sizeof(bias)), out_precomputed);
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Execute(IKernelExecContext* ctx) override {
    XPCOM_ENSURE_ARG_POINTER(ctx);
    XPCOM_TRY(ctx->AcquireExclusiveHmx());
    if (hits_ != nullptr) {
      uint32_t slice_idx = 0;
      (void)ctx->GetSliceIndex(&slice_idx);
      if (slice_idx == 0) hits_->fetch_add(1, std::memory_order_relaxed);
    }

    QhpiTensorView in{}, out{};
    XPCOM_TRY(ctx->GetInput(0, &in));
    XPCOM_TRY(ctx->GetOutput(0, &out));

    float bias = 0.0f;
    xpcom::ByteSlice pre{};
    if (xpcom::Succeeded(ctx->GetPrecomputedData(&pre)) && pre.length == sizeof(float)) {
      std::memcpy(&bias, pre.data, sizeof(float));
    }

    uint32_t s_idx = 0;
    uint32_t n_slices = 1;
    (void)ctx->GetSliceIndex(&s_idx);
    (void)ctx->GetNumSlices(&n_slices);
    uint64_t begin = 0, end = 0;
    qhpi::ComputeSliceRange(out.ne[0], s_idx, n_slices, 1u, begin, end);

    const auto* pi = static_cast<const float*>(in.data);
    auto* po = static_cast<float*>(out.data);
    for (uint64_t i = begin; i < end; ++i) {
      po[i] = pi[i] + bias;
    }

    return ctx->ReleaseExclusiveHmx();
  }

 private:
  std::atomic<int>* hits_;
  std::atomic<int>* precomp_;
};

class MockCooperativeFallbackKernel final
    : public qhpi::QhpiKernelBase<MockCooperativeFallbackKernel> {
 public:
  MockCooperativeFallbackKernel(std::atomic<int>* hit_count, bool try_illegal_hmx)
      : hits_(hit_count), try_illegal_hmx_(try_illegal_hmx) {}

  XPCOM_METHOD_IMPL(xpcom::Result) GetKernelInfo(QhpiKernelInfo* out_info) const override {
    XPCOM_ENSURE_ARG_POINTER(out_info);
    QhpiKernelInfo info{};
    info.resources = QhpiResourceType::CooperativeHvx;
    info.num_inputs = 1;
    info.num_outputs = 1;
    info.input_types[0] = static_cast<uint32_t>(DataType::F32);
    info.output_types[0] = static_cast<uint32_t>(DataType::F32);
    qhpi::CopyQhpiString(info.op_type, "CustomOp");
    qhpi::CopyQhpiString(info.kernel_name, "test.pkg::CustomOp_CoopHVX");
    *out_info = info;
    return xpcom::Result::Ok;
  }

  XPCOM_METHOD_IMPL(xpcom::Result) Execute(IKernelExecContext* ctx) override {
    XPCOM_ENSURE_ARG_POINTER(ctx);
    if (try_illegal_hmx_) {
      // Cooperative HVX kernels MUST NOT be allowed to acquire exclusive HMX lock.
      if (ctx->AcquireExclusiveHmx() != xpcom::Result::ErrInvalidArg) {
        return xpcom::Result::ErrFailure;
      }
    }
    uint32_t s_idx = 0;
    uint32_t n_slices = 1;
    (void)ctx->GetSliceIndex(&s_idx);
    (void)ctx->GetNumSlices(&n_slices);
    if (hits_ != nullptr && s_idx == 0) {
      hits_->fetch_add(1, std::memory_order_relaxed);
    }

    QhpiTensorView in{}, out{};
    XPCOM_TRY(ctx->GetInput(0, &in));
    XPCOM_TRY(ctx->GetOutput(0, &out));
    const auto* pi = static_cast<const float*>(in.data);
    auto* po = static_cast<float*>(out.data);
    const uint64_t n = out.ne[0] * out.ne[1];
    uint64_t begin = 0, end = 0;
    qhpi::ComputeSliceRange(n, s_idx, n_slices, 1u, begin, end);
    for (uint64_t i = begin; i < end; ++i) {
      po[i] = pi[i] * 3.0f;
    }
    return xpcom::Result::Ok;
  }

 private:
  std::atomic<int>* hits_;
  bool try_illegal_hmx_;
};

class TestOpPackage final : public qhpi::QhpiOpPackageBase<TestOpPackage> {
 public:
  explicit TestOpPackage(const char* name) : QhpiOpPackageBase(name, "1.0.0") {}
};

}  // namespace

TEST_CASE(QnnBackendQueryInterfaceBothBackends) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    auto qnn_cpu = sdk::AcquireQnnBackend(rt.Get(), BackendKind::Cpu);
    auto qnn_hex = sdk::AcquireQnnBackend(rt.Get(), BackendKind::HexagonHtp);
    ASSERT_TRUE(qnn_cpu != nullptr);
    ASSERT_TRUE(qnn_hex != nullptr);

    xpcom::ComPtr<INpuBackend> raw_hex;
    ASSERT_EQ(rt->FindBackend(BackendKind::HexagonHtp, raw_hex.Put()), xpcom::Result::Ok);
    EXPECT_TRUE(xpcom::SameObject(raw_hex, qnn_hex));
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(DynamicQhpiOpPackageMultiSliceAndPrecompute) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    auto qnn = sdk::AcquireQnnBackend(rt.Get(), BackendKind::HexagonHtp);
    ASSERT_TRUE(qnn != nullptr);

    // Load dynamic OpPackage with empty contract_id to test auto-discovery!
    ASSERT_EQ(qnn->LoadOpPackagePlugin(LITENPU_SAMPLE_QHPI_PKG_PATH, {}), xpcom::Result::Ok);
    uint32_t pkg_count = 0;
    ASSERT_EQ(qnn->GetOpPackageCount(&pkg_count), xpcom::Result::Ok);
    EXPECT_EQ(pkg_count, 1u);

    DeviceConfig dcfg{};
    dcfg.transport = HexagonTransportMode::Simulator;
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::HexagonHtp, dcfg);
    ASSERT_TRUE(dev != nullptr);

    QnnContextConfig ccfg{};
    ccfg.worker_slices = 4u;
    xpcom::ComPtr<IQnnContext> ctx;
    ASSERT_EQ(qnn->CreateContext(dev.Get(), ccfg, ctx.Put()), xpcom::Result::Ok);

    xpcom::ComPtr<IQnnProfile> profile;
    ASSERT_EQ(qnn->CreateProfile(QnnProfileLevel::Detailed, profile.Put()), xpcom::Result::Ok);

    xpcom::ComPtr<IQnnGraph> graph;
    ASSERT_EQ(ctx->CreateGraph("rms_silu_multi_slice", graph.Put()), xpcom::Result::Ok);

    constexpr uint64_t K = 16;
    constexpr uint64_t R = 8;
    std::vector<float> x(K * R), gamma(K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.2f);
    for (size_t i = 0; i < gamma.size(); ++i) gamma[i] = 0.5f + 0.1f * static_cast<float>(i);

    xpcom::ComPtr<ITensor> tx, tg, ty;
    ASSERT_EQ(graph->CreateTensor("x", QnnTensorRole::AppWrite, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, tx.Put()), xpcom::Result::Ok);
    ASSERT_EQ(graph->CreateTensor("gamma", QnnTensorRole::Static, TensorDesc::Make1D(DataType::F32, K), nullptr, AsBytes(gamma), tg.Put()), xpcom::Result::Ok);
    ASSERT_EQ(graph->CreateTensor("y", QnnTensorRole::AppRead, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, ty.Put()), xpcom::Result::Ok);

    ASSERT_EQ(sdk::AddNode(graph.Get(), "n0", "acme.hexagon.ops", "FusedRmsNormSiLU",
                           {QnnParam::F32("eps", 1e-5f)}, {tx.Get(), tg.Get()}, {ty.Get()}),
              xpcom::Result::Ok);
    ASSERT_EQ(graph->Finalize(profile.Get()), xpcom::Result::Ok);
    ASSERT_EQ(tx->WriteData(AsBytes(x)), xpcom::Result::Ok);
    ASSERT_EQ(sdk::ExecuteGraph(graph.Get(), {}, profile.Get()), xpcom::Result::Ok);

    std::vector<float> got(K * R, 0.0f);
    ASSERT_EQ(ty->ReadData(AsMutBytes(got)), xpcom::Result::Ok);

    // Reference SiLU(RMSNorm(x, eps) * gamma)
    for (uint64_t r = 0; r < R; ++r) {
      double ss = 0.0;
      for (uint64_t c = 0; c < K; ++c) ss += static_cast<double>(x[r * K + c]) * x[r * K + c];
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / K) + 1e-5f);
      for (uint64_t c = 0; c < K; ++c) {
        const float v = x[r * K + c] * inv_rms * gamma[c];
        const float ref = v / (1.0f + std::exp(-v));
        EXPECT_NEAR(got[r * K + c], ref, 1e-5);
      }
    }

    // Confirm multi-slice execution (4 slices) was profiled.
    bool saw_4_slices = false;
    uint32_t ev_count = 0;
    (void)profile->GetEventCount(&ev_count);
    for (uint32_t i = 0; i < ev_count; ++i) {
      QnnProfileEvent ev{};
      (void)profile->GetEventAt(i, &ev);
      if (ev.kind == QnnProfileEventKind::CustomQhpiKernel && ev.slice_count == 4u) {
        saw_4_slices = true;
      }
    }
    EXPECT_TRUE(saw_4_slices);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

static void SourceDestructiveInPlaceReuseVsAppWriteSafetyOn(BackendKind kind) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    auto qnn = sdk::AcquireQnnBackend(rt.Get(), kind);
    ASSERT_EQ(qnn->LoadOpPackagePlugin(LITENPU_SAMPLE_QHPI_PKG_PATH, {}), xpcom::Result::Ok);

    DeviceConfig dcfg{};
    dcfg.transport = HexagonTransportMode::Simulator;
    auto dev = sdk::CreateDevice(rt.Get(), kind, dcfg);

    QnnContextConfig ccfg{};
    ccfg.enable_source_destructive_reuse = true;
    xpcom::ComPtr<IQnnContext> ctx;
    ASSERT_EQ(qnn->CreateContext(dev.Get(), ccfg, ctx.Put()), xpcom::Result::Ok);
    xpcom::ComPtr<IQnnProfile> profile;
    ASSERT_EQ(qnn->CreateProfile(QnnProfileLevel::Detailed, profile.Put()), xpcom::Result::Ok);

    constexpr uint64_t N = 16;
    const std::vector<float> x_vals(N, 2.0f);
    const std::vector<float> r_vals(N, 1.0f);

    // Case A: Native intermediate -> Native output MUST reuse buffer in-place.
    {
      xpcom::ComPtr<IQnnGraph> g;
      ASSERT_EQ(ctx->CreateGraph("inplace_native", g.Put()), xpcom::Result::Ok);
      xpcom::ComPtr<ITensor> tx, tmid, tr, tscaled, tout;
      ASSERT_EQ(g->CreateTensor("x", QnnTensorRole::AppWrite, TensorDesc::Make1D(DataType::F32, N), nullptr, {}, tx.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("mid", QnnTensorRole::Native, TensorDesc::Make1D(DataType::F32, N), nullptr, {}, tmid.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("res", QnnTensorRole::Static, TensorDesc::Make1D(DataType::F32, N), nullptr, AsBytes(r_vals), tr.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("scaled", QnnTensorRole::Native, TensorDesc::Make1D(DataType::F32, N), nullptr, {}, tscaled.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("out", QnnTensorRole::AppRead, TensorDesc::Make1D(DataType::F32, N), nullptr, {}, tout.Put()), xpcom::Result::Ok);

      ASSERT_EQ(sdk::AddNode(g.Get(), "s0", kBuiltinPackageName, "Scale", {QnnParam::F32("factor", 2.0f)}, {tx.Get()}, {tmid.Get()}), xpcom::Result::Ok);
      ASSERT_EQ(sdk::AddNode(g.Get(), "s1", "acme.hexagon.ops", "InPlaceResidualScale", {QnnParam::F32("scale", 0.5f)}, {tmid.Get(), tr.Get()}, {tscaled.Get()}), xpcom::Result::Ok);
      ASSERT_EQ(sdk::AddNode(g.Get(), "s2", kBuiltinPackageName, "Scale", {QnnParam::F32("factor", 1.0f)}, {tscaled.Get()}, {tout.Get()}), xpcom::Result::Ok);

      ASSERT_EQ(g->Finalize(profile.Get()), xpcom::Result::Ok);
      QnnProfileSummary sum{};
      (void)profile->GetSummary(&sum);
      EXPECT_EQ(sum.inplace_reused_tensors, 1u);

      ASSERT_EQ(tx->WriteData(AsBytes(x_vals)), xpcom::Result::Ok);
      ASSERT_EQ(sdk::ExecuteGraph(g.Get(), {}, profile.Get()), xpcom::Result::Ok);
      std::vector<float> got(N, 0.0f);
      ASSERT_EQ(tout->ReadData(AsMutBytes(got)), xpcom::Result::Ok);
      // (2.0 * 2.0) * 0.5 + 1.0 = 3.0
      EXPECT_NEAR(got[0], 3.0, 1e-5);
    }

    // Case B: AppWrite input -> AppRead output MUST NOT alias or mutate AppWrite buffer.
    {
      xpcom::ComPtr<IQnnGraph> g;
      ASSERT_EQ(ctx->CreateGraph("safe_appwrite", g.Put()), xpcom::Result::Ok);
      xpcom::ComPtr<ITensor> tx, tr, tout;
      ASSERT_EQ(g->CreateTensor("x", QnnTensorRole::AppWrite, TensorDesc::Make1D(DataType::F32, N), nullptr, {}, tx.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("res", QnnTensorRole::Static, TensorDesc::Make1D(DataType::F32, N), nullptr, AsBytes(r_vals), tr.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("out", QnnTensorRole::AppRead, TensorDesc::Make1D(DataType::F32, N), nullptr, {}, tout.Put()), xpcom::Result::Ok);

      ASSERT_EQ(sdk::AddNode(g.Get(), "s0", "acme.hexagon.ops", "InPlaceResidualScale", {QnnParam::F32("scale", 5.0f)}, {tx.Get(), tr.Get()}, {tout.Get()}), xpcom::Result::Ok);
      ASSERT_EQ(g->Finalize(nullptr), xpcom::Result::Ok);
      ASSERT_EQ(tx->WriteData(AsBytes(x_vals)), xpcom::Result::Ok);
      ASSERT_EQ(sdk::ExecuteGraph(g.Get()), xpcom::Result::Ok);

      std::vector<float> x_after(N, 0.0f), out_after(N, 0.0f);
      ASSERT_EQ(tx->ReadData(AsMutBytes(x_after)), xpcom::Result::Ok);
      ASSERT_EQ(tout->ReadData(AsMutBytes(out_after)), xpcom::Result::Ok);
      EXPECT_NEAR(x_after[0], 2.0, 1e-5);     // untouched!
      EXPECT_NEAR(out_after[0], 11.0, 1e-5);  // 2.0 * 5.0 + 1.0
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(SourceDestructiveInPlaceReuseVsAppWriteSafety) {
  for (const BackendKind kind : {BackendKind::Cpu, BackendKind::HexagonHtp}) SourceDestructiveInPlaceReuseVsAppWriteSafetyOn(kind);
}

TEST_CASE(PredicateMatchingAndExclusiveHmxSrmEnforcement) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    auto qnn = sdk::AcquireQnnBackend(rt.Get(), BackendKind::HexagonHtp);

    std::atomic<int> excl_hits{0};
    std::atomic<int> coop_hits{0};
    std::atomic<int> precomp_hits{0};

    auto pkg = xpcom::MakeCom<TestOpPackage>("test.pkg");
    // List Exclusive kernel first (matches ne[0] % 32 == 0), then Cooperative fallback.
    pkg->RegisterKernel<MockExclusiveKernel>(&excl_hits, &precomp_hits);
    pkg->RegisterKernel<MockCooperativeFallbackKernel>(&coop_hits, true);
    ASSERT_EQ(qnn->RegisterOpPackage(pkg.As<IOpPackage>().Get()), xpcom::Result::Ok);

    DeviceConfig dcfg{};
    dcfg.transport = HexagonTransportMode::Simulator;
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::HexagonHtp, dcfg);
    xpcom::ComPtr<IQnnContext> ctx;
    ASSERT_EQ(qnn->CreateContext(dev.Get(), {}, ctx.Put()), xpcom::Result::Ok);

    // Graph 1: ne[0] == 64 -> picks ExclusiveHtp (acquires SRM HMX lock succeeds)
    {
      xpcom::ComPtr<IQnnGraph> g;
      ASSERT_EQ(ctx->CreateGraph("g64", g.Put()), xpcom::Result::Ok);
      xpcom::ComPtr<ITensor> ti, to;
      ASSERT_EQ(g->CreateTensor("in", QnnTensorRole::AppWrite, TensorDesc::Make1D(DataType::F32, 64), nullptr, {}, ti.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("out", QnnTensorRole::AppRead, TensorDesc::Make1D(DataType::F32, 64), nullptr, {}, to.Put()), xpcom::Result::Ok);
      ASSERT_EQ(sdk::AddNode(g.Get(), "c", "test.pkg", "CustomOp", {}, {ti.Get()}, {to.Get()}), xpcom::Result::Ok);
      ASSERT_EQ(g->Finalize(nullptr), xpcom::Result::Ok);
      std::vector<float> in64(64, 1.0f), out64(64, 0.0f);
      (void)ti->WriteData(AsBytes(in64));
      ASSERT_EQ(sdk::ExecuteGraph(g.Get()), xpcom::Result::Ok);
      (void)to->ReadData(AsMutBytes(out64));
      EXPECT_EQ(excl_hits.load(), 1);
      EXPECT_EQ(coop_hits.load(), 0);
      EXPECT_EQ(precomp_hits.load(), 1);
      EXPECT_NEAR(out64[0], 3.5, 1e-5);  // 1.0 + precomputed bias 2.5
    }

    // Graph 2: ne[0] == 16 -> falls through to CooperativeHvx (verifies illegal HMX lock fails!)
    {
      xpcom::ComPtr<IQnnGraph> g;
      ASSERT_EQ(ctx->CreateGraph("g16", g.Put()), xpcom::Result::Ok);
      xpcom::ComPtr<ITensor> ti, to;
      ASSERT_EQ(g->CreateTensor("in", QnnTensorRole::AppWrite, TensorDesc::Make1D(DataType::F32, 16), nullptr, {}, ti.Put()), xpcom::Result::Ok);
      ASSERT_EQ(g->CreateTensor("out", QnnTensorRole::AppRead, TensorDesc::Make1D(DataType::F32, 16), nullptr, {}, to.Put()), xpcom::Result::Ok);
      ASSERT_EQ(sdk::AddNode(g.Get(), "c", "test.pkg", "CustomOp", {}, {ti.Get()}, {to.Get()}), xpcom::Result::Ok);
      ASSERT_EQ(g->Finalize(nullptr), xpcom::Result::Ok);
      std::vector<float> in16(16, 2.0f), out16(16, 0.0f);
      (void)ti->WriteData(AsBytes(in16));
      ASSERT_EQ(sdk::ExecuteGraph(g.Get()), xpcom::Result::Ok);
      (void)to->ReadData(AsMutBytes(out16));
      EXPECT_EQ(excl_hits.load(), 1);
      EXPECT_EQ(coop_hits.load(), 1);
      EXPECT_NEAR(out16[0], 6.0, 1e-5);  // 2.0 * 3.0
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

static void HybridGraphAndContextBinaryRoundtripWithoutRePrecomputeOn(BackendKind kind) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    auto qnn = sdk::AcquireQnnBackend(rt.Get(), kind);
    ASSERT_EQ(qnn->LoadOpPackagePlugin(LITENPU_SAMPLE_QHPI_PKG_PATH, {}), xpcom::Result::Ok);

    std::atomic<int> precompute_calls{0};
    auto pkg = xpcom::MakeCom<TestOpPackage>("test.binpkg");
    pkg->RegisterKernel<MockExclusiveKernel>(nullptr, &precompute_calls);
    ASSERT_EQ(qnn->RegisterOpPackage(pkg.As<IOpPackage>().Get()), xpcom::Result::Ok);

    DeviceConfig dcfg{};
    dcfg.transport = HexagonTransportMode::Simulator;
    auto dev = sdk::CreateDevice(rt.Get(), kind, dcfg);

    QnnContextConfig ccfg{};
    ccfg.enable_fusion = true;
    ccfg.enable_source_destructive_reuse = true;
    xpcom::ComPtr<IQnnContext> ctx;
    ASSERT_EQ(qnn->CreateContext(dev.Get(), ccfg, ctx.Put()), xpcom::Result::Ok);

    xpcom::ComPtr<IQnnProfile> profile;
    ASSERT_EQ(qnn->CreateProfile(QnnProfileLevel::Detailed, profile.Put()), xpcom::Result::Ok);

    xpcom::ComPtr<IQnnGraph> g;
    ASSERT_EQ(ctx->CreateGraph("hybrid", g.Put()), xpcom::Result::Ok);

    constexpr uint64_t K = 32;
    constexpr uint64_t R = 2;
    constexpr uint64_t N = 4;

    std::vector<float> x_vals(K * R), gamma_vals(K, 1.0f), w_f32(K * N);
    for (size_t i = 0; i < x_vals.size(); ++i) x_vals[i] = std::sin(static_cast<float>(i) * 0.1f);
    for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = std::cos(static_cast<float>(i) * 0.12f);

    const uint64_t rb = ComputeRowBytes(DataType::Q4_0, K);
    std::vector<uint8_t> w_q4(static_cast<size_t>(rb * N));
    for (uint64_t n = 0; n < N; ++n) {
      core::QuantizeRowFromF32(DataType::Q4_0, w_f32.data() + n * K, w_q4.data() + n * rb, K);
    }

    xpcom::ComPtr<ITensor> tx, tg, t_rn, t_rnm, t_bias, tw, ty;
    ASSERT_EQ(g->CreateTensor("x", QnnTensorRole::AppWrite, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, tx.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g->CreateTensor("gamma", QnnTensorRole::Static, TensorDesc::Make1D(DataType::F32, K), nullptr, AsBytes(gamma_vals), tg.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g->CreateTensor("w_q4", QnnTensorRole::Static, TensorDesc::Make2D(DataType::Q4_0, K, N), nullptr, xpcom::ByteSlice(w_q4.data(), w_q4.size()), tw.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g->CreateTensor("t_rn", QnnTensorRole::Native, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_rn.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g->CreateTensor("t_rnm", QnnTensorRole::Native, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_rnm.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g->CreateTensor("t_bias", QnnTensorRole::Native, TensorDesc::Make2D(DataType::F32, K, R), nullptr, {}, t_bias.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g->CreateTensor("y", QnnTensorRole::AppRead, TensorDesc::Make2D(DataType::F32, N, R), nullptr, {}, ty.Put()), xpcom::Result::Ok);

    // Built-in fusion pair (RmsNorm + Mul -> RmsNormMul)
    ASSERT_EQ(sdk::AddNode(g.Get(), "n0", kBuiltinPackageName, "RmsNorm", {QnnParam::F32("eps", 1e-5f)}, {tx.Get()}, {t_rn.Get()}), xpcom::Result::Ok);
    ASSERT_EQ(sdk::AddNode(g.Get(), "n1", kBuiltinPackageName, "Mul", {}, {t_rn.Get(), tg.Get()}, {t_rnm.Get()}), xpcom::Result::Ok);
    // Custom QHPI op with Precompute (adds 2.5 bias)
    ASSERT_EQ(sdk::AddNode(g.Get(), "n2", "test.binpkg", "CustomOp", {}, {t_rnm.Get()}, {t_bias.Get()}), xpcom::Result::Ok);
    // Custom QHPI ExclusiveQuantLinear over Q4_0 Static weights
    ASSERT_EQ(sdk::AddNode(g.Get(), "n3", "acme.hexagon.ops", "ExclusiveQuantLinear", {}, {tw.Get(), t_bias.Get()}, {ty.Get()}), xpcom::Result::Ok);

    ASSERT_EQ(g->Finalize(profile.Get()), xpcom::Result::Ok);
    EXPECT_EQ(precompute_calls.load(), 1);

    QnnProfileSummary sum{};
    (void)profile->GetSummary(&sum);
    EXPECT_EQ(sum.fused_ops, 1u);

    ASSERT_EQ(tx->WriteData(AsBytes(x_vals)), xpcom::Result::Ok);
    ASSERT_EQ(sdk::ExecuteGraph(g.Get(), {}, profile.Get()), xpcom::Result::Ok);
    std::vector<float> ref_out(N * R, 0.0f);
    ASSERT_EQ(ty->ReadData(AsMutBytes(ref_out)), xpcom::Result::Ok);

    // Save Context Binary and restore into a brand new context!
    xpcom::ComPtr<xpcom::IBuffer> binary;
    ASSERT_EQ(ctx->GetBinary(binary.Put()), xpcom::Result::Ok);
    ASSERT_TRUE(binary != nullptr && binary->Size() > 64u);

    xpcom::ComPtr<IQnnContext> ctx2;
    ASSERT_EQ(qnn->CreateContextFromBinary(dev.Get(), ccfg, binary->AsByteSlice(), ctx2.Put()), xpcom::Result::Ok);
    QnnContextInfo ci{};
    ASSERT_EQ(ctx2->GetContextInfo(&ci), xpcom::Result::Ok);
    EXPECT_TRUE(ci.loaded_from_binary);
    EXPECT_EQ(ci.graph_count, 1u);
    EXPECT_EQ(ci.static_tensor_count, 2u);
    // CRITICAL: Precompute() must NOT be called again when loading from Context Binary!
    EXPECT_EQ(precompute_calls.load(), 1);

    xpcom::ComPtr<IQnnGraph> g2;
    ASSERT_EQ(ctx2->RetrieveGraph("hybrid", g2.Put()), xpcom::Result::Ok);
    xpcom::ComPtr<ITensor> tx2, ty2;
    ASSERT_EQ(g2->FindTensor("x", tx2.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g2->FindTensor("y", ty2.Put()), xpcom::Result::Ok);
    ASSERT_EQ(tx2->WriteData(AsBytes(x_vals)), xpcom::Result::Ok);
    ASSERT_EQ(sdk::ExecuteGraph(g2.Get()), xpcom::Result::Ok);

    std::vector<float> restored_out(N * R, 0.0f);
    ASSERT_EQ(ty2->ReadData(AsMutBytes(restored_out)), xpcom::Result::Ok);
    for (size_t i = 0; i < ref_out.size(); ++i) {
      EXPECT_NEAR(restored_out[i], ref_out[i], 1e-5);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(HybridGraphAndContextBinaryRoundtripWithoutRePrecompute) {
  for (const BackendKind kind : {BackendKind::Cpu, BackendKind::HexagonHtp}) HybridGraphAndContextBinaryRoundtripWithoutRePrecomputeOn(kind);
}

// Mul repeats its second input and takes the shape of the first one. The fused operations have to give the same.
TEST_CASE(FusedOperationsHaveTheShapesOfTheirInputs) {
  for (const BackendKind kind : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    auto qnn = sdk::AcquireQnnBackend(rt.Get(), kind);
    DeviceConfig dcfg{};
    dcfg.transport = HexagonTransportMode::Simulator;
    auto dev = sdk::CreateDevice(rt.Get(), kind, dcfg);
    for (const char* op : {"RmsNorm", "SiLU"}) {
      for (const bool is_first : {true, false}) {
        for (const uint64_t other_rows : {uint64_t{1}, uint64_t{4}}) {
          constexpr uint64_t K = 8, R = 4;
          const uint64_t out_rows = is_first ? R : other_rows;
          std::vector<float> x(K * R), g(K * other_rows), results[2];
          for (size_t i = 0; i < x.size(); ++i) x[i] = 0.25f * static_cast<float>(i) - 3.0f;
          for (size_t i = 0; i < g.size(); ++i) g[i] = 1.0f + static_cast<float>(i);
          for (const bool is_fused : {false, true}) {
            QnnContextConfig ccfg{};
            ccfg.enable_fusion = is_fused;
            xpcom::ComPtr<IQnnContext> ctx;
            xpcom::ComPtr<IQnnGraph> graph;
            xpcom::ComPtr<ITensor> tx, tg, tmid, ty;
            ASSERT_EQ(qnn->CreateContext(dev.Get(), ccfg, ctx.Put()), xpcom::Result::Ok);
            ASSERT_EQ(ctx->CreateGraph("shapes", graph.Put()), xpcom::Result::Ok);
            const auto x_desc = TensorDesc::Make2D(DataType::F32, K, R);
            ASSERT_EQ(graph->CreateTensor("x", QnnTensorRole::AppWrite, x_desc, nullptr, {}, tx.Put()), xpcom::Result::Ok);
            ASSERT_EQ(graph->CreateTensor("g", QnnTensorRole::Static, TensorDesc::Make2D(DataType::F32, K, other_rows), nullptr,
                                          AsBytes(g), tg.Put()), xpcom::Result::Ok);
            ASSERT_EQ(graph->CreateTensor("mid", QnnTensorRole::Native, x_desc, nullptr, {}, tmid.Put()), xpcom::Result::Ok);
            ASSERT_EQ(graph->CreateTensor("y", QnnTensorRole::AppRead, TensorDesc::Make2D(DataType::F32, K, out_rows), nullptr, {},
                                          ty.Put()), xpcom::Result::Ok);
            ASSERT_EQ(sdk::AddNode(graph.Get(), "n0", kBuiltinPackageName, op, {}, {tx.Get()}, {tmid.Get()}), xpcom::Result::Ok);
            ASSERT_EQ(sdk::AddNode(graph.Get(), "n1", kBuiltinPackageName, "Mul", {},
                                   {is_first ? tmid.Get() : tg.Get(), is_first ? tg.Get() : tmid.Get()}, {ty.Get()}),
                      xpcom::Result::Ok);
            ASSERT_EQ(graph->Finalize(nullptr), xpcom::Result::Ok);
            ASSERT_EQ(tx->WriteData(AsBytes(x)), xpcom::Result::Ok);
            ASSERT_EQ(sdk::ExecuteGraph(graph.Get()), xpcom::Result::Ok);
            auto& out = results[is_fused ? 1 : 0];
            out.resize(K * out_rows);
            ASSERT_EQ(ty->ReadData(AsMutBytes(out)), xpcom::Result::Ok);
          }
          for (size_t i = 0; i < results[0].size(); ++i) EXPECT_NEAR(results[1][i], results[0][i], 1e-4);
        }
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(RegisterMemoryDmaFdZeroCopy) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    auto qnn = sdk::AcquireQnnBackend(rt.Get(), BackendKind::HexagonHtp);
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::HexagonHtp);
    xpcom::ComPtr<IQnnContext> ctx;
    ASSERT_EQ(qnn->CreateContext(dev.Get(), {}, ctx.Put()), xpcom::Result::Ok);

    xpcom::ComPtr<IDeviceBuffer> dma_buf;
    ASSERT_EQ(ctx->RegisterMemory(4242, 256, kBufferHostVisible, dma_buf.Put()), xpcom::Result::Ok);
    int32_t fd = -1;
    ASSERT_EQ(dma_buf->GetDmaFd(&fd), xpcom::Result::Ok);
    EXPECT_EQ(fd, 4242);

    xpcom::ComPtr<IQnnGraph> g;
    ASSERT_EQ(ctx->CreateGraph("dma_test", g.Put()), xpcom::Result::Ok);
    xpcom::ComPtr<ITensor> tx, ty;
    ASSERT_EQ(g->CreateTensor("x", QnnTensorRole::AppWrite, TensorDesc::Make1D(DataType::F32, 8), dma_buf.Get(), {}, tx.Put()), xpcom::Result::Ok);
    ASSERT_EQ(g->CreateTensor("y", QnnTensorRole::AppRead, TensorDesc::Make1D(DataType::F32, 8), nullptr, {}, ty.Put()), xpcom::Result::Ok);
    ASSERT_EQ(sdk::AddNode(g.Get(), "sc", kBuiltinPackageName, "Scale", {QnnParam::F32("factor", 4.0f)}, {tx.Get()}, {ty.Get()}), xpcom::Result::Ok);
    ASSERT_EQ(g->Finalize(nullptr), xpcom::Result::Ok);

    const std::vector<float> in(8, 3.0f);
    ASSERT_EQ(tx->WriteData(AsBytes(in)), xpcom::Result::Ok);
    ASSERT_EQ(sdk::ExecuteGraph(g.Get()), xpcom::Result::Ok);

    std::vector<float> out(8, 0.0f);
    ASSERT_EQ(ty->ReadData(AsMutBytes(out)), xpcom::Result::Ok);
    EXPECT_NEAR(out[0], 12.0, 1e-5);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

int main() { return litenpu_test::RunAll("test_qnn_qhpi"); }
