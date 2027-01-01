#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "core/cpu_kernels.hpp"
#include "core/quant.hpp"
#include "core/thread_pool.hpp"
#include "litenpu/sdk.hpp"
#include "test_harness.hpp"

using namespace litenpu;

// Test-only allocator: while g_fail_alloc_bytes is non-zero, allocations of at least that size throw.
static std::atomic<size_t> g_fail_alloc_bytes{0};

void* operator new(size_t size) {
  const size_t limit = g_fail_alloc_bytes.load(std::memory_order_relaxed);
  if (limit != 0u && size >= limit) throw std::bad_alloc();
  if (void* p = std::malloc(size != 0u ? size : 1u)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {

xpcom::ByteSlice AsBytes(const std::vector<float>& v) {
  return xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(float));
}

xpcom::MutableByteSlice AsMutBytes(std::vector<float>& v) {
  return xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(v.data()), v.size() * sizeof(float));
}

// What MulMat should compute for one output: int8 activations when they apply, else the F32 kernel.
float ExpectedMulMatDot(DataType dt, const void* w_row, const float* x, size_t k) {
  if (!core::UseInt8Activations(dt, k)) return core::VecDotToF32Scalar(dt, w_row, x, k);
  std::vector<int8_t> qs(k);
  std::vector<float> scales(k / 32), sums(k / 32);
  core::QuantizeInt8RowScalar(x, k, qs.data(), scales.data(), sums.data());
  return core::VecDotInt8Scalar(dt, w_row, {qs.data(), scales.data(), sums.data()}, k);
}

void RunMulMatQuantTest(DataType weight_type, float tolerance) {
  auto rt = sdk::AcquireRuntime();
  ASSERT_TRUE(rt != nullptr);
  EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

  DeviceConfig cfg{};
  cfg.transport = HexagonTransportMode::Simulator;
  auto dev = sdk::CreateBestDevice(rt.Get(), cfg);
  ASSERT_TRUE(dev != nullptr);

  constexpr uint64_t K = 64;
  constexpr uint64_t N = 8;
  constexpr uint64_t M = 3;

  std::vector<float> w_f32(K * N);
  std::vector<float> x_f32(K * M);
  for (size_t i = 0; i < w_f32.size(); ++i) {
    w_f32[i] = std::sin(static_cast<float>(i) * 0.17f);
  }
  for (size_t i = 0; i < x_f32.size(); ++i) {
    x_f32[i] = std::cos(static_cast<float>(i) * 0.23f);
  }

  // Reference F32 MulMat
  std::vector<float> ref(N * M, 0.0f);
  for (uint64_t m = 0; m < M; ++m) {
    for (uint64_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint64_t k = 0; k < K; ++k) {
        acc += static_cast<double>(w_f32[n * K + k]) * static_cast<double>(x_f32[m * K + k]);
      }
      ref[m * N + n] = static_cast<float>(acc);
    }
  }

  // Encode weights into target dtype
  const uint64_t row_bytes = ComputeRowBytes(weight_type, K);
  std::vector<uint8_t> w_encoded(static_cast<size_t>(row_bytes * N));
  for (uint64_t n = 0; n < N; ++n) {
    EXPECT_TRUE(core::QuantizeRowFromF32(
        weight_type, w_f32.data() + n * K, w_encoded.data() + n * row_bytes, K));
  }

  xpcom::ComPtr<IComputeGraph> g;
  ASSERT_TRUE(xpcom::Succeeded(dev->CreateGraph(g.Put())));
  xpcom::ComPtr<ITensor> tw, tx, ty;
  ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make2D(weight_type, K, N), tw.Put())));
  ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, K, M), tx.Put())));
  ASSERT_TRUE(xpcom::Succeeded(
      tw->WriteData(xpcom::ByteSlice(w_encoded.data(), w_encoded.size()))));
  ASSERT_TRUE(xpcom::Succeeded(tx->WriteData(AsBytes(x_f32))));
  ASSERT_TRUE(xpcom::Succeeded(g->MulMat(tw.Get(), tx.Get(), ty.Put())));
  ASSERT_TRUE(xpcom::Succeeded(g->Compute()));

  std::vector<float> out(N * M, 0.0f);
  ASSERT_TRUE(xpcom::Succeeded(ty->ReadData(AsMutBytes(out))));

  for (size_t i = 0; i < ref.size(); ++i) {
    EXPECT_NEAR(out[i], ref[i], tolerance);
  }
}

}  // namespace

TEST_CASE(MulMatF32F16Q8Q4) {
  RunMulMatQuantTest(DataType::F32, 1e-4f);
  RunMulMatQuantTest(DataType::F16, 1e-2f);
  RunMulMatQuantTest(DataType::Q8_0, 0.1f);
  RunMulMatQuantTest(DataType::Q4_0, 0.65f);
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(FusedVsUnfusedParityAndAttention) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    DeviceConfig fused_cfg{};
    fused_cfg.transport = HexagonTransportMode::Simulator;
    fused_cfg.enable_fusion = true;
    auto dev_fused = sdk::CreateBestDevice(rt.Get(), fused_cfg);

    DeviceConfig unfused_cfg{};
    unfused_cfg.transport = HexagonTransportMode::Simulator;
    unfused_cfg.enable_fusion = false;
    auto dev_unfused = sdk::CreateBestDevice(rt.Get(), unfused_cfg);

    const std::vector<float> x = {0.5f, -1.2f, 2.3f, -0.4f, 1.1f, 0.2f, -0.8f, 1.9f};
    const std::vector<float> gamma = {1.2f, 0.8f, 1.5f, 0.7f};
    const std::vector<float> up = {-0.5f, 0.3f, 1.4f, -1.1f, 0.9f, 0.2f, -0.6f, 0.4f};

    auto run_chain = [&](INpuDevice* dev, GraphProfileStats& out_stats) {
      std::vector<float> res(x.size(), 0.0f);
      xpcom::ComPtr<IComputeGraph> g;
      (void)dev->CreateGraph(g.Put());
      xpcom::ComPtr<ITensor> tx, tg, tu, t1, t2, t3, t4;
      (void)g->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, 4, 2), tx.Put());
      (void)g->CreateNodeTensor(TensorDesc::Make1D(DataType::F32, 4), tg.Put());
      (void)g->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, 4, 2), tu.Put());
      (void)tx->WriteData(AsBytes(x));
      (void)tg->WriteData(AsBytes(gamma));
      (void)tu->WriteData(AsBytes(up));
      (void)g->RmsNorm(tx.Get(), 1e-5f, t1.Put());
      (void)g->Mul(t1.Get(), tg.Get(), t2.Put());
      (void)g->SiLU(t2.Get(), t3.Put());
      (void)g->Mul(t3.Get(), tu.Get(), t4.Put());
      (void)g->Compile();
      (void)g->GetProfileStats(&out_stats);
      (void)g->Compute();
      (void)t4->ReadData(AsMutBytes(res));
      return res;
    };

    GraphProfileStats s_fused{}, s_unfused{};
    auto y_fused = run_chain(dev_fused.Get(), s_fused);
    auto y_unfused = run_chain(dev_unfused.Get(), s_unfused);

    EXPECT_EQ(s_fused.fused_node_count, 2u);
    EXPECT_EQ(s_unfused.fused_node_count, 0u);
    for (size_t i = 0; i < y_fused.size(); ++i) {
      EXPECT_NEAR(y_fused[i], y_unfused[i], 1e-5);
    }

    // FlashAttention causal + GQA test (n_heads=4, n_kv_heads=2, head_dim=4, seq=3).
    constexpr uint64_t D = 4, H = 4, KVH = 2, T = 3;
    std::vector<float> q_data(D * H * T), k_data(D * KVH * T), v_data(D * KVH * T);
    for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = std::sin(static_cast<float>(i) * 0.3f);
    for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = std::cos(static_cast<float>(i) * 0.25f);
    for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = std::sin(static_cast<float>(i) * 0.4f + 0.5f);

    xpcom::ComPtr<IComputeGraph> g;
    ASSERT_TRUE(xpcom::Succeeded(dev_fused->CreateGraph(g.Put())));
    xpcom::ComPtr<ITensor> tq, tk_in, tv_in, tk_cache, tv_cache, tout;
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, D, H, T), tq.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, D, KVH, T), tk_in.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, D, KVH, T), tv_in.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, D, KVH, 8), tk_cache.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, D, KVH, 8), tv_cache.Put())));
    ASSERT_TRUE(xpcom::Succeeded(tq->WriteData(AsBytes(q_data))));
    ASSERT_TRUE(xpcom::Succeeded(tk_in->WriteData(AsBytes(k_data))));
    ASSERT_TRUE(xpcom::Succeeded(tv_in->WriteData(AsBytes(v_data))));

    ASSERT_TRUE(xpcom::Succeeded(g->SetRows(tk_cache.Get(), tk_in.Get(), 0)));
    ASSERT_TRUE(xpcom::Succeeded(g->SetRows(tv_cache.Get(), tv_in.Get(), 0)));
    FlashAttnParams fa{0, static_cast<int32_t>(T), 0.0f, 1u};
    ASSERT_TRUE(xpcom::Succeeded(g->FlashAttention(tq.Get(), tk_cache.Get(), tv_cache.Get(), fa, tout.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->Compute()));

    std::vector<float> fa_out(D * H * T, 0.0f);
    ASSERT_TRUE(xpcom::Succeeded(tout->ReadData(AsMutBytes(fa_out))));

    // Token 0 must attend only to KV position 0 => output equals V[0] for each GQA group.
    for (uint64_t h = 0; h < H; ++h) {
      const uint64_t kv_h = h / (H / KVH);
      for (uint64_t d = 0; d < D; ++d) {
        EXPECT_NEAR(fa_out[h * D + d], v_data[kv_h * D + d], 1e-5);
      }
    }

    // RoPE norm preservation check: ||RoPE(x)|| == ||x|| for every head vector.
    xpcom::ComPtr<IComputeGraph> rg;
    ASSERT_TRUE(xpcom::Succeeded(dev_fused->CreateGraph(rg.Put())));
    xpcom::ComPtr<ITensor> rx, ry;
    ASSERT_TRUE(xpcom::Succeeded(rg->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, D, H, T), rx.Put())));
    ASSERT_TRUE(xpcom::Succeeded(rx->WriteData(AsBytes(q_data))));
    RoPEParams rp{5, 10000.0f, 1.0f, static_cast<uint32_t>(D)};
    ASSERT_TRUE(xpcom::Succeeded(rg->RoPE(rx.Get(), rp, ry.Put())));
    ASSERT_TRUE(xpcom::Succeeded(rg->Compute()));
    std::vector<float> rope_out(q_data.size(), 0.0f);
    ASSERT_TRUE(xpcom::Succeeded(ry->ReadData(AsMutBytes(rope_out))));
    for (size_t vec = 0; vec < H * T; ++vec) {
      double n0 = 0.0, n1 = 0.0;
      for (size_t d = 0; d < D; ++d) {
        const double a = q_data[vec * D + d];
        const double b = rope_out[vec * D + d];
        n0 += a * a;
        n1 += b * b;
      }
      EXPECT_NEAR(n0, n1, 1e-5);
    }

    // Softmax rows sum to 1.
    xpcom::ComPtr<IComputeGraph> sg;
    ASSERT_TRUE(xpcom::Succeeded(dev_fused->CreateGraph(sg.Put())));
    xpcom::ComPtr<ITensor> sx, sy;
    ASSERT_TRUE(xpcom::Succeeded(sg->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, 4, 2), sx.Put())));
    ASSERT_TRUE(xpcom::Succeeded(sx->WriteData(AsBytes(x))));
    ASSERT_TRUE(xpcom::Succeeded(sg->Softmax(sx.Get(), sy.Put())));
    ASSERT_TRUE(xpcom::Succeeded(sg->Compute()));
    std::vector<float> sm(x.size(), 0.0f);
    ASSERT_TRUE(xpcom::Succeeded(sy->ReadData(AsMutBytes(sm))));
    EXPECT_NEAR(sm[0] + sm[1] + sm[2] + sm[3], 1.0, 1e-5);
    EXPECT_NEAR(sm[4] + sm[5] + sm[6] + sm[7], 1.0, 1e-5);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(KQuantDequantVecDotAndMulMat) {
  constexpr size_t K = 512;  // 2 full 256-element K-quant super-blocks
  constexpr size_t N = 4;
  constexpr size_t M = 2;

  std::vector<float> w_f32(K * N);
  std::vector<float> x_f32(K * M);
  for (size_t i = 0; i < w_f32.size(); ++i) {
    w_f32[i] = std::sin(static_cast<float>(i) * 0.17f) * 1.5f +
               std::cos(static_cast<float>(i) * 0.03f) * 0.4f;
  }
  for (size_t i = 0; i < x_f32.size(); ++i) {
    x_f32[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.9f;
  }

  auto measure_rmse = [&](DataType dt) -> double {
    const uint64_t rb = ComputeRowBytes(dt, K);
    std::vector<uint8_t> qbuf(static_cast<size_t>(rb));
    EXPECT_TRUE(core::QuantizeRowFromF32(dt, w_f32.data(), qbuf.data(), K));
    std::vector<float> deq(K, 0.0f);
    core::DequantizeRowToF32(dt, qbuf.data(), deq.data(), K);

    // Direct VecDotToF32 must match dot(deq, x_f32) to floating-point precision.
    double ref_dot = 0.0;
    double sq_err = 0.0;
    for (size_t i = 0; i < K; ++i) {
      const double diff = static_cast<double>(deq[i]) - static_cast<double>(w_f32[i]);
      sq_err += diff * diff;
      ref_dot += static_cast<double>(deq[i]) * static_cast<double>(x_f32[i]);
    }
    const float direct_dot = core::VecDotToF32(dt, qbuf.data(), x_f32.data(), K);
    EXPECT_NEAR(direct_dot, ref_dot, 1e-3);
    return std::sqrt(sq_err / static_cast<double>(K));
  };

  const double rmse_q4_1 = measure_rmse(DataType::Q4_1);
  const double rmse_q5_0 = measure_rmse(DataType::Q5_0);
  const double rmse_q5_1 = measure_rmse(DataType::Q5_1);
  const double rmse_q4k = measure_rmse(DataType::Q4_K);
  const double rmse_q5k = measure_rmse(DataType::Q5_K);
  const double rmse_q6k = measure_rmse(DataType::Q6_K);
  EXPECT_TRUE(rmse_q5_1 < rmse_q4_1);
  EXPECT_TRUE(rmse_q5_0 < 0.06);
  EXPECT_TRUE(rmse_q6k < rmse_q5k);
  EXPECT_TRUE(rmse_q5k < rmse_q4k);
  EXPECT_TRUE(rmse_q4k < 0.08);
  EXPECT_TRUE(rmse_q6k < 0.02);

  // Full MulMat parity on both Hexagon HTP and CPU backends for Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K.
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    DeviceConfig hcfg{};
    hcfg.transport = HexagonTransportMode::Simulator;
    auto hex_dev = sdk::CreateBestDevice(rt.Get(), hcfg);
    ASSERT_TRUE(hex_dev != nullptr);

    xpcom::ComPtr<INpuBackend> cpu_be;
    ASSERT_TRUE(xpcom::Succeeded(rt->FindBackend(BackendKind::Cpu, cpu_be.Put())));
    xpcom::ComPtr<INpuDevice> cpu_dev;
    ASSERT_TRUE(xpcom::Succeeded(cpu_be->CreateDevice(DeviceConfig{}, cpu_dev.Put())));

    for (DataType dt : {DataType::Q4_1, DataType::Q5_0, DataType::Q5_1,
                        DataType::Q4_K, DataType::Q5_K, DataType::Q6_K}) {
      const uint64_t rb = ComputeRowBytes(dt, K);
      std::vector<uint8_t> w_q(static_cast<size_t>(rb * N));
      for (size_t n = 0; n < N; ++n) {
        ASSERT_TRUE(core::QuantizeRowFromF32(dt, w_f32.data() + n * K, w_q.data() + n * rb, K));
      }

      auto run_on = [&](INpuDevice* dev) -> std::vector<float> {
        xpcom::ComPtr<IComputeGraph> g;
        EXPECT_TRUE(xpcom::Succeeded(dev->CreateGraph(g.Put())));
        xpcom::ComPtr<ITensor> tw, tx, ty;
        EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make2D(dt, K, N), tw.Put())));
        EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, K, M), tx.Put())));
        EXPECT_TRUE(xpcom::Succeeded(tw->WriteData(xpcom::ByteSlice(w_q.data(), w_q.size()))));
        EXPECT_TRUE(xpcom::Succeeded(tx->WriteData(AsBytes(x_f32))));
        EXPECT_TRUE(xpcom::Succeeded(g->MulMat(tw.Get(), tx.Get(), ty.Put())));
        EXPECT_TRUE(xpcom::Succeeded(g->Compute()));
        std::vector<float> out(N * M, 0.0f);
        EXPECT_TRUE(xpcom::Succeeded(ty->ReadData(AsMutBytes(out))));
        return out;
      };

      const std::vector<float> y_hex = run_on(hex_dev.Get());
      const std::vector<float> y_cpu = run_on(cpu_dev.Get());
      for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
          const float expected = ExpectedMulMatDot(dt, w_q.data() + n * rb, x_f32.data() + m * K, K);
          EXPECT_NEAR(y_hex[m * N + n], expected, 1e-4);
          EXPECT_NEAR(y_cpu[m * N + n], expected, 1e-4);
        }
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(RoPENeoxVsNormal) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    DeviceConfig hcfg{};
    hcfg.transport = HexagonTransportMode::Simulator;
    auto hex_dev = sdk::CreateBestDevice(rt.Get(), hcfg);
    ASSERT_TRUE(hex_dev != nullptr);

    const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    constexpr uint32_t D = 4;
    constexpr int32_t pos = 3;
    constexpr float base = 10000.0f;

    auto run_rope = [&](bool neox) -> std::vector<float> {
      xpcom::ComPtr<IComputeGraph> g;
      EXPECT_TRUE(xpcom::Succeeded(hex_dev->CreateGraph(g.Put())));
      xpcom::ComPtr<ITensor> tx, ty;
      EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, D, 1, 1), tx.Put())));
      EXPECT_TRUE(xpcom::Succeeded(tx->WriteData(AsBytes(x))));
      RoPEParams rp{};
      rp.start_pos = pos;
      rp.freq_base = base;
      rp.freq_scale = 1.0f;
      rp.n_dims = D;
      rp.SetNeox(neox);
      EXPECT_TRUE(xpcom::Succeeded(g->RoPE(tx.Get(), rp, ty.Put())));
      EXPECT_TRUE(xpcom::Succeeded(g->Compute()));
      std::vector<float> out(D, 0.0f);
      EXPECT_TRUE(xpcom::Succeeded(ty->ReadData(AsMutBytes(out))));
      return out;
    };

    const std::vector<float> y_norm = run_rope(false);
    const std::vector<float> y_neox = run_rope(true);

    // Analytical verification:
    // i=0 -> freq = 1.0, theta0 = 3.0
    // i=1 -> freq = 10000^(-2/4) = 0.01, theta1 = 0.03
    const float c0 = std::cos(3.0f);
    const float s0 = std::sin(3.0f);
    const float c1 = std::cos(0.03f);
    const float s1 = std::sin(0.03f);

    // Normal: pairs (0,1) with theta0, (2,3) with theta1
    EXPECT_NEAR(y_norm[0], x[0] * c0 - x[1] * s0, 1e-5);
    EXPECT_NEAR(y_norm[1], x[0] * s0 + x[1] * c0, 1e-5);
    EXPECT_NEAR(y_norm[2], x[2] * c1 - x[3] * s1, 1e-5);
    EXPECT_NEAR(y_norm[3], x[2] * s1 + x[3] * c1, 1e-5);

    // NeoX: pairs (0,2) with theta0, (1,3) with theta1
    EXPECT_NEAR(y_neox[0], x[0] * c0 - x[2] * s0, 1e-5);
    EXPECT_NEAR(y_neox[2], x[0] * s0 + x[2] * c0, 1e-5);
    EXPECT_NEAR(y_neox[1], x[1] * c1 - x[3] * s1, 1e-5);
    EXPECT_NEAR(y_neox[3], x[1] * s1 + x[3] * c1, 1e-5);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(RoPEWithFreqFactors) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_TRUE(xpcom::Succeeded(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH)));

    const BackendKind backends[] = {BackendKind::Cpu, BackendKind::HexagonHtp};
    for (BackendKind kind : backends) {
      auto dev = sdk::CreateDevice(rt.Get(), kind);
      ASSERT_TRUE(dev != nullptr);

      const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
      const std::vector<float> freqs = {2.0f, 8.0f};

      xpcom::ComPtr<IComputeGraph> g;
      ASSERT_TRUE(xpcom::Succeeded(dev->CreateGraph(g.Put())));

      xpcom::ComPtr<ITensor> tx, tf;
      ASSERT_TRUE(xpcom::Succeeded(
          g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, 4, 1, 1), tx.Put())));
      ASSERT_TRUE(xpcom::Succeeded(
          g->CreateNodeTensor(TensorDesc::Make1D(DataType::F32, 2), tf.Put())));
      ASSERT_TRUE(xpcom::Succeeded(tx->WriteData(AsBytes(x))));
      ASSERT_TRUE(xpcom::Succeeded(tf->WriteData(AsBytes(freqs))));

      RoPEParams rp_norm{};
      rp_norm.start_pos = 3;
      rp_norm.freq_base = 10000.0f;
      rp_norm.freq_scale = 1.0f;
      rp_norm.n_dims = 4;

      RoPEParams rp_neox = rp_norm;
      rp_neox.SetNeox(true);

      xpcom::ComPtr<IRoPEFreqExt> ext;
      ASSERT_TRUE(xpcom::Succeeded(
          g->QueryInterface(xpcom::InterfaceId<IRoPEFreqExt>(),
                            reinterpret_cast<void**>(ext.Put()))));
      ASSERT_TRUE(ext != nullptr);

      xpcom::ComPtr<ITensor> out_norm, out_neox;
      ASSERT_TRUE(xpcom::Succeeded(ext->RoPEWithFreqs(tx.Get(), tf.Get(), rp_norm, out_norm.Put())));
      ASSERT_TRUE(xpcom::Succeeded(ext->RoPEWithFreqs(tx.Get(), tf.Get(), rp_neox, out_neox.Put())));
      ASSERT_TRUE(xpcom::Succeeded(g->Compile()));
      ASSERT_TRUE(xpcom::Succeeded(g->Compute()));

      std::vector<float> y_norm(4, 0.0f);
      std::vector<float> y_neox(4, 0.0f);
      ASSERT_TRUE(xpcom::Succeeded(out_norm->ReadData(AsMutBytes(y_norm))));
      ASSERT_TRUE(xpcom::Succeeded(out_neox->ReadData(AsMutBytes(y_neox))));

      // i=0 -> freq = 1.0 / 2.0 = 0.5, theta0 = 1.5
      // i=1 -> freq = 0.01 / 8.0 = 0.00125, theta1 = 0.00375
      const float c0 = std::cos(1.5f);
      const float s0 = std::sin(1.5f);
      const float c1 = std::cos(0.00375f);
      const float s1 = std::sin(0.00375f);

      EXPECT_NEAR(y_norm[0], x[0] * c0 - x[1] * s0, 1e-5);
      EXPECT_NEAR(y_norm[1], x[0] * s0 + x[1] * c0, 1e-5);
      EXPECT_NEAR(y_norm[2], x[2] * c1 - x[3] * s1, 1e-5);
      EXPECT_NEAR(y_norm[3], x[2] * s1 + x[3] * c1, 1e-5);

      EXPECT_NEAR(y_neox[0], x[0] * c0 - x[2] * s0, 1e-5);
      EXPECT_NEAR(y_neox[2], x[0] * s0 + x[2] * c0, 1e-5);
      EXPECT_NEAR(y_neox[1], x[1] * c1 - x[3] * s1, 1e-5);
      EXPECT_NEAR(y_neox[3], x[1] * s1 + x[3] * c1, 1e-5);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(SimdVsScalarDotParity) {
  const DataType kTypes[] = {
      DataType::F32, DataType::F16, DataType::BF16,
      DataType::Q8_0, DataType::Q4_0, DataType::Q4_1, DataType::Q5_0, DataType::Q5_1,
      DataType::Q4_K, DataType::Q5_K, DataType::Q6_K,
  };
  const size_t kLengths[] = {17, 32, 37, 131, 256, 300, 512, 576};

  for (DataType dt : kTypes) {
    for (size_t k : kLengths) {
      std::vector<float> w_f32(k);
      std::vector<float> x_f32(k);
      for (size_t i = 0; i < k; ++i) {
        w_f32[i] = std::sin(static_cast<float>(i) * 0.173f + static_cast<float>(dt) * 0.31f) * 1.7f - 0.25f;
        x_f32[i] = std::cos(static_cast<float>(i) * 0.119f - 0.4f) * 1.3f + 0.15f;
      }
      const size_t row_bytes = static_cast<size_t>(ComputeRowBytes(dt, k));
      std::vector<uint8_t> w_q(row_bytes, 0);
      ASSERT_TRUE(core::QuantizeRowFromF32(dt, w_f32.data(), w_q.data(), k));

      const float ref = core::VecDotToF32Scalar(dt, w_q.data(), x_f32.data(), k);
      const float got = core::VecDotToF32(dt, w_q.data(), x_f32.data(), k);
      const float tol = std::max(1e-4f, std::fabs(ref) * 1e-5f);
      EXPECT_NEAR(got, ref, tol);
    }
  }
}

constexpr DataType kKvTypes[] = {DataType::F32, DataType::F16, DataType::Q8_0, DataType::Q4_0};

TEST_CASE(ScaleAddMatchesExpandedValues) {
  for (DataType dt : {DataType::F32, DataType::F16, DataType::BF16, DataType::Q8_0, DataType::Q4_0,
                      DataType::Q5_1, DataType::Q6_K}) {
    for (size_t k : {32u, 48u, 64u, 128u, 300u, 512u}) {
      std::vector<float> v(k), expanded(k), acc(k + 1, 7.0f);
      for (size_t i = 0; i < k; ++i) v[i] = std::sin(static_cast<float>(i) * 0.37f) * 2.0f - 0.1f;
      std::vector<uint8_t> row(static_cast<size_t>(ComputeRowBytes(dt, k)));
      ASSERT_TRUE(core::QuantizeRowFromF32(dt, v.data(), row.data(), k));
      core::DequantizeRowToF32(dt, row.data(), expanded.data(), k);
      for (size_t i = 0; i < k; ++i) acc[i] = static_cast<float>(i % 7) - 3.0f;
      auto scalar = acc;
      core::VecScaleAdd(dt, row.data(), 0.7f, 0.3f, acc.data(), k);
      core::VecScaleAddScalar(dt, row.data(), 0.7f, 0.3f, scalar.data(), k);
      for (size_t i = 0; i < k; ++i) {
        const float want = (static_cast<float>(i % 7) - 3.0f) * 0.3f + expanded[i] * 0.7f;
        EXPECT_NEAR(acc[i], want, 1e-5);
        EXPECT_NEAR(scalar[i], want, 1e-5);
      }
      EXPECT_EQ(acc[k], 7.0f);  // nothing written past the end
    }
  }
}

// The states of recurrent models, with sizes that do not fill a SIMD register.
TEST_CASE(StateUpdatesMatchTheFormula) {
  for (size_t n : {size_t{0}, size_t{1}, size_t{7}, size_t{8}, size_t{16}, size_t{23}, size_t{31}, size_t{64}}) {
    for (bool one_keep : {false, true}) {
      std::vector<float> keep(n + 1u), add(n + 1u), out(n + 1u), state(n + 1u, 7.0f);
      for (size_t i = 0; i < n; ++i) {
        const float x = static_cast<float>(i);
        keep[i] = 0.5f + 0.4f * std::sin(x);
        add[i] = std::cos(x * 0.7f);
        out[i] = std::sin(x * 1.3f) - 0.2f;
        state[i] = std::cos(x * 0.3f) * 2.0f;
      }
      auto scalar = state;
      const auto before = state;
      const float sum = core::VecUpdateState(state.data(), keep.data(), one_keep, add.data(), 1.5f, out.data(), n);
      const float scalar_sum =
          core::VecUpdateStateScalar(scalar.data(), keep.data(), one_keep, add.data(), 1.5f, out.data(), n);
      float want_sum = 0.0f;
      for (size_t i = 0; i < n; ++i) {
        const float want = before[i] * keep[one_keep ? 0u : i] + add[i] * 1.5f;
        want_sum += want * out[i];
        EXPECT_NEAR(state[i], want, 1e-6);
        EXPECT_NEAR(scalar[i], want, 1e-6);
      }
      EXPECT_NEAR(sum, want_sum, 1e-5);
      EXPECT_NEAR(scalar_sum, want_sum, 1e-5);
      EXPECT_EQ(state[n], 7.0f);  // nothing written past the end
      EXPECT_EQ(scalar[n], 7.0f);
    }
  }
}

// SetRows and FlashAttention through every pair of cache types, compared with attention computed directly
// from the values the cache really holds.
TEST_CASE(AttentionWithSmallKvCacheTypes) {
  constexpr uint32_t kDim = 64, kHeads = 4, kKvHeads = 2, kLen = 9, kTok = 3;
  const auto view = [&](DataType dt, void* data, uint32_t heads, uint32_t len) {
    return core::KernelTensorView::FromDesc(data, TensorDesc::Make3D(dt, kDim, heads, len));
  };
  const auto wave = [](size_t n, float f) {
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = std::sin(static_cast<float>(i) * f) * (1.0f + static_cast<float>(i % 5));
    return x;
  };
  auto k = wave(kDim * kKvHeads * kLen, 0.71f);
  auto v = wave(kDim * kKvHeads * kLen, 0.43f);
  auto q = wave(kDim * kHeads * kTok, 0.29f);

  for (DataType kt : kKvTypes) {
    for (DataType vt : kKvTypes) {
      std::vector<uint8_t> kc(static_cast<size_t>(ComputeRowBytes(kt, kDim)) * kKvHeads * (kLen + 1), 0);
      std::vector<uint8_t> vc(static_cast<size_t>(ComputeRowBytes(vt, kDim)) * kKvHeads * (kLen + 1), 0);
      const auto kv = view(kt, kc.data(), kKvHeads, kLen + 1);
      const auto vv = view(vt, vc.data(), kKvHeads, kLen + 1);
      const auto set = [&](const core::KernelTensorView& cache, std::vector<float>& src) {
        HtpOpDesc op{};
        op.opcode = HTP_OP_SET_ROWS;
        op.params[0] = 0;
        const core::KernelTensorView srcs[] = {cache, view(DataType::F32, src.data(), kKvHeads, kLen)};
        return core::ExecuteHtpOp(op, srcs, 2, nullptr, 0, nullptr);
      };
      ASSERT_EQ(set(kv, k), HTP_STATUS_OK);
      ASSERT_EQ(set(vv, v), HTP_STATUS_OK);

      for (uint32_t window : {0u, 1u, 4u, 8u, 100u}) {
        std::vector<float> out(kDim * kHeads * kTok);
        HtpOpDesc op{};
        op.opcode = HTP_OP_FLASH_ATTN;
        op.params[0] = kLen - kTok;
        op.params[1] = kLen;
        op.params[2] = core::PackFloatParam(0.0f);
        op.params[3] = 1;
        op.params[4] = static_cast<int32_t>(window);
        const core::KernelTensorView srcs[] = {view(DataType::F32, q.data(), kHeads, kTok), kv, vv};
        const core::KernelTensorView dsts[] = {view(DataType::F32, out.data(), kHeads, kTok)};
        ASSERT_EQ(core::ExecuteHtpOp(op, srcs, 3, dsts, 1, nullptr), HTP_STATUS_OK);

        std::vector<float> kf(k.size()), vf(v.size());
        for (size_t r = 0; r < kKvHeads * kLen; ++r) {
          core::DequantizeRowToF32(kt, kc.data() + r * kv.nb[1], kf.data() + r * kDim, kDim);
          core::DequantizeRowToF32(vt, vc.data() + r * vv.nb[1], vf.data() + r * kDim, kDim);
        }
        const double tolerance = (vt == DataType::Q4_0) ? 0.7 : (vt == DataType::F32) ? 0.0 : 0.05;
        for (size_t i = 0; i < v.size(); ++i) EXPECT_NEAR(vf[i], v[i], tolerance);  // the cache holds the input
        for (uint32_t t = 0; t < kTok; ++t) {
          for (uint32_t h = 0; h < kHeads; ++h) {
            const uint32_t visible = kLen - kTok + t + 1;
            const uint32_t first = (window == 0 || window >= visible) ? 0 : visible - window;
            std::vector<double> w(visible);
            double top = -1e300, sum = 0.0;
            for (uint32_t p = first; p < visible; ++p) {
              for (uint32_t d = 0; d < kDim; ++d) {
                w[p] += static_cast<double>(q[(t * kHeads + h) * kDim + d]) * kf[(p * kKvHeads + h / 2) * kDim + d];
              }
              w[p] /= std::sqrt(static_cast<double>(kDim));
              top = std::max(top, w[p]);
            }
            for (uint32_t p = first; p < visible; ++p) sum += (w[p] = std::exp(w[p] - top));
            for (uint32_t d = 0; d < kDim; ++d) {
              double want = 0.0;
              for (uint32_t p = first; p < visible; ++p) want += w[p] / sum * vf[(p * kKvHeads + h / 2) * kDim + d];
              EXPECT_NEAR(out[(t * kHeads + h) * kDim + d], want, 2e-4);
            }
          }
        }
      }
    }
  }
}

TEST_CASE(KvCacheKernelsRejectTypesThatDoNotFit) {
  std::vector<float> mem(4096, 0.0f);
  const auto view = [&](DataType dt, uint32_t dim, uint32_t len, size_t offset) {
    return core::KernelTensorView::FromDesc(mem.data() + offset, TensorDesc::Make3D(dt, dim, 2, len));
  };
  const auto set_rows = [&](DataType to, DataType from, uint32_t dim) {
    HtpOpDesc op{};
    op.opcode = HTP_OP_SET_ROWS;
    const core::KernelTensorView srcs[] = {view(to, dim, 4, 0), view(from, dim, 1, 2048)};
    return core::ExecuteHtpOp(op, srcs, 2, nullptr, 0, nullptr);
  };
  EXPECT_EQ(set_rows(DataType::Q8_0, DataType::F32, 64), HTP_STATUS_OK);
  EXPECT_EQ(set_rows(DataType::Q8_0, DataType::Q8_0, 64), HTP_STATUS_OK);
  EXPECT_EQ(set_rows(DataType::F32, DataType::Q4_0, 64), HTP_STATUS_OK);
  EXPECT_EQ(set_rows(DataType::F16, DataType::F32, 48), HTP_STATUS_OK);
  EXPECT_EQ(set_rows(DataType::Q8_0, DataType::F32, 48), HTP_STATUS_INVAL_PARAMS);
  EXPECT_EQ(set_rows(DataType::F32, DataType::Q4_0, 48), HTP_STATUS_INVAL_PARAMS);
  EXPECT_EQ(set_rows(DataType::Q8_0, DataType::F16, 64), HTP_STATUS_NO_SUPPORT);
  EXPECT_EQ(set_rows(DataType::I32, DataType::F32, 64), HTP_STATUS_NO_SUPPORT);
  const auto unknown = static_cast<DataType>(999);
  EXPECT_EQ(set_rows(unknown, DataType::F32, 64), HTP_STATUS_NO_SUPPORT);
  EXPECT_EQ(set_rows(unknown, unknown, 64), HTP_STATUS_NO_SUPPORT);
  EXPECT_EQ(set_rows(DataType::MXFP4, DataType::F32, 64), HTP_STATUS_NO_SUPPORT);  // can only be read

  const auto attend = [&](DataType k, DataType v, uint32_t dim, int32_t window = 0, int32_t start = 0) {
    HtpOpDesc op{};
    op.opcode = HTP_OP_FLASH_ATTN;
    op.params[1] = 1;
    op.params[0] = start;
    op.params[4] = window;
    const core::KernelTensorView srcs[] = {view(DataType::F32, dim, 1, 0), view(k, dim, 4, 1024),
                                           view(v, dim, 4, 2048)};
    const core::KernelTensorView dsts[] = {view(DataType::F32, dim, 1, 3072)};
    return core::ExecuteHtpOp(op, srcs, 3, dsts, 1, nullptr);
  };
  EXPECT_EQ(attend(DataType::Q8_0, DataType::F16, 64), HTP_STATUS_OK);
  EXPECT_EQ(attend(DataType::Q8_0, DataType::F32, 48), HTP_STATUS_INVAL_PARAMS);
  EXPECT_EQ(attend(DataType::F32, DataType::Q4_0, 48), HTP_STATUS_INVAL_PARAMS);
  EXPECT_EQ(attend(DataType::I32, DataType::F32, 64), HTP_STATUS_INVAL_PARAMS);
  EXPECT_EQ(attend(DataType::F32, unknown, 64), HTP_STATUS_INVAL_PARAMS);
  EXPECT_EQ(attend(DataType::F32, DataType::F32, 64, -1), HTP_STATUS_INVAL_PARAMS);
  for (int32_t start : {INT32_MIN, INT32_MAX}) {  // must not overflow (checked by UBSan)
    EXPECT_EQ(attend(DataType::F32, DataType::F32, 64, INT32_MAX, start), HTP_STATUS_OK);
  }
}

constexpr DataType kInt8WeightTypes[] = {DataType::Q8_0, DataType::Q4_0, DataType::Q4_1, DataType::Q5_0,
                                         DataType::Q5_1, DataType::Q4_K, DataType::Q5_K, DataType::Q6_K,
                                         DataType::Q2_K, DataType::Q3_K, DataType::IQ4_NL, DataType::IQ4_XS,
                                         DataType::IQ1_S, DataType::IQ1_M, DataType::IQ2_XXS, DataType::IQ2_XS,
                                         DataType::IQ2_S, DataType::IQ3_XXS, DataType::IQ3_S, DataType::TQ1_0,
                                         DataType::TQ2_0, DataType::MXFP4};

// IQ1_M spreads the FP16 scale of a block over the high bits of four 16-bit words at the end.
void SetIq1MScale(uint8_t* block, uint16_t scale) {
  for (size_t i = 0; i < 4u; ++i) {
    uint8_t& byte = block[48u + 2u * i + 1u];
    byte = static_cast<uint8_t>((byte & 0x0F) | (((scale >> (4u * i)) & 15u) << 4));
  }
}

// Gives a block of random bytes a sane scale, and an offset of -2 * scale if the format stores one.
void SetBlockScale(DataType dt, uint8_t* p, size_t block_bytes, float scale) {
  const uint16_t d = core::Fp32ToFp16(scale);
  const uint16_t m = core::Fp32ToFp16(-2.0f * scale);
  if (dt == DataType::IQ1_M) {
    SetIq1MScale(p, d);
    return;
  }
  if (dt == DataType::MXFP4) {
    p[0] = static_cast<uint8_t>(118u + p[0] % 8u);  // around 1/100
    return;
  }
  const bool scale_last = dt == DataType::Q6_K || dt == DataType::Q3_K || dt == DataType::TQ1_0 || dt == DataType::TQ2_0;
  const size_t at = scale_last ? block_bytes - 2 : dt == DataType::Q2_K ? block_bytes - 4 : 0;
  std::memcpy(p + at, &d, 2);
  if (dt == DataType::Q2_K) std::memcpy(p + at + 2, &m, 2);
  if (dt == DataType::Q4_1 || dt == DataType::Q5_1 || dt == DataType::Q4_K || dt == DataType::Q5_K) {
    std::memcpy(p + 2, &m, 2);
  }
}

// Checks that panels give the same bits as single rows, and calls check(token, fast result, reference) for 8 tokens made from x: token t is x shifted by t and, if t is odd, negated.
template <typename Check>
void ForEachPanelToken(DataType dt, const std::vector<uint8_t>& w, const std::vector<float>& x, size_t n_tokens, Check check) {
  const size_t k = x.size();
  constexpr size_t kTokens = core::kInt8PanelRows;
  std::vector<std::vector<int8_t>> qs(kTokens, std::vector<int8_t>(k));
  std::vector<std::vector<float>> scales(kTokens, std::vector<float>(k / 32)), sums = scales;
  std::vector<core::Int8Row> rows;
  for (size_t t = 0; t < n_tokens; ++t) {
    std::vector<float> row(k);
    for (size_t i = 0; i < k; ++i) row[i] = x[(i + t) % k] * (t % 2u ? -1.0f : 1.0f);
    core::QuantizeInt8Row(row.data(), k, qs[t].data(), scales[t].data(), sums[t].data());
    rows.push_back({qs[t].data(), scales[t].data(), sums[t].data()});
  }
  // Panels for 8 tokens, and for 4 if that is enough.
  for (size_t panel_rows : {core::kInt8PanelRows, core::kInt8HalfPanelRows}) {
    if (n_tokens > panel_rows) continue;
    std::vector<int8_t> panel_qs(k * kTokens, 99);
    std::vector<float> panel_scales(k / 32 * kTokens, 99.0f), panel_sums(k / 32 * kTokens, 99.0f);
    std::vector<float> panel_half_sums(k / 16 * kTokens, 99.0f);
    core::PackInt8Panel(rows.data(), n_tokens, k, panel_qs.data(), panel_scales.data(), panel_sums.data(),
                        panel_half_sums.data(), panel_rows);
    const core::Int8Panel panel{panel_qs.data(), panel_scales.data(), panel_sums.data(), panel_half_sums.data(), panel_rows};
    const auto run = [&](auto panel_kernel, auto row_kernel) {
      float result[core::kInt8PanelRows];
      panel_kernel(dt, w.data(), panel, k, result);
      for (size_t t = 0; t < panel_rows; ++t) {
        EXPECT_EQ(result[t], t < n_tokens ? row_kernel(dt, w.data(), rows[t], k) : 0.0f);
        check(t, result[t], t < n_tokens ? core::VecDotInt8Scalar(dt, w.data(), rows[t], k) : 0.0f);
      }
    };
    run(core::VecDotInt8PanelScalar, core::VecDotInt8Scalar);
    run(core::VecDotInt8Panel, core::VecDotInt8);
#if defined(__aarch64__) || defined(_M_ARM64)
    run(core::VecDotInt8PanelNeon, core::VecDotInt8Neon);
#endif
  }
}

TEST_CASE(Int8ActivationKernelsMatchReference) {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> byte(0, 255);
  std::normal_distribution<float> normal;
  for (DataType dt : kInt8WeightTypes) {
    const size_t block = DataTypeBlockSize(dt);
    for (size_t blocks : {1u, 2u, 3u, 7u, 8u, 11u}) {
      const size_t k = block * blocks;
      const size_t row_bytes = static_cast<size_t>(ComputeRowBytes(dt, k));
      // Random bytes reach every weight, scale and min code, including -128. Only the FP16 fields need
      // sane values.
      std::vector<uint8_t> w(row_bytes);
      for (auto& b : w) b = static_cast<uint8_t>(byte(rng));
      const size_t block_bytes = row_bytes / blocks;
      for (size_t b = 0; b < blocks; ++b) {
        SetBlockScale(dt, w.data() + b * block_bytes, block_bytes, 0.01f * static_cast<float>(b + 1));
      }
      std::vector<float> x(k);
      for (size_t i = 0; i < k; ++i) x[i] = normal(rng) * std::pow(10.0f, static_cast<float>(i / 32 % 5) - 2.0f);
      for (size_t i = 0; i < 32; ++i) x[i] = (i % 3 == 0) ? -2.0f : 2.0f;  // saturates every product

      std::vector<int8_t> qs(k), qs_ref(k);
      std::vector<float> scales(k / 32), sums(k / 32), scales_ref(k / 32), sums_ref(k / 32);
      core::QuantizeInt8RowScalar(x.data(), k, qs_ref.data(), scales_ref.data(), sums_ref.data());
      core::QuantizeInt8Row(x.data(), k, qs.data(), scales.data(), sums.data());
      EXPECT_TRUE(qs == qs_ref);
      EXPECT_TRUE(scales == scales_ref);
      EXPECT_TRUE(sums == sums_ref);

      // The F32 activation kernels, also with an incomplete last block.
      for (size_t n : {k, k - 13u, k - 32u}) {
        double size = 1e-3;
        std::vector<float> values(k);
        core::DequantizeRowToF32(dt, w.data(), values.data(), k);
        double exact = 0.0;
        for (size_t i = 0; i < n; ++i) {
          exact += static_cast<double>(values[i]) * x[i];
          size += std::fabs(static_cast<double>(values[i]) * x[i]);
        }
        EXPECT_NEAR(core::VecDotToF32Scalar(dt, w.data(), x.data(), n), exact, size * 2e-6);
        EXPECT_NEAR(core::VecDotToF32(dt, w.data(), x.data(), n), exact, size * 2e-6);
      }

      // Reference: the exact F32 kernel applied to the rounded activations.
      std::vector<float> rounded(k), wf(k);
      double magnitude = 1e-3;
      core::DequantizeRowToF32(dt, w.data(), wf.data(), k);
      for (size_t i = 0; i < k; ++i) {
        rounded[i] = scales_ref[i / 32] * static_cast<float>(qs_ref[i]);
        EXPECT_TRUE(std::fabs(rounded[i] - x[i]) <= scales_ref[i / 32] * 0.501f);
        magnitude += std::fabs(static_cast<double>(wf[i]) * rounded[i]);
      }
      const float ref = core::VecDotToF32Scalar(dt, w.data(), rounded.data(), k);
      const double tol = magnitude * 2e-6;
      const core::Int8Row act{qs_ref.data(), scales_ref.data(), sums_ref.data()};
      EXPECT_NEAR(core::VecDotInt8Scalar(dt, w.data(), act, k), ref, tol);
      EXPECT_NEAR(core::VecDotInt8(dt, w.data(), act, k), ref, tol);
#if defined(__aarch64__) || defined(_M_ARM64)
      EXPECT_NEAR(core::VecDotInt8Neon(dt, w.data(), act, k), ref, tol);
#endif

      double largest = 0.0;
      for (float v : x) largest = std::max(largest, std::fabs(static_cast<double>(v)));
      double size = 1e-3;
      for (float v : wf) size += std::fabs(static_cast<double>(v)) * largest;
      for (size_t tokens : {8u, 5u, 4u, 3u}) {
        ForEachPanelToken(dt, w, x, tokens, [&](size_t, float got, float expected) {
          EXPECT_NEAR(got, expected, size * 2e-6);
        });
      }
    }
  }
}

TEST_CASE(Int8PanelKernelsCannotOverflow) {
  // Every weight and every activation at its largest, which is where sums of 16-bit products are closest to overflow.
  for (DataType dt : kInt8WeightTypes) {
    const size_t k = DataTypeBlockSize(dt);
    std::vector<uint8_t> w(static_cast<size_t>(ComputeRowBytes(dt, k)));
    const auto fill = [&](int byte) {
      std::fill(w.begin(), w.end(), static_cast<uint8_t>(byte));
      SetBlockScale(dt, w.data(), w.size(), 0.01f);
    };
    double size = 0.0;
    std::vector<float> values(k);
    for (int byte = 0; byte < 256; ++byte) {
      fill(byte);
      core::DequantizeRowToF32(dt, w.data(), values.data(), k);
      for (float v : values) size = std::max(size, std::fabs(static_cast<double>(v)) * 2.0 * static_cast<double>(k));
    }
    for (int byte = 0; byte < 256; ++byte) {
      fill(byte);
      for (size_t n_tokens : {8u, 4u}) {
        ForEachPanelToken(dt, w, std::vector<float>(k, 2.0f), n_tokens, [&](size_t, float got, float expected) {
          EXPECT_NEAR(got, expected, size * 2e-6);
        });
      }
    }
  }
}

TEST_CASE(HalfPrecisionRoundsTiesToEven) {
  for (uint32_t h = 0; h < 0x7BFFu; ++h) {
    const float low = core::Fp16ToFp32(static_cast<uint16_t>(h));
    const float high = core::Fp16ToFp32(static_cast<uint16_t>(h + 1u));
    const float middle = 0.5f * (low + high);
    const uint32_t even = h + (h & 1u);
    if (core::Fp32ToFp16(low) != h || core::Fp32ToFp16(middle) != even ||
        core::Fp32ToFp16(-middle) != (0x8000u | even) || core::Fp32ToFp16(std::nextafter(middle, low)) != h ||
        core::Fp32ToFp16(std::nextafter(middle, high)) != h + 1u) {
      std::fprintf(stderr, "  half-precision value %u\n", h);
      EXPECT_TRUE(false);
      return;
    }
  }
}

// The hashes are of the bytes that quantize_row_*_ref in llama.cpp writes for the same weights.
TEST_CASE(EncodersMatchLlamaCpp) {
  constexpr size_t kBlocks = 64;
  std::vector<float> x(kBlocks * 256u);
  uint32_t v = 1;
  for (size_t i = 0; i < x.size(); ++i) {
    v = v * 1103515245u + 12345u;
    double f = (static_cast<double>((v >> 16) & 0x7FFFu) - 16384.0) / 16384.0;
    const size_t block = i / 256u;
    switch (block % 8u) {
      case 1: f = f * f * f; break;  // few large weights
      case 2: f = std::fabs(f); break;
      case 3: f = -std::fabs(f); break;
      case 4: f = 0.25; break;
      case 5: f = (i / 32u) % 2u != 0u ? 0.0 : f; break;
      case 6: f = std::ldexp(f, -30); break;  // needs a scale that is too small for half precision
      case 7: f = block == 7u ? 0.0 : std::ldexp(f, 10); break;
      default: break;
    }
    x[i] = static_cast<float>(f);
  }
  std::vector<float> importance(x.size());
  v = 7;
  for (size_t i = 0; i < x.size(); ++i) {
    v = v * 1103515245u + 12345u;
    const uint32_t r = (v >> 16) & 0x7FFFu;
    importance[i] = r % 16u == 0u || i / 256u == 10u ? 0.0f : static_cast<float>(r) / 4096.0f;
  }
  const struct {
    DataType dt;
    uint32_t hash;
    bool weighted = false;
  } cases[] = {
      {DataType::Q8_0, 0xA010BC4Au},
      {DataType::Q4_0, 0xEAE115E4u},
      {DataType::Q4_1, 0xBDA2AD17u},
      {DataType::Q5_0, 0xC0B2435Fu},
      {DataType::Q5_1, 0x493C278Bu},
      {DataType::Q2_K, 0xE9ED94FAu},
      {DataType::Q3_K, 0x6C6FEC64u},
      {DataType::Q4_K, 0xAB13ABA8u},
      {DataType::Q5_K, 0xAAAF69CEu},
      {DataType::Q6_K, 0xF41B0D85u},
      {DataType::IQ4_NL, 0x7B903191u},
      {DataType::IQ4_XS, 0x0578B6BCu},
      {DataType::Q4_0, 0xC9056610u, true},
      {DataType::Q4_1, 0x7AA363DAu, true},
      {DataType::Q5_0, 0x434BFB04u, true},
      {DataType::Q5_1, 0xC4D16BBAu, true},
      {DataType::Q2_K, 0xE6E17F8Eu, true},
      {DataType::Q3_K, 0x582D9A01u, true},
      {DataType::Q4_K, 0xC49170A6u, true},
      {DataType::Q5_K, 0x562BE596u, true},
      {DataType::Q6_K, 0xA3A5DCE3u, true},
      {DataType::IQ4_NL, 0x350D41BCu, true},
      {DataType::IQ4_XS, 0xADCD50D8u, true},
  };
  for (const auto& c : cases) {
    std::vector<uint8_t> row(static_cast<size_t>(ComputeRowBytes(c.dt, x.size())));
    const size_t row_bytes = static_cast<size_t>(ComputeRowBytes(c.dt, 256));
    for (size_t b = 0; b < kBlocks; ++b) {
      const float* columns = c.weighted ? importance.data() + 256u * b : nullptr;
      ASSERT_TRUE(core::QuantizeRowWithImportance(c.dt, x.data() + 256u * b, columns, row.data() + row_bytes * b, 256));
    }
    uint32_t hash = 2166136261u;
    for (uint8_t b : row) hash = (hash ^ b) * 16777619u;
    if (hash != c.hash) std::fprintf(stderr, "  %s%s: 0x%08X\n", DataTypeName(c.dt), c.weighted ? " weighted" : "", hash);
    EXPECT_EQ(hash, c.hash);
  }
}

// Hashes of the values that llama.cpp's gguf Python package gives for the same bytes.
TEST_CASE(ExpandedWeightsMatchGgufPackage) {
  struct Case {
    DataType dt;
    int scale_at;
    int min_at;
    uint32_t hash;
    size_t blocks = 2;
  };
  const Case cases[] = {
      {DataType::Q2_K, 80, 82, 0x8CC9A8B8u},
      {DataType::Q3_K, 108, -1, 0xA2714732u},
      {DataType::IQ4_NL, 0, -1, 0xBD766F72u},
      {DataType::IQ4_XS, 0, -1, 0x301A3AB2u},
      // Enough blocks to use nearly every entry of the tables.
      {DataType::IQ1_S, 0, -1, 0xB6E0B839u, 512},
      {DataType::IQ1_M, 0, -1, 0xF8F39E9Bu, 512},
      {DataType::IQ2_XXS, 0, -1, 0xA52606D0u, 512},
      {DataType::IQ2_XS, 0, -1, 0x1F56AE2Du, 512},
      {DataType::IQ2_S, 0, -1, 0xF49302C3u, 512},
      {DataType::IQ3_XXS, 0, -1, 0x99348B53u, 512},
      {DataType::IQ3_S, 0, -1, 0x49EC12FAu, 512},
      {DataType::TQ1_0, 52, -1, 0xFA02B13Du, 512},
      {DataType::TQ2_0, 64, -1, 0xA2A281A9u, 512},
      {DataType::MXFP4, -1, -1, 0x8EE773AFu, 512},
  };
  for (const Case& c : cases) {
    const size_t block_bytes = DataTypeBlockBytes(c.dt);
    const size_t n = c.blocks * DataTypeBlockSize(c.dt);
    std::vector<uint8_t> row(c.blocks * block_bytes);
    for (size_t i = 0; i < row.size(); ++i) row[i] = static_cast<uint8_t>(i * 167u + 13u + (i >> 3) * 59u);
    if (c.blocks > 2u) {
      uint32_t state = 1;
      for (uint8_t& byte : row) {
        state = state * 1103515245u + 12345u;
        byte = static_cast<uint8_t>(state >> 16);
      }
    }
    for (size_t b = 0; b < c.blocks; ++b) {
      if (c.dt == DataType::IQ1_M) {
        SetIq1MScale(&row[b * block_bytes], 0x2C3B);
        continue;
      }
      if (c.scale_at < 0) {  // MXFP4: every byte is a valid scale; the smallest two are denormal
        if (b < 3u) row[b * block_bytes] = static_cast<uint8_t>(b);
        continue;
      }
      const uint8_t scale[2] = {0x3B, 0x2C};
      const uint8_t min[2] = {0xA7, 0xB1};
      std::memcpy(&row[b * block_bytes + static_cast<size_t>(c.scale_at)], scale, 2);
      if (c.min_at >= 0) std::memcpy(&row[b * block_bytes + static_cast<size_t>(c.min_at)], min, 2);
    }
    std::vector<float> values(n);
    core::DequantizeRowToF32(c.dt, row.data(), values.data(), n);
    uint32_t hash = 2166136261u;
    for (float v : values) {
      v += 0.0f;  // -0 and 0 count as equal
      uint32_t bits = 0;
      std::memcpy(&bits, &v, 4);
      for (int i = 0; i < 4; ++i) hash = (hash ^ ((bits >> (8 * i)) & 0xFFu)) * 16777619u;
    }
    EXPECT_EQ(hash, c.hash);
  }
}

TEST_CASE(Int8ActivationRoundingHandlesExtremeValues) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  // One block each: zeros, tiny values, huge values, and three with one non-finite value.
  std::vector<float> x(32 * 6, 1.0f);
  std::fill(x.begin(), x.begin() + 32, 0.0f);
  std::fill(x.begin() + 32, x.begin() + 64, 1e-42f);
  std::fill(x.begin() + 64, x.begin() + 96, -std::numeric_limits<float>::max());
  x[96 + 5] = nan;
  x[128 + 31] = inf;
  x[160] = -inf;
  using Fn = void (*)(const float*, size_t, int8_t*, float*, float*) noexcept;
  for (Fn fn : {Fn(core::QuantizeInt8RowScalar), Fn(core::QuantizeInt8Row)}) {
    std::vector<int8_t> qs(x.size(), 99);
    std::vector<float> scales(6), sums(6);
    fn(x.data(), x.size(), qs.data(), scales.data(), sums.data());
    for (size_t b : {0u, 1u}) {
      EXPECT_EQ(scales[b], 0.0f);
      EXPECT_EQ(sums[b], 0.0f);
      EXPECT_EQ(static_cast<int>(qs[b * 32]), 0);
    }
    EXPECT_EQ(static_cast<int>(qs[64]), -127);
    EXPECT_TRUE(std::isfinite(scales[2]));
    for (size_t b : {3u, 4u, 5u}) {
      EXPECT_TRUE(std::isnan(scales[b]));
      EXPECT_TRUE(std::isnan(sums[b]));
    }
    // A bad activation must not vanish from the result, whatever the weights are. In a panel it stays in its token.
    for (DataType dt : {DataType::Q8_0, DataType::Q4_0, DataType::Q4_1}) {
      std::vector<float> wf(32, 0.5f);
      std::vector<uint8_t> w(static_cast<size_t>(ComputeRowBytes(dt, 32)));
      ASSERT_TRUE(core::QuantizeRowFromF32(dt, wf.data(), w.data(), 32));
      EXPECT_TRUE(std::isnan(core::VecDotInt8(dt, w.data(), {&qs[96], &scales[3], &sums[3]}, 32)));
      EXPECT_TRUE(std::isnan(core::VecDotInt8Scalar(dt, w.data(), {&qs[96], &scales[3], &sums[3]}, 32)));

      const core::Int8Row rows[3] = {{qs.data(), scales.data(), sums.data()},
                                     {&qs[96], &scales[3], &sums[3]},
                                     {&qs[32], &scales[1], &sums[1]}};
      std::vector<int8_t> panel_qs(32 * 8);
      std::vector<float> panel_scales(8), panel_sums(8), panel_half_sums(16);
      core::PackInt8Panel(rows, 3, 32, panel_qs.data(), panel_scales.data(), panel_sums.data(),
                          panel_half_sums.data());
      const core::Int8Panel panel{panel_qs.data(), panel_scales.data(), panel_sums.data(), panel_half_sums.data()};
      float out[8];
      for (auto kernel : {core::VecDotInt8PanelScalar, core::VecDotInt8Panel}) {
        kernel(dt, w.data(), panel, 32, out);
        for (size_t t = 0; t < 8u; ++t) EXPECT_EQ(std::isnan(out[t]), t == 1u);
      }
    }
  }
}

TEST_CASE(Int8ActivationsApplyOnlyToWholeQuantizedBlocks) {
  const bool on = core::Int8ActivationsEnabled();
  for (DataType dt : {DataType::F32, DataType::F16, DataType::BF16}) {
    EXPECT_TRUE(!core::UseInt8Activations(dt, 256));
  }
  EXPECT_EQ(core::UseInt8Activations(DataType::Q8_0, 288), on);
  EXPECT_TRUE(!core::UseInt8Activations(DataType::Q8_0, 300));
  EXPECT_EQ(core::UseInt8Activations(DataType::Q4_K, 512), on);
  EXPECT_TRUE(!core::UseInt8Activations(DataType::Q4_K, 288));
}

TEST_CASE(MulMatInt8ActivationBuffers) {
  // One token at a time, panels, and both: 1 or 2 tokens after the last full panel of 8 are handled one at a time.
  // Few tokens use stack buffers, others the heap. N covers both split modes.
  core::ThreadPool pool(4);
  constexpr uint32_t K = 256;
  for (uint32_t N : {3u, 40u}) {
    for (uint32_t M : {1u, 2u, 3u, 4u, 8u, 10u, 11u, 13u, 32u, 33u, 200u}) {
      std::vector<float> wf(static_cast<size_t>(K) * N), x(static_cast<size_t>(K) * M);
      for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.37f);
      for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.8f;
      const size_t rb = static_cast<size_t>(ComputeRowBytes(DataType::Q4_K, K));
      std::vector<uint8_t> w(rb * N);
      for (uint32_t n = 0; n < N; ++n) {
        ASSERT_TRUE(core::QuantizeRowFromF32(DataType::Q4_K, &wf[static_cast<size_t>(n) * K], &w[n * rb], K));
      }
      std::vector<float> y(static_cast<size_t>(N) * M, -1.0f);
      core::KernelTensorView tw{}, tx{}, ty{};
      const auto fill = [](core::KernelTensorView& t, DataType dt, void* data, uint32_t n0, uint32_t n1) {
        t.dtype = dt;
        t.data = data;
        t.ne[0] = n0;
        t.ne[1] = n1;
        t.ne[2] = t.ne[3] = 1;
        t.nb[1] = static_cast<uint32_t>(ComputeRowBytes(dt, n0));
        t.nb[2] = t.nb[3] = t.nb[1] * n1;
      };
      fill(tw, DataType::Q4_K, w.data(), K, N);
      fill(tx, DataType::F32, x.data(), K, M);
      fill(ty, DataType::F32, y.data(), N, M);
      HtpOpDesc op{};
      op.opcode = HTP_OP_MUL_MAT;
      const core::KernelTensorView srcs[] = {tw, tx};
      EXPECT_EQ(core::ExecuteHtpOp(op, srcs, 2, &ty, 1, &pool), HTP_STATUS_OK);
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
          const float expected = ExpectedMulMatDot(DataType::Q4_K, &w[n * rb], &x[static_cast<size_t>(m) * K], K);
          EXPECT_NEAR(y[static_cast<size_t>(m) * N + n], expected, 1e-4);
        }
        // The other tokens must not change the result, not even in the last bit.
        std::vector<float> alone(N);
        core::KernelTensorView one_x{}, one_y{};
        fill(one_x, DataType::F32, &x[static_cast<size_t>(m) * K], K, 1);
        fill(one_y, DataType::F32, alone.data(), N, 1);
        const core::KernelTensorView one[] = {tw, one_x};
        EXPECT_EQ(core::ExecuteHtpOp(op, one, 2, &one_y, 1, nullptr), HTP_STATUS_OK);
        EXPECT_TRUE(std::equal(alone.begin(), alone.end(), y.begin() + static_cast<std::ptrdiff_t>(size_t{m} * N)));
      }
    }
  }
}

TEST_CASE(ThreadPoolParallelAndReentrant) {
  core::ThreadPool pool(4);
  EXPECT_EQ(pool.NumThreads(), 4u);

  constexpr size_t N = 2000;
  std::vector<std::atomic<int>> hits(N);
  for (size_t i = 0; i < N; ++i) hits[i].store(0, std::memory_order_relaxed);

  pool.ParallelFor(N, 16, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      hits[i].fetch_add(1, std::memory_order_relaxed);
    }
    // Nested re-entrant call from worker must run inline without deadlocking.
    int inner_sum = 0;
    pool.ParallelFor(32, 4, [&](size_t ib, size_t ie) {
      for (size_t j = ib; j < ie; ++j) inner_sum += 1;
    });
    EXPECT_EQ(inner_sum, 32);
  });
  for (size_t i = 0; i < N; ++i) {
    EXPECT_EQ(hits[i].load(std::memory_order_relaxed), 1);
  }

  // Concurrent callers sharing one ThreadPool (TSan stress check).
  std::vector<std::thread> callers;
  for (int c = 0; c < 4; ++c) {
    callers.emplace_back([&, c]() {
      std::vector<int> out(512, 0);
      for (int iter = 0; iter < 10; ++iter) {
        pool.ParallelFor(out.size(), 16, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) out[i] = static_cast<int>(i) + c + iter;
        });
        for (size_t i = 0; i < out.size(); ++i) {
          EXPECT_EQ(out[i], static_cast<int>(i) + c + iter);
        }
      }
    });
  }
  for (auto& t : callers) t.join();

  // Dynamic thread count update.
  pool.SetNumThreads(2);
  EXPECT_EQ(pool.NumThreads(), 2u);
  int sum = 0;
  std::atomic<int> asum{0};
  pool.ParallelFor(100, 8, [&](size_t b, size_t e) {
    int local = 0;
    for (size_t i = b; i < e; ++i) local += static_cast<int>(i);
    asum.fetch_add(local, std::memory_order_relaxed);
  });
  sum = asum.load(std::memory_order_relaxed);
  EXPECT_EQ(sum, 4950);
}

namespace {

std::atomic<uint32_t> g_first_failing_worker{0};

void FailWorkerStart(uint32_t worker_id) {
  if (worker_id >= g_first_failing_worker.load()) {
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
  }
}

size_t CountCovered(core::ThreadPool& pool, size_t n) {
  std::vector<std::atomic<int>> hits(n);
  for (auto& h : hits) h.store(0);
  pool.ParallelFor(n, 1, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) hits[i].fetch_add(1);
  });
  size_t covered = 0;
  for (auto& h : hits) covered += (h.load() == 1) ? 1u : 0u;
  return covered;
}

}  // namespace

TEST_CASE(ThreadPoolSurvivesThreadStartFailure) {
  // Fail every worker, then only the last ones. Repeated dispatches must neither throw nor hang.
  for (uint32_t first_failing : {1u, 2u, 3u}) {
    core::ThreadPool pool(4);
    g_first_failing_worker = first_failing;
    core::ThreadPool::SetThreadStartHookForTesting(&FailWorkerStart);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(CountCovered(pool, 100), 100u);
    core::ThreadPool::SetThreadStartHookForTesting(nullptr);
    EXPECT_EQ(CountCovered(pool, 100), 100u);
  }
}

TEST_CASE(ThreadPoolPropagatesExceptions) {
  core::ThreadPool pool(4);
  // total == threads, so index 0 runs on the caller and index 3 on a worker.
  for (size_t throwing_index : {size_t{0}, size_t{3}}) {
    std::atomic<int> running{0};
    bool caught = false;
    try {
      pool.ParallelFor(4, 1, [&](size_t b, size_t) {
        running.fetch_add(1);
        if (b != throwing_index) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        running.fetch_sub(1);
        if (b == throwing_index) throw std::runtime_error("chunk failed");
      });
    } catch (const std::runtime_error&) {
      caught = true;
      EXPECT_EQ(running.load(), 0);  // Every chunk finished before the exception reached us.
    }
    EXPECT_TRUE(caught);
    EXPECT_EQ(CountCovered(pool, 100), 100u);
  }
}

TEST_CASE(KernelAllocationFailureReturnsError) {
  constexpr uint32_t HD = 1024, NH = 8, KV = 64;  // head_dim > 256 needs heap scratch buffers.
  std::vector<float> q(HD * NH, 0.1f), k(HD * NH * KV, 0.2f), v(HD * NH * KV, 0.3f), out(HD * NH);
  auto view = [](std::vector<float>& data, uint32_t n0, uint32_t n1, uint32_t n2) {
    return core::KernelTensorView::FromDesc(data.data(), TensorDesc::Make3D(DataType::F32, n0, n1, n2));
  };
  const core::KernelTensorView attn_srcs[] = {view(q, HD, NH, 1), view(k, HD, NH, KV), view(v, HD, NH, KV)};
  const core::KernelTensorView dst = view(out, HD, NH, 1);

  HtpOpDesc attn{};
  attn.opcode = HTP_OP_FLASH_ATTN;
  attn.params[1] = KV;
  attn.params[2] = core::PackFloatParam(1.0f);
  HtpOpDesc rope{};
  rope.opcode = HTP_OP_ROPE;
  rope.params[1] = core::PackFloatParam(10000.0f);
  rope.params[2] = core::PackFloatParam(1.0f);

  core::ThreadPool pool(4);
  EXPECT_EQ(CountCovered(pool, 100), 100u);  // Start the workers first.
  g_fail_alloc_bytes = 1024;
  const HtpStatus attn_failed = core::ExecuteHtpOp(attn, attn_srcs, 3, &dst, 1, &pool);
  const HtpStatus rope_failed = core::ExecuteHtpOp(rope, attn_srcs, 1, &dst, 1, &pool);
  g_fail_alloc_bytes = 0;
  EXPECT_EQ(attn_failed, HTP_STATUS_INTERNAL_ERR);
  EXPECT_EQ(rope_failed, HTP_STATUS_INTERNAL_ERR);
  EXPECT_EQ(core::ExecuteHtpOp(attn, attn_srcs, 3, &dst, 1, &pool), HTP_STATUS_OK);
  EXPECT_EQ(core::ExecuteHtpOp(rope, attn_srcs, 1, &dst, 1, &pool), HTP_STATUS_OK);
}

TEST_CASE(CpuDeviceReportsNoHvxUnits) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    DeviceConfig cfg{};
    cfg.hvx_threads = 4;
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu, cfg);
    ASSERT_TRUE(dev != nullptr);
    DeviceInfo info{};
    EXPECT_EQ(dev->GetDeviceInfo(&info), xpcom::Result::Ok);
    EXPECT_EQ(info.hvx_count, 0u);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(MultiThreadVsSingleThreadBackendParity) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    ASSERT_TRUE(xpcom::Succeeded(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH)));

    const BackendKind backends[] = {BackendKind::Cpu, BackendKind::HexagonHtp};
    const DataType quant_types[] = {DataType::Q4_0, DataType::Q5_0, DataType::Q4_K, DataType::Q6_K};
    constexpr uint32_t K = 512;
    constexpr uint32_t N = 384;
    constexpr uint32_t M_cases[] = {1, 11};

    for (BackendKind kind : backends) {
      DeviceConfig cfg1{};
      cfg1.transport = HexagonTransportMode::Simulator;
      cfg1.hvx_threads = 1;
      auto dev1 = sdk::CreateDevice(rt.Get(), kind, cfg1);
      ASSERT_TRUE(dev1 != nullptr);

      DeviceConfig cfg4{};
      cfg4.transport = HexagonTransportMode::Simulator;
      cfg4.hvx_threads = 4;
      auto dev4 = sdk::CreateDevice(rt.Get(), kind, cfg4);
      ASSERT_TRUE(dev4 != nullptr);

      for (DataType dt : quant_types) {
        const size_t rb = static_cast<size_t>(ComputeRowBytes(dt, K));
        std::vector<uint8_t> w_q(rb * N, 0);
        std::vector<float> row_f32(K);
        for (uint32_t n = 0; n < N; ++n) {
          for (uint32_t k = 0; k < K; ++k) {
            row_f32[k] = std::sin(static_cast<float>(n * 7 + k) * 0.037f) * 0.6f;
          }
          ASSERT_TRUE(core::QuantizeRowFromF32(dt, row_f32.data(), w_q.data() + n * rb, K));
        }

        for (uint32_t M : M_cases) {
          std::vector<float> x(static_cast<size_t>(K) * M);
          for (size_t i = 0; i < x.size(); ++i) {
            x[i] = std::cos(static_cast<float>(i) * 0.051f) * 0.9f;
          }

          auto run_mm = [&](INpuDevice* dev) -> std::vector<float> {
            xpcom::ComPtr<IComputeGraph> g;
            EXPECT_TRUE(xpcom::Succeeded(dev->CreateGraph(g.Put())));
            xpcom::ComPtr<ITensor> tw, tx, ty;
            EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make2D(dt, K, N), tw.Put())));
            EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, K, M), tx.Put())));
            EXPECT_TRUE(xpcom::Succeeded(tw->WriteData(xpcom::ByteSlice(w_q.data(), w_q.size()))));
            EXPECT_TRUE(xpcom::Succeeded(tx->WriteData(AsBytes(x))));
            EXPECT_TRUE(xpcom::Succeeded(g->MulMat(tw.Get(), tx.Get(), ty.Put())));
            EXPECT_TRUE(xpcom::Succeeded(g->Compute()));
            std::vector<float> out(static_cast<size_t>(N) * M, 0.0f);
            EXPECT_TRUE(xpcom::Succeeded(ty->ReadData(AsMutBytes(out))));
            return out;
          };

          const std::vector<float> y1 = run_mm(dev1.Get());
          const std::vector<float> y4 = run_mm(dev4.Get());
          ASSERT_EQ(y1.size(), y4.size());
          for (size_t i = 0; i < y1.size(); ++i) {
            EXPECT_NEAR(y4[i], y1[i], 1e-5);
          }
        }
      }

      // FlashAttention parallel vs single-thread parity (GQA 8:2, kv_len=64, n_tok=6).
      constexpr uint32_t HD = 64, NH = 8, NKV = 2, KV = 64, NT = 6;
      std::vector<float> q(HD * NH * NT), kc(HD * NKV * KV), vc(HD * NKV * KV);
      for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.07f);
      for (size_t i = 0; i < kc.size(); ++i) kc[i] = std::cos(static_cast<float>(i) * 0.05f);
      for (size_t i = 0; i < vc.size(); ++i) vc[i] = std::sin(static_cast<float>(i) * 0.03f + 0.5f);

      auto run_fa = [&](INpuDevice* dev) -> std::vector<float> {
        xpcom::ComPtr<IComputeGraph> g;
        EXPECT_TRUE(xpcom::Succeeded(dev->CreateGraph(g.Put())));
        xpcom::ComPtr<ITensor> tq, tk, tv, to;
        EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, HD, NH, NT), tq.Put())));
        EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, HD, NKV, KV), tk.Put())));
        EXPECT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(TensorDesc::Make3D(DataType::F32, HD, NKV, KV), tv.Put())));
        EXPECT_TRUE(xpcom::Succeeded(tq->WriteData(AsBytes(q))));
        EXPECT_TRUE(xpcom::Succeeded(tk->WriteData(AsBytes(kc))));
        EXPECT_TRUE(xpcom::Succeeded(tv->WriteData(AsBytes(vc))));
        FlashAttnParams fp{};
        fp.start_pos = 40;
        fp.kv_len = KV;
        fp.scale = 1.0f / std::sqrt(static_cast<float>(HD));
        fp.causal = true;
        EXPECT_TRUE(xpcom::Succeeded(g->FlashAttention(tq.Get(), tk.Get(), tv.Get(), fp, to.Put())));
        EXPECT_TRUE(xpcom::Succeeded(g->Compute()));
        std::vector<float> out(q.size(), 0.0f);
        EXPECT_TRUE(xpcom::Succeeded(to->ReadData(AsMutBytes(out))));
        return out;
      };

      const std::vector<float> fa1 = run_fa(dev1.Get());
      const std::vector<float> fa4 = run_fa(dev4.Get());
      for (size_t i = 0; i < fa1.size(); ++i) {
        EXPECT_NEAR(fa4[i], fa1[i], 1e-5);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

int main() { return litenpu_test::RunAll("test_npu_ops"); }
