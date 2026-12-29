#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

#include "litenpu/sdk.hpp"
#include "test_harness.hpp"

using namespace litenpu;

TEST_CASE(AbiLayoutInvariants) {
  EXPECT_TRUE(std::is_standard_layout_v<Int32Slice>);
  EXPECT_TRUE(std::is_trivially_copyable_v<Int32Slice>);
  EXPECT_TRUE(std::is_standard_layout_v<MutableFloatSlice>);
  EXPECT_TRUE(std::is_standard_layout_v<DeviceConfig>);
  EXPECT_TRUE(std::is_standard_layout_v<DeviceInfo>);
  EXPECT_TRUE(std::is_standard_layout_v<HexagonTelemetry>);
  EXPECT_TRUE(std::is_standard_layout_v<TensorDesc>);
  EXPECT_TRUE(std::is_standard_layout_v<ModelInfo>);
  EXPECT_TRUE(std::is_standard_layout_v<GenerationStats>);

  EXPECT_EQ(DataTypeBlockSize(DataType::Q4_0), 32u);
  EXPECT_EQ(DataTypeBlockBytes(DataType::Q4_0), 18u);
  EXPECT_EQ(DataTypeBlockSize(DataType::Q8_0), 32u);
  EXPECT_EQ(DataTypeBlockBytes(DataType::Q8_0), 34u);
  EXPECT_EQ(ComputeRowBytes(DataType::Q4_0, 64), 36u);
  EXPECT_EQ(ComputeRowBytes(DataType::Q8_0, 64), 68u);

  EXPECT_EQ(DeviceConfig{}.struct_size, sizeof(DeviceConfig));
  EXPECT_EQ(DeviceInfo{}.struct_size, sizeof(DeviceInfo));
  EXPECT_EQ(TensorDesc{}.struct_size, sizeof(TensorDesc));
}

TEST_CASE(DynamicHexagonPluginAndFusion) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    DeviceConfig cfg{};
    cfg.transport = HexagonTransportMode::Simulator;
    cfg.power_mode = HexagonPowerMode::Balanced;
    cfg.enable_fusion = true;
    cfg.enable_hmx = true;

    auto dev = sdk::CreateBestDevice(rt.Get(), cfg);
    ASSERT_TRUE(dev != nullptr);

    DeviceInfo info{};
    EXPECT_EQ(dev->GetDeviceInfo(&info), xpcom::Result::Ok);
    EXPECT_EQ(info.kind, BackendKind::HexagonHtp);
    EXPECT_FALSE(info.using_hardware_fastrpc);
    EXPECT_TRUE(info.zero_copy_rpcmem);
    EXPECT_TRUE(info.arch_version >= 73u);

    // QueryInterface to Hexagon-specific extension interface.
    auto hex = sdk::AsHexagonDevice(dev.Get());
    ASSERT_TRUE(hex != nullptr);
    EXPECT_TRUE(xpcom::SameObject(dev, hex));

    HexagonPowerMode mode = HexagonPowerMode::PowerSaver;
    EXPECT_EQ(hex->GetPowerMode(&mode), xpcom::Result::Ok);
    EXPECT_EQ(mode, HexagonPowerMode::Balanced);
    EXPECT_EQ(hex->SetPowerMode(HexagonPowerMode::Burst), xpcom::Result::Ok);
    EXPECT_EQ(hex->GetPowerMode(&mode), xpcom::Result::Ok);
    EXPECT_EQ(mode, HexagonPowerMode::Burst);

    // Zero-copy rpcmem buffer exposes positive DMA-BUF fd.
    xpcom::ComPtr<IDeviceBuffer> buf;
    EXPECT_EQ(dev->AllocateBuffer(256, kBufferZeroCopyRpcMem, buf.Put()), xpcom::Result::Ok);
    int32_t fd = -1;
    EXPECT_EQ(buf->GetDmaFd(&fd), xpcom::Result::Ok);
    EXPECT_TRUE(fd >= 0);

    // Build a graph containing BOTH fusable patterns:
    //   1) RmsNorm(x) -> Mul(gamma)   ==> RMS_NORM_MUL
    //   2) SiLU(gate) -> Mul(up)      ==> GLU_SWIGLU
    TensorDesc d = TensorDesc::Make2D(DataType::F32, 4, 2);
    TensorDesc gd = TensorDesc::Make1D(DataType::F32, 4);
    const std::vector<float> x_vals = {1, 2, 3, 4, -1, -2, 0.5f, 1.5f};
    const std::vector<float> g_vals = {1.0f, 0.5f, 2.0f, 1.5f};
    const std::vector<float> u_vals = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f, -1.0f, 2.0f, -2.0f};

    xpcom::ComPtr<IComputeGraph> g;
    ASSERT_TRUE(xpcom::Succeeded(dev->CreateGraph(g.Put())));
    xpcom::ComPtr<ITensor> tx, tgamma, tup, tn, tnm, ts, tsw;
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(d, tx.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(gd, tgamma.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(d, tup.Put())));
    EXPECT_EQ(tx->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(x_vals.data()),
                                             x_vals.size() * sizeof(float))),
              xpcom::Result::Ok);
    EXPECT_EQ(tgamma->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(g_vals.data()),
                                                 g_vals.size() * sizeof(float))),
              xpcom::Result::Ok);
    EXPECT_EQ(tup->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(u_vals.data()),
                                              u_vals.size() * sizeof(float))),
              xpcom::Result::Ok);

    ASSERT_TRUE(xpcom::Succeeded(g->RmsNorm(tx.Get(), 1e-5f, tn.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->Mul(tn.Get(), tgamma.Get(), tnm.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->SiLU(tnm.Get(), ts.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->Mul(ts.Get(), tup.Get(), tsw.Put())));

    EXPECT_EQ(g->Compile(), xpcom::Result::Ok);
    GraphProfileStats stats{};
    EXPECT_EQ(g->GetProfileStats(&stats), xpcom::Result::Ok);
    EXPECT_EQ(stats.raw_node_count, 4u);
    EXPECT_EQ(stats.compiled_op_count, 2u);
    EXPECT_EQ(stats.fused_node_count, 2u);

    EXPECT_EQ(g->Compute(), xpcom::Result::Ok);

    HexagonTelemetry tel{};
    EXPECT_EQ(hex->GetTelemetry(&tel), xpcom::Result::Ok);
    EXPECT_EQ(tel.total_opbatches, 1u);
    EXPECT_EQ(tel.total_ops_fused, 2u);
    EXPECT_TRUE(tel.total_hvx_ops >= 2u);
    EXPECT_TRUE(tel.total_dsp_cycles > 0u);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

namespace {

void SetEnvVar(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value);
#else
  ::setenv(name, value, 1);
#endif
}

void UnsetEnvVar(const char* name) {
#if defined(_WIN32)
  _putenv_s(name, "");
#else
  ::unsetenv(name);
#endif
}

}  // namespace

TEST_CASE(HardwareFastRpcTransportViaMockCdspRpc) {
  SetEnvVar("LITENPU_CDSPRPC_LIB", LITENPU_MOCK_CDSPRPC_PATH);
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    DeviceConfig cfg{};
    cfg.transport = HexagonTransportMode::HardwareFastRpc;
    auto dev = sdk::CreateBestDevice(rt.Get(), cfg);
    ASSERT_TRUE(dev != nullptr);

    DeviceInfo info{};
    EXPECT_EQ(dev->GetDeviceInfo(&info), xpcom::Result::Ok);
    EXPECT_TRUE(info.using_hardware_fastrpc);
    EXPECT_EQ(info.arch_version, 81u);  // Reported by mock_cdsprpc remote_session_control

    xpcom::ComPtr<IComputeGraph> g;
    ASSERT_TRUE(xpcom::Succeeded(dev->CreateGraph(g.Put())));
    TensorDesc d = TensorDesc::Make1D(DataType::F32, 4);
    const std::vector<float> a = {1, 2, 3, 4};
    const std::vector<float> b = {10, 20, 30, 40};
    xpcom::ComPtr<ITensor> ta, tb, tc;
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(d, ta.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->CreateNodeTensor(d, tb.Put())));
    EXPECT_EQ(ta->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(a.data()),
                                             a.size() * sizeof(float))),
              xpcom::Result::Ok);
    EXPECT_EQ(tb->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(b.data()),
                                             b.size() * sizeof(float))),
              xpcom::Result::Ok);
    ASSERT_TRUE(xpcom::Succeeded(g->Add(ta.Get(), tb.Get(), tc.Put())));
    ASSERT_TRUE(xpcom::Succeeded(g->Compute()));

    std::vector<float> out(4, 0.0f);
    EXPECT_EQ(tc->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(out.data()),
                                                   out.size() * sizeof(float))),
              xpcom::Result::Ok);
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(out[static_cast<size_t>(i)], a[static_cast<size_t>(i)] + b[static_cast<size_t>(i)], 1e-5);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
  UnsetEnvVar("LITENPU_CDSPRPC_LIB");
}

int main() { return litenpu_test::RunAll("test_abi_and_hexagon"); }
