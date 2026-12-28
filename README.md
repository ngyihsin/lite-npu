# lite-npu

A `llama.cpp` / `ggml-hexagon`-inspired **C++ ABI-compatible NPU & LLM inference framework** built on top of [`lite-com`](https://github.com/ngyihsin/lite-com), designed to give apps a stable binary interface for running GGUF models on the **Qualcomm Hexagon NPU (HTP)** accelerator.

## Architecture

```
Host App (C++ / Android / Desktop)
   │  uses ONLY lite-npu/sdk.hpp + generated litenpu.hpp (pure virtual COM ABI)
   ▼
liblitenpu.so  (IRuntime, IModelLoader, IModel, IInferenceContext, CPU fallback)
   │  loads backend plugin dynamically via lite-com IComponentManager::LoadModule()
   ▼
liblitenpu_hexagon_plugin.so  (INpuBackend, INpuDevice, IHexagonDevice, IComputeGraph)
   │  fuses RMSNorm+Mul & SiLU+Mul, packs HtpBufDesc/HtpTensorDesc/HtpOpDesc into rpcmem
   ▼
FastRpcDriver (dlopen libcdsprpc.so)  ◄──or──►  HtpSimulator (in-process opbatch engine)
   │  rpcmem zero-copy DMA-BUF fd + dspqueue opbatch
   ▼
dsp/htp_skel.c (Qualcomm Hexagon HTP v73/v75/v79/v81/v85)
```

## Key Features

- **Strict C++ ABI Compatibility (`lite-com` + `litenpu.xpidl`)**: All cross-library boundaries use pure virtual COM interfaces, `xpcom::Result`, `xpcom::StringView`, `xpcom::ByteSlice`, `Int32Slice`, `MutableFloatSlice`, `IBuffer`, and versioned standard-layout structs (`struct_size`). No `std::string`, `std::vector`, `std::function`, or C++ exceptions cross `.so` boundaries.
- **Dual-Layer Design**:
  - **Low-level NPU Tensor/Graph Layer** (analogous to `ggml-hexagon`): `IDeviceBuffer`, `ITensor`, `IComputeGraph`, `INpuDevice`, `IHexagonDevice` (power profiles, execution flags, HMX/HVX/cycle telemetry).
  - **High-level LLM / GGUF v3 Layer** (analogous to `llama.cpp`): `IModelLoader`, `IModel`, `IInferenceContext`, `ITokenStreamCallback`, supporting `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` weights with persistent KV cache, GQA FlashAttention, RoPE, SwiGLU, and streaming sampling.
- **Zero-Copy & Graph Fusion (`ggml-hexagon`-style)**:
  - `rpcmem`-backed `IDeviceBuffer` exposing DMA-BUF `fd` via `GetDmaFd()`.
  - Fusion lowering pass merges `RmsNorm -> Mul` into `HTP_OP_RMS_NORM_MUL` and `SiLU -> Mul` into `HTP_OP_GLU_SWIGLU`.
  - Serializes opbatches into `HtpBufDesc` / `HtpTensorDesc` / `HtpOpDesc` / `HtpProfDesc` wire format shared with `dsp/htp_skel.c`.
- **Dual Execution Mode (No Hexagon SDK Required to Develop/CI)**:
  - Dynamically loads Qualcomm `libcdsprpc.so` (or `LITENPU_CDSPRPC_LIB` override) at runtime for real FastRPC hardware execution.
  - Falls back cleanly to the built-in `HtpSimulator` (validating mapped DMA FDs, executing every opbatch numerically, reporting HMX/HVX & DSP cycle telemetry) or CPU reference backend.

## Quick Start

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure

# Run llama.cpp-style CLI demo on Hexagon HTP (simulator) with synthetic Q4_0 TinyLlama GGUF
./build/litenpu_cli --demo --quant q4_0 --tokens 16 --power burst

# Load a real GGUF v3 Llama model file
./build/litenpu_cli --model /path/to/model.gguf --prompt "Hello Qualcomm Hexagon" --tokens 32
```

## Using the ABI-Safe C++ SDK in Your App

```cpp
#include "litenpu/sdk.hpp"

auto rt = litenpu::sdk::AcquireRuntime();
rt->LoadBackendPlugin("liblitenpu_hexagon_plugin.so");

litenpu::DeviceConfig cfg{};
cfg.power_mode = litenpu::HexagonPowerMode::Burst;
auto dev = litenpu::sdk::CreateBestDevice(rt.Get(), cfg);

// Query Qualcomm Hexagon extension interface via COM QueryInterface
if (auto hex = litenpu::sdk::AsHexagonDevice(dev.Get())) {
  hex->SetPowerMode(litenpu::HexagonPowerMode::SustainedHighPerformance);
}

auto model = litenpu::sdk::LoadModelFromFile(rt.Get(), dev.Get(), "model.gguf");
xpcom::ComPtr<litenpu::IInferenceContext> ctx;
model->CreateContext({}, ctx.Put());

std::vector<int32_t> prompt;
litenpu::sdk::TokenizeToVector(model.Get(), "Hello Hexagon NPU", true, prompt);

std::string output;
litenpu::sdk::GenerateWithCallback(
    ctx.Get(), prompt, {},
    [](int32_t /*id*/, xpcom::StringView piece) {
      std::cout << piece.ToStd() << std::flush;
      return true;
    },
    output);

// Release all plugin ComPtrs before unloading backend plugins
litenpu::ShutdownRuntime();
```

## Building the Hexagon DSP Skeleton (Optional)

When building on a host with the Qualcomm Hexagon SDK installed:

```bash
cmake -S . -B build-dsp \
  -DLITENPU_BUILD_HEXAGON_SKEL=ON \
  -DHEXAGON_SDK_ROOT=/path/to/Hexagon_SDK \
  -DHEXAGON_TOOLS_ROOT=/path/to/hexagon-tools
```
