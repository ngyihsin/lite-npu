#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"

namespace {

litenpu::DataType ParseQuantArg(const char* s) {
  if (std::strcmp(s, "f32") == 0) return litenpu::DataType::F32;
  if (std::strcmp(s, "f16") == 0) return litenpu::DataType::F16;
  if (std::strcmp(s, "bf16") == 0) return litenpu::DataType::BF16;
  if (std::strcmp(s, "q8_0") == 0) return litenpu::DataType::Q8_0;
  return litenpu::DataType::Q4_0;
}

litenpu::HexagonPowerMode ParsePowerArg(const char* s) {
  if (std::strcmp(s, "balanced") == 0) return litenpu::HexagonPowerMode::Balanced;
  if (std::strcmp(s, "saver") == 0) return litenpu::HexagonPowerMode::PowerSaver;
  return litenpu::HexagonPowerMode::Burst;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace litenpu;

  bool demo_mode = true;
  std::string model_path;
  std::string prompt = "Hello Qualcomm Hexagon NPU";
  uint32_t max_tokens = 16;
  DataType quant = DataType::Q4_0;
  HexagonPowerMode power = HexagonPowerMode::Burst;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      model_path = argv[++i];
      demo_mode = false;
    } else if (std::strcmp(argv[i], "--demo") == 0) {
      demo_mode = true;
    } else if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
      prompt = argv[++i];
    } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
      max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
    } else if (std::strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
      quant = ParseQuantArg(argv[++i]);
    } else if (std::strcmp(argv[i], "--power") == 0 && i + 1 < argc) {
      power = ParsePowerArg(argv[++i]);
    }
  }

  {
    xpcom::Result hr = xpcom::Result::Ok;
    auto rt = sdk::AcquireRuntime(&hr);
    if (!rt) {
      std::cerr << "Failed to initialize lite-npu runtime: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    hr = rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
    if (xpcom::Failed(hr)) {
      std::cerr << "Warning: failed to load Hexagon plugin (" << xpcom::ResultToString(hr)
                << "), falling back to CPU.\n";
    }

    DeviceConfig cfg{};
    cfg.transport = HexagonTransportMode::Auto;
    cfg.power_mode = power;
    cfg.enable_fusion = true;
    cfg.enable_hmx = true;
    cfg.enable_weight_tiling = true;

    auto dev = sdk::CreateBestDevice(rt.Get(), cfg, &hr);
    if (!dev) {
      std::cerr << "Failed to create device: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    DeviceInfo dev_info{};
    (void)dev->GetDeviceInfo(&dev_info);
    std::cout << "=== lite-npu Device ===\n"
              << "  Name:      " << dev_info.name << "\n"
              << "  Arch:      Hexagon v" << dev_info.arch_version
              << " (HVX=" << dev_info.hvx_count << ", HMX=" << dev_info.hmx_count
              << ", VTCM=" << (dev_info.vtcm_size_bytes / (1024 * 1024)) << " MB)\n"
              << "  Transport: " << (dev_info.using_hardware_fastrpc ? "FastRPC" : "HTP Simulator")
              << " (zero-copy rpcmem=" << (dev_info.zero_copy_rpcmem ? "yes" : "no") << ")\n";

    std::vector<uint8_t> demo_gguf;
    xpcom::ComPtr<IModel> model;
    ModelLoadParams load_params{};
    load_params.prefer_zero_copy_weights = true;
    load_params.enable_weight_tiling = true;

    if (demo_mode) {
      llm::SyntheticLlamaConfig mcfg{};
      mcfg.weight_type = quant;
      demo_gguf = llm::BuildSyntheticLlamaGguf(mcfg);
      model = sdk::LoadModelFromMemory(
          rt.Get(),
          dev.Get(),
          xpcom::ByteSlice(demo_gguf.data(), demo_gguf.size()),
          load_params,
          &hr);
    } else {
      model = sdk::LoadModelFromFile(rt.Get(), dev.Get(), model_path, load_params, &hr);
    }

    if (!model) {
      std::cerr << "Failed to load GGUF model: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    ModelInfo mi{};
    (void)model->GetModelInfo(&mi);
    std::cout << "=== Model ===\n"
              << "  Name:      " << mi.model_name << " (" << mi.architecture << ")\n"
              << "  Layers:    " << mi.n_layers << ", Emb: " << mi.n_embd
              << ", Heads: " << mi.n_heads << "/" << mi.n_kv_heads
              << ", FFN: " << mi.n_ff << ", Weights: " << DataTypeName(mi.dominant_weight_type)
              << "\n";

    ContextParams cparams{};
    cparams.max_seq_len = 256;
    cparams.enable_profiling = true;

    xpcom::ComPtr<IInferenceContext> ctx;
    hr = model->CreateContext(cparams, ctx.Put());
    if (xpcom::Failed(hr) || !ctx) {
      std::cerr << "Failed to create context: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    std::vector<int32_t> prompt_tokens;
    hr = sdk::TokenizeToVector(model.Get(), prompt, true, prompt_tokens);
    if (xpcom::Failed(hr)) {
      std::cerr << "Tokenization failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    GenerationParams gparams{};
    gparams.max_new_tokens = max_tokens;
    gparams.stop_token_id = mi.eos_token_id;
    gparams.sampling.temperature = 0.0f;

    std::cout << "=== Generation Stream ===\nPrompt: \"" << prompt << "\"\nOutput: ";
    std::string generated;
    GenerationStats gstats{};
    hr = sdk::GenerateWithCallback(
        ctx.Get(),
        prompt_tokens,
        gparams,
        [](int32_t /*id*/, xpcom::StringView piece) {
          std::cout << piece.ToStd() << std::flush;
          return true;
        },
        generated,
        &gstats);
    std::cout << "\n";

    if (xpcom::Failed(hr)) {
      std::cerr << "Generation failed: " << xpcom::ResultToString(hr) << "\n";
      return 1;
    }

    std::cout << "=== Stats ===\n"
              << "  Prompt tokens:    " << gstats.prompt_tokens << "\n"
              << "  Generated tokens: " << gstats.generated_tokens << "\n"
              << "  Prefill / Decode: " << gstats.prefill_ms << " ms / " << gstats.decode_ms << " ms\n"
              << "  NPU opbatches:    " << gstats.npu_opbatches << "\n"
              << "  Fused ops/step:   " << (gstats.npu_opbatches ? gstats.npu_fused_ops / gstats.npu_opbatches : 0) << "\n"
              << "  DSP cycles:       " << gstats.npu_dsp_cycles << "\n";

    if (auto hex = sdk::AsHexagonDevice(dev.Get())) {
      HexagonTelemetry tel{};
      if (xpcom::Succeeded(hex->GetTelemetry(&tel))) {
        std::cout << "=== Hexagon Telemetry ===\n"
                  << "  rpcmem allocated: " << tel.rpcmem_allocated_bytes << " bytes ("
                  << tel.rpcmem_pinned_buffers << " pinned buffers)\n"
                  << "  Total ops:        " << tel.total_ops_executed
                  << " (fused=" << tel.total_ops_fused
                  << ", HMX=" << tel.total_hmx_ops
                  << ", HVX=" << tel.total_hvx_ops << ")\n"
                  << "  Total DSP cycles: " << tel.total_dsp_cycles << "\n";
      }
    }
  }

  // All plugin ComPtrs are out of scope before unloading backend plugins.
  (void)ShutdownRuntime();
  return 0;
}
