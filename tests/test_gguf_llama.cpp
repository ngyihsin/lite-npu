#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"
#include "test_harness.hpp"

using namespace litenpu;

TEST_CASE(GgufRoundtripAndPrefillVsStepKvCacheEquivalence) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    llm::SyntheticLlamaConfig mcfg{};
    mcfg.weight_type = DataType::Q4_0;
    auto gguf_bytes = llm::BuildSyntheticLlamaGguf(mcfg);
    EXPECT_TRUE(gguf_bytes.size() > 1024u);

    // Save to temp file to verify LoadFromFile as well as LoadFromMemory.
    const std::string tmp_path =
        (std::filesystem::temp_directory_path() / "litenpu_test_tinyllama.gguf").string();
    {
      std::ofstream ofs(tmp_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(gguf_bytes.data()),
                static_cast<std::streamsize>(gguf_bytes.size()));
    }

    DeviceConfig hex_cfg{};
    hex_cfg.transport = HexagonTransportMode::Simulator;
    hex_cfg.enable_fusion = true;
    auto hex_dev = sdk::CreateBestDevice(rt.Get(), hex_cfg);
    ASSERT_TRUE(hex_dev != nullptr);

    xpcom::ComPtr<INpuBackend> cpu_backend;
    ASSERT_TRUE(xpcom::Succeeded(rt->FindBackend(BackendKind::Cpu, cpu_backend.Put())));
    xpcom::ComPtr<INpuDevice> cpu_dev;
    ASSERT_TRUE(xpcom::Succeeded(cpu_backend->CreateDevice(DeviceConfig{}, cpu_dev.Put())));

    auto hex_model = sdk::LoadModelFromFile(rt.Get(), hex_dev.Get(), tmp_path);
    auto cpu_model = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf_bytes.data(), gguf_bytes.size()));
    ASSERT_TRUE(hex_model != nullptr);
    ASSERT_TRUE(cpu_model != nullptr);

    ModelInfo mi{};
    ASSERT_TRUE(xpcom::Succeeded(hex_model->GetModelInfo(&mi)));
    EXPECT_EQ(mi.n_layers, mcfg.n_layers);
    EXPECT_EQ(mi.n_embd, mcfg.n_embd);
    EXPECT_EQ(mi.vocab_size, mcfg.vocab_size);
    EXPECT_EQ(mi.dominant_weight_type, DataType::Q4_0);

    // Tokenize -> Detokenize check.
    std::vector<int32_t> prompt_tokens;
    ASSERT_TRUE(xpcom::Succeeded(
        sdk::TokenizeToVector(hex_model.Get(), "Hello Qualcomm Hexagon", true, prompt_tokens)));
    EXPECT_TRUE(prompt_tokens.size() >= 3u);

    // 1. Batched prefill eval on Hexagon.
    ContextParams cparams{};
    cparams.max_seq_len = 64;
    xpcom::ComPtr<IInferenceContext> hex_ctx;
    ASSERT_TRUE(xpcom::Succeeded(hex_model->CreateContext(cparams, hex_ctx.Put())));
    ASSERT_TRUE(xpcom::Succeeded(hex_ctx->EvalTokens(Int32Slice(prompt_tokens.data(), prompt_tokens.size()))));

    std::vector<float> prefill_logits(mi.vocab_size, 0.0f);
    ASSERT_TRUE(xpcom::Succeeded(
        hex_ctx->GetLogits(MutableFloatSlice(prefill_logits.data(), prefill_logits.size()))));

    // 2. Step-by-step single-token eval with KV cache on Hexagon.
    ASSERT_TRUE(xpcom::Succeeded(hex_ctx->ResetKvCache()));
    for (int32_t tok : prompt_tokens) {
      ASSERT_TRUE(xpcom::Succeeded(hex_ctx->EvalTokens(Int32Slice(&tok, 1))));
    }
    std::vector<float> step_logits(mi.vocab_size, 0.0f);
    ASSERT_TRUE(xpcom::Succeeded(
        hex_ctx->GetLogits(MutableFloatSlice(step_logits.data(), step_logits.size()))));

    for (uint32_t i = 0; i < mi.vocab_size; ++i) {
      EXPECT_NEAR(prefill_logits[i], step_logits[i], 1e-4);
    }

    // 3. Hexagon NPU vs CPU backend parity on identical GGUF model.
    xpcom::ComPtr<IInferenceContext> cpu_ctx;
    ASSERT_TRUE(xpcom::Succeeded(cpu_model->CreateContext(cparams, cpu_ctx.Put())));
    ASSERT_TRUE(xpcom::Succeeded(cpu_ctx->EvalTokens(Int32Slice(prompt_tokens.data(), prompt_tokens.size()))));
    std::vector<float> cpu_logits(mi.vocab_size, 0.0f);
    ASSERT_TRUE(xpcom::Succeeded(
        cpu_ctx->GetLogits(MutableFloatSlice(cpu_logits.data(), cpu_logits.size()))));

    for (uint32_t i = 0; i < mi.vocab_size; ++i) {
      EXPECT_NEAR(prefill_logits[i], cpu_logits[i], 1e-4);
    }

    // 4. Streaming generation + early stop when callback returns false.
    GenerationParams gparams{};
    gparams.max_new_tokens = 12;
    gparams.stop_token_id = 9999;  // don't stop on EOS
    gparams.sampling.temperature = 0.0f;

    uint32_t callback_hits = 0;
    std::string generated;
    GenerationStats gstats{};
    ASSERT_TRUE(xpcom::Succeeded(sdk::GenerateWithCallback(
        hex_ctx.Get(),
        prompt_tokens,
        gparams,
        [&](int32_t /*id*/, xpcom::StringView /*piece*/) {
          ++callback_hits;
          return callback_hits < 4;  // stop early after 4 streamed tokens
        },
        generated,
        &gstats)));

    EXPECT_EQ(callback_hits, 4u);
    EXPECT_EQ(gstats.generated_tokens, 4u);
    EXPECT_TRUE(gstats.npu_fused_ops > 0u);
    EXPECT_TRUE(gstats.npu_dsp_cycles > 0u);

    std::remove(tmp_path.c_str());
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

int main() { return litenpu_test::RunAll("test_gguf_llama"); }
