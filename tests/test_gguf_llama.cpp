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

TEST_CASE(ByteLevelBpeTokenizerAndSpecialTokens) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    xpcom::ComPtr<INpuBackend> cpu_be;
    ASSERT_TRUE(xpcom::Succeeded(rt->FindBackend(BackendKind::Cpu, cpu_be.Put())));
    xpcom::ComPtr<INpuDevice> cpu_dev;
    ASSERT_TRUE(xpcom::Succeeded(cpu_be->CreateDevice(DeviceConfig{}, cpu_dev.Put())));

    // Build a GPT-2 / Llama-3 / Qwen2-style byte-level BPE vocab:
    // Every raw byte 0..255 is represented via GPT-2 bytes_to_unicode(), plus merged words
    // and control tokens <|im_start|>, <|im_end|>.
    auto encode_utf8 = [](uint32_t cp) -> std::string {
      std::string s;
      if (cp < 0x80u) {
        s.push_back(static_cast<char>(cp));
      } else if (cp < 0x800u) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
      } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
      }
      return s;
    };

    std::vector<std::string> vocab;
    std::vector<int32_t> ttypes;
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
      const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      const uint32_t cp = direct ? static_cast<uint32_t>(b) : (256u + extra++);
      vocab.push_back(encode_utf8(cp));
      ttypes.push_back(1);  // NORMAL
    }

    // Add merged BPE tokens: "He", "Hel", "Hell", "Hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld", "'t"
    const std::string kG = encode_utf8(0x0120u);  // 'Ġ' (space)
    const std::vector<std::string> merged_toks = {
        "He", "Hel", "Hell", "Hello",
        kG + "w", kG + "wo", kG + "wor", kG + "worl", kG + "world",
        "'t",
    };
    for (const auto& t : merged_toks) {
      vocab.push_back(t);
      ttypes.push_back(1);
    }
    const int32_t id_hello = 256 + 3;
    const int32_t id_world = 256 + 8;
    const int32_t id_apos_t = 256 + 9;

    const int32_t id_im_start = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_start|>");
    ttypes.push_back(3);  // CONTROL
    const int32_t id_im_end = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_end|>");
    ttypes.push_back(3);  // CONTROL

    llm::SyntheticLlamaConfig cfg{};
    cfg.n_layers = 1;
    cfg.n_embd = 32;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.n_ff = 32;
    cfg.weight_type = DataType::Q8_0;
    cfg.architecture = "qwen2";
    cfg.tied_embeddings = true;
    cfg.tokenizer_model = "gpt2";
    cfg.custom_vocab = vocab;
    cfg.custom_token_types = ttypes;
    cfg.custom_merges = {
        "H e", "He l", "Hel l", "Hell o",
        kG + " w", kG + "w o", kG + "wo r", kG + "wor l", kG + "worl d",
        "' t",
    };
    cfg.bos_token_id = id_im_start;
    cfg.eos_token_id = id_im_end;

    auto gguf_bytes = llm::BuildSyntheticLlamaGguf(cfg);
    auto model = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf_bytes.data(), gguf_bytes.size()));
    ASSERT_TRUE(model != nullptr);

    // Encode text containing special tokens, merged words, contraction, newline, digits, and UTF-8 CJK.
    const std::string input = "<|im_start|>Hello world!\ndon't 1234 \xE4\xBD\xA0\xE5\xA5\xBD<|im_end|>";
    std::vector<int32_t> toks;
    ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), input, false, toks)));
    ASSERT_TRUE(toks.size() >= 6u);
    EXPECT_EQ(toks.front(), id_im_start);
    EXPECT_EQ(toks[1], id_hello);
    EXPECT_EQ(toks[2], id_world);
    EXPECT_EQ(toks.back(), id_im_end);
    // Verify "'t" contraction was merged into its single BPE token.
    bool saw_apos_t = false;
    for (int32_t id : toks) {
      if (id == id_apos_t) saw_apos_t = true;
    }
    EXPECT_TRUE(saw_apos_t);

    // Lossless UTF-8 round-trip through Detokenize.
    xpcom::ComPtr<xpcom::IBuffer> decoded;
    ASSERT_TRUE(xpcom::Succeeded(
        model->Detokenize(Int32Slice(toks.data(), toks.size()), decoded.Put())));
    EXPECT_EQ(decoded->ToString(), input);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(SentencePieceTokenizerAndByteFallback) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    xpcom::ComPtr<INpuBackend> cpu_be;
    ASSERT_TRUE(xpcom::Succeeded(rt->FindBackend(BackendKind::Cpu, cpu_be.Put())));
    xpcom::ComPtr<INpuDevice> cpu_dev;
    ASSERT_TRUE(xpcom::Succeeded(cpu_be->CreateDevice(DeviceConfig{}, cpu_dev.Put())));

    const std::string sp = "\xE2\x96\x81";  // U+2581 '▁'
    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>",
        sp, "H", "i", "t", "h", "e", "r",
        sp + "H", sp + "Hi",
        sp + "t", sp + "th", sp + "the", sp + "ther", sp + "there",
    };
    std::vector<float> scores = {
        0.0f, 0.0f, 0.0f,
        -10.0f, -9.0f, -9.0f, -9.0f, -9.0f, -9.0f, -9.0f,
        -5.0f, -1.0f,
        -6.0f, -4.0f, -3.0f, -2.0f, -0.5f,
    };
    std::vector<int32_t> ttypes(vocab.size(), 1);
    ttypes[0] = 2;  // UNKNOWN
    ttypes[1] = 3;  // CONTROL
    ttypes[2] = 3;  // CONTROL

    // Add <0x00>..<0xFF> byte fallback tokens (type = 6 BYTE).
    for (int b = 0; b < 256; ++b) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
      vocab.emplace_back(buf);
      scores.push_back(-20.0f);
      ttypes.push_back(6);  // BYTE
    }

    llm::SyntheticLlamaConfig cfg{};
    cfg.n_layers = 1;
    cfg.n_embd = 32;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.n_ff = 32;
    cfg.weight_type = DataType::Q8_0;
    cfg.tokenizer_model = "llama";
    cfg.custom_vocab = vocab;
    cfg.custom_scores = scores;
    cfg.custom_token_types = ttypes;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;

    auto gguf_bytes = llm::BuildSyntheticLlamaGguf(cfg);
    auto model = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf_bytes.data(), gguf_bytes.size()));
    ASSERT_TRUE(model != nullptr);

    // "Hi there!" -> <s>, "▁Hi" (11), "▁there" (16), <0x21> ('!' via byte fallback).
    std::vector<int32_t> toks;
    ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "Hi there!", true, toks)));
    ASSERT_EQ(toks.size(), 4u);
    EXPECT_EQ(toks[0], 1);
    EXPECT_EQ(toks[1], 11);
    EXPECT_EQ(toks[2], 16);
    EXPECT_EQ(toks[3], 17 + 0x21);

    // Detokenize without BOS should recover exact "Hi there!" (stripping SPM leading space).
    xpcom::ComPtr<xpcom::IBuffer> decoded;
    ASSERT_TRUE(xpcom::Succeeded(
        model->Detokenize(Int32Slice(toks.data() + 1, toks.size() - 1), decoded.Put())));
    EXPECT_EQ(decoded->ToString(), "Hi there!");
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(Qwen2AndQwen3WithKQuantsTiedWeightsAndMmap) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    DeviceConfig hex_cfg{};
    hex_cfg.transport = HexagonTransportMode::Simulator;
    hex_cfg.enable_fusion = true;
    auto hex_dev = sdk::CreateBestDevice(rt.Get(), hex_cfg);
    ASSERT_TRUE(hex_dev != nullptr);

    xpcom::ComPtr<INpuBackend> cpu_be;
    ASSERT_TRUE(xpcom::Succeeded(rt->FindBackend(BackendKind::Cpu, cpu_be.Put())));
    xpcom::ComPtr<INpuDevice> cpu_dev;
    ASSERT_TRUE(xpcom::Succeeded(cpu_be->CreateDevice(DeviceConfig{}, cpu_dev.Put())));

    // Nonexistent path must return ErrNotFound via MappedFile.
    xpcom::ComPtr<IModelLoader> loader;
    ASSERT_TRUE(xpcom::Succeeded(rt->GetModelLoader(loader.Put())));
    xpcom::ComPtr<IModel> missing;
    EXPECT_EQ(loader->LoadFromFile(cpu_dev.Get(),
                                   (std::filesystem::temp_directory_path() /
                                    "litenpu_definitely_missing_12345.gguf")
                                       .string(),
                                   ModelLoadParams{},
                                   missing.Put()),
              xpcom::Result::ErrNotFound);

    struct ArchSpec {
      const char* arch;
      DataType dtype;
      bool biases;
      bool qk_norm;
    };
    const ArchSpec specs[] = {
        {"qwen2", DataType::Q4_K, true, false},
        {"qwen3", DataType::Q6_K, false, true},
    };

    for (const auto& sp : specs) {
      llm::SyntheticLlamaConfig mcfg{};
      mcfg.architecture = sp.arch;
      mcfg.model_name = std::string("Synthetic-") + sp.arch;
      mcfg.vocab_size = 64;
      mcfg.n_layers = 2;
      mcfg.n_embd = 256;  // Full 256-element K-quant super-block
      mcfg.n_heads = 4;
      mcfg.n_kv_heads = 2;
      mcfg.n_ff = 256;
      mcfg.rope_freq_base = 1000000.0f;
      mcfg.weight_type = sp.dtype;
      mcfg.tied_embeddings = true;
      mcfg.attention_biases = sp.biases;
      mcfg.qk_norm = sp.qk_norm;

      auto gguf_bytes = llm::BuildSyntheticLlamaGguf(mcfg);
      const std::string tmp_path =
          (std::filesystem::temp_directory_path() /
           (std::string("litenpu_test_") + sp.arch + ".gguf"))
              .string();
      {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(gguf_bytes.data()),
                  static_cast<std::streamsize>(gguf_bytes.size()));
      }

      // Load via zero-copy mmap on Hexagon and from memory on CPU.
      auto hex_model = sdk::LoadModelFromFile(rt.Get(), hex_dev.Get(), tmp_path);
      auto cpu_model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf_bytes.data(), gguf_bytes.size()));
      ASSERT_TRUE(hex_model != nullptr);
      ASSERT_TRUE(cpu_model != nullptr);

      ModelInfo mi{};
      ASSERT_TRUE(xpcom::Succeeded(hex_model->GetModelInfo(&mi)));
      EXPECT_EQ(std::string(mi.architecture), std::string(sp.arch));
      EXPECT_EQ(mi.dominant_weight_type, sp.dtype);
      EXPECT_EQ(mi.n_embd, 256u);

      const std::vector<int32_t> prompt = {1, 4, 9, 10};
      ContextParams cparams{};
      cparams.max_seq_len = 32;

      xpcom::ComPtr<IInferenceContext> hex_ctx, cpu_ctx;
      ASSERT_TRUE(xpcom::Succeeded(hex_model->CreateContext(cparams, hex_ctx.Put())));
      ASSERT_TRUE(xpcom::Succeeded(cpu_model->CreateContext(cparams, cpu_ctx.Put())));

      // Batched prefill on Hexagon & CPU.
      ASSERT_TRUE(xpcom::Succeeded(hex_ctx->EvalTokens(Int32Slice(prompt.data(), prompt.size()))));
      ASSERT_TRUE(xpcom::Succeeded(cpu_ctx->EvalTokens(Int32Slice(prompt.data(), prompt.size()))));
      std::vector<float> hex_prefill(mi.vocab_size, 0.0f);
      std::vector<float> cpu_prefill(mi.vocab_size, 0.0f);
      ASSERT_TRUE(xpcom::Succeeded(hex_ctx->GetLogits(MutableFloatSlice(hex_prefill.data(), hex_prefill.size()))));
      ASSERT_TRUE(xpcom::Succeeded(cpu_ctx->GetLogits(MutableFloatSlice(cpu_prefill.data(), cpu_prefill.size()))));

      // Step-by-step decode on Hexagon must match batched prefill (validates biases, QK-norm, NeoX RoPE, KV cache).
      ASSERT_TRUE(xpcom::Succeeded(hex_ctx->ResetKvCache()));
      for (int32_t tok : prompt) {
        ASSERT_TRUE(xpcom::Succeeded(hex_ctx->EvalTokens(Int32Slice(&tok, 1))));
      }
      std::vector<float> hex_step(mi.vocab_size, 0.0f);
      ASSERT_TRUE(xpcom::Succeeded(hex_ctx->GetLogits(MutableFloatSlice(hex_step.data(), hex_step.size()))));

      for (uint32_t i = 0; i < mi.vocab_size; ++i) {
        EXPECT_NEAR(hex_prefill[i], hex_step[i], 1e-4);
        EXPECT_NEAR(hex_prefill[i], cpu_prefill[i], 1e-4);
      }

      std::remove(tmp_path.c_str());
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

int main() { return litenpu_test::RunAll("test_gguf_llama"); }
