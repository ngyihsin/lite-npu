#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_rank4.hpp"
#include "litenpu/sdk.hpp"
#include "llm/gguf.hpp"
#include "llm/synthetic_gguf.hpp"
#include "llm/unicode_tables.hpp"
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
      EXPECT_EQ(prefill_logits[i], step_logits[i]);  // rounding activations would magnify any difference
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

    // Text after a special token gets a leading space too, as in llama.cpp.
    std::vector<int32_t> split;
    ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "Hi</s>there", false, split)));
    ASSERT_EQ(split.size(), 3u);
    EXPECT_EQ(split[0], 11);
    EXPECT_EQ(split[1], 2);
    EXPECT_EQ(split[2], 16);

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

namespace {

std::string TestToGpt2Bpe(std::string_view raw) {
  std::string out;
  auto encode_cp = [&](uint32_t cp) {
    if (cp < 0x80u) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  };
  auto map_byte = [](uint8_t b) -> uint32_t {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) return b;
    uint32_t idx = 0;
    for (uint32_t c = 0; c < b; ++c) {
      const bool direct = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || c >= 174;
      if (!direct) ++idx;
    }
    return 256u + idx;
  };
  for (unsigned char ch : raw) {
    encode_cp(map_byte(ch));
  }
  return out;
}

// Helper for crafting minimal raw GGUF buffers for malformed-input regression tests.
struct RawGgufBuf {
  std::vector<uint8_t> data;

  template <typename T>
  void Push(T v) {
    const size_t off = data.size();
    data.resize(off + sizeof(T));
    std::memcpy(data.data() + off, &v, sizeof(T));
  }

  void PushStr(const std::string& s) {
    Push<uint64_t>(static_cast<uint64_t>(s.size()));
    data.insert(data.end(), s.begin(), s.end());
  }
};

}  // namespace

// Regression test for review item #1: stale priority-queue merges in both BPE and SPM.
TEST_CASE(BpeAndSpmStaleMergeRegression) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    // 1. BPE stale merge: "b c" (rank 0) merges before "a b" (rank 1).
    // Once node 1 grows from "b" to "bc", the queued candidate (0,1) must be rejected
    // as stale rather than merging "a" + "bc" into "abc" (which has NO merge rule!).
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = "gpt-2";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      cfg.custom_vocab = {
          "<s>", "</s>", "a", "b", "c", "ab", "bc", "abc",
      };
      cfg.custom_merges = {
          "b c",  // rank 0
          "a b",  // rank 1 (NO "a bc" merge!)
      };

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "abc", false, toks)));
      // Must be ["a" (2), "bc" (6)], NOT ["abc" (7)].
      ASSERT_EQ(toks.size(), 2u);
      EXPECT_EQ(toks[0], 2);
      EXPECT_EQ(toks[1], 6);
    }

    // 2. SentencePiece stale merge: "b"+"c" (-1.0) merges before "a"+"b" (-2.0).
    // Stale (a, b) with score -2.0 must NOT beat ("▁", "a") (-3.0) to form "abc" (-50.0).
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "llama";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      cfg.custom_vocab = {
          "<s>", "</s>", "\xE2\x96\x81", "a", "b", "c", "ab", "bc", "abc", "\xE2\x96\x81" "a",
      };
      cfg.custom_scores = {
          0.0f, 0.0f, -10.0f, -10.0f, -10.0f, -10.0f, -2.0f, -1.0f, -50.0f, -3.0f,
      };

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "abc", false, toks)));
      // Must be ["▁a" (9), "bc" (7)], NOT ["▁" (2), "abc" (8)].
      ASSERT_EQ(toks.size(), 2u);
      EXPECT_EQ(toks[0], 9);
      EXPECT_EQ(toks[1], 7);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// Regression test for review item #2: Llama 3 / Qwen2 / GPT-2 pre-tokenizer rules & UTF-8 classes.
TEST_CASE(PreTokenizerLlama3Qwen2Gpt2AndUtf8) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    auto make_bpe_vocab_with_pieces = [](const std::vector<std::string>& raw_pieces,
                                         std::vector<std::string>& vocab,
                                         std::vector<std::string>& merges) {
      std::unordered_map<std::string, bool> seen_vocab;
      std::unordered_map<std::string, bool> seen_merge;
      auto add_vocab = [&](const std::string& tok) {
        if (seen_vocab.emplace(tok, true).second) {
          vocab.push_back(tok);
        }
      };
      add_vocab("<|begin_of_text|>");
      add_vocab("<|end_of_text|>");
      // Add all 256 byte tokens first so any raw byte is representable.
      for (int b = 0; b < 256; ++b) {
        std::string raw(1, static_cast<char>(b));
        add_vocab(TestToGpt2Bpe(raw));
      }
      // Build full-piece merges left-to-right so each piece merges cleanly if kept in one chunk.
      for (const std::string& raw : raw_pieces) {
        if (raw.size() <= 1) continue;
        std::string cur = TestToGpt2Bpe(std::string_view(raw.data(), 1));
        for (size_t i = 1; i < raw.size(); ++i) {
          std::string next_b = TestToGpt2Bpe(std::string_view(raw.data() + i, 1));
          std::string merged = cur + next_b;
          std::string rule = cur + " " + next_b;
          if (seen_merge.emplace(rule, true).second) {
            merges.push_back(std::move(rule));
          }
          add_vocab(merged);
          cur = std::move(merged);
        }
      }
    };

    auto decode_pieces = [](IModel* model, const std::vector<int32_t>& ids) {
      std::vector<std::string> pieces;
      for (int32_t id : ids) {
        xpcom::ComPtr<xpcom::IBuffer> buf;
        if (xpcom::Succeeded(model->TokenToPiece(id, buf.Put())) && buf) {
          pieces.emplace_back(reinterpret_cast<const char*>(buf->Data()), buf->Size());
        }
      }
      return pieces;
    };

    // 1. Llama 3 pre-tokenizer on punctuation/newline/code/CJK strings.
    {
      const std::vector<std::string> pieces = {
          "Line", " one", ".\n\n", " two", "!\n",
          "def", " main", "(self", "):\n", "   ", " return", " self", ".value", "\n",
          "foo", "_bar", "(baz", ").", "get", "(\"", "key", "\")",
          "\xE4\xBD\xA0\xE5\xA5\xBD",                        // 你好
          "\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C",            // ，世界
          "\xEF\xBC\x81",                                    // ！ (CJK exclamation)
          // Tempting cross-boundary piece that MUST NOT merge because ， is punctuation:
          "\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C",
      };
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = "llama3";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      make_bpe_vocab_with_pieces(pieces, cfg.custom_vocab, cfg.custom_merges);

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      auto check_chunks = [&](const std::string& input, const std::vector<std::string>& expected) {
        std::vector<int32_t> toks;
        ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), input, false, toks)));
        const auto got = decode_pieces(model.Get(), toks);
        ASSERT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(got[i], expected[i]);
        }
      };

      check_chunks("Line one.\n\nLine two!\n",
                   {"Line", " one", ".\n\n", "Line", " two", "!\n"});
      check_chunks("def main(self):\n    return self.value\n",
                   {"def", " main", "(self", "):\n", "   ", " return", " self", ".value", "\n"});
      check_chunks("foo_bar(baz).get(\"key\")",
                   {"foo", "_bar", "(baz", ").", "get", "(\"", "key", "\")"});
      // Note: in Llama 3, [^\r\n\p{L}\p{N}]?\p{L}+ attaches leading '，' onto '世界',
      // while '你好' stays separate from '，' (proving UTF-8 CJK letters vs punctuation works).
      check_chunks("\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C\xEF\xBC\x81",
                   {"\xE4\xBD\xA0\xE5\xA5\xBD",
                    "\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C",
                    "\xEF\xBC\x81"});
    }

    // 2. Qwen2 pre-tokenizer splits every digit individually (\p{N}), even when "20" is mergeable.
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.architecture = "qwen2";
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = "qwen2";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      make_bpe_vocab_with_pieces({"20", "25", "2025"}, cfg.custom_vocab, cfg.custom_merges);

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "2025", false, toks)));
      const auto got = decode_pieces(model.Get(), toks);
      ASSERT_EQ(got.size(), 4u);
      EXPECT_EQ(got[0], "2");
      EXPECT_EQ(got[1], "0");
      EXPECT_EQ(got[2], "2");
      EXPECT_EQ(got[3], "5");
    }

    // 3. GPT-2 pre-tokenizer does NOT attach '.' onto following letters ("foo.bar" -> "foo",".","bar").
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = "gpt-2";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      make_bpe_vocab_with_pieces({"foo", "bar", ".bar"}, cfg.custom_vocab, cfg.custom_merges);

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "foo.bar", false, toks)));
      const auto got = decode_pieces(model.Get(), toks);
      ASSERT_EQ(got.size(), 3u);
      EXPECT_EQ(got[0], "foo");
      EXPECT_EQ(got[1], ".");
      EXPECT_EQ(got[2], "bar");
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// Regression test for review items #3 and #4: reject unsupported architectures and RoPE scaling types.
TEST_CASE(UnsupportedArchitectureAndRopeScalingRejected) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    const char* bad_archs[] = {"gemma", "gemma2", "phi3", "unknown_arch"};
    for (const char* arch : bad_archs) {
      llm::SyntheticLlamaConfig cfg{};
      cfg.architecture = arch;
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      xpcom::Result hr = xpcom::Result::Ok;
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr);
      EXPECT_TRUE(model == nullptr);
      EXPECT_EQ(hr, xpcom::Result::ErrNotImplemented);
    }

    const char* bad_scaling[] = {"yarn", "longrope"};
    for (const char* st : bad_scaling) {
      llm::SyntheticLlamaConfig cfg{};
      cfg.architecture = "llama";
      cfg.rope_scaling_type = st;
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      xpcom::Result hr = xpcom::Result::Ok;
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr);
      EXPECT_TRUE(model == nullptr);
      EXPECT_EQ(hr, xpcom::Result::ErrNotImplemented);
    }

    // "linear" scaling is supported and must load cleanly.
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.architecture = "llama";
      cfg.rope_scaling_type = "linear";
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      xpcom::Result hr = xpcom::Result::Ok;
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr);
      EXPECT_EQ(hr, xpcom::Result::Ok);
      ASSERT_TRUE(model != nullptr);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(RopeFrequenciesWithRank4Load) {
  auto rt = sdk::AcquireRuntime();
  ASSERT_TRUE(rt != nullptr);
  xpcom::ComPtr<INpuBackend> backend;
  ASSERT_TRUE(xpcom::Succeeded(rt->FindBackend(BackendKind::Cpu, backend.Put())));
  xpcom::ComPtr<INpuDevice> device;
  ASSERT_TRUE(xpcom::Succeeded(backend->CreateDevice(DeviceConfig{}, device.Put())));

  llm::SyntheticLlamaConfig cfg{};
  cfg.rope_freqs = {1.0f, 1.0f, 2.0f, 4.0f, 8.0f, 8.0f, 16.0f, 32.0f};
  std::vector<uint8_t> bytes = llm::BuildSyntheticLlamaGguf(cfg);
  const auto logits = [&](std::vector<float>& out) {
    auto model = sdk::LoadModelFromMemory(rt.Get(), device.Get(), xpcom::ByteSlice(bytes.data(), bytes.size()));
    if (!model) return false;
    ContextParams params{};
    params.max_seq_len = 32;
    xpcom::ComPtr<IInferenceContext> context;
    if (xpcom::Failed(model->CreateContext(params, context.Put()))) return false;
    const std::vector<int32_t> tokens = {1, 4, 9, 10, 11, 5};
    out.resize(cfg.vocab_size);
    return xpcom::Succeeded(context->EvalTokens(Int32Slice(tokens.data(), tokens.size()))) &&
           xpcom::Succeeded(context->GetLogits(MutableFloatSlice(out.data(), out.size())));
  };
  std::vector<float> rank1;
  ASSERT_TRUE(logits(rank1));
  ::litenpu_test::StoreVectorWithRank4(bytes, "rope_freqs.weight", cfg.model_name);
  std::vector<float> rank4;
  ASSERT_TRUE(logits(rank4));
  EXPECT_TRUE(rank1 == rank4);
}

// Regression test for review item #4: Llama 3.1/3.2 rope_freqs.weight end-to-end on CPU & Hexagon.
TEST_CASE(Llama3RopeFreqsWeightEndToEnd) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);

    DeviceConfig hex_cfg{};
    hex_cfg.transport = HexagonTransportMode::Simulator;
    hex_cfg.enable_fusion = true;
    auto hex_dev = sdk::CreateBestDevice(rt.Get(), hex_cfg);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(hex_dev != nullptr);
    ASSERT_TRUE(cpu_dev != nullptr);

    llm::SyntheticLlamaConfig base_cfg{};
    base_cfg.architecture = "llama";
    base_cfg.vocab_size = 32;
    base_cfg.n_layers = 1;
    base_cfg.n_embd = 64;
    base_cfg.n_heads = 4;  // head_dim = 16 -> head_dim/2 = 8
    base_cfg.n_kv_heads = 2;
    base_cfg.n_ff = 128;
    base_cfg.weight_type = DataType::F32;
    base_cfg.seed = 999;

    llm::SyntheticLlamaConfig scaled_cfg = base_cfg;
    scaled_cfg.rope_freqs = {1.0f, 1.0f, 2.0f, 4.0f, 8.0f, 8.0f, 16.0f, 32.0f};

    auto base_gguf = llm::BuildSyntheticLlamaGguf(base_cfg);
    auto scaled_gguf = llm::BuildSyntheticLlamaGguf(scaled_cfg);

    auto base_cpu = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(base_gguf.data(), base_gguf.size()));
    auto scaled_cpu = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(scaled_gguf.data(), scaled_gguf.size()));
    auto scaled_hex = sdk::LoadModelFromMemory(
        rt.Get(), hex_dev.Get(), xpcom::ByteSlice(scaled_gguf.data(), scaled_gguf.size()));
    ASSERT_TRUE(base_cpu != nullptr);
    ASSERT_TRUE(scaled_cpu != nullptr);
    ASSERT_TRUE(scaled_hex != nullptr);

    const std::vector<int32_t> prompt = {1, 4, 5, 9, 10};
    ContextParams cparams{};
    cparams.max_seq_len = 32;

    auto eval_logits = [&](IModel* m) {
      xpcom::ComPtr<IInferenceContext> ctx;
      EXPECT_EQ(m->CreateContext(cparams, ctx.Put()), xpcom::Result::Ok);
      EXPECT_EQ(ctx->EvalTokens(Int32Slice(prompt.data(), prompt.size())), xpcom::Result::Ok);
      std::vector<float> logits(base_cfg.vocab_size, 0.0f);
      EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())), xpcom::Result::Ok);
      return logits;
    };

    const auto logits_base = eval_logits(base_cpu.Get());
    const auto logits_scaled_cpu = eval_logits(scaled_cpu.Get());
    const auto logits_scaled_hex = eval_logits(scaled_hex.Get());

    float max_diff_from_base = 0.0f;
    for (uint32_t i = 0; i < base_cfg.vocab_size; ++i) {
      EXPECT_NEAR(logits_scaled_cpu[i], logits_scaled_hex[i], 1e-4);
      max_diff_from_base =
          std::max(max_diff_from_base, std::fabs(logits_scaled_cpu[i] - logits_base[i]));
    }
    EXPECT_TRUE(max_diff_from_base > 1e-4f);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// Regression test for review items #5 and #6: malformed GGUF counts, overflows, nesting, block_count.
TEST_CASE(MalformedGgufRejectedSafely) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    auto expect_reject = [&](const std::vector<uint8_t>& buf) {
      xpcom::Result hr = xpcom::Result::Ok;
      auto m = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(buf.data(), buf.size()), {}, &hr);
      EXPECT_TRUE(m == nullptr);
      EXPECT_TRUE(xpcom::Failed(hr));
    };

    // 1. Tensor dimension product overflow (2^32 * 2^32 would wrap to 0 in unchecked uint64).
    {
      RawGgufBuf b;
      b.Push<uint32_t>(0x46554747u);
      b.Push<uint32_t>(3u);
      b.Push<uint64_t>(1u);  // n_tensors
      b.Push<uint64_t>(0u);  // n_kv
      b.PushStr("t");
      b.Push<uint32_t>(2u);
      b.Push<uint64_t>(0x100000000ULL);
      b.Push<uint64_t>(0x100000000ULL);
      b.Push<uint32_t>(0u);  // F32
      b.Push<uint64_t>(0u);
      b.data.resize(b.data.size() + 64, 0);
      expect_reject(b.data);
    }

    // 2. Zero tensor dimension.
    {
      RawGgufBuf b;
      b.Push<uint32_t>(0x46554747u);
      b.Push<uint32_t>(3u);
      b.Push<uint64_t>(1u);
      b.Push<uint64_t>(0u);
      b.PushStr("z");
      b.Push<uint32_t>(2u);
      b.Push<uint64_t>(0u);
      b.Push<uint64_t>(4u);
      b.Push<uint32_t>(0u);
      b.Push<uint64_t>(0u);
      b.data.resize(b.data.size() + 64, 0);
      expect_reject(b.data);
    }

    // 3. Huge int32 array count (0x100000000) in tiny buffer -> must NOT OOM/throw.
    {
      RawGgufBuf b;
      b.Push<uint32_t>(0x46554747u);
      b.Push<uint32_t>(3u);
      b.Push<uint64_t>(0u);  // n_tensors
      b.Push<uint64_t>(1u);  // n_kv
      b.PushStr("arr");
      b.Push<uint32_t>(9u);  // GGUF_TYPE_ARRAY
      b.Push<uint32_t>(5u);  // GGUF_TYPE_INT32
      b.Push<uint64_t>(0x100000000ULL);
      expect_reject(b.data);
    }

    // 4. Huge n_tensors in tiny buffer.
    {
      RawGgufBuf b;
      b.Push<uint32_t>(0x46554747u);
      b.Push<uint32_t>(3u);
      b.Push<uint64_t>(0x100000000ULL);
      b.Push<uint64_t>(0u);
      expect_reject(b.data);
    }

    // 5. Deeply nested arrays (depth 32) -> rejected cleanly without stack overflow.
    {
      RawGgufBuf b;
      b.Push<uint32_t>(0x46554747u);
      b.Push<uint32_t>(3u);
      b.Push<uint64_t>(0u);  // n_tensors
      b.Push<uint64_t>(1u);  // n_kv
      b.PushStr("nest");
      b.Push<uint32_t>(9u);  // GGUF_TYPE_ARRAY
      for (int d = 0; d < 32; ++d) {
        b.Push<uint32_t>(9u);  // elem_type = ARRAY
        b.Push<uint64_t>(1u);  // count = 1
      }
      b.Push<uint32_t>(0u);  // UINT8
      b.Push<uint64_t>(1u);
      b.Push<uint8_t>(42u);
      expect_reject(b.data);
    }

    // 6. Huge llama.block_count = 0xffffffffu in a valid small GGUF -> must NOT try to alloc 515 GiB.
    {
      RawGgufBuf b;
      b.Push<uint32_t>(0x46554747u);
      b.Push<uint32_t>(3u);
      b.Push<uint64_t>(1u);  // 1 tensor (token_embd.weight)
      b.Push<uint64_t>(4u);  // n_kv
      // general.architecture = "llama"
      b.PushStr("general.architecture");
      b.Push<uint32_t>(8u);
      b.PushStr("llama");
      // llama.block_count = 0xffffffff
      b.PushStr("llama.block_count");
      b.Push<uint32_t>(4u);
      b.Push<uint32_t>(0xffffffffu);
      // llama.attention.head_count = 2
      b.PushStr("llama.attention.head_count");
      b.Push<uint32_t>(4u);
      b.Push<uint32_t>(2u);
      // llama.embedding_length = 4
      b.PushStr("llama.embedding_length");
      b.Push<uint32_t>(4u);
      b.Push<uint32_t>(4u);
      // token_embd.weight [4, 2] F32 = 32 bytes
      b.PushStr("token_embd.weight");
      b.Push<uint32_t>(2u);
      b.Push<uint64_t>(4u);
      b.Push<uint64_t>(2u);
      b.Push<uint32_t>(0u);  // F32
      b.Push<uint64_t>(0u);
      b.data.resize(((b.data.size() + 31u) / 32u) * 32u + 32u, 0);
      expect_reject(b.data);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// Regression test for review item #7: tokenizer.ggml.add_bos_token & versioned ModelInfo::struct_size.
TEST_CASE(AddBosTokenAndVersionedModelInfo) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    auto load_info = [&](const llm::SyntheticLlamaConfig& cfg) {
      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto m = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      EXPECT_TRUE(m != nullptr);
      ModelInfo mi{};
      EXPECT_EQ(m->GetModelInfo(&mi), xpcom::Result::Ok);
      return mi;
    };

    // Llama defaults to add_bos_token = true, unless overridden to false.
    llm::SyntheticLlamaConfig llama_default{};
    llama_default.n_layers = 1;
    llama_default.n_embd = 32;
    llama_default.n_heads = 2;
    llama_default.n_kv_heads = 2;
    llama_default.n_ff = 64;
    llama_default.weight_type = DataType::F32;
    EXPECT_TRUE(load_info(llama_default).add_bos_token);

    llm::SyntheticLlamaConfig llama_nobos = llama_default;
    llama_nobos.add_bos_token = 0;
    EXPECT_FALSE(load_info(llama_nobos).add_bos_token);

    // Qwen2 defaults to add_bos_token = false when omitted.
    llm::SyntheticLlamaConfig qwen_default = llama_default;
    qwen_default.architecture = "qwen2";
    EXPECT_FALSE(load_info(qwen_default).add_bos_token);

    // Versioned struct_size backwards compatibility: older caller passing smaller struct_size
    // must not have bytes past caller_size overwritten.
    auto gguf = llm::BuildSyntheticLlamaGguf(llama_nobos);
    auto model = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);

    ModelInfo old_caller{};
    const uint32_t old_size = static_cast<uint32_t>(offsetof(ModelInfo, add_bos_token));
    old_caller.struct_size = old_size;
    old_caller.add_bos_token = true;  // sentinel (model has false; must remain untouched!)
    ASSERT_EQ(model->GetModelInfo(&old_caller), xpcom::Result::Ok);
    EXPECT_EQ(old_caller.struct_size, old_size);
    EXPECT_EQ(old_caller.n_embd, 32u);
    EXPECT_TRUE(old_caller.add_bos_token);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// Regression test for review item #8: Generate stops cleanly when KV context is full.
TEST_CASE(GenerateStopsWhenContextIsFull) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    llm::SyntheticLlamaConfig cfg{};
    cfg.n_layers = 1;
    cfg.n_embd = 32;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.n_ff = 64;
    cfg.weight_type = DataType::F32;

    auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    auto model = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);

    ContextParams cparams{};
    cparams.max_seq_len = 8;
    xpcom::ComPtr<IInferenceContext> ctx;
    ASSERT_EQ(model->CreateContext(cparams, ctx.Put()), xpcom::Result::Ok);

    const std::vector<int32_t> prompt = {1, 4, 5};  // 3 prompt tokens -> 5 KV slots left -> 6 tokens generated
    GenerationParams gparams{};
    gparams.max_new_tokens = 20;
    gparams.stop_token_id = 999999;  // never stop on EOS
    gparams.sampling.temperature = 0.0f;

    std::string generated;
    GenerationStats stats{};
    uint32_t streamed = 0;
    ASSERT_EQ(sdk::GenerateWithCallback(
                  ctx.Get(),
                  prompt,
                  gparams,
                  [&](int32_t /*id*/, xpcom::StringView /*piece*/) {
                    ++streamed;
                    return true;
                  },
                  generated,
                  &stats),
              xpcom::Result::Ok);

    EXPECT_EQ(stats.generated_tokens, 6u);
    EXPECT_EQ(streamed, 6u);
    uint32_t pos = 0;
    ASSERT_EQ(ctx->GetCurrentPosition(&pos), xpcom::Result::Ok);
    EXPECT_EQ(pos, 8u);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// Regression test for re-review follow-up #1: SmolLM rules, deepseek-r1-qwen -> Qwen2,
// explicit llama-v3, and rejecting unknown tokenizer.ggml.pre names.
TEST_CASE(SmolLMPreTokenizerAndUnknownPreRejected) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    auto make_bpe_vocab = [](const std::vector<std::string>& raw_pieces,
                             std::vector<std::string>& vocab,
                             std::vector<std::string>& merges) {
      std::unordered_map<std::string, bool> seen_v, seen_m;
      auto add_v = [&](const std::string& t) {
        if (seen_v.emplace(t, true).second) vocab.push_back(t);
      };
      add_v("<s>");
      add_v("</s>");
      for (int b = 0; b < 256; ++b) {
        add_v(TestToGpt2Bpe(std::string(1, static_cast<char>(b))));
      }
      for (const std::string& raw : raw_pieces) {
        if (raw.size() <= 1) continue;
        std::string cur = TestToGpt2Bpe(std::string_view(raw.data(), 1));
        for (size_t i = 1; i < raw.size(); ++i) {
          std::string nb = TestToGpt2Bpe(std::string_view(raw.data() + i, 1));
          std::string merged = cur + nb;
          std::string rule = cur + " " + nb;
          if (seen_m.emplace(rule, true).second) merges.push_back(std::move(rule));
          add_v(merged);
          cur = std::move(merged);
        }
      }
    };

    auto decode_pieces = [](IModel* model, const std::vector<int32_t>& ids) {
      std::vector<std::string> pieces;
      for (int32_t id : ids) {
        xpcom::ComPtr<xpcom::IBuffer> buf;
        if (xpcom::Succeeded(model->TokenToPiece(id, buf.Put())) && buf) {
          pieces.emplace_back(reinterpret_cast<const char*>(buf->Data()), buf->Size());
        }
      }
      return pieces;
    };

    // 1. SmolLM uses two-pass { \p{N}, gpt2 }: splits digits individually (even detaching
    // leading space) and keeps GPT-2 punctuation splitting ("foo.bar" -> "foo", ".", "bar").
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = "smollm";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      make_bpe_vocab({"foo", "bar", ".bar", " 2", "20", "2025"}, cfg.custom_vocab, cfg.custom_merges);

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "foo.bar 2025", false, toks)));
      const auto got = decode_pieces(model.Get(), toks);
      const std::vector<std::string> exp = {"foo", ".", "bar", " ", "2", "0", "2", "5"};
      ASSERT_EQ(got.size(), exp.size());
      for (size_t i = 0; i < exp.size(); ++i) EXPECT_EQ(got[i], exp[i]);
    }

    // 2. deepseek-r1-qwen uses Qwen2 rules (single-digit splitting).
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.architecture = "qwen2";
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = "deepseek-r1-qwen";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      make_bpe_vocab({"202", "2025"}, cfg.custom_vocab, cfg.custom_merges);

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "2025", false, toks)));
      const auto got = decode_pieces(model.Get(), toks);
      ASSERT_EQ(got.size(), 4u);
      EXPECT_EQ(got[0], "2");
      EXPECT_EQ(got[1], "0");
      EXPECT_EQ(got[2], "2");
      EXPECT_EQ(got[3], "5");
    }

    // 3. llama-v3 is explicitly recognized and uses Llama 3 rules (3-digit grouping + ".bar").
    {
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = "llama-v3";
      cfg.bos_token_id = 0;
      cfg.eos_token_id = 1;
      make_bpe_vocab({"foo", ".bar", "202"}, cfg.custom_vocab, cfg.custom_merges);

      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), "foo.bar 2025", false, toks)));
      const auto got = decode_pieces(model.Get(), toks);
      const std::vector<std::string> exp = {"foo", ".bar", " ", "202", "5"};
      ASSERT_EQ(got.size(), exp.size());
      for (size_t i = 0; i < exp.size(); ++i) EXPECT_EQ(got[i], exp[i]);
    }

    // 4. Present but unrecognized tokenizer.ggml.pre must fail with ErrNotImplemented.
    const char* bad_pres[] = {"tekken", "unknown_pre_name"};
    for (const char* bad_pre : bad_pres) {
      llm::SyntheticLlamaConfig cfg{};
      cfg.architecture = "llama";
      cfg.n_layers = 1;
      cfg.n_embd = 32;
      cfg.n_heads = 2;
      cfg.n_kv_heads = 2;
      cfg.n_ff = 64;
      cfg.weight_type = DataType::F32;
      cfg.tokenizer_model = "gpt2";
      cfg.tokenizer_pre = bad_pre;
      auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      xpcom::Result hr = xpcom::Result::Ok;
      auto model = sdk::LoadModelFromMemory(
          rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()), {}, &hr);
      EXPECT_TRUE(model == nullptr);
      EXPECT_EQ(hr, xpcom::Result::ErrNotImplemented);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// Regression test for re-review follow-up #2: full Unicode \p{L} and \p{N} tables
// covering Thai letters, superscripts, fractions, and Latin-1 symbol letters.
TEST_CASE(UnicodeCategoriesAndThaiSymbolsPreTokenizer) {
  // Spot-check codepoints reported in review.
  EXPECT_TRUE(llm::unicode::IsLetter(0x00B5u));   // 'µ' (Ll)
  EXPECT_TRUE(llm::unicode::IsLetter(0x00AAu));   // 'ª' (Lo)
  EXPECT_TRUE(llm::unicode::IsLetter(0x00BAu));   // 'º' (Lo)
  EXPECT_TRUE(llm::unicode::IsLetter(0x0E40u));   // Thai 'เ' (Lo)
  EXPECT_TRUE(llm::unicode::IsLetter(0x0E32u));   // Thai 'า' (Lo)
  EXPECT_FALSE(llm::unicode::IsLetter(0x00D7u));  // '×' (Sm)
  EXPECT_FALSE(llm::unicode::IsLetter(0x00F7u));  // '÷' (Sm)
  EXPECT_FALSE(llm::unicode::IsLetter(0x0E48u));  // Thai tone mark '่' (Mn)

  EXPECT_TRUE(llm::unicode::IsNumber(0x00B2u));   // '²' (No)
  EXPECT_TRUE(llm::unicode::IsNumber(0x00BDu));   // '½' (No)
  EXPECT_TRUE(llm::unicode::IsNumber(0x0E55u));   // Thai digit '๕' (Nd)
  EXPECT_FALSE(llm::unicode::IsNumber(0x00B5u));  // 'µ'

  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu_dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu_dev != nullptr);

    // Expected Llama 3 pre-tokenizer chunks for the two strings from the review.
    const std::vector<std::string> sym_chunks = {
        "x", "\xC2\xB2", " +", " ", "\xC2\xBD", "y", " =", " ", "5",
        "\xC2\xB5m", " at", " ", "20", "\xC2\xBA" "C",
    };
    const std::vector<std::string> thai_chunks = {
        "\xE0\xB8\xA7",
        "\xE0\xB8\xB1\xE0\xB8\x99\xE0\xB8\x99",
        "\xE0\xB8\xB5\xE0\xB9\x89",
        "\xE0\xB8\xAD\xE0\xB8\xB2\xE0\xB8\x81\xE0\xB8\xB2\xE0\xB8\xA8\xE0\xB8\x94",
        "\xE0\xB8\xB5\xE0\xB8\xA1\xE0\xB8\xB2\xE0\xB8\x81",
        " \xE0\xB9\x80\xE0\xB8\xA3\xE0\xB8\xB2\xE0\xB9\x84\xE0\xB8\x9B\xE0\xB9\x80\xE0\xB8\x97",
        "\xE0\xB8\xB5\xE0\xB9\x88",
        "\xE0\xB8\xA2\xE0\xB8\xA7\xE0\xB8\x97\xE0\xB8\xB0\xE0\xB9\x80\xE0\xB8\xA5\xE0\xB8\x81",
        "\xE0\xB8\xB1\xE0\xB8\x99\xE0\xB9\x80\xE0\xB8\x96\xE0\xB8\xAD\xE0\xB8\xB0",
    };

    std::vector<std::string> all_pieces = sym_chunks;
    all_pieces.insert(all_pieces.end(), thai_chunks.begin(), thai_chunks.end());
    // Tempting cross-boundary merges that MUST NOT fire if \p{L}/\p{N} are accurate:
    all_pieces.push_back("x\xC2\xB2");       // 'x' + '²'
    all_pieces.push_back("\xC2\xBDy");       // '½' + 'y'
    all_pieces.push_back("5\xC2\xB5m");      // '5' + 'µm'
    all_pieces.push_back("20\xC2\xBA" "C");  // '20' + 'ºC'

    llm::SyntheticLlamaConfig cfg{};
    cfg.n_layers = 1;
    cfg.n_embd = 32;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.n_ff = 64;
    cfg.weight_type = DataType::F32;
    cfg.tokenizer_model = "gpt2";
    cfg.tokenizer_pre = "llama3";
    cfg.bos_token_id = 0;
    cfg.eos_token_id = 1;

    std::unordered_map<std::string, bool> seen_v, seen_m;
    auto add_v = [&](const std::string& t) {
      if (seen_v.emplace(t, true).second) cfg.custom_vocab.push_back(t);
    };
    add_v("<s>");
    add_v("</s>");
    for (int b = 0; b < 256; ++b) {
      add_v(TestToGpt2Bpe(std::string(1, static_cast<char>(b))));
    }
    // First merge every multi-byte UTF-8 codepoint into a single token, then merge
    // codepoints left-to-right into each target chunk (avoids shared 0xE0 0xB8 prefix races).
    auto split_utf8 = [](const std::string& raw) {
      std::vector<std::string> cps;
      size_t i = 0;
      while (i < raw.size()) {
        const uint8_t b = static_cast<uint8_t>(raw[i]);
        size_t len = 1;
        if ((b & 0xE0u) == 0xC0u) len = 2;
        else if ((b & 0xF0u) == 0xE0u) len = 3;
        else if ((b & 0xF8u) == 0xF0u) len = 4;
        if (i + len > raw.size()) len = raw.size() - i;
        cps.push_back(raw.substr(i, len));
        i += len;
      }
      return cps;
    };

    for (const std::string& raw : all_pieces) {
      for (const std::string& cp : split_utf8(raw)) {
        if (cp.size() <= 1) continue;
        std::string cur = TestToGpt2Bpe(std::string_view(cp.data(), 1));
        for (size_t i = 1; i < cp.size(); ++i) {
          std::string nb = TestToGpt2Bpe(std::string_view(cp.data() + i, 1));
          std::string merged = cur + nb;
          std::string rule = cur + " " + nb;
          if (seen_m.emplace(rule, true).second) cfg.custom_merges.push_back(std::move(rule));
          add_v(merged);
          cur = std::move(merged);
        }
      }
    }
    for (const std::string& raw : all_pieces) {
      const auto cps = split_utf8(raw);
      if (cps.size() <= 1) continue;
      std::string cur = TestToGpt2Bpe(cps[0]);
      for (size_t i = 1; i < cps.size(); ++i) {
        std::string ncp = TestToGpt2Bpe(cps[i]);
        std::string merged = cur + ncp;
        std::string rule = cur + " " + ncp;
        if (seen_m.emplace(rule, true).second) cfg.custom_merges.push_back(std::move(rule));
        add_v(merged);
        cur = std::move(merged);
      }
    }

    auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    auto model = sdk::LoadModelFromMemory(
        rt.Get(), cpu_dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);

    auto check_chunks = [&](const std::string& input, const std::vector<std::string>& expected) {
      std::vector<int32_t> toks;
      ASSERT_TRUE(xpcom::Succeeded(sdk::TokenizeToVector(model.Get(), input, false, toks)));
      std::vector<std::string> got;
      for (int32_t id : toks) {
        xpcom::ComPtr<xpcom::IBuffer> buf;
        ASSERT_TRUE(xpcom::Succeeded(model->TokenToPiece(id, buf.Put())));
        got.emplace_back(reinterpret_cast<const char*>(buf->Data()), buf->Size());
      }
      ASSERT_EQ(got.size(), expected.size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(got[i], expected[i]);
      }
    };

    check_chunks("x\xC2\xB2 + \xC2\xBDy = 5\xC2\xB5m at 20\xC2\xBA" "C", sym_chunks);
    check_chunks(
        "\xE0\xB8\xA7\xE0\xB8\xB1\xE0\xB8\x99\xE0\xB8\x99\xE0\xB8\xB5\xE0\xB9\x89"
        "\xE0\xB8\xAD\xE0\xB8\xB2\xE0\xB8\x81\xE0\xB8\xB2\xE0\xB8\xA8\xE0\xB8\x94"
        "\xE0\xB8\xB5\xE0\xB8\xA1\xE0\xB8\xB2\xE0\xB8\x81 "
        "\xE0\xB9\x80\xE0\xB8\xA3\xE0\xB8\xB2\xE0\xB9\x84\xE0\xB8\x9B\xE0\xB9\x80"
        "\xE0\xB8\x97\xE0\xB8\xB5\xE0\xB9\x88\xE0\xB8\xA2\xE0\xB8\xA7\xE0\xB8\x97"
        "\xE0\xB8\xB0\xE0\xB9\x80\xE0\xB8\xA5\xE0\xB8\x81\xE0\xB8\xB1\xE0\xB8\x99"
        "\xE0\xB9\x80\xE0\xB8\x96\xE0\xB8\xAD\xE0\xB8\xB0",
        thai_chunks);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(SmallKvCachesStayCloseToF32) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      auto dev = sdk::CreateDevice(rt.Get(), backend);
      ASSERT_TRUE(dev != nullptr);
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_embd = 128;  // head size 32
      cfg.weight_type = DataType::F32;
      const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
      auto model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      ASSERT_TRUE(model != nullptr);

      const std::vector<int32_t> tokens = {1, 5, 9, 13, 4, 8, 22, 31};
      const auto eval = [&](DataType k, DataType v) {
        ContextExParams p{};
        p.max_seq_len = 16;
        p.k_cache_type = k;
        p.v_cache_type = v;
        auto ctx = sdk::CreateContextEx(model.Get(), p);
        std::vector<float> logits(cfg.vocab_size);
        EXPECT_TRUE(ctx != nullptr);
        if (!ctx) return logits;
        EXPECT_EQ(ctx->EvalTokens(Int32Slice(tokens.data(), 5)), xpcom::Result::Ok);
        EXPECT_EQ(ctx->EvalTokens(Int32Slice(tokens.data() + 5, 3)), xpcom::Result::Ok);
        EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())), xpcom::Result::Ok);
        return logits;
      };
      const auto ref = eval(DataType::F32, DataType::F32);
      const auto diff = [&](DataType k, DataType v) {
        const auto got = eval(k, v);
        double worst = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::fabs(double{got[i]} - ref[i]));
        return worst;
      };
      const double f16 = diff(DataType::F16, DataType::F16);
      const double q8 = diff(DataType::Q8_0, DataType::Q8_0);
      const double q4 = diff(DataType::Q4_0, DataType::Q4_0);
      // Each type is really used (some error), and a smaller type costs more accuracy.
      EXPECT_TRUE(f16 > 0.0 && f16 < 0.01);
      EXPECT_TRUE(q8 > f16 && q8 < 0.1);
      EXPECT_TRUE(q4 > q8 && q4 < 2.0);
      EXPECT_TRUE(diff(DataType::Q8_0, DataType::F16) < 0.1);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

namespace {

xpcom::ComPtr<IInferenceContext> MakeKvContext(IModel* model, DataType k, DataType v, uint32_t len = 32) {
  ContextExParams p{};
  p.max_seq_len = len;
  p.k_cache_type = k;
  p.v_cache_type = v;
  return sdk::CreateContextEx(model, p);
}

std::vector<float> EvalForLogits(IInferenceContext* ctx, const std::vector<int32_t>& tokens, size_t vocab) {
  std::vector<float> logits(vocab);
  EXPECT_EQ(ctx->EvalTokens(Int32Slice(tokens.data(), tokens.size())), xpcom::Result::Ok);
  EXPECT_EQ(ctx->GetLogits(MutableFloatSlice(logits.data(), logits.size())), xpcom::Result::Ok);
  return logits;
}

double WorstDifference(const std::vector<float>& a, const std::vector<float>& b) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(double{a[i]} - b[i]));
  return worst;
}

KvCacheStats KvStats(IInferenceContext* ctx) {
  KvCacheStats s{};
  EXPECT_EQ(xpcom::QueryInterface<IKvCacheExt>(ctx)->GetKvCacheStats(&s), xpcom::Result::Ok);
  return s;
}

}  // namespace

// With one layer, a token's key and value depend only on the token and its position. So here, unlike in a
// real model, a shifted cache must equal the cache of the shorter text.
TEST_CASE(ShiftedKvCacheMatchesShorterText) {
  {
    auto rt = sdk::AcquireRuntime();
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      auto dev = sdk::CreateDevice(rt.Get(), backend);
      ASSERT_TRUE(dev != nullptr);
      for (int variant = 0; variant < 3; ++variant) {
        llm::SyntheticLlamaConfig cfg{};
        cfg.n_layers = 1;
        cfg.n_embd = 128;  // head size 32
        cfg.weight_type = DataType::F32;
        if (variant == 1) {
          cfg.rope_freqs.assign(16, 1.0f);
          for (size_t i = 8; i < 16; ++i) cfg.rope_freqs[i] = 4.0f;
        }
        if (variant == 2) cfg.architecture = "qwen2";  // the other RoPE layout
        const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
        auto model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
        ASSERT_TRUE(model != nullptr);

        const std::vector<int32_t> text = {1, 5, 9, 13, 4, 8, 22, 31, 17, 40, 3, 11};
        const std::vector<int32_t> shorter = {1, 5, 8, 22, 31, 17, 40, 3, 11};  // without 9, 13, 4
        const std::vector<int32_t> next = {7, 19};
        const auto shifted = [&](DataType k, DataType v) {
          auto ctx = MakeKvContext(model.Get(), k, v);
          (void)EvalForLogits(ctx.Get(), text, cfg.vocab_size);
          EXPECT_EQ(xpcom::QueryInterface<IKvCacheExt>(ctx.Get())->ShiftKvCache(2, 3), xpcom::Result::Ok);
          EXPECT_EQ(KvStats(ctx.Get()).current_pos, 9u);
          return EvalForLogits(ctx.Get(), next, cfg.vocab_size);
        };
        const auto fresh = [&](DataType k, DataType v, const std::vector<int32_t>& tokens) {
          auto ctx = MakeKvContext(model.Get(), k, v);
          (void)EvalForLogits(ctx.Get(), tokens, cfg.vocab_size);
          return EvalForLogits(ctx.Get(), next, cfg.vocab_size);
        };
        const auto diff = [&](DataType k, DataType v) {
          return WorstDifference(shifted(k, v), fresh(k, v, shorter));
        };
        const double exact = diff(DataType::F32, DataType::F32);
        const double effect = WorstDifference(fresh(DataType::F32, DataType::F32, text),
                                              fresh(DataType::F32, DataType::F32, shorter));
        EXPECT_TRUE(exact < 1e-4);
        EXPECT_TRUE(effect > 100.0 * exact && effect > 0.01);
        EXPECT_TRUE(diff(DataType::F32, DataType::Q4_0) < 1e-4);  // values are only copied
        EXPECT_TRUE(diff(DataType::F16, DataType::F16) < 0.01);
        EXPECT_TRUE(diff(DataType::Q8_0, DataType::Q8_0) < 0.25 * effect);
      }
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

// With one layer, a model with a window must give the same logits as one that never saw the older tokens.
TEST_CASE(SlidingWindowIgnoresOlderTokens) {
  {
    auto rt = sdk::AcquireRuntime();
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      auto dev = sdk::CreateDevice(rt.Get(), backend);
      const std::vector<int32_t> text = {1, 5, 9, 13, 4, 8, 22, 31, 17, 40};
      const auto logits = [&](const char* arch, uint32_t window, size_t skip, size_t batch) {
        llm::SyntheticLlamaConfig cfg{};
        cfg.architecture = arch;
        cfg.n_layers = 1;
        cfg.weight_type = DataType::F32;
        cfg.sliding_window = window;
        const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
        auto model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
        std::vector<float> out;
        EXPECT_TRUE(model != nullptr);
        if (!model) return out;
        auto ctx = MakeKvContext(model.Get(), DataType::F32, DataType::F32);
        for (size_t i = skip; i < text.size(); i += batch) {
          const auto first = text.begin() + static_cast<std::ptrdiff_t>(i);
          const auto n = static_cast<std::ptrdiff_t>(std::min(batch, text.size() - i));
          out = EvalForLogits(ctx.Get(), std::vector<int32_t>(first, first + n), cfg.vocab_size);
        }
        return out;
      };
      const auto full = logits("llama", 0, 0, 10);
      for (size_t batch : {size_t{1}, size_t{4}, size_t{10}}) {
        const auto windowed = logits("llama", 4, 0, batch);
        EXPECT_TRUE(WorstDifference(windowed, logits("llama", 0, 6, 4)) < 1e-4);
        EXPECT_TRUE(WorstDifference(windowed, full) > 0.01);
      }
      EXPECT_TRUE(logits("llama", 10, 0, 10) == full);  // wide enough for everything
      EXPECT_TRUE(logits("qwen2", 4, 0, 10) == logits("qwen2", 0, 0, 10));  // ignored for Qwen
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(FlashAttentionExChecksItsArguments) {
  {
    auto rt = sdk::AcquireRuntime();
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      auto dev = sdk::CreateDevice(rt.Get(), backend);
      const uint32_t dim = 8, len = 5;
      const auto make = [&](uint32_t n, float f) {
        std::vector<float> data(size_t{dim} * n);
        for (size_t i = 0; i < data.size(); ++i) data[i] = std::sin(static_cast<float>(i) * f);
        const TensorDesc desc = TensorDesc::Make3D(DataType::F32, dim, 1, n);
        xpcom::ComPtr<IDeviceBuffer> buffer;
        xpcom::ComPtr<ITensor> tensor;
        EXPECT_EQ(dev->AllocateBuffer(desc.ByteSize(), 0u, buffer.Put()), xpcom::Result::Ok);
        EXPECT_EQ(dev->CreateTensor(desc, buffer.Get(), tensor.Put()), xpcom::Result::Ok);
        EXPECT_EQ(tensor->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(data.data()),
                                                     data.size() * sizeof(float))),
                  xpcom::Result::Ok);
        return tensor;
      };
      auto q = make(1, 0.7f);
      auto k = make(len, 0.3f);
      auto v = make(len, 0.9f);
      // A null params runs the original FlashAttention.
      const auto run = [&](FlashAttnExParams* params) {
        xpcom::ComPtr<IComputeGraph> graph;
        EXPECT_EQ(dev->CreateGraph(graph.Put()), xpcom::Result::Ok);
        xpcom::ComPtr<ITensor> result;
        if (params != nullptr) {
          auto ext = xpcom::QueryInterface<IAttentionExt>(graph.Get());
          EXPECT_TRUE(ext != nullptr);
          EXPECT_EQ(ext->FlashAttentionEx(q.Get(), k.Get(), v.Get(), params, result.Put()), xpcom::Result::Ok);
        } else {
          FlashAttnParams p{};
          p.start_pos = 4;
          p.kv_len = 5;
          EXPECT_EQ(graph->FlashAttention(q.Get(), k.Get(), v.Get(), p, result.Put()), xpcom::Result::Ok);
        }
        EXPECT_EQ(graph->Compile(), xpcom::Result::Ok);
        EXPECT_EQ(graph->Compute(), xpcom::Result::Ok);
        std::vector<float> out(dim);
        EXPECT_EQ(result->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(out.data()),
                                                           out.size() * sizeof(float))),
                  xpcom::Result::Ok);
        return out;
      };
      const auto full = run(nullptr);
      FlashAttnExParams p{};
      p.start_pos = 4;
      p.kv_len = 5;
      EXPECT_TRUE(run(&p) == full);
      p.window = 2;
      EXPECT_TRUE(run(&p) != full);
      p.struct_size = offsetof(FlashAttnExParams, window);  // a caller that does not know about windows
      EXPECT_TRUE(run(&p) == full);

      xpcom::ComPtr<IComputeGraph> graph;
      EXPECT_EQ(dev->CreateGraph(graph.Put()), xpcom::Result::Ok);
      auto ext = xpcom::QueryInterface<IAttentionExt>(graph.Get());
      xpcom::ComPtr<ITensor> result;
      p.struct_size = 0;
      EXPECT_EQ(ext->FlashAttentionEx(q.Get(), k.Get(), v.Get(), &p, result.Put()), xpcom::Result::ErrInvalidArg);
      EXPECT_EQ(ext->FlashAttentionEx(q.Get(), k.Get(), v.Get(), nullptr, result.Put()),
                xpcom::Result::ErrInvalidPointer);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(TruncateSaveAndLoadKvCache) {
  {
    auto rt = sdk::AcquireRuntime();
    EXPECT_EQ(rt->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH), xpcom::Result::Ok);
    for (BackendKind backend : {BackendKind::Cpu, BackendKind::HexagonHtp}) {
      auto dev = sdk::CreateDevice(rt.Get(), backend);
      llm::SyntheticLlamaConfig cfg{};
      cfg.n_embd = 128;
      const auto load = [&](const llm::SyntheticLlamaConfig& c) {
        const auto gguf = llm::BuildSyntheticLlamaGguf(c);
        return sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
      };
      auto model = load(cfg);
      llm::SyntheticLlamaConfig other_cfg = cfg;
      other_cfg.seed = 777;
      auto other_model = load(other_cfg);
      ASSERT_TRUE(model != nullptr && other_model != nullptr);

      const std::vector<int32_t> start = {1, 5, 9, 13, 4};
      const std::vector<int32_t> next = {7, 19, 2};
      const DataType q8 = DataType::Q8_0;
      const DataType f16 = DataType::F16;
      auto ctx = MakeKvContext(model.Get(), q8, f16);
      auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get());
      ASSERT_TRUE(cache != nullptr);
      const auto start_logits = EvalForLogits(ctx.Get(), start, cfg.vocab_size);
      xpcom::ComPtr<xpcom::IBuffer> state;
      ASSERT_EQ(cache->SaveState(state.Put()), xpcom::Result::Ok);
      const auto expected = EvalForLogits(ctx.Get(), next, cfg.vocab_size);

      // Truncating brings back the earlier position exactly.
      EXPECT_EQ(cache->TruncateKvCache(9), xpcom::Result::ErrOutOfRange);
      EXPECT_EQ(cache->TruncateKvCache(5), xpcom::Result::Ok);
      EXPECT_TRUE(EvalForLogits(ctx.Get(), next, cfg.vocab_size) == expected);

      // So does loading, also into a context of another length, and right away for the logits.
      auto longer = MakeKvContext(model.Get(), q8, f16, 50);
      auto longer_cache = xpcom::QueryInterface<IKvCacheExt>(longer.Get());
      EXPECT_EQ(longer_cache->LoadState(state->AsByteSlice()), xpcom::Result::Ok);
      std::vector<float> logits(cfg.vocab_size);
      EXPECT_EQ(longer->GetLogits(MutableFloatSlice(logits.data(), logits.size())), xpcom::Result::Ok);
      EXPECT_TRUE(logits == start_logits);
      EXPECT_TRUE(EvalForLogits(longer.Get(), next, cfg.vocab_size) == expected);

      const auto try_load = [&](IModel* m, DataType k, DataType v, uint32_t len) {
        auto c = MakeKvContext(m, k, v, len);
        return xpcom::QueryInterface<IKvCacheExt>(c.Get())->LoadState(state->AsByteSlice());
      };
      EXPECT_EQ(try_load(model.Get(), q8, f16, 5), xpcom::Result::Ok);
      EXPECT_EQ(try_load(model.Get(), q8, f16, 4), xpcom::Result::ErrOutOfRange);
      EXPECT_EQ(try_load(model.Get(), f16, f16, 32), xpcom::Result::ErrInvalidArg);
      EXPECT_EQ(try_load(model.Get(), q8, q8, 32), xpcom::Result::ErrInvalidArg);
      EXPECT_EQ(try_load(other_model.Get(), q8, f16, 32), xpcom::Result::ErrInvalidArg);

      // Damaged data is rejected, and leaves the context as it was.
      const std::vector<uint8_t> good(state->Data(), state->Data() + state->Size());
      const auto rejected = [&](const std::vector<uint8_t>& bytes) {
        return cache->LoadState(xpcom::ByteSlice(bytes.data(), bytes.size())) == xpcom::Result::ErrInvalidArg;
      };
      for (size_t size : {size_t{0}, size_t{47}, size_t{48}, size_t{60}, good.size() - 1u}) {
        EXPECT_TRUE(rejected(std::vector<uint8_t>(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(size))));
      }
      auto bad = good;
      bad.push_back(0);
      EXPECT_TRUE(rejected(bad));
      for (size_t i = 0; i < 48u; ++i) {  // every header byte
        bad = good;
        bad[i] ^= 0x01u;
        EXPECT_TRUE(rejected(bad) || i / 4u == 10u);  // a wrong token count may be ErrOutOfRange instead
        bad[i] ^= 0x81u;
        EXPECT_TRUE(cache->LoadState(xpcom::ByteSlice(bad.data(), bad.size())) != xpcom::Result::Ok);
      }
      bad = good;
      bad[48 + 3] = 0x80;  // a negative token ID
      EXPECT_TRUE(rejected(bad));
      bad = good;
      bad[48] = 64;  // the first ID past the vocabulary
      EXPECT_TRUE(rejected(bad));
      const float nan = std::nanf("");
      bad = good;
      std::memcpy(bad.data() + 48 + 5 * 4, &nan, sizeof(nan));  // the first logit
      EXPECT_TRUE(rejected(bad));
      EXPECT_EQ(KvStats(ctx.Get()).current_pos, 8u);
      EXPECT_EQ(cache->TruncateKvCache(5), xpcom::Result::Ok);
      EXPECT_TRUE(EvalForLogits(ctx.Get(), next, cfg.vocab_size) == expected);

      // An empty cache can be saved too.
      EXPECT_EQ(cache->TruncateKvCache(0), xpcom::Result::Ok);
      EXPECT_EQ(cache->SaveState(state.Put()), xpcom::Result::Ok);
      EXPECT_EQ(cache->LoadState(state->AsByteSlice()), xpcom::Result::Ok);
      EXPECT_EQ(KvStats(ctx.Get()).current_pos, 0u);
    }
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(ContextShiftAndKvCacheStats) {
  {
    auto rt = sdk::AcquireRuntime();
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    llm::SyntheticLlamaConfig cfg{};
    cfg.n_embd = 128;
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    auto model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);
    auto ctx = MakeKvContext(model.Get(), DataType::Q8_0, DataType::F16, 16);
    auto cache = xpcom::QueryInterface<IKvCacheExt>(ctx.Get());

    const std::vector<int32_t> prompt = {1, 5, 9, 13, 4, 8, 22, 31, 17, 40};
    const auto generate = [&](uint32_t shift, uint32_t keep) {
      GenerationExParams p{};
      p.max_new_tokens = 60;
      p.temperature = 0.0f;
      p.stop_token_id = 1 << 20;  // never
      p.context_shift = shift;
      p.context_keep = keep;
      std::string text;
      GenerationStats stats{};
      EXPECT_EQ(sdk::GenerateExWithCallback(
                    ctx.Get(), prompt, p, [](int32_t, xpcom::StringView) { return true; }, text, &stats),
                xpcom::Result::Ok);
      return stats.generated_tokens;
    };
    EXPECT_EQ(generate(0, 0), 7u);  // six more fit, and one is sampled after the last
    KvCacheStats s = KvStats(ctx.Get());
    EXPECT_EQ(s.current_pos, 16u);
    EXPECT_EQ(s.last_reused_tokens, 0u);
    EXPECT_EQ(generate(1, 3), 60u);
    EXPECT_EQ(KvStats(ctx.Get()).last_reused_tokens, 9u);
    EXPECT_EQ(generate(1, 3), 60u);
    s = KvStats(ctx.Get());
    EXPECT_TRUE(s.last_reused_tokens >= 3u);  // the kept tokens are still there
    EXPECT_EQ(s.total_reused_tokens, uint64_t{9} + s.last_reused_tokens);
    EXPECT_EQ(generate(1, 16), 7u);  // everything is kept, so nothing can be dropped
    EXPECT_EQ(generate(1, 0), 60u);

    EXPECT_TRUE(s.k_cache_type == DataType::Q8_0 && s.v_cache_type == DataType::F16);
    EXPECT_EQ(s.max_seq_len, 16u);
    // 2 layers * 2 KV heads * 16 positions * (34 + 64) bytes per row of 32
    EXPECT_EQ(s.allocated_bytes, uint64_t{2 * 2 * 16 * (34 + 64)});

    KvCacheStats partial{};
    partial.struct_size = offsetof(KvCacheStats, current_pos);
    partial.current_pos = 12345u;
    EXPECT_EQ(cache->GetKvCacheStats(&partial), xpcom::Result::Ok);
    EXPECT_EQ(partial.max_seq_len, 16u);
    EXPECT_EQ(partial.current_pos, 12345u);
    EXPECT_EQ(cache->GetKvCacheStats(nullptr), xpcom::Result::ErrInvalidPointer);

    const uint32_t pos = KvStats(ctx.Get()).current_pos;
    EXPECT_EQ(cache->ShiftKvCache(pos + 1u, 0), xpcom::Result::ErrOutOfRange);
    EXPECT_EQ(cache->ShiftKvCache(1, pos), xpcom::Result::ErrOutOfRange);
    EXPECT_EQ(cache->ShiftKvCache(1, 0xFFFFFFFFu), xpcom::Result::ErrOutOfRange);
    EXPECT_EQ(cache->ShiftKvCache(1, pos - 1u), xpcom::Result::Ok);  // drops all after the first
    EXPECT_EQ(KvStats(ctx.Get()).current_pos, 1u);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(CreateContextExChecksItsArguments) {
  {
    auto rt = sdk::AcquireRuntime();
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    llm::SyntheticLlamaConfig cfg{};
    cfg.n_embd = 192;  // head size 48, like stories15M
    const auto gguf = llm::BuildSyntheticLlamaGguf(cfg);
    auto model = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(gguf.data(), gguf.size()));
    ASSERT_TRUE(model != nullptr);
    const auto create = [&](DataType k, DataType v, uint32_t struct_size = sizeof(ContextExParams)) {
      ContextExParams p{};
      p.struct_size = struct_size;
      p.k_cache_type = k;
      p.v_cache_type = v;
      xpcom::Result hr = xpcom::Result::Ok;
      auto ctx = sdk::CreateContextEx(model.Get(), p, &hr);
      EXPECT_EQ(ctx != nullptr, hr == xpcom::Result::Ok);
      return hr;
    };
    EXPECT_EQ(create(DataType::F16, DataType::F32), xpcom::Result::Ok);
    EXPECT_EQ(create(DataType::Q8_0, DataType::F32), xpcom::Result::ErrInvalidArg);
    EXPECT_EQ(create(DataType::F32, DataType::Q4_0), xpcom::Result::ErrInvalidArg);
    EXPECT_EQ(create(DataType::BF16, DataType::F32), xpcom::Result::ErrInvalidArg);
    EXPECT_EQ(create(DataType::F32, DataType::I32), xpcom::Result::ErrInvalidArg);
    EXPECT_EQ(create(DataType::F32, DataType::F32, 0), xpcom::Result::ErrInvalidArg);
    // Fields beyond the caller's struct_size are ignored.
    EXPECT_EQ(create(DataType::I32, DataType::I32, offsetof(ContextExParams, k_cache_type)), xpcom::Result::Ok);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

namespace {

struct ShardFields {
  uint16_t no = 0;
  uint16_t count = 0;
  int32_t total = 0;
};

// Cuts a GGUF file into parts the way llama-gguf-split does: the first keeps the metadata, and holds no tensors if
// empty_first is set.
std::vector<std::vector<uint8_t>> SplitGguf(const std::vector<uint8_t>& whole,
                                            size_t parts,
                                            bool empty_first,
                                            const std::function<void(size_t, ShardFields&)>& change = {}) {
  const auto u64_at = [&](size_t at) {
    uint64_t v = 0;
    std::memcpy(&v, &whole[at], 8);
    return v;
  };
  const auto put = [](std::vector<uint8_t>& out, const auto& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(v));
  };
  const auto put_key = [&](std::vector<uint8_t>& out, const std::string& key, uint32_t type) {
    put(out, uint64_t{key.size()});
    out.insert(out.end(), key.begin(), key.end());
    put(out, type);
  };
  const auto align = [](std::vector<uint8_t>& out) { out.resize((out.size() + 31u) / 32u * 32u); };

  const size_t n_tensors = static_cast<size_t>(u64_at(8));
  const std::string first_name = "token_embd.weight";
  const auto name_at = std::search(whole.begin(), whole.end(), first_name.begin(), first_name.end());
  const size_t infos_at = static_cast<size_t>(name_at - whole.begin()) - 8u;

  struct Tensor {
    std::vector<uint8_t> info;  // without the offset
    size_t offset = 0;
    std::vector<uint8_t> data;
  };
  std::vector<Tensor> tensors(n_tensors);
  size_t at = infos_at;
  for (Tensor& t : tensors) {
    const size_t start = at;
    at += 8u + static_cast<size_t>(u64_at(at));
    uint32_t n_dims = 0;
    std::memcpy(&n_dims, &whole[at], 4);
    at += 4u + 8u * n_dims + 4u;
    t.info.assign(&whole[start], &whole[start] + (at - start));
    t.offset = static_cast<size_t>(u64_at(at));
    at += 8u;
  }
  const size_t data_at = (at + 31u) / 32u * 32u;
  for (size_t i = 0; i < n_tensors; ++i) {
    const size_t stop = i + 1u < n_tensors ? data_at + tensors[i + 1u].offset : whole.size();
    tensors[i].data.assign(whole.begin() + static_cast<std::ptrdiff_t>(data_at + tensors[i].offset),
                           whole.begin() + static_cast<std::ptrdiff_t>(stop));
  }

  std::vector<std::vector<uint8_t>> files(parts);
  const size_t filled = empty_first ? parts - 1u : parts;
  for (size_t p = 0; p < parts; ++p) {
    ShardFields fields{static_cast<uint16_t>(p), static_cast<uint16_t>(parts), static_cast<int32_t>(n_tensors)};
    if (change) change(p, fields);
    const size_t slot = empty_first ? p - 1u : p;  // not used for an empty first file
    const bool empty = empty_first && p == 0;
    const size_t from = empty ? 0u : n_tensors * slot / filled;
    const size_t to = empty ? 0u : n_tensors * (slot + 1u) / filled;
    std::vector<uint8_t>& out = files[p];
    out.assign(whole.begin(), whole.begin() + 8);
    put(out, uint64_t{to - from});
    put(out, uint64_t{(p == 0 ? u64_at(16) : 0u) + 3u});
    if (p == 0) {
      out.insert(out.end(), whole.begin() + 24, whole.begin() + static_cast<std::ptrdiff_t>(infos_at));
    }
    put_key(out, "split.no", 2);
    put(out, fields.no);
    put_key(out, "split.count", 2);
    put(out, fields.count);
    put_key(out, "split.tensors.count", 5);
    put(out, fields.total);
    uint64_t offset = 0;
    for (size_t i = from; i < to; ++i) {
      out.insert(out.end(), tensors[i].info.begin(), tensors[i].info.end());
      put(out, offset);
      offset += (tensors[i].data.size() + 31u) / 32u * 32u;
    }
    if (empty) continue;
    align(out);
    for (size_t i = from; i < to; ++i) {
      out.insert(out.end(), tensors[i].data.begin(), tensors[i].data.end());
      align(out);
    }
  }
  return files;
}

// A folder for model files, removed at the end.
class TempFolder {
 public:
  explicit TempFolder(const std::string& name) : path_(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }
  ~TempFolder() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  std::string Write(const std::string& name, const std::vector<uint8_t>& bytes) const {
    const std::string file = (path_ / name).string();
    std::ofstream(file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return file;
  }
  // Returns the path of the first file.
  std::string WriteShards(const std::vector<std::vector<uint8_t>>& files, size_t skip = SIZE_MAX) const {
    std::string first;
    for (size_t i = 0; i < files.size(); ++i) {
      char name[64];
      std::snprintf(name, sizeof(name), "m-%05u-of-%05u.gguf", static_cast<unsigned>(i + 1u),
                    static_cast<unsigned>(files.size()));
      std::filesystem::remove(path_ / name);
      if (i != skip) (void)Write(name, files[i]);
      if (i == 0) first = (path_ / name).string();
    }
    return first;
  }

 private:
  std::filesystem::path path_;
};

// Passes everything on to a CPU device, and counts how weights arrive.
class CountingDevice : public xpcom::Implements<CountingDevice, INpuDevice, IHostMemoryExt> {
 public:
  CountingDevice(xpcom::ComPtr<INpuDevice> inner, bool can_wrap) : inner_(std::move(inner)), can_wrap_(can_wrap) {}

  XPCOM_METHOD_IMPL(xpcom::Result) QueryInterface(const xpcom::IID& iid, void** out) override {
    if (!can_wrap_ && iid == xpcom::InterfaceId<IHostMemoryExt>()) {
      *out = nullptr;
      return xpcom::Result::ErrNoInterface;
    }
    return Implements::QueryInterface(iid, out);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) GetDeviceInfo(DeviceInfo* out_info) const override {
    return inner_->GetDeviceInfo(out_info);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) AllocateBuffer(size_t size, uint32_t flags, IDeviceBuffer** out) override {
    if ((flags & kBufferWeights) != 0u) ++copied;
    return inner_->AllocateBuffer(size, flags, out);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) CreateTensor(TensorDesc desc, IDeviceBuffer* buffer, ITensor** out) override {
    return inner_->CreateTensor(desc, buffer, out);
  }
  XPCOM_METHOD_IMPL(xpcom::Result) CreateGraph(IComputeGraph** out) override { return inner_->CreateGraph(out); }
  XPCOM_METHOD_IMPL(xpcom::Result) Synchronize() override { return inner_->Synchronize(); }
  XPCOM_METHOD_IMPL(xpcom::Result) WrapMemory(xpcom::IBuffer* memory,
                                              WrapMemoryParams* params,
                                              IDeviceBuffer** out) override {
    ++wrapped;
    return xpcom::QueryInterface<IHostMemoryExt>(inner_.Get())->WrapMemory(memory, params, out);
  }

  size_t copied = 0;
  size_t wrapped = 0;

 private:
  xpcom::ComPtr<INpuDevice> inner_;
  bool can_wrap_;
};

std::vector<float> LogitsOf(IModel* model, uint32_t vocab) {
  auto ctx = MakeKvContext(model, DataType::F32, DataType::F32);
  return EvalForLogits(ctx.Get(), {1, 4, 5, 9, 10}, vocab);
}

}  // namespace

TEST_CASE(SplitGgufFilesLoadAsOneModel) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(dev != nullptr);
    const llm::SyntheticLlamaConfig cfg{};
    const auto whole = llm::BuildSyntheticLlamaGguf(cfg);
    const TempFolder folder("litenpu_test_split");

    auto reference = sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(whole.data(), whole.size()));
    ASSERT_TRUE(reference != nullptr);
    const auto expected = LogitsOf(reference.Get(), cfg.vocab_size);

    xpcom::Result hr = xpcom::Result::Ok;
    const auto load = [&](const std::string& path) {
      auto model = sdk::LoadModelFromFile(rt.Get(), dev.Get(), path, {}, &hr);
      EXPECT_EQ(model != nullptr, hr == xpcom::Result::Ok);
      return model;
    };
    for (bool empty_first : {false, true}) {
      auto model = load(folder.WriteShards(SplitGguf(whole, 3, empty_first)));
      ASSERT_TRUE(model != nullptr);
      EXPECT_EQ(LogitsOf(model.Get(), cfg.vocab_size), expected);
    }

    const auto shards = SplitGguf(whole, 3, false);
    (void)load(folder.WriteShards(shards, 1));
    EXPECT_EQ(hr, xpcom::Result::ErrNotFound);
    // Only the first file, under its own name, can be opened.
    (void)load(folder.Write("m-00002-of-00003.gguf", shards[1]));
    EXPECT_EQ(hr, xpcom::Result::ErrInvalidArg);
    (void)load(folder.Write("renamed.gguf", shards[0]));
    EXPECT_EQ(hr, xpcom::Result::ErrInvalidArg);
    (void)sdk::LoadModelFromMemory(rt.Get(), dev.Get(), xpcom::ByteSlice(shards[0].data(), shards[0].size()), {}, &hr);
    EXPECT_EQ(hr, xpcom::Result::ErrInvalidArg);

    // Files that do not belong together.
    const auto load_changed = [&](const std::function<void(size_t, ShardFields&)>& change) {
      (void)load(folder.WriteShards(SplitGguf(whole, 3, false, change)));
      return hr;
    };
    EXPECT_EQ(load_changed([](size_t p, ShardFields& f) { if (p == 2) f.no = 1; }), xpcom::Result::ErrInvalidArg);
    EXPECT_EQ(load_changed([](size_t p, ShardFields& f) { if (p == 2) f.count = 4; }), xpcom::Result::ErrInvalidArg);
    EXPECT_EQ(load_changed([](size_t, ShardFields& f) { ++f.total; }), xpcom::Result::ErrInvalidArg);
    auto twice = shards;
    twice[2] = SplitGguf(whole, 3, false, [](size_t, ShardFields& f) { f.no = 2; })[1];
    (void)load(folder.WriteShards(twice));
    EXPECT_EQ(hr, xpcom::Result::ErrInvalidArg);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(CpuUsesWeightsInTheMappedFile) {
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto cpu = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(cpu != nullptr);
    const llm::SyntheticLlamaConfig cfg{};
    const auto whole = llm::BuildSyntheticLlamaGguf(cfg);
    const TempFolder folder("litenpu_test_mapped");
    const std::string path = folder.Write("model.gguf", whole);

    auto reference = sdk::LoadModelFromMemory(rt.Get(), cpu.Get(), xpcom::ByteSlice(whole.data(), whole.size()));
    ASSERT_TRUE(reference != nullptr);
    const auto expected = LogitsOf(reference.Get(), cfg.vocab_size);

    struct Case {
      bool can_wrap;
      uint32_t zero_copy;
      uint32_t lock;
      xpcom::Result result;
      bool wraps;
    };
    const Case cases[] = {
        {true, 1, 0, xpcom::Result::Ok, true},
        {true, 0, 0, xpcom::Result::Ok, false},
        {false, 1, 0, xpcom::Result::Ok, false},
        {true, 0, 1, xpcom::Result::ErrInvalidArg, false},
        {false, 1, 1, xpcom::Result::ErrNotImplemented, false},
        {true, 1, 1, xpcom::Result::Ok, true},  // or ErrOutOfMemory, if the system does not allow locking
    };
    for (const Case& c : cases) {
      auto dev = xpcom::MakeCom<CountingDevice>(cpu, c.can_wrap);
      ModelLoadExParams p{};
      p.prefer_zero_copy_weights = c.zero_copy;
      p.lock_memory = c.lock;
      xpcom::Result hr = xpcom::Result::Ok;
      auto model = sdk::LoadModelFromFileEx(rt.Get(), dev.Get(), path, p, &hr);
      if (c.lock != 0u && c.result == xpcom::Result::Ok && hr == xpcom::Result::ErrOutOfMemory) continue;
      EXPECT_EQ(hr, c.result);
      ASSERT_TRUE((model != nullptr) == (c.result == xpcom::Result::Ok));
      if (!model) continue;
      EXPECT_EQ(dev->wrapped > 0u, c.wraps);
      EXPECT_EQ(dev->copied > 0u, !c.wraps);
      EXPECT_EQ(LogitsOf(model.Get(), cfg.vocab_size), expected);
    }

    // Fields beyond the caller's struct_size take their defaults.
    auto dev = xpcom::MakeCom<CountingDevice>(cpu, true);
    ModelLoadExParams p{};
    p.struct_size = sizeof(uint32_t);
    p.prefer_zero_copy_weights = 0;
    EXPECT_TRUE(sdk::LoadModelFromFileEx(rt.Get(), dev.Get(), path, p) != nullptr);
    EXPECT_EQ(dev->copied, size_t{0});
    p.struct_size = 0;
    xpcom::Result hr = xpcom::Result::Ok;
    EXPECT_TRUE(sdk::LoadModelFromFileEx(rt.Get(), dev.Get(), path, p, &hr) == nullptr);
    EXPECT_EQ(hr, xpcom::Result::ErrInvalidArg);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

TEST_CASE(WrappedMemoryIsReadOnlyAndKeepsItsOwner) {
  class Memory final : public xpcom::Implements<Memory, xpcom::IBuffer> {
   public:
    explicit Memory(bool* alive) : alive_(alive) { *alive_ = true; }
    ~Memory() override { *alive_ = false; }
    XPCOM_METHOD_IMPL(const uint8_t*) Data() const override { return reinterpret_cast<const uint8_t*>(values_); }
    XPCOM_METHOD_IMPL(size_t) Size() const override { return sizeof(values_); }

   private:
    bool* alive_;
    float values_[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  };
  {
    auto rt = sdk::AcquireRuntime();
    ASSERT_TRUE(rt != nullptr);
    auto dev = sdk::CreateDevice(rt.Get(), BackendKind::Cpu);
    ASSERT_TRUE(dev != nullptr);
    auto host = xpcom::QueryInterface<IHostMemoryExt>(dev.Get());
    ASSERT_TRUE(host != nullptr);

    bool alive = false;
    auto memory = xpcom::MakeCom<Memory>(&alive);
    xpcom::ComPtr<IDeviceBuffer> buf;
    const auto wrap = [&](uint64_t offset, uint64_t size) {
      WrapMemoryParams p{};
      p.byte_offset = offset;
      p.byte_size = size;
      return host->WrapMemory(memory.Get(), &p, buf.Put());
    };
    EXPECT_EQ(wrap(16, 17), xpcom::Result::ErrOutOfRange);
    EXPECT_EQ(wrap(33, 0), xpcom::Result::ErrOutOfRange);
    EXPECT_EQ(wrap(16, UINT64_MAX), xpcom::Result::ErrOutOfRange);
    WrapMemoryParams bad{};
    bad.struct_size = 0;
    EXPECT_EQ(host->WrapMemory(memory.Get(), &bad, buf.Put()), xpcom::Result::ErrInvalidArg);
    EXPECT_EQ(host->WrapMemory(memory.Get(), nullptr, buf.Put()), xpcom::Result::ErrInvalidPointer);

    ASSERT_EQ(wrap(16, 16), xpcom::Result::Ok);
    memory = nullptr;
    EXPECT_TRUE(alive);
    float v[4] = {};
    EXPECT_EQ(buf->Read(0, xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(v), sizeof(v))), xpcom::Result::Ok);
    EXPECT_EQ(v[0], 5.0f);
    EXPECT_EQ(buf->Write(0, xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(v), 4)), xpcom::Result::ErrNotImplemented);
    void* ptr = nullptr;
    EXPECT_EQ(buf->MapMutable(&ptr), xpcom::Result::ErrNotImplemented);

    // It can be read by a graph, but not written.
    xpcom::ComPtr<IDeviceBuffer> plain;
    ASSERT_EQ(dev->AllocateBuffer(16, kBufferNone, plain.Put()), xpcom::Result::Ok);
    const TensorDesc desc = TensorDesc::Make2D(DataType::F32, 4, 1);
    xpcom::ComPtr<ITensor> wrapped, other;
    ASSERT_EQ(dev->CreateTensor(desc, buf.Get(), wrapped.Put()), xpcom::Result::Ok);
    ASSERT_EQ(dev->CreateTensor(desc, plain.Get(), other.Put()), xpcom::Result::Ok);
    {
      xpcom::ComPtr<IComputeGraph> graph;
      xpcom::ComPtr<ITensor> sum;
      ASSERT_EQ(dev->CreateGraph(graph.Put()), xpcom::Result::Ok);
      EXPECT_EQ(graph->Add(wrapped.Get(), wrapped.Get(), sum.Put()), xpcom::Result::Ok);
      EXPECT_EQ(graph->SetRows(other.Get(), sum.Get(), 0), xpcom::Result::Ok);
      EXPECT_EQ(graph->Compile(), xpcom::Result::Ok);
      EXPECT_EQ(graph->Compute(), xpcom::Result::Ok);
    }
    EXPECT_EQ(plain->Read(0, xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(v), sizeof(v))), xpcom::Result::Ok);
    EXPECT_EQ(v[3], 16.0f);
    {
      xpcom::ComPtr<IComputeGraph> graph;
      ASSERT_EQ(dev->CreateGraph(graph.Put()), xpcom::Result::Ok);
      EXPECT_EQ(graph->SetRows(wrapped.Get(), other.Get(), 0), xpcom::Result::Ok);
      EXPECT_EQ(graph->Compile(), xpcom::Result::Ok);
      EXPECT_EQ(graph->Compute(), xpcom::Result::ErrNotImplemented);
    }

    wrapped = nullptr;
    buf = nullptr;
    EXPECT_FALSE(alive);
  }
  EXPECT_EQ(ShutdownRuntime(), xpcom::Result::Ok);
}

int main() { return litenpu_test::RunAll("test_gguf_llama"); }
