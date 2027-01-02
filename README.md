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
  - **Low-level NPU Tensor/Graph Layer** (analogous to `ggml-hexagon`): `IDeviceBuffer`, `ITensor`, `IComputeGraph`, `IRoPEFreqExt`, `INpuDevice`, `IHexagonDevice` (power profiles, execution flags, HMX/HVX/cycle telemetry).
  - **High-level LLM / GGUF v2/v3 Layer** (analogous to `llama.cpp`): `IModelLoader`, `IModel`, `IInferenceContext`, `ITokenStreamCallback`, supporting `llama` (Llama 1/2/3/3.1/3.2, TinyLlama, SmolLM, Mixtral), `qwen2` (Qwen2/2.5 with QKV biases & NeoX RoPE), `qwen3` (per-head Q/K RMSNorm & NeoX RoPE), the mixture-of-experts models `qwen2moe`, `qwen3moe`, `olmoe`, `gpt-oss`, `deepseek` (DeepSeek-MoE) and `deepseek2` (DeepSeek-V2, V2.5, V3 and R1, with multi-head latent attention), `gemma`, `gemma2` and `gemma3` (text only), `phi3` (Phi-3, Phi-3.5 and Phi-4, not the mixture-of-experts ones), `starcoder2`, `gptneox` (GPT-NeoX, Pythia), `falcon` (Falcon 7B, 40B and 180B; Falcon 3 is a `llama`), `command-r` (Command-R and R+) and `cohere2` (Command-R7B, Command A), `bitnet` (BitNet b1.58), the models without attention `mamba` (also Falcon Mamba), `mamba2` and `rwkv7`, and the encoders `bert`, `nomic-bert`, `modern-bert` and `jina-bert-v2` (only for embeddings and reranking) architectures. Supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`/`IQ1_M`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`, `IQ3_XXS`/`IQ3_S`, `IQ4_NL`/`IQ4_XS`, `TQ1_0`/`TQ2_0`, and `MXFP4` weights, tied embeddings, `rope_freqs.weight`, YaRN context extension, split GGUF files, weights used directly from the memory-mapped file (`mmap` / `MapViewOfFile`) on the CPU backend, Byte-level BPE (90 `tokenizer.ggml.pre` names, among them those of Llama 3, Qwen, Mistral, DeepSeek, Falcon, StarCoder, Command-R and GPT-4o), SentencePiece, Gemma 4, WordPiece (BERT), Unigram (T5, XLM-RoBERTa) and RWKV tokenizers, persistent KV cache, GQA FlashAttention, RoPE, SwiGLU, and streaming sampling.
- **Zero-Copy & Graph Fusion (`ggml-hexagon`-style)**:
  - `rpcmem`-backed `IDeviceBuffer` exposing DMA-BUF `fd` via `GetDmaFd()`.
  - Fusion lowering pass merges `RmsNorm -> Mul` into `HTP_OP_RMS_NORM_MUL` and `SiLU -> Mul` into `HTP_OP_GLU_SWIGLU`.
  - Serializes opbatches into `HtpBufDesc` / `HtpTensorDesc` / `HtpOpDesc` / `HtpProfDesc` wire format shared with `dsp/htp_skel.c`.
- **Multi-Threaded + SIMD Execution**:
  - Per-device lazily-spawned `ThreadPool` (configured via `DeviceConfig::hvx_threads`, `--threads N`, or `LITENPU_THREADS`) parallelizes `MulMat` (with L1 weight tiling across prefill tokens), `FlashAttention`, `RmsNorm`, `SwiGLU`, and contiguous elementwise ops with deterministic shutdown before plugin unload.
  - Runtime-dispatched **AVX2+FMA+F16C** (x86_64 via CPUID+OSXSAVE) and **ARM64 NEON** SIMD dot-product kernels across all float and quantized weight formats (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S` to `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`), with automatic scalar fallback (`LITENPU_DISABLE_SIMD=1`).
  - **Int8 activations** (on by default): for quantized weights, `MulMat` rounds each activation row to int8 once, with one scale per 32 values, and then uses integer dot products (AVX2, ARM64 NEON, or ARMv8.2 `sdot` when the CPU has it). Prompts are processed 8 tokens at a time, which unpacks each weight only once for all of them and gives bit-identical results to one token at a time. This is faster but slightly less exact, as in `llama.cpp`; CI checks on real models that the error is no larger than `llama.cpp`'s. Set `LITENPU_DISABLE_INT8_ACT=1` to keep activations in F32.
- **Dual Execution Mode (No Hexagon SDK Required to Develop/CI)**:
  - Dynamically loads Qualcomm `libcdsprpc.so` (or `LITENPU_CDSPRPC_LIB` override) at runtime for real FastRPC hardware execution. Note: `dsp/htp_skel.c` is currently a skeleton stub; `Q4_1`/`Q5_0`/`Q5_1`, K-quant (`Q2_K` to `Q6_K`), `IQ1_S` to `IQ4_XS`, `TQ1_0`/`TQ2_0`, `MXFP4`, NeoX RoPE, and `rope_freqs.weight` execution run on the built-in `HtpSimulator` and host CPU backend.
  - Falls back cleanly to the built-in `HtpSimulator` (validating mapped DMA FDs, executing every opbatch numerically, reporting HMX/HVX & DSP cycle telemetry) or CPU reference backend.

## Quick Start

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# Run llama.cpp-style CLI demo on Hexagon HTP (simulator) or CPU fallback
./build/litenpu_cli --demo --backend hexagon --quant q4_k --tokens 16 --power burst
./build/litenpu_cli --demo --backend cpu --quant q6_k --tokens 16 --threads 4

# Run QNN + QHPI hybrid graph & Context Binary demo
./build/litenpu_cli --qnn-demo

# Load a real GGUF v2/v3 Llama / Qwen2 / Qwen3 / Gemma / Phi model file
./build/litenpu_cli --model /path/to/model.gguf --prompt "Hello Qualcomm Hexagon" --tokens 32

# Chat with an instruct model (with the Jinja chat template in the GGUF file)
./build/litenpu_cli --model /path/to/model-instruct.gguf --backend cpu --chat \
  --system "Answer briefly." --temp 0.7 --min-p 0.05 --ctx-len 4096

# Serve a model over HTTP, with the API of OpenAI
./build/litenpu_server -m /path/to/model.gguf --port 8080

# Make a model smaller: convert an F16, BF16 or F32 GGUF file to Q4_K_M (--help lists the types)
./build/litenpu_quantize /path/to/model-f16.gguf /path/to/model-q4_k_m.gguf Q4_K_M
# Small types lose less quality with an importance matrix, which llama-imatrix from llama.cpp makes from a sample text
./build/litenpu_quantize --imatrix /path/to/imatrix.gguf /path/to/model-f16.gguf /path/to/model-iq4_xs.gguf IQ4_XS

# Verify a real GGUF model end-to-end (Hexagon/CPU parity + tokenization & greedy parity vs llama.cpp)
python3 scripts/verify_real_gguf.py \
  --litenpu-runner ./build/test_real_gguf \
  --llama-dir /path/to/llama-bin \
  --model /path/to/model.gguf \
  --prompt "Once upon a time" \
  --tokens 12
```

## QNN-Like C++ ABI & QHPI Custom Kernels

Both the **Hexagon HTP** and **CPU** backends expose `IQnnBackend` via `QueryInterface` (preserving full binary compatibility with existing `lite-npu` interfaces):

- **Core QNN-style COM interfaces** (`idl/litenpu.xpidl`):
  - `IQnnBackend`: register/dynamically load `IOpPackage` plugins (`LoadOpPackagePlugin`), create `IQnnProfile`, `IQnnContext`, and `CreateContextFromBinary`.
  - `IQnnContext`: `RegisterMemory` (external DMA-BUF fd zero-copy), `CreateGraph`, `RetrieveGraph`, and `GetBinary` (Context Binary serialization including `Static` weights, `source_destructive` buffer aliases, and QHPI `Precompute()` blobs).
  - `IQnnGraph`: `CreateTensor` (`AppWrite`, `AppRead`, `AppReadWrite`, `Native`, `Static`), `AddNode` (built-in fused ops + custom QHPI ops in the same graph), `Finalize`, and `Execute`.
  - `IQnnProfile`: `Off` / `Basic` / `Detailed` profiling with per-event timings, cycles, slice counts, and in-place buffer reuse stats.
- **QHPI-style Custom Kernel Plugins** (`include/litenpu/qhpi.hpp`):
  - Author custom kernels using `QhpiKernelBase<Derived>`, `QhpiOpPackageBase<Derived>`, `ComputeSliceRange`, and `LITENPU_EXPORT_OP_PACKAGE(...)`.
  - Supports tensor signature matching + `Matches()` predicates, `LegalizeTileShape()`, `Precompute()` (cached into Context Binaries), `source_destructive` in-place buffer reuse, per-slice VTCM scratch allocation (`AllocateScratch()`), multi-slice HVX execution, and SRM-enforced `ExclusiveHtp` HMX locking (`AcquireExclusiveHmx()` / `ReleaseExclusiveHmx()`).
  - See [`examples/qhpi_custom_op/sample_qhpi_package.cpp`](examples/qhpi_custom_op/sample_qhpi_package.cpp) for a complete dynamically loaded `.so` plugin (`FusedRmsNormSiLU`, `InPlaceResidualScale`, `ExclusiveQuantLinear`).

## Using the ABI-Safe C++ SDK in Your App

```cpp
#include "litenpu/sdk.hpp"

auto rt = litenpu::sdk::AcquireRuntime();
rt->LoadBackendPlugin("liblitenpu_hexagon_plugin.so");

// Query QNN-like ABI on Hexagon HTP (or BackendKind::Cpu)
auto qnn = litenpu::sdk::AcquireQnnBackend(rt.Get(), litenpu::BackendKind::HexagonHtp);
qnn->LoadOpPackagePlugin("liblitenpu_sample_qhpi_pkg.so", {});

auto dev = litenpu::sdk::CreateDevice(rt.Get(), litenpu::BackendKind::HexagonHtp);
xpcom::ComPtr<litenpu::IQnnContext> ctx;
qnn->CreateContext(dev.Get(), {}, ctx.Put());

xpcom::ComPtr<litenpu::IQnnGraph> graph;
ctx->CreateGraph("my_graph", graph.Put());
// ... graph->CreateTensor(...), sdk::AddNode(...), graph->Finalize(...), ctx->GetBinary(...)
// ... sdk::ExecuteGraph(graph.Get(), bindings, profile.Get());

// Or use the high-level llama.cpp-style GGUF API:
auto model = litenpu::sdk::LoadModelFromFile(rt.Get(), dev.Get(), "model.gguf");
xpcom::ComPtr<litenpu::IInferenceContext> llm_ctx;
model->CreateContext({}, llm_ctx.Put());

std::vector<int32_t> prompt;
litenpu::sdk::TokenizeToVector(model.Get(), "Hello Hexagon NPU", true, prompt);

std::string output;
litenpu::sdk::GenerateWithCallback(
    llm_ctx.Get(), prompt, {},
    [](int32_t /*id*/, xpcom::StringView piece) {
      std::cout << piece.ToStd() << std::flush;
      return true;
    },
    output);

// Release all plugin ComPtrs before unloading backend plugins
litenpu::ShutdownRuntime();
```

### Chat and sampling

`sdk::FormatChatExToVector` turns a conversation into token IDs with the model's own Jinja chat template, and `sdk::GenerateExWithCallback` generates the reply:

```cpp
std::vector<litenpu::ChatMessage> messages = {{litenpu::ChatRole::User, "Hello!"}};
std::vector<int32_t> tokens;
const std::string json = litenpu::sdk::ChatMessagesToJson(messages);  // the format of OpenAI's chat API
litenpu::ChatFormatParams chat{};
chat.messages_json = json;
std::string error;  // says why it failed, for example because of an error in the template
litenpu::sdk::FormatChatExToVector(model.Get(), chat, tokens, &error);

litenpu::GenerationExParams params{};
params.temperature = 0.7f;
params.min_p = 0.05f;
std::string reply;
litenpu::sdk::GenerateExWithCallback(
    llm_ctx.Get(), tokens, params,
    [](int32_t, xpcom::StringView piece) { std::cout << piece.ToStd() << std::flush; }, reply);
```

- **Cache reuse:** send the whole conversation each turn. The part that is already in the KV cache is not evaluated again.
- **Control tokens:** text such as `<|im_end|>` inside a message stays ordinary text, so it cannot pose as another role. The same holds for tool results, tool definitions and variables. Only text that the template itself writes can become a control token.
- **Tools and thinking:** `tools_json` takes tool definitions, and messages can contain `tool_calls`, tool results and `reasoning_content`, all as in OpenAI's API. `enable_thinking = 0` (`--no-thinking`) asks a model to answer without reasoning first, if its template supports that.
- **Other templates:** `template_source` (`--chat-template-file`) replaces the model's template, and `variables_json` passes more variables to it. The interpreter supports what chat templates use, but not `include`, `import` and `extends`. It limits steps, memory and nesting, so a template from an untrusted file cannot hang or crash the app.
- **Built-in formats:** `sdk::FormatChatToVector` (`--chat-template chatml`, `llama3`, `llama2` or `zephyr`) does without a Jinja template.

### Samplers

A chain of samplers picks each token instead of the options above:

```cpp
litenpu::SamplerParams dry{}, min_p{}, temperature{}, last{};
dry.kind = litenpu::SamplerKind::Dry;
dry.dry_multiplier = 0.8f;
min_p.kind = litenpu::SamplerKind::MinP;
temperature.kind = litenpu::SamplerKind::Temperature;
last.kind = litenpu::SamplerKind::Distribution;  // draws the token
std::string error;
auto chain = litenpu::sdk::CreateSamplerChain(model.Get(), {dry, min_p, temperature, last}, nullptr, &error);
params.sampler = chain.Get();  // keep the chain until GenerateEx returns
```

- **Kinds:** penalties, DRY, top-n-sigma, top-k, typical-p, top-p, min-p, XTC, temperature (also dynamic) and logit bias change the candidates. Greedy, distribution and Mirostat 1 and 2 select one. They work like those of `llama.cpp`.
- **Your own:** implement `ISampler` and add it to a chain, or use it alone.
- **State:** `GenerateEx` resets the sampler, then lets it accept the whole prompt and each new token. So the same seed and prompt give the same reply.
- **Your own loop:** `ISampler::Apply` also works on the logits from `IInferenceContext::GetLogits`. Then call `Accept` for the token you use.

`litenpu_cli` has an option for each, such as `--dry-multiplier 0.8`, `--xtc-probability 0.5`, `--mirostat 2` or `--logit-bias 42-inf`. `--samplers "top_k;temperature"` sets which are used and in what order. The default order is that of `llama.cpp`.

### Grammars

A grammar limits what the model may write. It uses GBNF, the notation of `llama.cpp`:

```cpp
std::string error;
auto grammar = litenpu::sdk::CreateGrammar(model.Get(), "root ::= \"yes\" | \"no\"", nullptr, &error);
params.grammar = grammar.Get();  // keep it until GenerateEx returns
```

- **In the CLI:** `--grammar 'root ::= "yes" | "no"'` or `--grammar-file json.gbnf`.
- **End:** the text can only end where the grammar is complete. It is still cut off by `max_new_tokens`, a stop string or a full context.
- **Tokens:** `<think>` or `<[42]>` in a grammar stand for one token, and `!<think>` for any other. Control tokens never match as text.
- **Later start:** with trigger words, everything is allowed up to the first of them. The grammar starts with that word. `SamplerParams` also takes token IDs. Regular expressions are not supported.
- **Errors:** left recursion, undefined rules and syntax errors are reported with the line or the rule. A text that a grammar could match in more than about 65,000 ways at once counts as not allowed.

### JSON Schemas

With a JSON Schema, the reply is always JSON that is valid for it, as long as it is not cut off:

```cpp
auto grammar = litenpu::sdk::CreateJsonGrammar(model.Get(), R"({
  "type": "object",
  "properties": {"city": {"type": "string"}, "population": {"type": "integer", "minimum": 0}},
  "required": ["city", "population"]
})", nullptr, &error);
```

- **In the CLI:** `--json-schema '<schema>'` or `--json-schema-file schema.json`. The model does not see the schema, so describe the JSON in the prompt too.
- **Supported:** `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`, `minLength`, `maxLength`, `pattern`, the limits of numbers, `anyOf`, `allOf`, `$ref` within the schema, and the formats `date`, `time`, `date-time`, `uuid`, `ipv4` and `email`.
- **Supported in part:** `oneOf` only if it is clear that no value is valid for two alternatives. `minProperties` up to 1 or the number of required properties, and `maxProperties` for objects without named properties. `unevaluatedProperties` and `unevaluatedItems` at the top of a value.
- **Not supported:** other keywords, such as `multipleOf`, `uniqueItems`, `not`, `if` and `patternProperties`, are an error that says where they are. So are unknown keywords, because they are often typing errors. `--json-schema-lenient` or `ignore_unsupported_schema_keywords` ignores them, and the reply may then break them. Remarks such as `title` and `description` are always ignored.
- **Narrower than the schema:** properties are written in the order of the schema. Unknown ones are only written if `additionalProperties` allows them explicitly or there are no named ones. Numbers have up to 15 digits.

### Tool calls and reasoning in replies

`sdk::CreateReplyParser` makes a parser that splits a reply into `reasoning_content`, `content` and `tool_calls` while it is generated, in the JSON form of OpenAI's API:

```cpp
litenpu::ChatReplyParams rp{};
rp.tools_json = tools;  // the same as for the prompt
rp.prompt_tokens = litenpu::Int32Slice(tokens.data(), tokens.size());
auto parser = litenpu::sdk::CreateReplyParser(model.Get(), rp);
litenpu::sdk::GenerateExWithCallback(
    llm_ctx.Get(), tokens, params,
    [&](int32_t id, xpcom::StringView) {
      if (id < 0) return;
      xpcom::ComPtr<xpcom::IBuffer> delta;  // for example {"content": "Hi"}
      parser->AddTokens(litenpu::Int32Slice(&id, 1), delta.Put());
      if (delta) std::cout << delta->ToString() << "\n";
    },
    reply);
xpcom::ComPtr<xpcom::IBuffer> last_delta, message;
parser->Finish(last_delta.Put(), message.Put());  // {"role": "assistant", "content": ..., "tool_calls": [...]}
```

Add the message to the conversation, then one with the role `tool` for each result, and generate again.

- **Formats:** Hermes and Qwen, Llama 3 (JSON and Pythonic), Mistral, Gemma 4, DeepSeek R1, V3 and V3.1, Qwen3-Coder and Qwen3.5 (XML), and gpt-oss (Harmony). The parser finds out from the chat template which one a model uses; `tool_format` and `reasoning_format` choose one by hand. Calls in other formats stay in the content.
- **What counts as a call:** if a marker such as `[TOOL_CALLS]` is a control token of the model, only that token counts, not the same text. In formats that use ordinary text, a call must name one of the tools in `tools_json`. The model can still call a tool with any arguments, unless you use [strict tool calls](#strict-tool-calls).
- **Types in XML calls:** Qwen3-Coder writes values as plain text, so their types come from the JSON schema in `tools_json`. A value that does not fit its type is passed on as a string.
- **Broken calls:** nothing is lost. Text that turns out not to be a call becomes content, and a call that is cut off keeps the arguments it has, which are then not valid JSON.
- **Stop strings:** the parser sees whole tokens, so its content can include a stop string and what follows it in the same token.

`litenpu_cli --chat` shows reasoning dimmed in a terminal, and between `<think>` tags elsewhere.

### Strict tool calls

A grammar can make sure that each call names one of the tools and that its arguments are valid for the JSON schema of the tool:

```cpp
// rp is the same as for CreateReplyParser, with the tools and the prompt
auto grammar = litenpu::sdk::CreateToolGrammar(model.Get(), rp, litenpu::ToolChoice::Auto, nullptr, &error);
params.grammar = grammar.Get();
```

- **`ToolChoice::Auto`:** the model can answer or call tools. **`ToolChoice::Required`:** it has to call one, and only reasoning may come before. To force a certain tool, only pass that one. `SamplerParams::single_tool_call` allows no more than one call.
- **Formats:** Hermes and Qwen, Llama 3 (JSON), Mistral, DeepSeek R1, V3 and V3.1, Gemma 4, Qwen3-Coder and Qwen3.5 (XML), and gpt-oss.
- **XML calls** have some limits, because a value is only text there. If a parameter can be a string or something else, a `pattern` or `format` is an error, and some strings are never written: with an integer from 5 to 9 as the other type, no string starts with a digit. Limited strings have no `<`.
- **Schemas:** the same as [above](#json-schemas), so a keyword that is not supported is an error that names the tool. A tool without `parameters` takes no arguments.
- **Llama 3 has no marker for calls.** With `Auto`, text becomes a strict call once it says `{"name": "f"` with the name of a tool, also after `"type": "function"`. Pythonic calls such as `[f(x=1)]` are possible but not checked. `Required` always gives JSON.
- **Cut-off replies:** a call that `max_new_tokens` cuts off is not valid, and with `Required` long reasoning can use up all tokens before the call.

### Smaller KV caches

The KV cache holds keys and values as `F32` by default. `--kv-type`, or `ContextExParams` with `sdk::CreateContextEx`, picks a smaller type:

| Type | Size | Mean log-probability error, Qwen3-0.6B Q4_K_M |
| :--- | ---: | ---: |
| `f32` | 100% | 0.085 |
| `f16` | 50% | 0.066 |
| `q8_0` | 27% | 0.093 |
| `q4_0` | 14% | much higher (see below) |

The error is measured against the same model with `F32` weights, so it includes the weights' own rounding; differences of about 0.02 are noise. `q4_0` clearly costs accuracy: 0.34 instead of 0.07 on SmolLM2-135M. `q8_0` and `q4_0` need a head size that is a multiple of 32. `--cache-type-k` and `--cache-type-v` set keys and values separately.

### Model files and memory

- **Split models:** give the first file, such as `model-00001-of-00003.gguf`. The others are found in the same folder.
- **Weights stay in the file:** the CPU backend uses the weights in the mapped file instead of copying them, so several processes with the same model share one copy, and the system can drop the pages when memory is short. Do not change or truncate the file while the model is loaded; on Windows it cannot be deleted either. `--no-mmap` copies the weights, as other backends always do.
- **`--mlock`** keeps the weights in RAM. Loading fails if the system does not allow locking that much (`ulimit -l` on Linux).

In the C++ API, `sdk::LoadModelFromFileEx` takes these options.

**Graphs** use the same memory for several results, once the later operations no longer need them. Results that the application still has a pointer to when `Compute` starts keep their own memory, and so do their views and buffers. `Compute` gets all memory before the first operation, so `ErrOutOfMemory` changes nothing. On Hexagon, this is decided in the first `Compute` after an operation was added. With `LITENPU_FILL_UNUSED_MEMORY=1`, unused memory is filled with NaN, to find errors in this or in a kernel; on Hexagon only before each `Compute`.

**DeepSeek models** (`deepseek2`) cache one short vector for each token, instead of keys and values for each head. For GLM-4.7-Flash, which has this architecture too, that takes 108 KB per token instead of 1.9 MB with `F32`. Keys and values are then made from the same rows, so only the type for keys counts. GGUF files from before April 2025 have `attn_kv_b` matrices, which need the full-size cache; convert the model again to get the smaller one. If a file has extra layers for predicting several tokens at once, they are not used.

**BitNet** needs weights as `TQ1_0` or `TQ2_0`. Microsoft's own GGUF file has the type `i2_s`, which only their fork of `llama.cpp` knows, so it is refused. BitNet b1.58 2B4T also needs `bitnet.hidden_activation` = `relu2` in the file. Some older files do not have it, and then the text is wrong, as in `llama.cpp`.

**Mamba, Mamba 2 and RWKV-7** have no KV cache. Each sequence has a state of a fixed size instead, however long the text is, for example 19.4 MB for Mamba2-130M and 2.4 MB for RWKV7-G1 0.1B. The context has twice that for each sequence. A state can't go back to an earlier token, so some functions work differently:

- **Removing tokens** (`SeqRemove`, `TruncateKvCache`): only all tokens of a sequence, or none. `SeqCopy` copies whole sequences. Anything else, and shifting, returns `ErrNotImplemented` and changes nothing.
- **Reusing a prompt:** only if the new prompt starts with everything that was evaluated before. Otherwise all of it is read again.
- **Full context:** generation stops at `max_seq_len`, also with `context_shift`.
- **Cache types** (`--kv-type`) have no effect. States are always `F32`.

RWKV-6 and older, ARWKV, and models that mix these layers with attention are not supported.

### Saving and shifting the KV cache

`IKvCacheExt`, queried from an `IInferenceContext`, truncates, shifts, saves and restores the cache.

- **`--prompt-cache <file>`** loads the cache at the start and saves it at the end, so a long prompt is processed only once. The file must come from the same model and cache types; otherwise it is ignored with a warning, and replaced at the end. It contains the text of the conversation as token IDs, so treat it as private.
- **`--context-shift`** lets generation go on when the context is full: it drops the older half of the tokens, except the first `--keep <n>`. `--chat` always does this and keeps the system message. If a new message does not fit, it forgets the oldest turns.

After a shift, the remaining tokens still carry some influence of the dropped ones, so the output can differ from that of the shorter text.

### Several texts at once
A context can hold several sequences, which are texts of their own, and evaluate tokens of all of them in one batch.
`IBatchEvalExt`, queried from an `IInferenceContext`, does this:

```cpp
ContextExParams params{};
params.max_seq_len = 4096;   // cells of the KV cache, shared by all sequences
params.max_sequences = 4;
auto ctx = sdk::CreateContextEx(model.Get(), params);
auto eval = xpcom::QueryInterface<IBatchEvalExt>(ctx.Get());

sdk::Batch batch;
for (int32_t token : prompt) batch.Add(token, /*seq=*/0);
uint32_t last = batch.Add(question, /*seq=*/0, /*logits=*/true);
BatchDesc desc = batch.Get();
eval->EvalBatch(&desc);
eval->GetBatchLogits(last, MutableFloatSlice(logits.data(), logits.size()));
eval->SeqCopy(0, 1, -1, -1);  // sequence 1 goes on from the same text, without copying the cache
```

- **Results:** a token gets exactly the same logits as in a context of its own.
- **Ranges:** `SeqRemove`, `SeqCopy` and `SeqShift` take positions `[p0, p1)`. A negative `p0` means from the start, and a
  negative `p1` to the end.
- **Shared text:** sequences that were copied share their cells. `SeqShift` copies those that it has to change, and fails
  without changing anything if there is no room.
- **Errors:** a batch that fails changes no sequence. `GetBatchLogits` returns `ErrNotFound` for a token whose logits the
  batch did not ask for.
- **Other methods:** `EvalTokens`, generation and `IKvCacheExt`, including saving and loading, work on sequence 0 and
  leave the others alone. `ResetKvCache` clears all.
- **Long inputs** are evaluated in chunks of `max_ubatch_tokens` (512), also by `EvalTokens`. This needs less memory and
  does not change the results.
- **Backends** need `IBatchGraphExt` for this. The CPU and Hexagon backends have it.

### Pick tokens yourself
An application that uses `IBatchEvalExt` with its own samplers needs to know more about the vocabulary. `IVocabularyExt` on
the model tells it:

```cpp
auto vocabulary = xpcom::QueryInterface<IVocabularyExt>(model.Get());
uint32_t flags = 0;
vocabulary->GetTokenFlags(token, &flags);
if (flags & kTokenEndsReply) { /* the reply is over; many models have several such tokens */ }
if (flags & kTokenHidden) { /* a control token, which is not part of the text */ }

xpcom::ComPtr<xpcom::IBuffer> tokens;
vocabulary->TokenizeEx(user_text, nullptr, tokens.Put());  // "<|im_end|>" stays text, unlike with IModel::Tokenize
```

`GetSpecialToken` finds single tokens, for example those to fill in the middle of code.

### Speculative decoding
Something cheap drafts the next few tokens, and the model checks all of them in one evaluation. Right ones save time, and
wrong ones are dropped. The result is exactly that of `GenerateEx`, also with samplers and grammars.

```bash
# A small model drafts for a large one with the same vocabulary
./build/litenpu_cli --model Qwen2.5-7B-Instruct-Q4_K_M.gguf --backend cpu --chat \
  --draft-model Qwen2.5-0.5B-Instruct-Q4_K_M.gguf

# No second model: suggest what followed the last 2 to 4 tokens earlier in the text
./build/litenpu_cli --model /path/to/model-instruct.gguf --backend cpu --chat --lookup-ngram 4
```

`--draft-max` (default 5) and `--draft-min` set how many tokens to draft, and `--draft-p-min` stops a draft model at a token
that it finds unlikely. The statistics, or `/stats` in a chat, show how many drafts were right. In C++:

```cpp
auto factory = xpcom::QueryInterface<IDrafterFactoryExt>(model.Get());
LookupDrafterParams lookup{};  // looks for the last few tokens earlier in the text
xpcom::ComPtr<IDrafter> drafter;
factory->CreateLookupDrafter(&lookup, drafter.Put());

GenerationExParams params{};
SpeculativeParams speculative{};
speculative.drafter = drafter.Get();
SpeculativeStats spec_stats{};
GenerationStats stats{};
xpcom::ComPtr<xpcom::IBuffer> text;
xpcom::QueryInterface<ISpeculativeExt>(ctx.Get())->GenerateSpeculative(
    Int32Slice(prompt.data(), prompt.size()), &params, &speculative, nullptr, text.Put(), &stats, &spec_stats);
```

- **Lookup** needs no other model. It helps with text that repeats itself, such as code edits and summaries. Where
  its drafts are mostly wrong, it can be 10 to 20 % slower than `GenerateEx`, and
  more with `LITENPU_DISABLE_INT8_ACT=1`.
- **A draft model:** `CreateModelDrafter` takes a context of a smaller model with the same vocabulary. Nothing else may use
  that context meanwhile. This only pays off if the draft model is much faster than the main one. On a 4-core CPU
  with int8 activations, Qwen2.5-7B needed up to 28 % less time with Qwen2.5-0.5B in three of four tests, and 18 % more in
  one. The same draft model slowed down Qwen2.5-1.5B, and SmolLM2-135M slowed down SmolLM2-360M.
- **Your own:** implement `IDrafter`. It must not use the context that it drafts for.
- **Callbacks** must not read or change the KV cache: it can have drafted tokens that are not accepted yet.
- **Not supported:** Mamba and RWKV, which can't take tokens back, and encoders. They fail with `ErrNotImplemented`.
- **After a context shift**, a draft model reads the text that is left again, which takes a moment.

### HTTP server
`litenpu_server` answers several requests at once, in the form of OpenAI's API and `llama-server`:

```bash
# 4 replies at once (-np), each with up to 16384 / 4 tokens for its prompt and reply
./build/litenpu_server -m model.gguf --port 8080 -np 4 -c 16384

curl http://localhost:8080/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "stream": true}'
```

| Endpoint | |
| :--- | :--- |
| `GET /health` | status 200 when the model is loaded, and 503 before |
| `GET /v1/models` | the name of the model and its limits |
| `POST /v1/chat/completions` | answers in a chat, also with [tool calls](#tool-calls-and-reasoning-in-replies) and JSON |
| `POST /v1/completions` | continues a text, a list of tokens, or a list of these |
| `POST /apply-template` | shows the prompt that the messages of a chat become |
| `POST /tokenize`, `POST /detokenize` | as in `llama-server` |

Embeddings and metrics are not there yet ([#16](https://github.com/ngyihsin/lite-npu/issues/16)).

- **Sampling:** the names are those of `llama-server`, such as `temperature`, `top_k`, `min_p`, `repeat_penalty`, `seed`,
  `logit_bias` and `ignore_eos`. Fields that the server does not know are ignored. Those that it knows but can't do, such as
  `n` above 1, are an error.
- **Chats** need a template in the model, or one given with `--chat-template-file`. Reasoning is in `reasoning_content`;
  `"reasoning_effort": "none"` turns it off in models such as Qwen3, and `chat_template_kwargs` sets other variables of a
  template. Messages can only have text. `logprobs` gives the probabilities before the samplers.
- **JSON:** `response_format` takes a [schema](#json-schemas), and `grammar` one in GBNF. The model can still reason first.
  A keyword that can't be enforced is an error, unless the request has `"strict": false`, and then it is ignored.
- **Tools:** calls always name one of the `tools` and have arguments for its schema. Keywords that can't be enforced are
  ignored and logged, or an error for a tool with `"strict": true`. `tool_choice` and `parallel_tool_calls` work as in
  OpenAI's API. With `"tool_choice": "none"`, the model does not see the tools, unlike in `llama-server`. Tools can't be
  combined with a schema or grammar for the answer.
- **Memory** is reserved at the start and divided equally, so a reply never ends early because of others. A prompt that does
  not fit is an error. The cache is `f16` by default; see `--kv-type`.
- **Prompt cache:** the text of a finished reply stays until its place is needed. A request that starts in the same way only
  evaluates the rest. Mamba and RWKV can only go on from the end of such a text.
- **More requests** than places wait, up to `--max-queue`. After that, they get status 503.
- **If a client leaves,** its reply ends with the next step.

**Security**

- It only listens on 127.0.0.1 unless `--host` says otherwise. Then use `--api-key-file` or the variable `LITENPU_API_KEY`:
  without a key, everyone who can reach the server can use it. Clients send `Authorization: Bearer <key>`.
- **Websites can't use it,** unlike `llama-server`. Otherwise any page in your browser could. Allow those that should with
  `--cors-origins https://example.com,http://localhost:3000`. The same goes for a proxy that passes on its own name as `Host`.
- There is no HTTPS. For other networks, put a proxy in front of it that has.
- `--max-body-mb`, `--max-queue` and `--timeout` limit what a client can take up.

CMake leaves the server and its bundled [cpp-httplib](third_party/cpp-httplib/README.md) out with `-DLITENPU_BUILD_SERVER=OFF`,
which is the default if lite-npu is part of another project.

### Measuring speed
`litenpu_bench` measures how fast a model reads a prompt (`pp`) and writes text (`tg`), like `llama-bench`:

```bash
# All combinations of two models, three numbers of threads and two cache types, as a Markdown table
./build/litenpu_bench -m model-q4_k_m.gguf,model-q8_0.gguf -p 512 -n 128 -t 1,2,4 -ctk f32,f16 -ctv f16

# Int8 and F32 activations need a run each
./build/litenpu_bench -m model.gguf --act int8 -o jsonl >> results.jsonl
./build/litenpu_bench -m model.gguf --act f32  -o jsonl >> results.jsonl
```

- **Tests:** `-p` and `-n` set the numbers of tokens, `-pg 512,128` measures both together, and `-d 1024` puts tokens into the
  KV cache first. Each test runs once to warm up and then 5 times (`-r`). The result is the mean and the standard deviation.
- **Formats:** `-o md`, `csv`, `json` or `jsonl`. Fields that `llama-bench` has too are named the same, but the text of
  `model_type` is another one, so match models by `model_filename`. Missing here are `build_number`, `n_batch`, `type_act`,
  `cpu_mask`, `cpu_strict`, `poll`, `load_mode`, `lazy_mode`, `embeddings`, `repack` and those for GPUs.
- **`activations`** is the mode of the device. Models with F32, F16 or BF16 weights never round activations, whatever it says.
- **Compared with `llama-bench`:** its KV cache is `f16` by default, and this one `f32`, as elsewhere in lite-npu. Use
  `-ctk f16 -ctv f16` here for a fair comparison.
- **Memory:** the peak is that of each test on Linux, without what fills the cache for `-d`. It
  includes a copy of the filled cache, from which each repetition starts. Other systems only know the peak since the program started.
- **For numbers you can trust,** run nothing else meanwhile. A large deviation means that something disturbed the test.

### Measuring quality
`litenpu_perplexity` measures how well a model predicts a text, like `llama-perplexity`. A lower perplexity is better:

```bash
# wiki.test.raw is in https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
./build/litenpu_perplexity -m model-q4_k_m.gguf -f wiki.test.raw --chunks 20

# What a smaller format changes: first write the probabilities of the best model, then compare with them
./build/litenpu_perplexity -m model-f16.gguf -f wiki.test.raw --chunks 20 --act f32 --kl-divergence-base f16.base
./build/litenpu_perplexity -m model-q4_k_m.gguf --kl-divergence-base f16.base --kl-divergence
```

- **The KL divergence** is 0 if all probabilities are the same. It tells more than the perplexity, which can even improve by
  chance. Perplexities of models with different vocabularies can not be compared.
- **What else to compare:** `--act int8|f32`, `-ctk`/`-ctv` and `--backend`, with the same model and the same file.
- **The file** has the format of `llama-perplexity`, and each program can read that of the other. It is large: 24 MiB for each
  chunk of 512 tokens with a vocabulary of 49152. It raises very small probabilities a little, so the perplexity of the
  reference can differ from what was shown when it was written, and the divergence of a model from itself can be just below 0.
- **`--ppl-stride <n>`** counts the last n tokens of overlapping chunks instead. The result is another one than without it.
  Here `-c` is the real size of a chunk, and each starts with the start token if the model wants one; `llama-perplexity` makes
  chunks longer than asked for and only starts the first one with it.

It also has two multiple-choice tests, which ask what fits best into a text:

```bash
# https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt
./build/litenpu_perplexity -m model.gguf -f hellaswag_val_full.txt --hellaswag --tasks 400
# https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp
./build/litenpu_perplexity -m model.gguf -f winogrande-debiased-eval.csv --winogrande
```

- **Data:** the texts are from [HellaSwag](https://github.com/rowanz/hellaswag) (MIT licence) and Winogrande (the file above is
  under Apache 2.0). They are not part of this repository.
- **The tasks** and their scores are those of `llama-perplexity`, which only uses 400 tasks of HellaSwag by default. With few
  tasks, the accuracy is uncertain: see the confidence interval.
- **A difference in Winogrande:** if little text follows the missing word, `llama-perplexity` scores the second answer with the
  wrong logits. Its source code says so too. This is right here, so the scores of a few tasks differ.

### Embeddings
`--embedding` turns each `--prompt` into a vector and shows how similar the texts are:

```bash
./build/litenpu_cli --model Qwen3-Embedding-0.6B-Q8_0.gguf --backend cpu --embedding \
  --prompt "What is the capital of China?" --prompt "The capital of China is Beijing." --embd-output vectors.json
```

`--pooling` is `mean`, `cls` (the first token), `last` or `none` (a vector for each token). By default, the model file
says which one to use. The vectors have length 1 unless you add `--no-normalize`.

In C++, `sdk::EmbedTexts` does this for a list of texts, and `IEmbeddingExt`, queried from an `IInferenceContext`, for a
batch of tokens. The sequences in the context stay as they are, but the context needs free cells for the texts.

- **Models:** decoders such as Qwen3-Embedding, and the encoders BERT (such as BGE, E5 and MiniLM), XLM-RoBERTa (such
  as BGE-M3), Nomic-BERT, ModernBERT and Jina v2. Rerankers with ModernBERT load, but give no scores.
- **Encoders** have no KV cache and do not write text. Each token sees the whole text, so a text can not be longer than
  the model allows (512 tokens for BERT; for ModernBERT and Jina v2 it is usually 8192, which lite-npu does not check), nor than `ContextExParams::max_ubatch_tokens`.
- **Prefixes:** some models expect one before each text, such as `search_query: ` for Nomic. lite-npu does not add it.
- **Accuracy:** the int8 mode, which is on by default, rounds more than usual at the first token of some models. This can
  change `cls` and `mean` vectors noticeably, as in `llama.cpp`. `LITENPU_DISABLE_INT8_ACT=1` avoids it.

### Reranking
`--rerank` scores how relevant each `--document` is for `--prompt`, and shows the best one first:

```bash
./build/litenpu_cli --model bge-reranker-v2-m3-Q4_K_M.gguf --backend cpu --rerank --prompt "What is a panda?" \
  --document "it is a bear" --document "The giant panda is a bear species endemic to China." --embd-output scores.json
```

This needs a model that is made for it: a BERT or XLM-RoBERTa cross-encoder, such as BGE-Reranker, or Qwen3-Reranker.
In C++, `sdk::Rerank` does the same. `IRerankExt`, queried from an `IModel`, combines a query and a document into the
tokens that the model expects, and `IEmbeddingExt` with `PoolingType::Rank` scores them.

- **Scores** are what the model says, without changes. For BGE-Reranker they are any number, and for Qwen3-Reranker between
  0 and 1. Only compare scores of the same model.
- **Safety:** neither a query nor a document can add control tokens, whatever it spells.
- **MiniLM:** `llama.cpp` leaves a layer out when it converts BERT cross-encoders such as `ms-marco-MiniLM-L6-v2` (not
  XLM-RoBERTa ones). The scores of such files are of little use, here as there.
- **Not supported:** ModernBERT and Jina rerankers.

### Sliding-window attention

If a GGUF file with the `llama`, `gemma2`, `gemma3`, `cohere2` or `gpt-oss` architecture sets `<architecture>.attention.sliding_window`, each token attends only to that many recent positions. In some models this applies to some layers only: every second one in Gemma 2, five of six in Gemma 3, every second one in gpt-oss, and three of four in Command-R7B.

By default, the KV cache still holds the whole context for these layers. `--small-window-cache`, or `ContextExParams::small_window_cache`, keeps only what they need: two windows for each sequence, and `max_ubatch_tokens`. The logits stay the same. For Gemma-3-270M with a context of 32,768 tokens and `F32`, the cache takes 248 MB instead of 1.2 GB.

- **Going back:** old rows are gone, so removing tokens, copying a part of a sequence and shifting can return `ErrNotImplemented`, and then change nothing. The only sequence of a context can normally go back by at least `max_ubatch_tokens` (512).
- **Reusing a prompt:** if the new prompt differs too early, all of it is read again.
- **Saved caches** only fit contexts with the same setting.
- **Short contexts:** nothing changes where the small cache would not be smaller.

StarCoder2 and Phi-3 were trained with a window, but it is ignored, as in `llama.cpp`.

### Long contexts of Phi-3 and Phi-4

Some of these models have two lists of factors for the RoPE frequencies. Which one is used depends on the size of the context (`--ctx-len`, `max_seq_len`), not on the length of the text: contexts larger than the original one, usually 4096 tokens, get the factors for long texts. So do not choose a larger context than you need. A saved KV cache can only be loaded into a context that uses the same list.

These use the `IModelContextExt`, `IKvCacheExt`, `IAttentionExt`, `IChatTemplateExt`, `IChatTemplateExExt`, `IChatReplyExt`, `ISamplerFactoryExt`, `IBatchEvalExt`, `IBatchGraphExt`, `IEmbeddingExt`, `IEncoderGraphExt`, `IRerankExt`, `IDecoderGraphExt`, `IUnaryGraphExt`, `IExpertGraphExt`, `IRowGraphExt`, `IRecurrentGraphExt` and `IGenerationExt` extension interfaces; the existing interfaces and structs are unchanged.

## Building the Hexagon DSP Skeleton (Optional)

When building on a host with the Qualcomm Hexagon SDK installed:

```bash
cmake -S . -B build-dsp \
  -DLITENPU_BUILD_HEXAGON_SKEL=ON \
  -DHEXAGON_SDK_ROOT=/path/to/Hexagon_SDK \
  -DHEXAGON_TOOLS_ROOT=/path/to/hexagon-tools
```
