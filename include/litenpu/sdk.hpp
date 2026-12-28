#pragma once

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "litenpu/runtime.hpp"
#include "xpcom/implements.hpp"
#include "xpcom/xpcom.hpp"

namespace litenpu::sdk {

namespace detail {

template <typename Callable>
class LambdaTokenCallback final
    : public xpcom::Implements<LambdaTokenCallback<Callable>, ITokenStreamCallback> {
 public:
  explicit LambdaTokenCallback(Callable&& fn) : fn_(std::forward<Callable>(fn)) {}

  XPCOM_METHOD_IMPL(bool) OnToken(int32_t token_id, xpcom::StringView piece) override {
    try {
      if constexpr (std::is_same_v<std::invoke_result_t<Callable&, int32_t, xpcom::StringView>,
                                   bool>) {
        return fn_(token_id, piece);
      } else {
        fn_(token_id, piece);
        return true;
      }
    } catch (...) {
      return false;
    }
  }

 private:
  Callable fn_;
};

}  // namespace detail

// Wraps any callable `(int32_t token_id, xpcom::StringView piece) -> bool|void`
// into an ABI-safe ITokenStreamCallback COM object.
template <typename Callable>
xpcom::ComPtr<ITokenStreamCallback> MakeTokenCallback(Callable&& fn) {
  using Decayed = std::decay_t<Callable>;
  return xpcom::MakeComAs<ITokenStreamCallback, detail::LambdaTokenCallback<Decayed>>(
      std::forward<Callable>(fn));
}

inline xpcom::ComPtr<IRuntime> AcquireRuntime(xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IRuntime> rt;
  const xpcom::Result hr = GetRuntime(rt.Put());
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return rt;
}

inline xpcom::ComPtr<INpuDevice> CreateBestDevice(IRuntime* rt,
                                                  const DeviceConfig& cfg = {},
                                                  xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<INpuDevice> dev;
  if (rt == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return dev;
  }
  const xpcom::Result hr = rt->CreateBestDevice(cfg, dev.Put());
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return dev;
}

inline xpcom::ComPtr<IHexagonDevice> AsHexagonDevice(INpuDevice* dev) noexcept {
  return xpcom::QueryInterface<IHexagonDevice>(dev);
}

inline xpcom::ComPtr<IModel> LoadModelFromFile(IRuntime* rt,
                                               INpuDevice* dev,
                                               xpcom::StringView gguf_path,
                                               const ModelLoadParams& params = {},
                                               xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IModel> model;
  if (rt == nullptr || dev == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return model;
  }
  xpcom::ComPtr<IModelLoader> loader;
  xpcom::Result hr = rt->GetModelLoader(loader.Put());
  if (xpcom::Succeeded(hr) && loader) {
    hr = loader->LoadFromFile(dev, gguf_path, params, model.Put());
  }
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return model;
}

inline xpcom::ComPtr<IModel> LoadModelFromMemory(IRuntime* rt,
                                                 INpuDevice* dev,
                                                 xpcom::ByteSlice gguf_bytes,
                                                 const ModelLoadParams& params = {},
                                                 xpcom::Result* out_result = nullptr) noexcept {
  xpcom::ComPtr<IModel> model;
  if (rt == nullptr || dev == nullptr) {
    if (out_result != nullptr) *out_result = xpcom::Result::ErrInvalidPointer;
    return model;
  }
  xpcom::ComPtr<IModelLoader> loader;
  xpcom::Result hr = rt->GetModelLoader(loader.Put());
  if (xpcom::Succeeded(hr) && loader) {
    hr = loader->LoadFromMemory(dev, gguf_bytes, params, model.Put());
  }
  if (out_result != nullptr) {
    *out_result = hr;
  }
  return model;
}

// Header-only convenience helper for tokenizing into a std::vector<int32_t>
// strictly on the caller side of the ABI boundary.
inline xpcom::Result TokenizeToVector(IModel* model,
                                      xpcom::StringView text,
                                      bool add_bos,
                                      std::vector<int32_t>& out_tokens) {
  XPCOM_ENSURE_ARG_POINTER(model);
  size_t needed = 0;
  xpcom::Result hr = model->Tokenize(text, add_bos, MutableInt32Slice{}, &needed);
  if (xpcom::Failed(hr) && hr != xpcom::Result::ErrOutOfRange) {
    return hr;
  }
  out_tokens.resize(needed);
  if (needed == 0) {
    return xpcom::Result::Ok;
  }
  size_t written = 0;
  hr = model->Tokenize(
      text, add_bos, MutableInt32Slice(out_tokens.data(), out_tokens.size()), &written);
  if (xpcom::Succeeded(hr)) {
    out_tokens.resize(written);
  }
  return hr;
}

// Header-only convenience helper for streaming text generation using a lambda.
template <typename Callable>
xpcom::Result GenerateWithCallback(IInferenceContext* ctx,
                                   const std::vector<int32_t>& prompt_tokens,
                                   const GenerationParams& params,
                                   Callable&& on_token,
                                   std::string& out_text,
                                   GenerationStats* out_stats = nullptr) {
  XPCOM_ENSURE_ARG_POINTER(ctx);
  auto cb = MakeTokenCallback(std::forward<Callable>(on_token));
  xpcom::ComPtr<xpcom::IBuffer> text_buf;
  GenerationStats stats{};
  const xpcom::Result hr = ctx->Generate(
      Int32Slice(prompt_tokens.data(), prompt_tokens.size()),
      params,
      cb.Get(),
      text_buf.Put(),
      out_stats != nullptr ? out_stats : &stats);
  if (xpcom::Succeeded(hr) && text_buf) {
    out_text = text_buf->ToString();
  }
  return hr;
}

}  // namespace litenpu::sdk
