// What litenpu_bench and other measuring tools share.
#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// After windows.h
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "litenpu/sdk.hpp"

namespace litenpu::tools {

// Chooses the kernels for int8 or F32 activations, whatever the environment says. The library reads this once, so call
// it before anything else. False if it could not be set.
inline bool SetInt8Activations(bool on) {
#if defined(_WIN32)
  return _putenv_s("LITENPU_DISABLE_INT8_ACT", on ? "0" : "1") == 0;
#else
  return setenv("LITENPU_DISABLE_INT8_ACT", on ? "0" : "1", 1) == 0;
#endif
}

enum class Activations { Unknown, F32, Int8 };

// Finds out which kernels a device really uses: a product that int8 rounds to 0 shows it.
inline Activations FindActivations(INpuDevice* device) {
  constexpr uint32_t kBlock = 32;
  std::array<float, kBlock> x{};
  x[0] = 1.0f;       // so that a step of the int8 values is 1/127
  x[1] = 0.001953125f;  // less than half a step
  // A Q8_0 block: the scale 1.0 as F16, then the values.
  std::array<uint8_t, 2u + kBlock> weights{};
  weights[1] = 0x3C;
  weights[2u + 1u] = 64;
  float product = -1.0f;
  xpcom::ComPtr<IComputeGraph> graph;
  xpcom::ComPtr<ITensor> w, a, out;
  if (device == nullptr || xpcom::Failed(device->CreateGraph(graph.Put())) ||
      xpcom::Failed(graph->CreateNodeTensor(TensorDesc::Make2D(DataType::Q8_0, kBlock, 1), w.Put())) ||
      xpcom::Failed(graph->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, kBlock, 1), a.Put())) ||
      xpcom::Failed(w->WriteData(xpcom::ByteSlice(weights.data(), weights.size()))) ||
      xpcom::Failed(a->WriteData(xpcom::ByteSlice(reinterpret_cast<const uint8_t*>(x.data()), sizeof(x)))) ||
      xpcom::Failed(graph->MulMat(w.Get(), a.Get(), out.Put())) || xpcom::Failed(graph->Compute()) ||
      xpcom::Failed(out->ReadData(xpcom::MutableByteSlice(reinterpret_cast<uint8_t*>(&product), sizeof(product))))) {
    return Activations::Unknown;
  }
  if (product == 0.0f) return Activations::Int8;
  return product > 0.12f && product < 0.13f ? Activations::F32 : Activations::Unknown;
}

// The types that a KV cache can have.
inline bool ParseCacheType(const std::string& name, DataType& out) {
  for (const auto& [known, type] : {std::pair{"f32", DataType::F32}, std::pair{"f16", DataType::F16},
                                    std::pair{"q8_0", DataType::Q8_0}, std::pair{"q4_0", DataType::Q4_0}}) {
    if (name == known) {
      out = type;
      return true;
    }
  }
  return false;
}

inline const char* CacheTypeName(DataType type) {
  return type == DataType::F16 ? "f16" : type == DataType::Q8_0 ? "q8_0" : type == DataType::Q4_0 ? "q4_0" : "f32";
}

inline const char* ActivationsName(Activations a) {
  return a == Activations::Int8 ? "int8" : a == Activations::F32 ? "f32" : "unknown";
}

// Makes PeakRssBytes start again from what is used now. Only Linux can do that.
inline bool ResetPeakRss() {
#if defined(__linux__)
#if defined(__GLIBC__)
  (void)malloc_trim(0);  // or memory that is free already would count
#endif
  std::ofstream out("/proc/self/clear_refs");
  out << "5" << std::flush;
  return out.good();
#else
  return false;
#endif
}

// The most RAM that this process has used, or 0 if that is not known. Mapped model files count as far as they are in RAM.
inline uint64_t PeakRssBytes() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS counters{};
  return K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) != 0 ? counters.PeakWorkingSetSize : 0u;
#else
#if defined(__linux__)
  std::ifstream in("/proc/self/status");
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("VmHWM:", 0) == 0) return std::strtoull(line.c_str() + 6, nullptr, 10) * 1024u;
  }
#endif
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#if defined(__APPLE__)
  return static_cast<uint64_t>(usage.ru_maxrss);
#else
  return static_cast<uint64_t>(usage.ru_maxrss) * 1024u;
#endif
#endif
}

// The name of the processor, or nothing if the system does not tell.
inline std::string CpuName() {
#if defined(_WIN32)
  char name[256] = {};
  DWORD size = sizeof(name) - 1u;
  (void)RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString",
                     RRF_RT_REG_SZ, nullptr, name, &size);
  return name;
#elif defined(__APPLE__)
  char name[256] = {};
  size_t size = sizeof(name) - 1u;
  (void)sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0);
  return name;
#else
  std::ifstream in("/proc/cpuinfo");
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("model name", 0) != 0) continue;
    const size_t colon = line.find(": ");
    if (colon != std::string::npos) return line.substr(colon + 2u);
  }
  return {};
#endif
}

}  // namespace litenpu::tools
