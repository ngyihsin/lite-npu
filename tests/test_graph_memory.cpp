// The memory of the results in a graph: which ones share it, and that nobody can notice.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

#include "core/graph_memory.hpp"
#include "litenpu.hpp"
#include "litenpu/sdk.hpp"
#include "test_harness.hpp"

using namespace litenpu;
using xpcom::ComPtr;
using xpcom::Result;

// Counts the bytes of large allocations, and lets those of at least g_fail_from bytes fail while it is not 0.
static std::atomic<size_t> g_fail_from{0}, g_large_bytes{0};
constexpr size_t kLarge = 100000;
void* operator new(size_t size) {
  const size_t limit = g_fail_from.load();
  if (limit != 0u && size >= limit) throw std::bad_alloc();
  if (size >= kLarge) g_large_bytes += size;
  if (void* p = std::malloc(size != 0u ? size : 1u)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {

using Floats = std::vector<float>;

template <typename T>
xpcom::ByteSlice Bytes(const std::vector<T>& v) {
  return {reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(T)};
}

Floats Read(ITensor* tensor) {
  TensorDesc desc{};
  EXPECT_EQ(tensor->GetDesc(&desc), Result::Ok);
  Floats out(static_cast<size_t>(desc.ElementCount()));
  EXPECT_EQ(tensor->ReadData({reinterpret_cast<uint8_t*>(out.data()), out.size() * sizeof(float)}), Result::Ok);
  return out;
}

Floats Row(size_t n, float first) {
  Floats out(n);
  for (size_t i = 0; i < n; ++i) out[i] = first + static_cast<float>(i);
  return out;
}

Floats Times(Floats v, float factor) {
  for (float& x : v) x *= factor;
  return v;
}

struct Fixture {
  ComPtr<IRuntime> runtime = sdk::AcquireRuntime();
  ComPtr<INpuDevice> device;
  ComPtr<IComputeGraph> graph;

  explicit Fixture(BackendKind kind = BackendKind::Cpu) {
    if (kind == BackendKind::HexagonHtp) (void)runtime->LoadBackendPlugin(LITENPU_HEXAGON_PLUGIN_PATH);
    DeviceConfig config{};
    config.transport = HexagonTransportMode::Simulator;
    device = sdk::CreateDevice(runtime.Get(), kind, config);
    EXPECT_TRUE(device != nullptr);
    EXPECT_EQ(device->CreateGraph(graph.Put()), Result::Ok);
  }

  template <typename T>
  ComPtr<ITensor> Input(const std::vector<T>& values, uint64_t n_rows = 1, DataType type = DataType::F32) {
    ComPtr<ITensor> out;
    EXPECT_EQ(graph->CreateNodeTensor(TensorDesc::Make2D(type, values.size() / n_rows, n_rows), out.Put()), Result::Ok);
    EXPECT_EQ(out->WriteData(Bytes(values)), Result::Ok);
    return out;
  }
  ComPtr<ITensor> Scale(ITensor* x, float factor) {
    ComPtr<ITensor> out;
    EXPECT_EQ(graph->Scale(x, factor, out.Put()), Result::Ok);
    return out;
  }
  // n more operations, whose results want memory.
  ComPtr<ITensor> Chain(ComPtr<ITensor> x, size_t n) {
    for (size_t i = 0; i < n; ++i) x = Scale(x.Get(), i % 2u == 0u ? 2.0f : 0.5f);
    return x;
  }
  ComPtr<ITensor> View(ITensor* x, TensorDesc desc) {
    ComPtr<IDeviceBuffer> buffer;
    ComPtr<ITensor> out;
    EXPECT_EQ(x->GetBuffer(buffer.Put()), Result::Ok);
    EXPECT_EQ(device->CreateTensor(desc, buffer.Get(), out.Put()), Result::Ok);
    return out;
  }
};

constexpr BackendKind kBackends[] = {BackendKind::Cpu, BackendKind::HexagonHtp};

}  // namespace

TEST_CASE(PlacesNeverOverlap) {
  std::mt19937 rng(1);
  double worst = 0.0;
  for (int round = 0; round < 2000; ++round) {
    const size_t n_nodes = 1u + rng() % 60u;
    std::vector<core::MemoryUse> uses(rng() % 80u);
    for (auto& use : uses) {
      use.byte_size = rng() % 8u == 0u ? 0u : 1u + rng() % 5000u;
      use.first_use = rng() % n_nodes;
      use.last_use = std::min<size_t>(n_nodes - 1u, use.first_use + rng() % 6u);
    }
    const size_t total = core::PlaceMemory(uses);
    size_t needed = 0;  // at once, at least
    for (size_t n = 0; n < n_nodes; ++n) {
      size_t now = 0;
      for (const auto& use : uses) now += use.first_use <= n && n <= use.last_use ? use.byte_size : 0u;
      needed = std::max(needed, now);
    }
    for (size_t i = 0; i < uses.size(); ++i) {
      const auto& a = uses[i];
      if (a.byte_size == 0u) continue;
      EXPECT_TRUE(a.offset % 128u == 0u && a.offset + a.byte_size <= total);
      for (size_t j = 0; j < i; ++j) {
        const auto& b = uses[j];
        if (b.byte_size == 0u || a.last_use < b.first_use || b.last_use < a.first_use) continue;
        EXPECT_TRUE(a.offset + a.byte_size <= b.offset || b.offset + b.byte_size <= a.offset);
      }
    }
    EXPECT_TRUE(total >= needed);
    if (needed > 20000u) worst = std::max(worst, static_cast<double>(total) / static_cast<double>(needed));
  }
  std::fprintf(stderr, "  at most %.2f times what is needed at once\n", worst);
  EXPECT_TRUE(worst < 2.0);

  std::vector<core::MemoryUse> huge(3, core::MemoryUse{static_cast<size_t>(PTRDIFF_MAX) / 2u, 0, 0, 0});
  bool failed = false;
  try {
    (void)core::PlaceMemory(huge);
  } catch (const std::bad_alloc&) {
    failed = true;
  }
  EXPECT_TRUE(failed);
}

TEST_CASE(LongGraphsNeedTheMemoryOfAFewResults) {
  Fixture f;
  const size_t n = 50000, n_operations = 40, before = g_large_bytes;
  const Floats values = Row(n, 1.0f);
  const auto out = f.Chain(f.Input(values), n_operations);
  EXPECT_EQ(f.graph->Compute(), Result::Ok);
  EXPECT_TRUE(Read(out.Get()) == values);
#if !defined(_WIN32)  // there, a DLL has its own operator new
  const size_t used = (g_large_bytes - before) / (n * sizeof(float));
  // values, the copy to compare, the input, the result that is kept, and two that share memory; not 40 more.
  EXPECT_TRUE(used >= 4u && used <= 7u);
#endif
}

TEST_CASE(LongGraphsNeedTheMemoryOfAFewResultsOnHexagon) {
  Fixture f(BackendKind::HexagonHtp);
  const auto hexagon = xpcom::QueryInterface<IHexagonDevice>(f.device.Get());
  const size_t n = 50000;
  const Floats values = Row(n, 1.0f);
  const auto out = f.Chain(f.Input(values), 40);
  EXPECT_EQ(f.graph->Compile(), Result::Ok);
  for (int round = 0; round < 2; ++round) {
    EXPECT_EQ(f.graph->Compute(), Result::Ok);
    EXPECT_TRUE(Read(out.Get()) == values);
    HexagonTelemetry telemetry{};
    EXPECT_EQ(hexagon->GetTelemetry(&telemetry), Result::Ok);
    // The input, the result that is kept, and two that share memory. Also the list of operations.
    const size_t used = static_cast<size_t>(telemetry.rpcmem_allocated_bytes) / (n * sizeof(float));
    EXPECT_TRUE(used >= 4u && used <= 5u);
  }
}

// Hexagon runs RmsNorm + Mul and SiLU + Mul as one operation, without the result in between. Not if something else reads
// it, also through another tensor.
TEST_CASE(FusedOperationsKeepWhatOthersRead) {
  for (const bool is_read : {false, true}) {
    Floats wanted;
    for (const BackendKind kind : kBackends) {
      Fixture f(kind);
      ComPtr<ITensor> last;
      {
        const auto x = f.Input(Row(64, 1.0f)), y = f.Input(Row(64, 2.0f));
        ComPtr<ITensor> silu, norm, a, b;
        EXPECT_EQ(f.graph->SiLU(x.Get(), silu.Put()), Result::Ok);
        EXPECT_EQ(f.graph->Mul(silu.Get(), y.Get(), a.Put()), Result::Ok);
        EXPECT_EQ(f.graph->RmsNorm(a.Get(), 1e-5f, norm.Put()), Result::Ok);
        EXPECT_EQ(f.graph->Mul(norm.Get(), y.Get(), b.Put()), Result::Ok);
        last = f.Chain(b, 4);
        for (const auto& t : {silu, norm}) {
          ComPtr<ITensor> sum;
          const auto view = f.View(t.Get(), TensorDesc::Make2D(DataType::F32, 64, 1));
          if (is_read) EXPECT_EQ(f.graph->Add(last.Get(), view.Get(), sum.Put()), Result::Ok);
          if (is_read) last = sum;
        }
      }
      for (int round = 0; round < 2; ++round) {
        EXPECT_EQ(f.graph->Compute(), Result::Ok);
        const Floats got = Read(last.Get());
        if (wanted.empty()) wanted = got;
        for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], wanted[i], 1e-3);
      }
      GraphProfileStats stats{};
      EXPECT_EQ(f.graph->GetProfileStats(&stats), Result::Ok);
      EXPECT_EQ(stats.fused_node_count, kind == BackendKind::HexagonHtp && !is_read ? 2u : 0u);
    }
  }
}

#if !defined(_WIN32)
// A result of another graph, which was never computed, gets its memory before the first operation too.
TEST_CASE(LackOfMemoryForAnotherGraphChangesNothing) {
  Fixture f;
  const size_t n = 50000;
  ComPtr<IComputeGraph> other;
  ComPtr<ITensor> zeros;
  EXPECT_EQ(f.device->CreateGraph(other.Put()), Result::Ok);
  const Floats values = Row(n, 1.0f);
  const auto cache = f.Input(Floats(n)), x = f.Input(values);
  EXPECT_EQ(other->Scale(x.Get(), 2.0f, zeros.Put()), Result::Ok);
  EXPECT_EQ(f.graph->SetRows(cache.Get(), x.Get(), 0), Result::Ok);
  const auto small_rows = f.View(zeros.Get(), TensorDesc::Make2D(DataType::F32, 8, 1));
  const auto last = f.Scale(small_rows.Get(), 1.0f);
  g_fail_from = kLarge;
  const Result hr = f.graph->Compute();
  g_fail_from = 0;
  EXPECT_EQ(hr, Result::ErrOutOfMemory);
  EXPECT_TRUE(Read(cache.Get()) == Floats(n));
  EXPECT_EQ(f.graph->Compute(), Result::Ok);
  EXPECT_TRUE(Read(cache.Get()) == values);
  EXPECT_TRUE(Read(last.Get()) == Floats(8));
}
#endif

TEST_CASE(ResultsThatTheApplicationHoldsStay) {
  for (const BackendKind kind : kBackends) {
    Fixture f(kind);
    const Floats values = Row(64, 1.0f);
    std::vector<ComPtr<ITensor>> held;
    ComPtr<ITensor> x = f.Input(values);
    for (int i = 0; i < 6; ++i) {
      x = f.Scale(x.Get(), 2.0f);
      if (i % 2 == 0) held.push_back(x);
      x = f.Chain(x, 2);
    }
    // Three times: the second time nobody holds the first one any more, and the third time with more operations.
    for (int round = 0; round < 3; ++round) {
      EXPECT_EQ(f.graph->Compute(), Result::Ok);
      for (size_t i = 0; i < held.size(); ++i) {
        if (held[i]) EXPECT_TRUE(Read(held[i].Get()) == Times(values, static_cast<float>(2u << (2u * i))));
      }
      EXPECT_TRUE(Read(x.Get()) == Times(values, round == 2 ? 192.0f : 64.0f));
      if (round == 0) held[0] = nullptr;
      if (round == 1) x = f.Scale(x.Get(), 3.0f);
    }
    f.graph = nullptr;  // they have their own memory
    EXPECT_TRUE(Read(held[1].Get()) == Times(values, 8.0f));
  }
}

TEST_CASE(ViewsKeepTheMemoryOfAResult) {
  for (const BackendKind kind : kBackends) {
    Fixture f(kind);
    const Floats values = Row(64, 1.0f);
    const auto desc = TensorDesc::Make2D(DataType::F32, 16, 4);
    ComPtr<ITensor> used_later, held, sum;
    {
      const auto a = f.Scale(f.Input(values).Get(), 2.0f), b = f.Scale(a.Get(), 2.0f);
      used_later = f.View(a.Get(), desc);
      held = f.View(b.Get(), desc);
    }
    const auto last = f.Chain(f.Scale(held.Get(), 1.0f), 9);
    EXPECT_EQ(f.graph->Add(last.Get(), used_later.Get(), sum.Put()), Result::Ok);
    used_later = nullptr;
    for (int round = 0; round < 2; ++round) {
      EXPECT_EQ(f.graph->Compute(), Result::Ok);
      EXPECT_TRUE(Read(held.Get()) == Times(values, 4.0f));
      EXPECT_TRUE(Read(sum.Get()) == Times(values, 10.0f));  // 4 * 2 + 2
    }
  }
}

// The application has no tensor of the graph, only another one on the same buffer, or the buffer.
TEST_CASE(BuffersThatTheApplicationHoldsStay) {
  for (const BackendKind kind : kBackends) {
    Fixture f(kind);
    const Floats values = Row(64, 1.0f);
    ComPtr<ITensor> view, last;
    ComPtr<IDeviceBuffer> buffer;
    {
      const auto a = f.Scale(f.Input(values).Get(), 2.0f), b = f.Scale(a.Get(), 2.0f);
      view = f.View(a.Get(), TensorDesc::Make2D(DataType::F32, 16, 4));
      EXPECT_EQ(b->GetBuffer(buffer.Put()), Result::Ok);
      last = f.Chain(b, 8);
    }
    EXPECT_EQ(f.graph->Compute(), Result::Ok);
    EXPECT_TRUE(Read(view.Get()) == Times(values, 2.0f));
    Floats out(64);
    EXPECT_EQ(buffer->Read(0, {reinterpret_cast<uint8_t*>(out.data()), 256}), Result::Ok);
    EXPECT_TRUE(out == Times(values, 4.0f));
  }
}

TEST_CASE(InputsThatNobodyWroteAreZero) {
  for (const BackendKind kind : kBackends) {
    Fixture f(kind);
    ComPtr<ITensor> last;
    {
      ComPtr<ITensor> zeros;
      EXPECT_EQ(f.graph->CreateNodeTensor(TensorDesc::Make2D(DataType::F32, 64, 1), zeros.Put()), Result::Ok);
      const auto other = f.Chain(f.Input(Row(64, 1.0f)), 4);
      EXPECT_EQ(f.graph->Add(zeros.Get(), other.Get(), last.Put()), Result::Ok);
      last = f.Chain(last, 4);
    }
    for (int round = 0; round < 2; ++round) {
      EXPECT_EQ(f.graph->Compute(), Result::Ok);
      EXPECT_TRUE(Read(last.Get()) == Row(64, 1.0f));
    }
  }
}

TEST_CASE(PointersToAResultStayValid) {
  for (const BackendKind kind : kBackends) {
    Fixture f(kind);
    const Floats values = Row(64, 1.0f);
    void* mapped = nullptr;
    ComPtr<ITensor> last;
    {
      const auto x = f.Scale(f.Input(values).Get(), 3.0f);
      ComPtr<IDeviceBuffer> buffer;
      EXPECT_EQ(x->GetBuffer(buffer.Put()), Result::Ok);
      EXPECT_EQ(buffer->MapReadOnly(&mapped), Result::Ok);
      last = f.Chain(x, 8);
    }
    EXPECT_EQ(f.graph->Compute(), Result::Ok);
    const Floats wanted = Times(values, 3.0f);
    EXPECT_TRUE(mapped != nullptr && std::equal(wanted.begin(), wanted.end(), static_cast<const float*>(mapped)));
  }
}

static void ResultsAreZeroBeforeComputeOn(BackendKind kind) {
  Fixture f(kind);
  const auto x = f.Scale(f.Input(Row(64, 1.0f)).Get(), 3.0f);
  EXPECT_TRUE(Read(x.Get()) == Floats(64));
  ComPtr<IDeviceBuffer> buffer;
  size_t size = 0;
  EXPECT_EQ(x->GetBuffer(buffer.Put()), Result::Ok);
  EXPECT_EQ(buffer->GetByteSize(&size), Result::Ok);
  EXPECT_EQ(size, 256u);
  EXPECT_EQ(buffer->Write(252, {reinterpret_cast<const uint8_t*>("abcdefgh"), 8}), Result::ErrOutOfRange);
}

TEST_CASE(ResultsAreZeroBeforeCompute) {
  for (const BackendKind kind : kBackends) ResultsAreZeroBeforeComputeOn(kind);
}

TEST_CASE(SetRowsIntoAResult) {
  for (const BackendKind kind : kBackends) {
    Fixture f(kind);
    ComPtr<ITensor> last;
    {
      const auto cache = f.Scale(f.Input(Row(32, 1.0f), 4).Get(), 2.0f);  // 4 rows of 8
      const auto other = f.Chain(f.Input(Row(32, 50.0f), 4), 6);
      EXPECT_EQ(f.graph->SetRows(cache.Get(), f.Input(Row(8, 100.0f)).Get(), 1), Result::Ok);
      EXPECT_EQ(f.graph->Add(cache.Get(), other.Get(), last.Put()), Result::Ok);
    }
    Floats wanted = Times(Row(32, 1.0f), 2.0f);
    for (size_t i = 0; i < 8; ++i) wanted[8u + i] = 100.0f + static_cast<float>(i);
    for (size_t i = 0; i < 32; ++i) wanted[i] += 50.0f + static_cast<float>(i);
    for (int round = 0; round < 2; ++round) {
      EXPECT_EQ(f.graph->Compute(), Result::Ok);
      EXPECT_TRUE(Read(last.Get()) == wanted);
    }
  }
}

// A state goes on from one Compute to the next, also if only the graph has it, and a lack of memory does not change it.
TEST_CASE(StatesSurvive) {
  for (const BackendKind kind : kBackends) {
    Fixture f(kind);
    const size_t n = 4, n_tokens = 3;
    ComPtr<ITensor> last;
    const auto x = f.Input(Row(n * n_tokens, 1.0f), n_tokens);
    {
      Floats previous;  // a kernel that gives the token before
      for (size_t i = 0; i < n; ++i) previous.insert(previous.end(), {1.0f, 0.0f});
      const auto kernel = f.Input(previous, n);
      const auto state = f.Input(Row(n, -9.0f));
      const auto runs = f.Input(std::vector<int32_t>{static_cast<int32_t>(n_tokens), 0, 0}, 1, DataType::I32);
      SequenceStateParams params{};
      params.states = state.Get();
      params.runs = runs.Get();
      auto recurrent = xpcom::QueryInterface<IRecurrentGraphExt>(f.graph.Get());
      ComPtr<ITensor> out;
      EXPECT_EQ(recurrent->CausalConv(f.Scale(x.Get(), 1.0f).Get(), kernel.Get(), &params, out.Put()), Result::Ok);
      last = f.Chain(out, 6);
    }
#if !defined(_WIN32)
    g_fail_from = n * n_tokens * sizeof(float);
    const Result hr = f.graph->Compute();
    g_fail_from = 0;
    EXPECT_EQ(hr, Result::ErrOutOfMemory);
#endif
    for (int round = 0; round < 2; ++round) {
      EXPECT_EQ(x->WriteData(Bytes(Row(n * n_tokens, round == 0 ? 1.0f : 101.0f))), Result::Ok);
      EXPECT_EQ(f.graph->Compute(), Result::Ok);
      Floats wanted = Row(n, round == 0 ? -9.0f : 9.0f);  // the last token of the round before
      const Floats rest = Row(n * (n_tokens - 1u), round == 0 ? 1.0f : 101.0f);
      wanted.insert(wanted.end(), rest.begin(), rest.end());
      EXPECT_TRUE(Read(last.Get()) == wanted);
    }
  }
}

int main() {
  const int rc = litenpu_test::RunAll("test_graph_memory");
  (void)ShutdownRuntime();
  return rc;
}
