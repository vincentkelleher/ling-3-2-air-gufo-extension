// Per-launch dispatch cost on gfx1151: the same sequence of kernels replayed from a
// host launch loop and from a captured HIP graph. This is the ceiling on what capturing
// the decode step can return, measured without the engine (notes/optimization-plan.md D3).
//
//   hipcc -O3 --offload-arch=gfx1151 tools/launch_dispatch_probe.hip -o /work/dispatch_probe
//   /work/dispatch_probe [launches] [replays] [kernel_work]
//
// The decode step's own launch count and inter-kernel gaps come from
// `rocprofv3 --kernel-trace`; this probe says how much of that gap a graph removes.
// `kernel_work` is the tiny kernel's inner loop trip count, so a run can be made
// compute-bound (decode averages ~21.6 us per kernel today) or left at the launch floor.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

__global__ void TinyKernel(float* sink, int work) {
  float acc = static_cast<float>(threadIdx.x);
  for (int i = 0; i < work; ++i) {
    acc = fmaf(acc, 1.000001f, 0.5f);
  }
  if (threadIdx.x == 0 && acc == 12345.0f) {
    sink[blockIdx.x] = acc;
  }
}

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

int main(int argc, char** argv) {
  const int launches = argc > 1 ? std::atoi(argv[1]) : 1665;
  const int replays = argc > 2 ? std::atoi(argv[2]) : 40;
  const int work = argc > 3 ? std::atoi(argv[3]) : 0;
  int device = 0;
  hipGetDevice(&device);
  hipDeviceProp_t props{};
  hipGetDeviceProperties(&props, device);
  std::printf("%s (%s), %d launches x %d replays, work %d\n", props.name,
              props.gcnArchName, launches, replays, work);

  float* sink = nullptr;
  if (hipMalloc(&sink, 4096) != hipSuccess) return 1;
  hipStream_t stream = nullptr;
  hipStreamCreate(&stream);

  // Warm: module load and the first launch are not part of the measurement.
  for (int i = 0; i < 32; ++i) TinyKernel<<<1, 256, 0, stream>>>(sink, work);
  hipStreamSynchronize(stream);

  // Plain host loop: one API call per node, the shape of the decode step.
  double start = NowMs();
  for (int r = 0; r < replays; ++r) {
    for (int i = 0; i < launches; ++i) TinyKernel<<<1, 256, 0, stream>>>(sink, work);
    hipStreamSynchronize(stream);
  }
  const double plain_ms = (NowMs() - start) / replays;

  // The same sequence captured once and replayed: one API call for the whole step.
  if (hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) != hipSuccess) {
    std::printf("capture start failed\n");
    return 1;
  }
  for (int i = 0; i < launches; ++i) TinyKernel<<<1, 256, 0, stream>>>(sink, work);
  hipGraph_t graph = nullptr;
  if (hipStreamEndCapture(stream, &graph) != hipSuccess) {
    std::printf("capture end failed\n");
    return 1;
  }
  hipGraphExec_t exec = nullptr;
  if (hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) {
    std::printf("instantiate failed\n");
    return 1;
  }
  for (int r = 0; r < 4; ++r) {
    hipGraphLaunch(exec, stream);
    hipStreamSynchronize(stream);
  }
  start = NowMs();
  for (int r = 0; r < replays; ++r) {
    hipGraphLaunch(exec, stream);
    hipStreamSynchronize(stream);
  }
  const double graph_ms = (NowMs() - start) / replays;

  std::printf("plain  %8.3f ms/replay  %6.3f us/launch\n", plain_ms,
              plain_ms * 1000.0 / launches);
  std::printf("graph  %8.3f ms/replay  %6.3f us/launch\n", graph_ms,
              graph_ms * 1000.0 / launches);
  std::printf("saving %8.3f ms/replay  %6.3f us/launch  (%.1f %%)\n",
              plain_ms - graph_ms, (plain_ms - graph_ms) * 1000.0 / launches,
              100.0 * (plain_ms - graph_ms) / plain_ms);
  return 0;
}
