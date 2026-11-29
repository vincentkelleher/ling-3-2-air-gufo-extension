// MLA chunk attention: the per-(row, head) fused kernel against the tiled (flash-style)
// ones -- 16 and 32 query rows per block -- on the shapes the prefill path runs (32 heads,
// 512 latent + 64 rope, 128 value per head, 512 chunk rows, cache lengths 512/2048/2420).
//
// The tiled kernels also absorb the query, so the three sides are the whole stages the
// engine runs per MLA layer and chunk pass:
//   current: LaunchMlaAbsorbQRows + LaunchMlaChunkAttend
//   tiled16: LaunchMlaTiledAttend
//   tiled32: LaunchMlaTiled32Attend (128-bit key staging)
//   f16:     LaunchMlaF16Attend (the same 32-row block on the fp16 matrix cores, the
//            engine's default)
// All four write `out[row][head][128]`; the bench reports max abs / max rel difference
// against the current path (an independent acceptance signal, since the tiled forms
// reorder the fp32 sums and run an online softmax), whether tiled32 is bit-identical to
// tiled16 (it should be: same per-row order, twice the queries per cache fetch), how far
// f16 sits from tiled32 (the same block on fp16 operands), and the medians of the timings.
// The 8 192 case is the long-context probe: MLA is what a 8K prefill spends its time in.
//
// Usage: mla_bench [rows] [reps]   (default 256 rows, 5 reps)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/hip/attention.hpp"

namespace {

using gufo::ext::ling3_air::hip::kMlaCacheStride;
using gufo::ext::ling3_air::hip::kMlaLatent;
using gufo::ext::ling3_air::hip::kMlaNope;
using gufo::ext::ling3_air::hip::kMlaRope;
using gufo::ext::ling3_air::hip::kMlaV;

constexpr int kHeads = 32;
constexpr int kValueDim = kHeads * static_cast<int>(kMlaV);  // 4096, the bgated stride

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

template <typename T>
T* Upload(const std::vector<float>& host) {
  T* device = nullptr;
  Check(hipMalloc(&device, host.size() * sizeof(float)), "malloc");
  Check(hipMemcpy(device, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice),
        "upload");
  return device;
}

float Median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

/// Milliseconds for one launch sequence, measured with events around `reps` repetitions
/// after a warmup, divided by the repetitions.
template <typename Fn>
float TimeIt(Fn&& fn, int reps) {
  fn();
  Check(hipDeviceSynchronize(), "warmup");
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  Check(hipEventCreate(&start), "event");
  Check(hipEventCreate(&stop), "event");
  Check(hipEventRecord(start), "record");
  for (int i = 0; i < reps; ++i) {
    fn();
  }
  Check(hipEventRecord(stop), "record");
  Check(hipEventSynchronize(stop), "sync");
  float elapsed = 0.0f;
  Check(hipEventElapsedTime(&elapsed, start, stop), "elapsed");
  Check(hipEventDestroy(start), "destroy");
  Check(hipEventDestroy(stop), "destroy");
  return elapsed / reps;
}

struct Case {
  int rows;
  int position0;  // cache rows before the chunk, so max length = position0 + rows
  const char* label;
};

}  // namespace

int main(int argc, char** argv) {
  const int rows = argc > 1 ? std::atoi(argv[1]) : 256;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  const int cache_capacity = 8192;

  std::mt19937 rng(1234);
  std::normal_distribution<float> unit(0.0f, 1.0f);

  // Query/value/gate tensors do not depend on the cache length.
  std::vector<float> q_nope(static_cast<std::size_t>(rows) * kHeads * kMlaNope);
  std::vector<float> q_pe(static_cast<std::size_t>(rows) * kHeads * kMlaRope);
  std::vector<float> gate(static_cast<std::size_t>(rows) * kHeads);
  std::vector<float> wk_b(static_cast<std::size_t>(kHeads) * kMlaLatent * kMlaNope);
  std::vector<float> wv_b(static_cast<std::size_t>(kHeads) * kMlaV * kMlaLatent);
  for (auto& v : q_nope) v = unit(rng);
  for (auto& v : q_pe) v = unit(rng);
  for (auto& v : gate) v = unit(rng);
  // attn_k_b / attn_v_b are trained matrices; a unit scale keeps the absorbed query O(1)
  // and the scores in the range the real model's softmax sees.
  for (auto& v : wk_b) v = unit(rng) / std::sqrt(static_cast<float>(kMlaNope));
  for (auto& v : wv_b) v = unit(rng) / std::sqrt(static_cast<float>(kMlaLatent));

  std::vector<float> cache(static_cast<std::size_t>(cache_capacity) * kMlaCacheStride);
  for (auto& v : cache) v = unit(rng);

  float* d_q_nope = Upload<float>(q_nope);
  float* d_q_pe = Upload<float>(q_pe);
  float* d_gate = Upload<float>(gate);
  float* d_wk_b = Upload<float>(wk_b);
  float* d_wv_b = Upload<float>(wv_b);
  float* d_cache = Upload<float>(cache);
  float* d_q_abs = nullptr;
  float* d_out_ref = nullptr;
  float* d_out_tiled = nullptr;
  float* d_out_tiled32 = nullptr;
  float* d_out_f16 = nullptr;
  Check(hipMalloc(&d_q_abs, static_cast<std::size_t>(rows) * kHeads * kMlaLatent *
                                sizeof(float)),
        "malloc");
  Check(hipMalloc(&d_out_ref, static_cast<std::size_t>(rows) * kValueDim * sizeof(float)),
        "malloc");
  Check(hipMalloc(&d_out_tiled, static_cast<std::size_t>(rows) * kValueDim * sizeof(float)),
        "malloc");
  Check(hipMalloc(&d_out_tiled32, static_cast<std::size_t>(rows) * kValueDim * sizeof(float)),
        "malloc");
  Check(hipMalloc(&d_out_f16, static_cast<std::size_t>(rows) * kValueDim * sizeof(float)),
        "malloc");

  const Case cases[] = {
      {rows, 512 - rows, "len 512"},
      {rows, 2048 - rows, "len 2048"},
      {rows, 2420 - rows, "len 2420"},
      {rows, 8192 - rows, "len 8192"},
  };

  std::printf("MLA chunk attention, %d rows x %d heads, %d reps\n", rows, kHeads, reps);
  std::printf("| cache | current (ms) | tiled16 (ms) | tiled32 (ms) | f16 (ms) | speedup "
              "| 32 abs | 32 rel | f16 abs | f16 rel | f16 vs 32 |\n");
  std::printf("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
  for (const Case& c : cases) {
    const std::size_t cache_len = static_cast<std::size_t>(c.position0 + c.rows);
    auto current = [&] {
      gufo::ext::ling3_air::hip::LaunchMlaAbsorbQRows(d_q_nope, d_wk_b, d_q_abs,
                                                      static_cast<std::size_t>(c.rows),
                                                      kHeads, /*stream=*/nullptr);
      gufo::ext::ling3_air::hip::LaunchMlaChunkAttend(
          d_q_abs, d_q_pe, d_cache, d_wv_b, d_gate, static_cast<std::size_t>(c.rows),
          kHeads, static_cast<std::size_t>(c.position0), d_out_ref, kValueDim, kHeads,
          /*stream=*/nullptr);
    };
    auto tiled = [&] {
      gufo::ext::ling3_air::hip::LaunchMlaTiledAttend(
          d_q_nope, d_q_pe, d_wk_b, d_cache, d_wv_b, d_gate,
          static_cast<std::size_t>(c.rows), kHeads, static_cast<std::size_t>(c.position0),
          cache_len, d_out_tiled, kValueDim, kHeads, /*stream=*/nullptr);
    };
    auto tiled32 = [&] {
      gufo::ext::ling3_air::hip::LaunchMlaTiled32Attend(
          d_q_nope, d_q_pe, d_wk_b, d_cache, d_wv_b, d_gate,
          static_cast<std::size_t>(c.rows), kHeads, static_cast<std::size_t>(c.position0),
          cache_len, d_out_tiled32, kValueDim, kHeads, /*vec_stage=*/true,
          /*stream=*/nullptr);
    };
    auto f16 = [&] {
      gufo::ext::ling3_air::hip::LaunchMlaF16Attend(
          d_q_nope, d_q_pe, d_wk_b, d_cache, d_wv_b, d_gate,
          static_cast<std::size_t>(c.rows), kHeads, static_cast<std::size_t>(c.position0),
          cache_len, d_out_f16, kValueDim, kHeads, /*stream=*/nullptr);
    };
    // Warm up all four, then time four separate medians so a clock dip cannot be read as
    // one form's cost.
    current();
    tiled();
    tiled32();
    f16();
    Check(hipDeviceSynchronize(), "sync");
    std::vector<float> current_ms;
    std::vector<float> tiled_ms;
    std::vector<float> tiled32_ms;
    std::vector<float> f16_ms;
    for (int r = 0; r < 3; ++r) {
      current_ms.push_back(TimeIt(current, reps));
      tiled_ms.push_back(TimeIt(tiled, reps));
      tiled32_ms.push_back(TimeIt(tiled32, reps));
      f16_ms.push_back(TimeIt(f16, reps));
    }
    const float current_median = Median(current_ms);
    const float tiled_median = Median(tiled_ms);
    const float tiled32_median = Median(tiled32_ms);
    const float f16_median = Median(f16_ms);

    std::vector<float> ref(static_cast<std::size_t>(c.rows) * kValueDim);
    std::vector<float> got(ref.size());
    std::vector<float> got32(ref.size());
    std::vector<float> gotf16(ref.size());
    Check(hipMemcpy(ref.data(), d_out_ref, ref.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy");
    Check(hipMemcpy(got.data(), d_out_tiled, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy");
    Check(hipMemcpy(got32.data(), d_out_tiled32, got32.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy");
    Check(hipMemcpy(gotf16.data(), d_out_f16, gotf16.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy");
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    float drift_32 = 0.0f;
    float f16_abs = 0.0f;
    float f16_rel = 0.0f;
    float drift_f16 = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const float diff = std::fabs(ref[i] - got32[i]);
      max_abs = std::fmax(max_abs, diff);
      const float denom = std::fmax(std::fabs(ref[i]), 1e-3f);
      max_rel = std::fmax(max_rel, diff / denom);
      drift_32 = std::fmax(drift_32, std::fabs(got[i] - got32[i]));
      const float d16 = std::fabs(ref[i] - gotf16[i]);
      f16_abs = std::fmax(f16_abs, d16);
      f16_rel = std::fmax(f16_rel, d16 / denom);
      drift_f16 = std::fmax(drift_f16, std::fabs(got32[i] - gotf16[i]));
    }
    std::printf("| %s | %.3f | %.3f | %.3f | **%.3f** | %.2fx | %.2e | %.2e | %.2e | %.2e "
                "| %.2e |\n",
                c.label, current_median, tiled_median, tiled32_median, f16_median,
                current_median / f16_median, max_abs, max_rel, f16_abs, f16_rel, drift_f16);
    std::fflush(stdout);
  }

  std::printf(
      "\nA layer is one case; a 2 420-row pp2048 pass at chunk 1024 runs 3 chunk passes\n"
      "over the MLA layers, so the per-pass stage is ~23x the per-layer number above.\n");
  return 0;
}
