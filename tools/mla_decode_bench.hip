// Decode MLA: the stages one token's attention runs, their cost at a long cache, and the
// split-K (flash-decoding) form that replaces the second pass over the cache.
//
// The decode path is five launches per MLA layer:
//   absorb  q_abs = q_nope x wk_b                     (16 heads x 512 out of 128 in)
//   scores  score[h][p] = q_abs[h] . latent[p] + q_pe[h] . rope[p]
//   softmax probs[h][.] over the cache
//   latent  latent_out[h] = sum_p probs[h][p] * latent[p][:]      (512 out)
//   absorbv out[h] = latent_out[h] x wv_b + gate                 (128 out)
// and it reads the cache twice (scores, then latent). `splitk` fuses softmax+latent into one
// pass over position tiles: each block owns (head, tile) and produces a partial
// (max, denominator, 512-vector) in the online-softmax form, then a combine kernel merges the
// tiles per head. The cache is still read twice, but the 512-wide accumulation is split over
// `tiles` blocks instead of one, which is the stage that does not grow with the tile count.
//
// Usage: mla_decode_bench [reps] [caches...]   (default 20 reps, 512 2048 2420 8192)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#include "src/hip/attention.hpp"
#include "src/hip/mla_decode.hpp"

namespace {

using namespace gufo::ext::ling3_air::hip;

constexpr int kHeads = 32;      // the model's MLA head count (v_dim 4096 = 32 x 128)
constexpr int kValueDim = kHeads * static_cast<int>(kMlaV);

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

float Time(int reps, const std::function<void()>& body) {
  std::vector<float> samples;
  for (int i = 0; i < reps; ++i) {
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    Check(hipEventCreate(&start), "event");
    Check(hipEventCreate(&stop), "event");
    Check(hipEventRecord(start), "record");
    body();
    Check(hipEventRecord(stop), "record");
    Check(hipEventSynchronize(stop), "sync");
    float elapsed = 0.0f;
    Check(hipEventElapsedTime(&elapsed, start, stop), "elapsed");
    samples.push_back(elapsed);
    hipEventDestroy(start);
    hipEventDestroy(stop);
  }
  return Median(samples);
}

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
  std::vector<std::size_t> caches;
  for (int i = 2; i < argc; ++i) {
    caches.push_back(static_cast<std::size_t>(std::atoi(argv[i])));
  }
  if (caches.empty()) {
    caches = {512, 2048, 2420, 8192};
  }
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> unit(-0.5F, 0.5F);
  const auto fill = [&](std::size_t count) {
    std::vector<float> values(count);
    for (auto& value : values) {
      value = unit(rng);
    }
    return values;
  };

  const auto q_nope_host = fill(static_cast<std::size_t>(kHeads) * kMlaNope);
  const auto q_pe_host = fill(static_cast<std::size_t>(kHeads) * kMlaRope);
  const auto wk_b_host = fill(static_cast<std::size_t>(kHeads) * kMlaLatent * kMlaNope);
  const auto wv_b_host = fill(static_cast<std::size_t>(kHeads) * kMlaV * kMlaLatent);
  const auto gate_host = fill(static_cast<std::size_t>(kHeads) * kMlaV);

  float* d_q_nope = Upload<float>(q_nope_host);
  float* d_q_pe = Upload<float>(q_pe_host);
  float* d_wk_b = Upload<float>(wk_b_host);
  float* d_wv_b = Upload<float>(wv_b_host);
  float* d_gate = Upload<float>(gate_host);

  float* d_q_abs = nullptr;
  float* d_scores = nullptr;
  float* d_latent = nullptr;
  float* d_out = nullptr;
  float* d_out_split = nullptr;
  float* d_partial = nullptr;
  std::size_t partial_capacity = 0;
  Check(hipMalloc(&d_q_abs, static_cast<std::size_t>(kHeads) * kMlaLatent * sizeof(float)),
        "malloc");
  Check(hipMalloc(&d_latent, static_cast<std::size_t>(kHeads) * kMlaLatent * sizeof(float)),
        "malloc");
  Check(hipMalloc(&d_out, static_cast<std::size_t>(kValueDim) * sizeof(float)), "malloc");
  Check(hipMalloc(&d_out_split, static_cast<std::size_t>(kValueDim) * sizeof(float)),
        "malloc");
  std::vector<float> host_out(kValueDim);
  std::vector<float> host_split(kValueDim);

  std::printf("decode MLA, %d heads, %d reps\n", kHeads, reps);
  std::printf("| cache | absorb | scores | softmax | latent | value | total | "
              "splitk | speedup | max abs | max rel |\n");
  std::printf("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
  for (const std::size_t cache_len : caches) {
    const auto cache_host = fill(cache_len * kMlaCacheStride);
    float* d_cache = Upload<float>(cache_host);
    if (d_scores != nullptr) {
      hipFree(d_scores);
    }
    Check(hipMalloc(&d_scores,
                    static_cast<std::size_t>(kHeads) * cache_len * sizeof(float)),
          "malloc");
    const std::size_t partial_bytes =
        MlaSplitKPartialsBytes(kHeads, cache_len, MlaSplitKTileFor(cache_len));
    if (partial_bytes > partial_capacity) {
      if (d_partial != nullptr) {
        hipFree(d_partial);
      }
      Check(hipMalloc(&d_partial, partial_bytes), "malloc");
      partial_capacity = partial_bytes;
    }
    std::uint32_t* d_tiles = nullptr;
    (void)d_tiles;

    const float absorb = Time(reps, [&] {
      LaunchMlaAbsorbQ(d_q_nope, d_wk_b, d_q_abs, kHeads, nullptr);
    });
    const float scores = Time(reps, [&] {
      LaunchMlaScoresMulti(d_q_abs, d_q_pe, d_cache, kHeads, cache_len, 16, d_scores,
                           nullptr);
    });
    const float softmax = Time(reps, [&] {
      LaunchMlaSoftmax(d_scores, kHeads, cache_len, nullptr);
    });
    const float latent = Time(reps, [&] {
      LaunchMlaLatentSum(d_scores, d_cache, kHeads, cache_len, d_latent, nullptr);
    });
    const float value = Time(reps, [&] {
      LaunchMlaValueAbsorb(d_latent, d_wv_b, d_gate, d_out, kHeads, nullptr);
    });
    const float total = absorb + scores + softmax + latent + value;

    // The split-K form: softmax+latent in one pass over position tiles, then a combine.
    const std::size_t tile = MlaSplitKTileFor(cache_len);
    const float split = Time(reps, [&] {
      LaunchMlaSplitKLatent(d_scores, d_cache, kHeads, cache_len, tile, d_partial,
                            d_latent, nullptr);
    });
    const float split_total = absorb + scores + split + value;
    Check(hipMemcpy(host_out.data(), d_out, host_out.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy");
    // Rerun the split path once with the same probs for the value comparison.
    LaunchMlaSplitKLatent(d_scores, d_cache, kHeads, cache_len, tile, d_partial, d_latent,
                          nullptr);
    LaunchMlaValueAbsorb(d_latent, d_wv_b, d_gate, d_out_split, kHeads, nullptr);
    Check(hipMemcpy(host_split.data(), d_out_split, host_split.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy");
    double worst_abs = 0.0;
    double worst_rel = 0.0;
    for (std::size_t i = 0; i < host_out.size(); ++i) {
      const double delta = std::fabs(static_cast<double>(host_out[i]) - host_split[i]);
      worst_abs = std::max(worst_abs, delta);
      worst_rel = std::max(worst_rel, delta / (std::fabs(static_cast<double>(host_out[i])) + 1e-12));
    }
    std::printf("| %zu | %.3f | %.3f | %.3f | %.3f | %.3f | **%.3f** | %.3f | "
                "**%.2fx** | %.2e | %.2e |\n",
                cache_len, absorb, scores, softmax, latent, value, total, split_total,
                total / split_total, worst_abs, worst_rel);
    hipFree(d_cache);
  }
  std::printf("\n(time: ms per token per MLA layer, medians of %d; splitk = absorb + scores + "
              "split-K softmax+latent + value)\n", reps);
  return 0;
}
