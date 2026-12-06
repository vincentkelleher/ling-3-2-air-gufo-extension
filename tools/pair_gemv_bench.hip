// Standalone microbenchmark: the D5 verification pass's shared-weight dot.
//
// `LaunchGemvPreparedPair` computes two rows' Q8_0 prepared dot in one launch, reading each
// 34-byte weight block once and each row's prepared activation from its own vector. Per row
// the arithmetic is `LaunchGemvPrepared`'s exactly (same lane map, same per-block integer
// sum, same `d * scale * total` fold, same shuffle tree), so the bench checks bit equality
// against two single-row launches as well as the time.
//
// Shapes are the pinned model's dense projections, Q8_0, in decode's one-row-per-warp form:
//   kda q/k/v, f_a, g_a        4096 x 2560
//   kda output                 2560 x 4096
//   shared-expert gate/up       768 x 2560
//   shared-expert down         2560 x 768
//   MLA kv_a                    576 x 2560
//   dense ffn gate/up          6144 x 2560
//   dense ffn down             2560 x 6144
//
// What is measured per shape: two single-row launches against one pair launch (medians of
// `reps`), the weight bytes each reads, and the achieved GB/s. The pair's advantage is the
// ratio of the two times; its ceiling is 2x (no bytes for the second row).
//
// `pair-dot4` is the same pair over the repacked (SoA) layout with `v_dot4_i32_i8`: four integer
// products an instruction, which is what a pair needs because it does twice the integer work per
// weight byte a single row does. It is checked for bit equality against the pair and against the
// singles, and its ratio is the one that matters -- the pair reads the same bytes either way.
//
// Usage: pair_gemv_bench [reps]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include "src/hip/kernels.hpp"

namespace hip = gufo::ext::ling3_air::hip;

namespace {

constexpr std::size_t kAlign = 256;

bool Check(hipError_t status, const char* what) {
  if (status == hipSuccess) {
    return true;
  }
  std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
  return false;
}

__global__ void FillQ8_0Kernel(std::uint8_t* weights, int blocks) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  std::uint8_t* block = weights + static_cast<std::size_t>(b) * 34;
  // A valid fp16 scale (1.0), so the dot sees finite values; the codes are positive.
  block[0] = 0x00;
  block[1] = 0x3C;
  unsigned x = static_cast<unsigned>(b) * 1664525u + 11u;
  for (int j = 0; j < 32; ++j) {
    x ^= x >> 13;
    block[2 + j] = static_cast<std::uint8_t>((x >> 3) & 0x3F);
  }
}

/// Reads a buffer far larger than the L2 so the next timed launch starts cold. Its result is
/// written to `sink` so the reads cannot be eliminated.
__global__ void FlushKernel(const float4* source, std::size_t count, float* sink) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float4 v = source[i];
  if (v.x + v.y + v.z + v.w == 1234567.0f) {
    sink[0] = v.x;
  }
}

__global__ void FillKernel(std::int8_t* target, std::size_t count, unsigned seed) {
  std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  unsigned x = static_cast<unsigned>(i) * 1664525u + seed;
  x ^= x >> 13;
  target[i] = static_cast<std::int8_t>((x >> 3) & 0x7F);
}

__global__ void FillFloatKernel(float* target, std::size_t count, float base) {
  std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  target[i] = base + static_cast<float>(i % 97) * 1.0e-3f;
}

struct Shape {
  const char* name;
  std::size_t rows;
  std::size_t cols;
};

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 5;
  const Shape shapes[] = {
      {"kda q/k/v/f_a/g_a", 4096, 2560},
      {"kda out", 2560, 4096},
      {"shexp gate/up", 768, 2560},
      {"shexp down", 2560, 768},
      {"mla kv_a", 576, 2560},
      {"dense ffn gate/up", 6144, 2560},
      {"dense ffn down", 2560, 6144},
  };
  std::printf("reps %d, medians; bytes are the weight stream one launch reads\n", reps);
  std::printf("%-20s %7s %7s %10s %10s %10s %8s %8s %8s %8s  %s\n", "shape", "rows", "cols",
              "single_ms", "pair_ms", "dot4_ms", "single", "pair", "dot4", "ratio",
              "bit-equal");
  for (const Shape& shape : shapes) {
    const std::size_t row_bytes = hip::RowBytes(hip::kQ8_0, shape.cols);
    const std::size_t weight_bytes = shape.rows * row_bytes;
    std::uint8_t* weights = nullptr;
    std::int8_t* values0 = nullptr;
    std::int8_t* values1 = nullptr;
    float* scales0 = nullptr;
    float* scales1 = nullptr;
    float* y0 = nullptr;
    float* y1 = nullptr;
    float* y2 = nullptr;
    float* y3 = nullptr;
    std::uint16_t* soa_scales = nullptr;
    std::int8_t* soa_codes = nullptr;
    float* y4 = nullptr;
    float* y5 = nullptr;
    if (!Check(hipMalloc(&weights, weight_bytes), "weights") ||
        !Check(hipMalloc(&values0, shape.cols), "values0") ||
        !Check(hipMalloc(&values1, shape.cols), "values1") ||
        !Check(hipMalloc(&scales0, (shape.cols / 32) * sizeof(float)), "scales0") ||
        !Check(hipMalloc(&scales1, (shape.cols / 32) * sizeof(float)), "scales1") ||
        !Check(hipMalloc(&y0, shape.rows * sizeof(float)), "y0") ||
        !Check(hipMalloc(&y1, shape.rows * sizeof(float)), "y1") ||
        !Check(hipMalloc(&y2, shape.rows * sizeof(float)), "y2") ||
        !Check(hipMalloc(&y3, shape.rows * sizeof(float)), "y3") ||
        !Check(hipMalloc(&y4, shape.rows * sizeof(float)), "y4") ||
        !Check(hipMalloc(&y5, shape.rows * sizeof(float)), "y5") ||
        !Check(hipMalloc(&soa_scales, shape.rows * (shape.cols / 32) * sizeof(std::uint16_t)),
               "soa scales") ||
        !Check(hipMalloc(&soa_codes, shape.rows * (shape.cols / 32) * 32), "soa codes")) {
      return 1;
    }
    FillQ8_0Kernel<<<static_cast<int>((shape.rows * (shape.cols / 32) + 255) / 256), 256>>>(
        weights, static_cast<int>(shape.rows * (shape.cols / 32)));
    FillKernel<<<static_cast<int>((shape.cols + 255) / 256), 256>>>(values0, shape.cols, 11);
    FillKernel<<<static_cast<int>((shape.cols + 255) / 256), 256>>>(values1, shape.cols, 29);
    FillFloatKernel<<<1, 1>>>(scales0, shape.cols / 32, 0.01f);
    FillFloatKernel<<<1, 1>>>(scales1, shape.cols / 32, 0.02f);
    hip::LaunchRepackQ8_0Soa(weights, shape.rows, shape.cols, soa_scales, soa_codes, nullptr);
    if (!Check(hipDeviceSynchronize(), "fill")) {
      return 1;
    }

    // The matrices are 2-16 MB, so they would otherwise be L2-resident between reps and the
    // bench would measure L2 bandwidth instead of the decode's DRAM stream. Flush before every
    // timed launch.
    constexpr std::size_t kFlushBytes = 256u << 20;
    float4* flush = nullptr;
    float* sink = nullptr;
    if (!Check(hipMalloc(&flush, kFlushBytes), "flush") ||
        !Check(hipMalloc(&sink, sizeof(float)), "sink")) {
      return 1;
    }
    const int flush_blocks = static_cast<int>(kFlushBytes / (16 * 256));
    const auto evict = [&] {
      FlushKernel<<<flush_blocks, 256>>>(flush, kFlushBytes / 16, sink);
    };
    // Warm both forms, then alternate so a clock drift cannot be read as a difference.
    std::vector<double> single;
    std::vector<double> pair;
    std::vector<double> dot4;
    hipEvent_t begin = nullptr;
    hipEvent_t end = nullptr;
    hipEventCreate(&begin);
    hipEventCreate(&end);
    for (int rep = 0; rep < reps + 2; ++rep) {
      float ms = 0.0f;
      evict();
      hipEventRecord(begin, nullptr);
      hip::LaunchGemvPrepared(weights, hip::kQ8_0, shape.rows, shape.cols, values0, scales0,
                              y0, nullptr);
      hip::LaunchGemvPrepared(weights, hip::kQ8_0, shape.rows, shape.cols, values1, scales1,
                              y1, nullptr);
      hipEventRecord(end, nullptr);
      hipEventSynchronize(end);
      hipEventElapsedTime(&ms, begin, end);
      evict();
      hipEventRecord(begin, nullptr);
      hip::LaunchGemvPreparedPair(weights, shape.rows, shape.cols, values0, scales0, values1,
                                  scales1, y2, y3, nullptr);
      hipEventRecord(end, nullptr);
      hipEventSynchronize(end);
      float pair_ms = 0.0f;
      hipEventElapsedTime(&pair_ms, begin, end);
      evict();
      hipEventRecord(begin, nullptr);
      hip::LaunchGemvPreparedPairDot4(soa_scales, soa_codes, shape.rows, shape.cols, values0,
                                      scales0, values1, scales1, y4, y5, nullptr);
      hipEventRecord(end, nullptr);
      hipEventSynchronize(end);
      float dot4_ms = 0.0f;
      hipEventElapsedTime(&dot4_ms, begin, end);
      if (rep >= 2) {
        single.push_back(ms);
        pair.push_back(pair_ms);
        dot4.push_back(dot4_ms);
      }
    }
    // y0/y1 hold the single-row results from the last timed single launch, y2/y3 the pair's.
    hip::LaunchGemvPrepared(weights, hip::kQ8_0, shape.rows, shape.cols, values0, scales0,
                            y0, nullptr);
    hip::LaunchGemvPrepared(weights, hip::kQ8_0, shape.rows, shape.cols, values1, scales1,
                            y1, nullptr);
    hip::LaunchGemvPreparedPair(weights, shape.rows, shape.cols, values0, scales0, values1,
                                scales1, y2, y3, nullptr);
    hip::LaunchGemvPreparedPairDot4(soa_scales, soa_codes, shape.rows, shape.cols, values0,
                                    scales0, values1, scales1, y4, y5, nullptr);
    hipFree(flush);
    hipFree(sink);
    if (!Check(hipDeviceSynchronize(), "compare")) {
      return 1;
    }
    std::vector<float> host0(shape.rows);
    std::vector<float> host1(shape.rows);
    std::vector<float> host2(shape.rows);
    std::vector<float> host3(shape.rows);
    std::vector<float> host4(shape.rows);
    std::vector<float> host5(shape.rows);
    hipMemcpy(host0.data(), y0, shape.rows * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(host1.data(), y1, shape.rows * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(host2.data(), y2, shape.rows * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(host3.data(), y3, shape.rows * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(host4.data(), y4, shape.rows * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(host5.data(), y5, shape.rows * sizeof(float), hipMemcpyDeviceToHost);
    std::size_t mismatches = 0;
    float worst = 0.0f;
    for (std::size_t r = 0; r < shape.rows; ++r) {
      const float d0 = std::fabs(host0[r] - host2[r]);
      const float d1 = std::fabs(host1[r] - host3[r]);
      const float d = std::max(d0, d1);
      if (d != 0.0f) {
        ++mismatches;
        worst = std::max(worst, d);
      }
    }
    std::size_t dot4_mismatches = 0;
    float dot4_worst = 0.0f;
    for (std::size_t r = 0; r < shape.rows; ++r) {
      const float d = std::max(std::fabs(host0[r] - host4[r]), std::fabs(host1[r] - host5[r]));
      if (d != 0.0f) {
        ++dot4_mismatches;
        dot4_worst = std::max(dot4_worst, d);
      }
    }
    const double single_ms = Median(single);
    const double pair_ms = Median(pair);
    const double dot4_ms = Median(dot4);
    const double gb = static_cast<double>(weight_bytes) / 1.0e9;
    std::printf("%-20s %7zu %7zu %10.4f %10.4f %10.4f %8.1f %8.1f %8.1f %7.2fx  %s",
                shape.name, shape.rows, shape.cols, single_ms, pair_ms, dot4_ms,
                2.0 * gb / (single_ms / 1.0e3), gb / (pair_ms / 1.0e3),
                gb / (dot4_ms / 1.0e3), single_ms / dot4_ms,
                mismatches == 0 && dot4_mismatches == 0 ? "0 mismatches" : "MISMATCH");
    if (mismatches != 0) {
      std::printf(" (pair %zu rows, worst abs %.6g)", mismatches, worst);
    }
    if (dot4_mismatches != 0) {
      std::printf(" (dot4 %zu rows, worst abs %.6g)", dot4_mismatches, dot4_worst);
    }
    std::printf("\n");
    hipFree(weights);
    hipFree(values0);
    hipFree(values1);
    hipFree(scales0);
    hipFree(scales1);
    hipFree(y0);
    hipFree(y1);
    hipFree(y2);
    hipFree(y3);
    hipFree(y4);
    hipFree(y5);
    hipFree(soa_scales);
    hipFree(soa_codes);
    hipEventDestroy(begin);
    hipEventDestroy(end);
  }
  return 0;
}
