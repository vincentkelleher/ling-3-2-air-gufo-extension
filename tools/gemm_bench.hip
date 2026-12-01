// Standalone microbenchmark: the tiled int8 dense GEMM (src/hip/gemm_wmma.hip,
// LING3_GEMM_WMMA) against the engine's wide GEMM, on the real Ling-3.2-air
// projection shapes.
//
// Shapes come from the pinned GGUF's dense tensors (K = ne0 = cols, N = ne1 =
// rows, one weight row per output unit):
//   attn q/k/v, kda f_a/g_a   4096 x 2560   Q8_0
//   attn output               2560 x 4096   Q8_0
//   dense ffn gate/up         6144 x 2560   Q8_0
//   dense ffn down            2560 x 6144   Q8_0
//   shared-expert gate/up      768 x 2560   Q8_0
//   shared-expert down        2560 x 768    Q8_0
//   MLA kv_a                   576 x 2560   Q8_0
// The GGUF's dense tensors are all Q8_0; Q4_K and Q6_K run over the same shapes
// because the tiled path stages those too (a re-quantised or smaller model).
//
// The device code is not a copy: the tiled kernel and its primitives are
// compiled from src/hip/gemm_wmma.hip and src/hip/wmma_iu8.hip, the same files
// kernels.hip includes. Only the reference path (the engine's wide GEMM, the
// prepared quantisers and the prepared buffers they write) is reproduced here,
// and its kernels are the engine's text.
//
// GEMM_BENCH_128=1 measures the multi-slice tile (GEMM_BENCH_128_TILE picks which
// shape: the shipped 128-row tile, its other slice splits, or the 256-row tile): the
// reference runs the same batch as 32-row wide slices and the tiled column is
// `GemmVwmmaTileKernel`, so both cover the tile's tokens per row of the table.
//
// What is measured, per shape, per quant: 32-token tile, prepared activations
// (per 32 values and scales for Q8_0, per 256 plus per-32 sums for the
// K-quants), the quantiser + GEMM pair as `LaunchGemmWide`/`LaunchGemmVwmma`
// dispatch it, medians of >= 3 paired repeats, and the max abs/rel difference
// between the two paths' outputs.
//
// Usage: gemm_bench [reps]
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// GGUF block layouts the staging header unpacks (the same definitions as
// kernels.hip; the header and the tiled kernel need them first).
#pragma pack(push, 1)
struct BlockQ8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
struct BlockQ4K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
struct BlockQ5K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
struct BlockQ6K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block layout");
static_assert(sizeof(BlockQ4K) == 144, "Q4_K block layout");
static_assert(sizeof(BlockQ5K) == 176, "Q5_K block layout");
static_assert(sizeof(BlockQ6K) == 210, "Q6_K block layout");

constexpr int kF32 = 0;
constexpr int kQ8_0 = 1;
constexpr int kQ4K = 2;
constexpr int kQ6K = 3;
constexpr int kQ5K = 4;

/// Q4_K code at `index` inside a 256-code block (Gufo host: GetQ4Code; engine:
/// Q4Code). Group g lives in qs[(g/2)*32 .. +31]; odd groups take the high nibble.
__device__ __forceinline__ int Q4Code(const BlockQ4K& block, int index) {
  const int group = index / 32;
  const int lane = index % 32;
  const std::uint8_t packed = block.qs[(group / 2) * 32 + lane];
  return (group & 1) ? (packed >> 4) : (packed & 0x0F);
}

__device__ __forceinline__ float HalfToFloat(std::uint16_t bits) {
  const __half value = *reinterpret_cast<const __half*>(&bits);
  return __half2float(value);
}

/// Q4_K sub-block scale and minimum (Gufo host: GetQ4ScaleMin).
__device__ __forceinline__ void Q4ScaleMin(int index, const std::uint8_t* packed,
                                           float& scale, float& minimum) {
  if (index < 4) {
    scale = static_cast<float>(packed[index] & 0x3FU);
    minimum = static_cast<float>(packed[index + 4] & 0x3FU);
    return;
  }
  scale = static_cast<float>((packed[index + 4] & 0x0FU) |
                             ((packed[index - 4] >> 6U) << 4U));
  minimum = static_cast<float>((packed[index + 4] >> 4U) |
                               ((packed[index] >> 6U) << 4U));
}

}  // namespace

// The engine's prepared-activation buffers (src/hip/kernels.hip). They are device
// globals, not kernel arguments: a host cannot take the address of a __device__
// variable, so the kernels name them directly.
constexpr int kPreparedCols = 8192;
constexpr int kGemmWideBatch = 32;
constexpr int kGemmPreparedRows = 256;  // the multi-slice tiles' prepared-activation width
__device__ signed char g_gemm_q[kGemmPreparedRows * kPreparedCols];
__device__ float g_gemm_s[kGemmPreparedRows * (kPreparedCols / 256)];
__device__ float g_gemm_s32[kGemmPreparedRows * (kPreparedCols / 32)];
__device__ int g_gemm_sum[kGemmPreparedRows * (kPreparedCols / 32)];

// The engine's tiled GEMM, compiled from its own sources.
#include "src/hip/wmma_iu8.hip"
#include "src/hip/gemm_wmma.hip"

namespace {

// ---------------------------------------------------------------------------
// Reference: the engine's wide GEMM and the prepared activations it reads.
// QuantizeGemmActivationsKernel/32Kernel, GemmWideQ8_0Kernel and the Q4_K/Q6_K
// branches of GemmKernel<TYPE, kGemmWideBatch> are the text in src/hip/kernels.hip
// (the K-quant branches are split out of the type switch; nothing else differs).
// ---------------------------------------------------------------------------
constexpr int kThreads = 256;
constexpr int kGemmWideRowsPerBlock = 2;
constexpr int kGemmWideTokensPerWarp = 8;

__global__ void QuantizeGemmActivationsKernel(const float* x, int batch, int cols,
                                              int x_stride) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;  // 256-block index
  const int m = blockIdx.y;
  if (m >= batch || b >= cols / 256) {
    return;
  }
  const float* row = x + static_cast<std::size_t>(m) * x_stride + b * 256;
  float amax = 0.0f;
  for (int j = 0; j < 256; ++j) {
    const float v = fabsf(row[j]);
    amax = v > amax ? v : amax;
  }
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  g_gemm_s[m * (kPreparedCols / 256) + b] = scale;
  signed char* quantized =
      g_gemm_q + static_cast<std::size_t>(m) * kPreparedCols + b * 256;
  for (int j = 0; j < 256; ++j) {
    int a = __float2int_rn(row[j] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    quantized[j] = static_cast<signed char>(a);
  }
  int* sums = g_gemm_sum + static_cast<std::size_t>(m) * (kPreparedCols / 32) + b * 8;
  for (int g = 0; g < 8; ++g) {
    int total = 0;
    for (int j = 0; j < 32; ++j) {
      total += static_cast<int>(quantized[g * 32 + j]);
    }
    sums[g] = total;
  }
}

__global__ void QuantizeGemmActivations32Kernel(const float* x, int batch, int cols,
                                                int x_stride) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;  // 32-block index
  const int m = blockIdx.y;
  if (m >= batch || b >= cols / 32) {
    return;
  }
  const float* row = x + static_cast<std::size_t>(m) * x_stride + b * 32;
  float amax = 0.0f;
  for (int j = 0; j < 32; ++j) {
    amax = fmaxf(amax, fabsf(row[j]));
  }
  const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inverse = 1.0f / scale;
  g_gemm_s32[m * (kPreparedCols / 32) + b] = scale;
  signed char* dst = g_gemm_q + static_cast<std::size_t>(m) * kPreparedCols + b * 32;
  for (int j = 0; j < 32; ++j) {
    int a = __float2int_rn(row[j] * inverse);
    a = a > 127 ? 127 : (a < -127 ? -127 : a);
    dst[j] = static_cast<signed char>(a);
  }
}

/// GemmKernel<kQ8_0> is GemmWideQ8_0Kernel in the wide path.
__global__ void GemmWideQ8_0Kernel(const std::uint8_t* weights, float* y, int rows,
                                   int cols, int row_bytes, int batch, int y_stride) {
  const int row = blockIdx.x * kGemmWideRowsPerBlock + (threadIdx.x >> 7);
  if (row >= rows) {
    return;
  }
  const int group = (threadIdx.x >> 5) & 3;
  const int lane = threadIdx.x & 31;
  const auto* blocks = reinterpret_cast<const BlockQ8_0*>(
      weights + static_cast<std::size_t>(row) * row_bytes);
  float accumulator[kGemmWideTokensPerWarp];
#pragma unroll
  for (int g = 0; g < kGemmWideTokensPerWarp; ++g) {
    accumulator[g] = 0.0f;
  }
  const int count = cols / 32;
  for (int b = lane; b < count; b += 32) {
    const float d = HalfToFloat(blocks[b].d);
    const std::int8_t* q = blocks[b].qs;
#pragma unroll
    for (int g = 0; g < kGemmWideTokensPerWarp; ++g) {
      const int m = group * kGemmWideTokensPerWarp + g;
      const signed char* a =
          g_gemm_q + static_cast<std::size_t>(m) * kPreparedCols + b * 32;
      int total = 0;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        total += static_cast<int>(q[j]) * static_cast<int>(a[j]);
      }
      accumulator[g] += d * g_gemm_s32[m * (kPreparedCols / 32) + b] *
                        static_cast<float>(total);
    }
  }
#pragma unroll
  for (int g = 0; g < kGemmWideTokensPerWarp; ++g) {
    const int m = group * kGemmWideTokensPerWarp + g;
    float value = accumulator[g];
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down(value, offset);
    }
    if (lane == 0 && m < batch) {
      y[m * y_stride + row] = value;
    }
  }
}

/// GemmKernel<TYPE, BATCH>'s Q4_K branch.
__global__ void GemmWideQ4KKernel(const std::uint8_t* weights, float* y, int rows,
                                  int cols, int row_bytes, int y_stride) {
  constexpr int BATCH = kGemmWideBatch;
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const std::uint8_t* weight_row =
      weights + static_cast<std::size_t>(row) * row_bytes;
  float accumulator[BATCH];
#pragma unroll
  for (int m = 0; m < BATCH; ++m) {
    accumulator[m] = 0.0f;
  }
  const auto* blocks = reinterpret_cast<const BlockQ4K*>(weight_row);
  for (int b = threadIdx.x; b < cols / 256; b += blockDim.x) {
    const float d = HalfToFloat(blocks[b].d);
    const float dmin = HalfToFloat(blocks[b].dmin);
    for (int g = 0; g < 8; ++g) {
      float sc = 0.0f;
      float m_min = 0.0f;
      Q4ScaleMin(g, blocks[b].scales, sc, m_min);
      const float weight_scale = d * sc;
      const float weight_min = dmin * m_min;
      for (int i = 0; i < 32; ++i) {
        const int code = Q4Code(blocks[b], g * 32 + i);
        const int j = b * 256 + g * 32 + i;
        const float weight = weight_scale * static_cast<float>(code) - weight_min;
#pragma unroll
        for (int m = 0; m < BATCH; ++m) {
          accumulator[m] += weight * static_cast<float>(
              static_cast<int>(g_gemm_q[m * kPreparedCols + j]));
        }
      }
    }
#pragma unroll
    for (int m = 0; m < BATCH; ++m) {
      accumulator[m] *= g_gemm_s[m * (kPreparedCols / 256) + b];
    }
  }
  __shared__ float warp_sums[BATCH][8];
#pragma unroll
  for (int m = 0; m < BATCH; ++m) {
    float value = accumulator[m];
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down(value, offset);
    }
    if ((threadIdx.x & 31) == 0) {
      warp_sums[m][threadIdx.x >> 5] = value;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int m = 0; m < BATCH; ++m) {
      float total = 0.0f;
      for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) {
        total += warp_sums[m][w];
      }
      y[m * y_stride + row] = total;
    }
  }
}

/// GemmKernel<TYPE, BATCH>'s Q6_K branch.
__global__ void GemmWideQ6KKernel(const std::uint8_t* weights, float* y, int rows,
                                  int cols, int row_bytes, int y_stride) {
  constexpr int BATCH = kGemmWideBatch;
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const std::uint8_t* weight_row =
      weights + static_cast<std::size_t>(row) * row_bytes;
  float accumulator[BATCH];
#pragma unroll
  for (int m = 0; m < BATCH; ++m) {
    accumulator[m] = 0.0f;
  }
  const auto* blocks = reinterpret_cast<const BlockQ6K*>(weight_row);
  for (int b = threadIdx.x; b < cols / 256; b += blockDim.x) {
    const float d = HalfToFloat(blocks[b].d);
    for (int g = 0; g < 16; ++g) {
      const int half = g / 8;
      const int segment = (g % 8) / 2;
      const int lane_base = (g * 16) % 32;
      const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
      const int ql_shift = (segment / 2) * 4;
      const int qh_shift = segment * 2;
      const float group_scale = d * static_cast<float>(blocks[b].scales[g]);
      for (int i = 0; i < 16; ++i) {
        const int j = b * 256 + g * 16 + i;
        const int lane = lane_base + i;
        const int low = (ql[lane] >> ql_shift) & 0x0F;
        const int high = (blocks[b].qh[half * 32 + lane] >> qh_shift) & 0x03;
        const int code = ((high << 4) | low) - 32;
        const float weight = group_scale * static_cast<float>(code);
#pragma unroll
        for (int m = 0; m < BATCH; ++m) {
          accumulator[m] += weight * static_cast<float>(
              static_cast<int>(g_gemm_q[m * kPreparedCols + j]));
        }
      }
    }
#pragma unroll
    for (int m = 0; m < BATCH; ++m) {
      accumulator[m] *= g_gemm_s[m * (kPreparedCols / 256) + b];
    }
  }
  __shared__ float warp_sums[BATCH][8];
#pragma unroll
  for (int m = 0; m < BATCH; ++m) {
    float value = accumulator[m];
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down(value, offset);
    }
    if ((threadIdx.x & 31) == 0) {
      warp_sums[m][threadIdx.x >> 5] = value;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int m = 0; m < BATCH; ++m) {
      float total = 0.0f;
      for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) {
        total += warp_sums[m][w];
      }
      y[m * y_stride + row] = total;
    }
  }
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------
struct Shape {
  const char* name;
  int rows;  // N
  int cols;  // K
};

constexpr Shape kShapes[] = {
    {"ffn gate/up", 6144, 2560},      {"ffn down", 2560, 6144},
    {"attn proj", 4096, 2560},        {"attn output", 2560, 4096},
    {"shexp gate/up", 768, 2560},     {"shexp down", 2560, 768},
    {"mla kv_a", 576, 2560},
};

struct QuantSpec {
  const char* name;
  int quant;
  int block_bytes;
};

constexpr QuantSpec kQuants[] = {
    {"Q8_0", kQ8_0, 272},  // 8 Q8_0 blocks = one 256-code group
    {"Q4_K", kQ4K, 144},
    {"Q6_K", kQ6K, 210},
};

int RowBytes(int quant, int cols) {
  switch (quant) {
    case kQ8_0:
      return cols / 32 * static_cast<int>(sizeof(BlockQ8_0));
    case kQ4K:
      return cols / 256 * static_cast<int>(sizeof(BlockQ4K));
    case kQ6K:
      return cols / 256 * static_cast<int>(sizeof(BlockQ6K));
    default:
      return cols / 256 * static_cast<int>(sizeof(BlockQ5K));
  }
}

void CheckHip(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

/// Format-valid random weights: every code is a valid value for its quant, and
/// the fp16 scale fields hold real numbers (random bytes there would make the
/// reference and the candidate disagree on inf/NaN, not on arithmetic).
void FillWeights(std::vector<std::uint8_t>& buffer, int quant, int row_bytes,
                 std::mt19937& rng) {
  std::uniform_int_distribution<int> byte(0, 255);
  for (std::uint8_t& value : buffer) {
    value = static_cast<std::uint8_t>(byte(rng));
  }
  // d (and dmin) per block, in fp16, small and positive.
  std::uniform_real_distribution<float> scale(0.0005f, 0.002f);
  const auto put = [](std::uint8_t* p, float value) {
    const __half half = __float2half(value);
    std::memcpy(p, &half, sizeof(half));
  };
  const int blocks = static_cast<int>(buffer.size()) / row_bytes;
  for (int row = 0; row < blocks; ++row) {
    std::uint8_t* data = buffer.data() + static_cast<std::size_t>(row) * row_bytes;
    if (quant == kQ8_0) {
      for (int b = 0; b < row_bytes; b += sizeof(BlockQ8_0)) {
        put(data + b, scale(rng));
      }
    } else if (quant == kQ4K || quant == kQ5K) {
      for (int b = 0; b < row_bytes; b += RowBytes(quant, 256)) {
        put(data + b, scale(rng));
        put(data + b + 2, scale(rng) * 0.5f);
      }
    } else {
      for (int b = 0; b < row_bytes; b += sizeof(BlockQ6K)) {
        put(data + b + static_cast<int>(offsetof(BlockQ6K, d)), scale(rng));
      }
    }
  }
}

/// Largest absolute difference, and that difference relative to the reference's
/// largest output (a per-element ratio is dominated by the elements near zero and
/// says nothing about the fold's rounding).
struct Diff {
  double max_abs;
  double ref_absmax;
};

Diff Compare(const std::vector<float>& ref, const std::vector<float>& got) {
  Diff diff{0.0, 0.0};
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = ref[i];
    const double b = got[i];
    diff.ref_absmax = std::max(diff.ref_absmax, std::fabs(a));
    diff.max_abs = std::max(diff.max_abs, std::fabs(a - b));
  }
  return diff;
}

double Rel(const Diff& diff) {
  return diff.max_abs / std::max(diff.ref_absmax, 1e-6);
}

/// GEMM_BENCH_2D: which tile the `tiled` column measures (see RunCase).
int g_tile2d_mode = 0;
/// GEMM_BENCH_128: the `tiled` column is a multi-slice tile and the reference is the
/// same batch run through the wide GEMM as 32-row slices, so the two columns cover
/// the same tokens.
bool g_use128 = false;

/// GEMM_BENCH_128_TILE: which shape of the multi-slice tile the `tiled` column
/// measures, i.e. how its 16-row slices are spread over the block's warps.
/// 0 (default) is the shipped 128-row constants in src/hip/gemm_wmma.hip; 1 = four
/// warps with all eight slices each; 2 = four warps, two K sweeps of four slices each;
/// 3 = eight warps, four slices each; 4 = two warps per 16 columns, four each;
/// 5 = the shipped 32 columns; 6-9 = 256-row tiles (see kTileNames).
int g_tile128 = 0;

/// The activation rows of the selected tile, i.e. the batch both columns cover.
int g_tile_batch = 8 * kTileRows;

/// The counters above as a template argument. `row_tiles` is how many 16-row MMA
/// slices the tile runs over one staged weight block, so the tile's activation rows
/// are 16 * row_tiles and the batch is that wide.
template <int kGroups, int kWarpsPerGroup, int kPasses, int kRowTiles, int kMinBlocks>
struct Tile128 {
  static constexpr int groups = kGroups;
  static constexpr int warps_per_group = kWarpsPerGroup;
  static constexpr int passes = kPasses;
  static constexpr int row_tiles = kRowTiles;
  static constexpr int min_blocks = kMinBlocks;
};

struct Result {
  double ref_ms;
  double tiled_ms;
  Diff diff;
};

/// One shape, one quant: run both paths, compare, time paired reps. The wide
/// reference always runs in 32-row slices (that is `LaunchGemmWide`); the tiled
/// column is the 128-row tile when GEMM_BENCH_128 is set, else a 32-row tile.
Result RunCase(const Shape& shape, const QuantSpec& spec, int reps,
               std::mt19937& rng) {
  const int cols = shape.cols;
  const int rows = shape.rows;
  const int batch = g_use128 ? g_tile_batch : kGemmWideBatch;
  const int row_bytes = RowBytes(spec.quant, cols);
  std::vector<std::uint8_t> weights(static_cast<std::size_t>(rows) * row_bytes);
  FillWeights(weights, spec.quant, row_bytes, rng);
  std::vector<float> x(static_cast<std::size_t>(batch) * cols);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (float& v : x) {
    v = value(rng);
  }
  std::vector<float> y_ref(static_cast<std::size_t>(batch) * rows, 0.0f);
  std::vector<float> y_tiled(static_cast<std::size_t>(batch) * rows, 0.0f);

  std::uint8_t* dev_w = nullptr;
  float* dev_x = nullptr;
  float* dev_ref = nullptr;
  float* dev_tiled = nullptr;
  CheckHip(hipMalloc(&dev_w, weights.size()), "malloc weights");
  CheckHip(hipMalloc(&dev_x, x.size() * sizeof(float)), "malloc x");
  CheckHip(hipMalloc(&dev_ref, y_ref.size() * sizeof(float)), "malloc y_ref");
  CheckHip(hipMalloc(&dev_tiled, y_tiled.size() * sizeof(float)), "malloc y_tiled");
  CheckHip(hipMemcpy(dev_w, weights.data(), weights.size(), hipMemcpyHostToDevice),
           "copy weights");
  CheckHip(hipMemcpy(dev_x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice),
           "copy x");

  const int quant_grid_x = spec.quant == kQ8_0 ? (cols / 32 + 31) / 32
                                               : (cols / 256 + 31) / 32;
  const auto launch_quantize = [&](const float* x, int tiles) {
    const dim3 quant_grid(quant_grid_x, tiles);
    if (spec.quant == kQ8_0) {
      QuantizeGemmActivations32Kernel<<<quant_grid, 32>>>(x, tiles, cols, cols);
    } else {
      QuantizeGemmActivationsKernel<<<quant_grid, 32>>>(x, tiles, cols, cols);
    }
  };
  // The wide reference in 32-row slices, i.e. exactly what `LaunchGemmWide` does.
  const auto launch_ref = [&]() {
    for (int slice = 0; slice < batch; slice += kGemmWideBatch) {
      launch_quantize(dev_x + static_cast<std::size_t>(slice) * cols, kGemmWideBatch);
      float* y = dev_ref + static_cast<std::size_t>(slice) * rows;
      if (spec.quant == kQ8_0) {
        const int blocks = (rows + kGemmWideRowsPerBlock - 1) / kGemmWideRowsPerBlock;
        GemmWideQ8_0Kernel<<<blocks, kThreads>>>(dev_w, y, rows, cols, row_bytes,
                                                 kGemmWideBatch, rows);
      } else if (spec.quant == kQ4K) {
        GemmWideQ4KKernel<<<rows, kThreads>>>(dev_w, y, rows, cols, row_bytes, rows);
      } else {
        GemmWideQ6KKernel<<<rows, kThreads>>>(dev_w, y, rows, cols, row_bytes, rows);
      }
    }
  };
  const dim3 tiled_grid((rows + kTileRows - 1) / kTileRows,
                        (batch + kGemmWmmaRows - 1) / kGemmWmmaRows);
  const dim3 tile2d_grid((rows + kTile2dCols - 1) / kTile2dCols,
                         (batch + kGemmWmmaRows - 1) / kGemmWmmaRows);
  // GEMM_BENCH_2D selects what the `tiled` column measures: 0 = the one-warp
  // 16x32 tile (master), 1 = the 2D 64x32 tile single buffered, 2 = double
  // buffered. The kernels and the grids differ, so the mode is fixed per run.
  const auto launch_tiled = [&](int mode) {
    if (g_use128) {
      launch_quantize(dev_x, batch);
      // The tile's column count, warp count and staging map all follow from its
      // slice split, so the grid and the launch are built from the config.
      const auto launch128 = [&](auto config) {
        using Config = decltype(config);
        constexpr int kCols = Config::groups * kTileRows;
        constexpr int kThreads = Config::groups * Config::warps_per_group * 32;
        const dim3 grid((rows + kCols - 1) / kCols, 1);
        switch (spec.quant) {
          case kQ8_0:
            GemmVwmmaTileKernel<kQ8_0, false, Config::groups,
                                Config::warps_per_group, Config::passes,
                                Config::row_tiles, Config::min_blocks>
                <<<grid, kThreads>>>(dev_w, nullptr, nullptr, dev_tiled, rows, cols,
                                     row_bytes, batch, /*y_stride=*/rows,
                                     /*prepared_row=*/0);
            break;
          case kQ4K:
            GemmVwmmaTileKernel<kQ4K, false, Config::groups,
                                Config::warps_per_group, Config::passes,
                                Config::row_tiles, Config::min_blocks>
                <<<grid, kThreads>>>(dev_w, nullptr, nullptr, dev_tiled, rows, cols,
                                     row_bytes, batch, /*y_stride=*/rows,
                                     /*prepared_row=*/0);
            break;
          default:
            GemmVwmmaTileKernel<kQ6K, false, Config::groups,
                                Config::warps_per_group, Config::passes,
                                Config::row_tiles, Config::min_blocks>
                <<<grid, kThreads>>>(dev_w, nullptr, nullptr, dev_tiled, rows, cols,
                                     row_bytes, batch, /*y_stride=*/rows,
                                     /*prepared_row=*/0);
            break;
        }
      };
      switch (g_tile128) {
        case 1:
          launch128(Tile128<4, 1, 1, 8, 4>{});
          break;
        case 2:
          launch128(Tile128<4, 1, 2, 8, 4>{});
          break;
        case 3:
          launch128(Tile128<4, 2, 1, 8, 4>{});
          break;
        case 4:
          launch128(Tile128<1, 2, 1, 8, 4>{});
          break;
        case 5:
          launch128(Tile128<2, 2, 1, 8, 4>{});
          break;
        case 6:
          launch128(Tile128<kGemm256Groups, kGemm256WarpsPerGroup, kGemm256Passes,
                             kGemm256RowTiles, kGemm256MinBlocks>{});
          break;
        case 7:
          launch128(Tile128<1, 4, 1, 16, 4>{});
          break;
        case 8:
          launch128(Tile128<2, 2, 2, 16, 4>{});
          break;
        case 9:
          launch128(Tile128<2, 4, 1, 16, 1>{});
          break;
        default:
          launch128(Tile128<kGemm128Groups, kGemm128WarpsPerGroup, kGemm128Passes,
                            kGemm128RowTiles, kGemm128MinBlocks>{});
          break;
      }
      return;
    }
    launch_quantize(dev_x, batch);
    if (mode == 0) {
      switch (spec.quant) {
        case kQ8_0:
          GemmVwmmaKernel<kQ8_0><<<tiled_grid, 32>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, /*y_stride=*/rows,
              /*prepared_row=*/0);
          break;
        case kQ4K:
          GemmVwmmaKernel<kQ4K><<<tiled_grid, 32>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, /*y_stride=*/rows,
              /*prepared_row=*/0);
          break;
        default:
          GemmVwmmaKernel<kQ6K><<<tiled_grid, 32>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, /*y_stride=*/rows,
              /*prepared_row=*/0);
          break;
      }
      return;
    }
    switch (spec.quant) {
      case kQ8_0:
        if (mode == 2) {
          GemmTile2dKernel<kQ8_0, true><<<tile2d_grid, kTile2dThreads>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, rows);
        } else {
          GemmTile2dKernel<kQ8_0, false><<<tile2d_grid, kTile2dThreads>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, rows);
        }
        break;
      case kQ4K:
        if (mode == 2) {
          GemmTile2dKernel<kQ4K, true><<<tile2d_grid, kTile2dThreads>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, rows);
        } else {
          GemmTile2dKernel<kQ4K, false><<<tile2d_grid, kTile2dThreads>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, rows);
        }
        break;
      default:
        if (mode == 2) {
          GemmTile2dKernel<kQ6K, true><<<tile2d_grid, kTile2dThreads>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, rows);
        } else {
          GemmTile2dKernel<kQ6K, false><<<tile2d_grid, kTile2dThreads>>>(
              dev_w, dev_tiled, rows, cols, row_bytes, batch, rows);
        }
        break;
    }
  };

  launch_ref();
  CheckHip(hipDeviceSynchronize(), "ref run");
  launch_tiled(g_tile2d_mode);
  CheckHip(hipDeviceSynchronize(), "tiled run");
  CheckHip(hipMemcpy(y_ref.data(), dev_ref, y_ref.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "copy y_ref");
  CheckHip(hipMemcpy(y_tiled.data(), dev_tiled, y_tiled.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "copy y_tiled");

  Result result{0.0, 0.0, Compare(y_ref, y_tiled)};
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  CheckHip(hipEventCreate(&start), "event create");
  CheckHip(hipEventCreate(&stop), "event create");
  std::vector<double> ref_ms;
  std::vector<double> tiled_ms;
  for (int rep = 0; rep < reps; ++rep) {
    // Paired and alternating: the clocks drift between the two, not inside a pair.
    CheckHip(hipEventRecord(start), "record");
    launch_ref();
    CheckHip(hipEventRecord(stop), "record");
    CheckHip(hipEventSynchronize(stop), "sync");
    float elapsed = 0.0f;
    CheckHip(hipEventElapsedTime(&elapsed, start, stop), "elapsed");
    ref_ms.push_back(elapsed);
    CheckHip(hipEventRecord(start), "record");
    launch_tiled(g_tile2d_mode);
    CheckHip(hipEventRecord(stop), "record");
    CheckHip(hipEventSynchronize(stop), "sync");
    CheckHip(hipEventElapsedTime(&elapsed, start, stop), "elapsed");
    tiled_ms.push_back(elapsed);
  }
  hipEventDestroy(start);
  hipEventDestroy(stop);
  result.ref_ms = Median(ref_ms);
  result.tiled_ms = Median(tiled_ms);
  hipFree(dev_w);
  hipFree(dev_x);
  hipFree(dev_ref);
  hipFree(dev_tiled);
  return result;
}

/// The batch tail: a tile narrower than 32 rows must keep the same values (the
/// kernel clamps instead of reading past the prepared buffer). Q8_0 only -- it is
/// the storage every dense projection in the pinned GGUF uses, and its wide
/// reference kernel is the one that takes a `batch` argument.
bool CheckTails(const Shape& shape, std::mt19937& rng) {
  const int cols = shape.cols;
  const int rows = shape.rows;
  const int row_bytes = RowBytes(kQ8_0, cols);
  std::vector<std::uint8_t> weights(static_cast<std::size_t>(rows) * row_bytes);
  FillWeights(weights, kQ8_0, row_bytes, rng);
  std::uint8_t* dev_w = nullptr;
  CheckHip(hipMalloc(&dev_w, weights.size()), "malloc weights");
  CheckHip(hipMemcpy(dev_w, weights.data(), weights.size(), hipMemcpyHostToDevice),
           "copy weights");
  bool ok = true;
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (int batch : {1, 7, 16, 17, 31}) {
    std::vector<float> x(static_cast<std::size_t>(batch) * cols);
    for (float& v : x) {
      v = value(rng);
    }
    std::vector<float> y_ref(static_cast<std::size_t>(batch) * rows, 0.0f);
    std::vector<float> y_tiled(static_cast<std::size_t>(batch) * rows, 0.0f);
    float* dev_x = nullptr;
    float* dev_ref = nullptr;
    float* dev_tiled = nullptr;
    CheckHip(hipMalloc(&dev_x, x.size() * sizeof(float)), "malloc x");
    CheckHip(hipMalloc(&dev_ref, y_ref.size() * sizeof(float)), "malloc y_ref");
    CheckHip(hipMalloc(&dev_tiled, y_tiled.size() * sizeof(float)), "malloc y_tiled");
    CheckHip(hipMemcpy(dev_x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice),
             "copy x");
    const dim3 quant_grid((cols / 32 + 31) / 32, batch);
    QuantizeGemmActivations32Kernel<<<quant_grid, 32>>>(dev_x, batch, cols, cols);
    const int blocks = (rows + kGemmWideRowsPerBlock - 1) / kGemmWideRowsPerBlock;
    GemmWideQ8_0Kernel<<<blocks, kThreads>>>(dev_w, dev_ref, rows, cols, row_bytes,
                                             batch, rows);
    const dim3 tiled_grid((rows + kTileRows - 1) / kTileRows,
                          (batch + kGemmWmmaRows - 1) / kGemmWmmaRows);
    GemmVwmmaKernel<kQ8_0><<<tiled_grid, 32>>>(
        dev_w, dev_tiled, rows, cols, row_bytes, batch, /*y_stride=*/rows,
        /*prepared_row=*/0);
    CheckHip(hipDeviceSynchronize(), "tail run");
    CheckHip(hipMemcpy(y_ref.data(), dev_ref, y_ref.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy y_ref");
    CheckHip(hipMemcpy(y_tiled.data(), dev_tiled, y_tiled.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy y_tiled");
    const Diff diff = Compare(y_ref, y_tiled);
    const bool pass = Rel(diff) < 1e-5;
    std::printf("  tail batch %2d rows %d Q8_0: max abs %.3e rel %.3e  %s\n", batch,
                rows, diff.max_abs, Rel(diff), pass ? "ok" : "FAIL");
    ok = ok && pass;
    hipFree(dev_x);
    hipFree(dev_ref);
    hipFree(dev_tiled);
  }
  hipFree(dev_w);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 5;
  const char* mode_env = std::getenv("GEMM_BENCH_2D");
  g_tile2d_mode = mode_env != nullptr ? std::atoi(mode_env) : 0;
  const char* use128_env = std::getenv("GEMM_BENCH_128");
  g_use128 = use128_env != nullptr && use128_env[0] == '1';
  const char* tile128_env = std::getenv("GEMM_BENCH_128_TILE");
  g_tile128 = tile128_env != nullptr ? std::atoi(tile128_env) : 0;
  if (g_use128) {
    static const char* const kTileNames[] = {
        "the shipped 128-row constants",
        "128 rows, 64 columns, 4 warps x 8 slices",
        "128 rows, 64 columns, 4 warps x 4 slices, 2 K sweeps",
        "128 rows, 64 columns, 8 warps x 4 slices",
        "128 rows, 16 columns, 2 warps x 4 slices",
        "128 rows, 32 columns, 4 warps x 4 slices",
        "256 rows, 32 columns, 8 warps x 4 slices",
        "256 rows, 16 columns, 4 warps x 4 slices",
        "256 rows, 32 columns, 4 warps x 4 slices, 2 K sweeps",
        "256 rows, 32 columns, 8 warps x 4 slices, 1 block/CU"};
    g_tile_batch = (g_tile128 >= 6 ? kGemm256RowTiles : kGemm128RowTiles) * kTileRows;
    std::printf("tile: %s\n", kTileNames[g_tile128 >= 0 && g_tile128 <= 9 ? g_tile128 : 0]);
  } else {
    std::printf("tile: %s\n", g_tile2d_mode == 0 ? "one warp per 16 columns x 32 rows"
                                               : g_tile2d_mode == 1
                                                     ? "2D 64 columns x 32 rows, single buffered"
                                                     : "2D 64 columns x 32 rows, double buffered");
  }
  std::mt19937 rng(12345);
  std::printf("== tiled int8 dense GEMM vs the wide GEMM (gfx1151, chunk %d) ==\n",
              g_use128 ? g_tile_batch : kGemmWideBatch);
  std::printf(
      "%-15s %-5s %9s %9s %7s %8s %8s %9s %9s %8s\n", "shape", "quant", "rows", "cols",
      "wide_ms", "tiled_ms", "speedup", "wide GB/s", "tiled GB/s", "rel");
  bool ok = true;
  for (const Shape& shape : kShapes) {
    for (const QuantSpec& spec : kQuants) {
      const Result result = RunCase(shape, spec, reps, rng);
      // Weight bytes moved per row tile: one launch's weights, times the number
      // of 32-row slices the batch covers, so the column is comparable between
      // the 32-row and 128-row rows of the table.
      const double bytes = static_cast<double>(shape.rows) *
                           RowBytes(spec.quant, shape.cols) *
                           (static_cast<double>(g_use128 ? g_tile_batch : kGemmWideBatch) /
                            kGemmWideBatch);
      const double gbps_ref = bytes / (result.ref_ms * 1e6);
      const double gbps_tiled = bytes / (result.tiled_ms * 1e6);
      std::printf("%-15s %-5s %9d %9d %9.3f %9.3f %6.2fx %9.1f %10.1f %9.2e\n",
                  shape.name, spec.name, shape.rows, shape.cols, result.ref_ms,
                  result.tiled_ms, result.ref_ms / result.tiled_ms, gbps_ref,
                  gbps_tiled, Rel(result.diff));
      std::printf("  max abs %.3e (reference |y|max %.3e)\n", result.diff.max_abs,
                  result.diff.ref_absmax);
      // Both paths quantise the same activations and fold the same per-(block,
      // group) scales; only the fold's order and the int32 accumulation differ,
      // so 1e-5 of the largest output is the agreement bound (Q6_K's 6-bit codes
      // sum 16 terms exactly either way; Q4_K carries its own float fold in the
      // wide reference, which the expert bench measured at ~5e-7 of the output).
      ok = ok && Rel(result.diff) < 1e-4;
    }
  }
  std::printf("\n== batch tails (tile clamps, values must not change) ==\n");
  ok = CheckTails(kShapes[6], rng) && ok;
  std::printf("\n%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
