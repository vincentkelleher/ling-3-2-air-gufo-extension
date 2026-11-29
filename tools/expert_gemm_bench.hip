// Standalone microbenchmark: tiled WMMA iu8 expert GEMM against the engine's
// grouped float dot, on the real Ling-3.2-air expert shapes.
//
// Shapes come from the pinned GGUF (bartowski Ling-3.2-air-Q4_K_M, verified
// 2026-11-29 by parsing the tensor table):
//   ffn_gate_exps [2560, 768, 512] Q4_K   -> N = 768  rows, K = 2560
//   ffn_up_exps   [2560, 768, 512] Q6_K   -> N = 768  rows, K = 2560
//   ffn_down_exps [768, 2560, 512] Q6_K   -> N = 2560 rows, K = 768
// (GGUF dims are [ne0 = K, ne1 = N, ne2 = experts]; a row is one output unit.)
// Per expert: gate 1.106 MB, up 1.613 MB, down 1.613 MB.
//
// Two kernels, same inputs, same bucket list:
//   engine dot  -- DotRowPreGroupQ4K2/Q6K2 copied verbatim from
//                  src/hip/kernels.hip (commit fd235dd), one warp per (expert,
//                  output row), Pairs = 4/2/1 batching, i.e. what the engine runs.
//   wmma tiled  -- 16x16x16 int8 matrix cores (v_wmma_i32_16x16x16_iu8, wave32
//                  form via __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32), weight
//                  codes dequantised on the fly into double-buffered LDS tiles,
//                  per-(block, group) float scale applied after the integer
//                  accumulation in the engine dot's own mathematical form.
//
// Usage: expert_gemm_bench [experts] [rows|mix32|mix256] [reps]
//   expert_gemm_bench selftest        -- WMMA fragment-layout validation
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 256;                    // engine dot: 8 warps per block
constexpr int kWmmaThreads = 128;                // wmma GEMM: 4 warps x 16 columns
constexpr int kWmmaWarps = kWmmaThreads / 32;
constexpr int kWmmaColumns = kWmmaWarps * 16;    // output columns per block
constexpr int kMaxRows = 32;  // widest bucket in the row sweep

#pragma pack(push, 1)
struct BlockQ4K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
struct BlockQ6K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4K) == 144, "Q4_K block layout");
static_assert(sizeof(BlockQ6K) == 210, "Q6_K block layout");

constexpr int kQ4K = 12;
constexpr int kQ6K = 14;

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

__device__ __forceinline__ float WarpSum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset);
  }
  return value;
}

// ---------------------------------------------------------------------------
// Engine dot: copied verbatim from src/hip/kernels.hip (fd235dd), Pairs batched.
// Kept byte-for-byte equivalent so the baseline times and the reference values
// are the engine's, not a re-derivation.
// ---------------------------------------------------------------------------

template <int Pairs>
__device__ __forceinline__ void DotRowPreGroupQ4K2(const std::uint8_t* row,
                                                   const std::int8_t* const* q,
                                                   const float* const* scales,
                                                   const int* const* sums, int cols,
                                                   float* out) {
  const auto* blocks = reinterpret_cast<const BlockQ4K*>(row);
  const int count = cols / 256;
  const int items = count * 8;
  const int lane = threadIdx.x & 31;
  float local[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) local[p] = 0.0f;
  for (int item = lane; item < items; item += 32) {
    const int b = item >> 3;
    const int g = item & 7;
    const float d = HalfToFloat(blocks[b].d);
    const float dmin = HalfToFloat(blocks[b].dmin);
    float sc = 0.0f;
    float m = 0.0f;
    Q4ScaleMin(g, blocks[b].scales, sc, m);
    const std::uint32_t* packed =
        reinterpret_cast<const std::uint32_t*>(blocks[b].qs + (g / 2) * 32);
    const int nibble_shift = (g & 1) != 0 ? 4 : 0;
    int sum_qa[Pairs];
#pragma unroll
    for (int p = 0; p < Pairs; ++p) sum_qa[p] = 0;
    for (int half = 0; half < 2; ++half) {
      std::uint32_t codes[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        codes[k] = (packed[half * 4 + k] >> nibble_shift) & 0x0F0F0F0Fu;
      }
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        const std::int8_t* act = q[p] + b * 256 + g * 32;
        const uint4 values = reinterpret_cast<const uint4*>(act)[half];
        const std::uint32_t word[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int code = static_cast<int>((codes[k] >> (8 * j)) & 0xFFu);
            const int a = static_cast<int>(word[k] << (24 - 8 * j)) >> 24;
            sum_qa[p] += code * a;
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < Pairs; ++p) {
      local[p] += (d * sc * static_cast<float>(sum_qa[p]) -
                   dmin * m * static_cast<float>(sums[p][b * 8 + g])) *
                  scales[p][b];
    }
  }
#pragma unroll
  for (int p = 0; p < Pairs; ++p) out[p] = WarpSum(local[p]);
}

template <int Pairs>
__device__ __forceinline__ void DotRowPreGroupQ6K2(const std::uint8_t* row,
                                                   const std::int8_t* const* q,
                                                   const float* const* scales,
                                                   int cols, float* out) {
  const auto* blocks = reinterpret_cast<const BlockQ6K*>(row);
  const int count = cols / 256;
  float local[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) local[p] = 0.0f;
  for (int b = threadIdx.x & 31; b < count; b += 32) {
    const float d = HalfToFloat(blocks[b].d);
    float inner[Pairs];
#pragma unroll
    for (int p = 0; p < Pairs; ++p) inner[p] = 0.0f;
    for (int g = 0; g < 16; ++g) {
      const int half = g / 8;
      const int segment = (g % 8) / 2;
      const int lane_base = (g * 16) % 32;
      const std::uint8_t* ql = blocks[b].ql + half * 64 + (segment % 2) * 32;
      const int ql_shift = (segment / 2) * 4;
      const int qh_shift = segment * 2;
      int codes[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int lane = lane_base + i;
        const int low = (ql[lane] >> ql_shift) & 0x0F;
        const int high = (blocks[b].qh[half * 32 + lane] >> qh_shift) & 0x03;
        codes[i] = ((high << 4) | low) - 32;
      }
      int total[Pairs];
#pragma unroll
      for (int p = 0; p < Pairs; ++p) total[p] = 0;
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        const std::int8_t* act = q[p] + b * 256 + g * 16;
        const uint4 values = *reinterpret_cast<const uint4*>(act);
        const std::uint32_t word[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int a = static_cast<int>(word[k] << (24 - 8 * j)) >> 24;
            total[p] += codes[k * 4 + j] * a;
          }
        }
      }
#pragma unroll
      for (int p = 0; p < Pairs; ++p) {
        inner[p] += d * static_cast<float>(blocks[b].scales[g]) * scales[p][b] *
                    static_cast<float>(total[p]);
      }
    }
#pragma unroll
    for (int p = 0; p < Pairs; ++p) local[p] += inner[p];
  }
#pragma unroll
  for (int p = 0; p < Pairs; ++p) out[p] = WarpSum(local[p]);
}

/// One warp per (bucket, output row); the bucket's pairs are batched 4/2/1 as in
/// GroupedExpertGemvKernel. `pair_slots[base + i]` is the pair index (= the
/// activation row), `q`/`scales`/`sums` are indexed by that row.
template <int QT, int Pairs>
__device__ __forceinline__ void EngineDotWrite(const std::uint8_t* row,
                                               const std::int8_t* q,
                                               const float* scales, const int* sums,
                                               int cols, int blocks,
                                               const std::int32_t* pair_slots,
                                               int base, int i, float* y,
                                               int out_stride, int out_index) {
  const std::int8_t* q_group[Pairs];
  const float* scale_group[Pairs];
  const int* sums_group[Pairs];
  int index_group[Pairs];
#pragma unroll
  for (int p = 0; p < Pairs; ++p) {
    const int index = pair_slots[base + i + p];
    index_group[p] = index;
    q_group[p] = q + static_cast<std::size_t>(index) * cols;
    scale_group[p] = scales + static_cast<std::size_t>(index) * blocks;
    sums_group[p] = sums + static_cast<std::size_t>(index) * blocks * 8;
  }
  float values[Pairs];
  if constexpr (QT == kQ4K) {
    DotRowPreGroupQ4K2<Pairs>(row, q_group, scale_group, sums_group, cols, values);
  } else {
    DotRowPreGroupQ6K2<Pairs>(row, q_group, scale_group, cols, values);
  }
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int p = 0; p < Pairs; ++p) {
      y[static_cast<std::size_t>(index_group[p]) * out_stride + out_index] =
          values[p];
    }
  }
}

/// The engine's grouped dot, standalone: grid.y indexes the output row, the warp
/// walks the bucket's pairs.
template <int QT>
__global__ void EngineDotKernel(const std::uint8_t* weights,
                                const std::int32_t* counts,
                                const std::int32_t* pair_slots, int experts,
                                int out_rows, int cols, int row_stride,
                                const std::int8_t* q, const float* scales,
                                const int* sums, float* y, int y_stride) {
  constexpr int kWarps = kThreads / 32;
  const int expert = blockIdx.x;
  const int row = blockIdx.y * kWarps + (threadIdx.x >> 5);
  if (expert >= experts || row >= out_rows) {
    return;
  }
  const int count = counts[expert];
  if (count <= 0) {
    return;
  }
  const int base = expert * kMaxRows;
  const std::uint8_t* weight_row =
      weights + (static_cast<std::size_t>(expert) * out_rows + row) * row_stride;
  const int blocks = cols / 256;
  int i = 0;
  for (; i + 4 <= count; i += 4) {
    EngineDotWrite<QT, 4>(weight_row, q, scales, sums, cols, blocks, pair_slots, base,
                          i, y, y_stride, row);
  }
  if (i + 2 <= count) {
    EngineDotWrite<QT, 2>(weight_row, q, scales, sums, cols, blocks, pair_slots, base,
                          i, y, y_stride, row);
    i += 2;
  }
  for (; i < count; ++i) {
    EngineDotWrite<QT, 1>(weight_row, q, scales, sums, cols, blocks, pair_slots, base,
                          i, y, y_stride, row);
  }
}

// ---------------------------------------------------------------------------
// Tiled WMMA iu8 expert GEMM.
//
// gfx1151 wave32 form of v_wmma_i32_16x16x16_iu8: D = 8 int32/lane, A and B are
// v4i32 with the 16x16 int8 matrix packed into the low 8 bytes (2 dwords):
//   A: lane l -> 16-row tile row l/2,   k = 8*(l%2) + 0..7
//   B: lane l -> 16-col tile col l/2,   k = 8*(l%2) + 0..7
//   D: lane l -> row l/2,               col = 8*(l%2) + 0..7
// (`selftest` validates all three against a host reference.)
// ---------------------------------------------------------------------------
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i MmaIu8(const uint2& a, const uint2& b, const v8i& c) {
  v4i av;
  av[0] = static_cast<int>(a.x);
  av[1] = static_cast<int>(a.y);
  av[2] = 0;
  av[3] = 0;
  v4i bv;
  bv[0] = static_cast<int>(b.x);
  bv[1] = static_cast<int>(b.y);
  bv[2] = 0;
  bv[3] = 0;
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, av, false, bv, c, false);
}

constexpr int kTileDwords = 64;         // 256 int8 codes per 16-row weight tile
constexpr int kTileBytes = kTileDwords * 4;

/// LDS dword index of code position d (0..63) of tile row n: XOR swizzle at
/// 8-byte granularity, so a lane's mma load (2 adjacent dwords) stays adjacent
/// while the 32 lanes of one store instruction spread over all 32 banks.
__device__ __forceinline__ int Swzl(int n, int d) {
  const int s = (n & 15) * 2;
  const int mask = kTileDwords - 1;
  return (d ^ s) & mask;
}

/// Dequantise one 256-code block of one weight row into the LDS tile. Lane l
/// owns output column n = l/2 and half a = l%2 of the block's K range, i.e.
/// 128 codes = 32 dwords, written at tile dwords [32a, 32a+32).
/// GGUF K-quant blocks are 144/210 bytes and a Q6_K row is a multiple of 210, so
/// a block's fields are only guaranteed 2-byte aligned: every read below is a
/// plain 4-byte global load through a byte pointer (memcpy form, so no alignment
/// assumption), which the ISA serves for any address.
__device__ __forceinline__ std::uint32_t LoadU32(const std::uint8_t* p) {
  std::uint32_t value = 0;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

template <int QT>
__device__ __forceinline__ void StageTile(const std::uint8_t* block,
                                          std::uint32_t* tile, int n, int a) {
  const int swz = (n & 15) * 2;
  if constexpr (QT == kQ4K) {
    const auto* blocks = reinterpret_cast<const BlockQ4K*>(block);
    const std::uint8_t* packed = blocks->qs + 64 * a;
#pragma unroll
    for (int i = 0; i < 16; ++i) {           // qs dwords inside the lane's half
      const std::uint32_t word = LoadU32(packed + 4 * i);
      const int p = 2 * a + (i >> 3);        // Q4_K group pair
      const int d = 16 * p + (i & 7);
      tile[(d ^ swz) & (kTileDwords - 1)] = word & 0x0F0F0F0Fu;
      tile[((d + 8) ^ swz) & (kTileDwords - 1)] = (word >> 4) & 0x0F0F0F0Fu;
    }
  } else {
    const auto* blocks = reinterpret_cast<const BlockQ6K*>(block);
    const std::uint8_t* ql = blocks->ql + 64 * a;
    const std::uint8_t* qh = blocks->qh + 32 * a;
    std::uint32_t qlw[16];
    std::uint32_t qhw[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) qlw[i] = LoadU32(ql + 4 * i);
#pragma unroll
    for (int i = 0; i < 8; ++i) qhw[i] = LoadU32(qh + 4 * i);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int ql_shift = (s >> 1) * 4;
      const int qh_shift = 2 * s;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const std::uint32_t low = (qlw[(s & 1) * 8 + j] >> ql_shift) & 0x0F0F0F0Fu;
        const std::uint32_t high = (qhw[j] >> qh_shift) & 0x03030303u;
        const int d = 32 * a + 8 * s + j;
        tile[(d ^ swz) & (kTileDwords - 1)] = low | (high << 4);
      }
    }
  }
}

/// Float scale/min of group `g` of `block` for one weight row, read from the
/// (already L1-hot) block header.
template <int QT>
__device__ __forceinline__ void GroupScale(const std::uint8_t* block, int g,
                                           float& weight_scale, float& bias,
                                           int& codes_offset) {
  if constexpr (QT == kQ4K) {
    const auto* blocks = reinterpret_cast<const BlockQ4K*>(block);
    float sc = 0.0f;
    float m = 0.0f;
    Q4ScaleMin(g, blocks->scales, sc, m);
    weight_scale = HalfToFloat(blocks->d) * sc;
    bias = HalfToFloat(blocks->dmin) * m;
    codes_offset = 0;
  } else {
    const auto* blocks = reinterpret_cast<const BlockQ6K*>(block);
    weight_scale = HalfToFloat(blocks->d) * static_cast<float>(blocks->scales[g]);
    bias = 0.0f;
    codes_offset = 32;  // LDS holds the uncentred 0..63 code
  }
}

/// Y[bucket][row][n] = sum_k A[row][k] * W[expert][n][k], int8 x int8 -> int32
/// matrix cores with the engine dot's per-(block, group) float scaling.
/// Weights are addressed column (output row) major: W[expert][n][k].
/// MT = number of 16-row activation tiles (1 for buckets of <= 16 rows).
template <int QT, int MT>
__global__ void WmmaExpertGemmKernel(const std::uint8_t* weights,
                                     const std::int32_t* counts, int experts,
                                     int out_rows, int cols, int row_stride,
                                     const std::int8_t* q, const float* scales,
                                     const int* sums16, float* y, int y_stride) {
  constexpr int kBlockBytes = QT == kQ4K ? 144 : 210;
  __shared__ std::uint32_t lds[kWmmaWarps][2][16 * kTileDwords];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int expert = blockIdx.y;
  const int rows = min(counts[expert], kMaxRows);
  if (expert >= experts || rows <= 0) {
    return;
  }
  const int n0 = blockIdx.x * kWmmaColumns + warp * 16;
  if (n0 >= out_rows) {
    return;
  }
  const int n = n0 + (lane >> 1);
  const int half = lane & 1;
  const int kblocks = cols / 256;

  // Alertnate the two LDS buffers; every warp owns its pair, so no barrier is
  // needed, only the per-warp ordering the pipeline gives us (stage b+1 while
  // the matrix cores chew on b).
  std::uint32_t* tile[2] = {lds[warp][0], lds[warp][1]};
  const std::uint8_t* weight_row =
      weights + (static_cast<std::size_t>(expert) * out_rows + n) * row_stride;

  StageTile<QT>(weight_row, tile[0], n & 15, half);
  __syncwarp();

  v8i acc[MT];
  float accf[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    v8i zero;
#pragma unroll
    for (int j = 0; j < 8; ++j) zero[j] = 0;
    acc[mt] = zero;
#pragma unroll
    for (int j = 0; j < 8; ++j) accf[mt][j] = 0.0f;
  }

  int cur = 0;
  for (int b = 0; b < kblocks; ++b) {
    // Prefetch the next block into the other buffer.
    if (b + 1 < kblocks) {
      StageTile<QT>(weight_row + (b + 1) * kBlockBytes, tile[1 - cur], n & 15, half);
    }
    __syncwarp();
    const std::uint32_t* src = tile[cur];
    const std::uint8_t* block = weight_row + b * kBlockBytes;

    // Activation rows of this bucket are contiguous; row r < rows is real, the
    // rest were zeroed by the host so the 16-row tile pads with zeros.
    const std::uint8_t* a_row[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      a_row[mt] = reinterpret_cast<const std::uint8_t*>(
          q + (static_cast<std::size_t>(expert) * kMaxRows + mt * 16 + (lane >> 1)) *
                  cols);
    }
    // Per-lane activation scale and group sums for this block (row = lane/2).
    float act_scale[MT];
    const int* act_sums[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = expert * kMaxRows + mt * 16 + (lane >> 1);
      act_scale[mt] = scales[static_cast<std::size_t>(row) * kblocks + b];
      act_sums[mt] = sums16 + static_cast<std::size_t>(row) * (cols / 16) +
                     b * 16;
    }

    constexpr int kGroups = QT == kQ4K ? 8 : 16;
    constexpr int kSteps = QT == kQ4K ? 2 : 1;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      float weight_scale = 0.0f;
      float weight_bias = 0.0f;
      int codes_offset = 0;
      GroupScale<QT>(block, g, weight_scale, weight_bias, codes_offset);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        v8i zero;
#pragma unroll
        for (int j = 0; j < 8; ++j) zero[j] = 0;
        acc[mt] = zero;
      }
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        const int t = g * kSteps + st;
        const int d = 4 * t + 2 * half;
        uint2 bfrag;
        bfrag.x = src[(d ^ ((n & 15) * 2)) & (kTileDwords - 1)];
        bfrag.y = src[((d + 1) ^ ((n & 15) * 2)) & (kTileDwords - 1)];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint2 afrag =
              *reinterpret_cast<const uint2*>(a_row[mt] + 16 * t + 8 * half);
          acc[mt] = MmaIu8(afrag, bfrag, acc[mt]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // Q4_K: (d*sc*sum(code*q) - dmin*m*sum(q)) * actscale, group = 32 codes.
        // Q6_K: d*scales[g]*actscale*(sum(code*q) - 32*sum(q)), group = 16 codes.
        int group_sum = 0;
        if constexpr (QT == kQ4K) {
          group_sum = act_sums[mt][2 * g] + act_sums[mt][2 * g + 1];
        } else {
          group_sum = act_sums[mt][g];
        }
        const float coef = weight_scale * act_scale[mt];
        const float corr =
            (weight_bias + weight_scale * static_cast<float>(codes_offset)) *
            act_scale[mt] * static_cast<float>(group_sum);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          accf[mt][j] = fmaf(coef, static_cast<float>(acc[mt][j]), accf[mt][j]) - corr;
        }
      }
    }
    cur ^= 1;
  }

  // D: lane l holds row l/2, columns 8*(l%2)+0..7.
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int row = mt * 16 + (lane >> 1);
    if (row < rows) {
      float* dst = y + (static_cast<std::size_t>(expert) * kMaxRows + row) * y_stride +
                   n0 + 8 * half;
      *reinterpret_cast<float4*>(dst) = make_float4(accf[mt][0], accf[mt][1],
                                                    accf[mt][2], accf[mt][3]);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(
          accf[mt][4], accf[mt][5], accf[mt][6], accf[mt][7]);
    }
  }
}

// ---------------------------------------------------------------------------
// Fragment-layout selftest.
// ---------------------------------------------------------------------------
__global__ void LayoutKernel(const std::int8_t* a_bytes, const std::int8_t* b_bytes,
                             std::int32_t* d_out) {
  const int lane = threadIdx.x;
  uint2 a;
  uint2 b;
  std::memcpy(&a, a_bytes + lane * 8, 8);
  std::memcpy(&b, b_bytes + lane * 8, 8);
  v8i zero;
#pragma unroll
  for (int j = 0; j < 8; ++j) zero[j] = 0;
  const v8i r = MmaIu8(a, b, zero);
  for (int j = 0; j < 8; ++j) d_out[lane * 8 + j] = r[j];
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------
struct Matrix {
  const char* name;
  int quant;        // kQ4K / kQ6K
  int out_rows;     // N
  int cols;         // K
  int row_bytes;    // GGUF bytes per output row
  int row_stride;   // 16-byte padded, so every block field is 4-byte aligned
  int block_bytes;
};

int PaddedStride(int row_bytes) { return (row_bytes + 15) & ~15; }

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

void CheckHip(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

int RunSelftest() {
  std::printf("== WMMA fragment layout selftest (gfx1151, wave32) ==\n");
  std::vector<std::int8_t> a(32 * 8);
  std::vector<std::int8_t> b(32 * 8);
  std::vector<std::int32_t> d(32 * 8);
  std::int8_t* dev_a = nullptr;
  std::int8_t* dev_b = nullptr;
  std::int32_t* dev_d = nullptr;
  CheckHip(hipMalloc(&dev_a, a.size()), "malloc a");
  CheckHip(hipMalloc(&dev_b, b.size()), "malloc b");
  CheckHip(hipMalloc(&dev_d, d.size() * sizeof(std::int32_t)), "malloc d");

  const auto run = [&]() {
    CheckHip(hipMemcpy(dev_a, a.data(), a.size(), hipMemcpyHostToDevice), "copy a");
    CheckHip(hipMemcpy(dev_b, b.data(), b.size(), hipMemcpyHostToDevice), "copy b");
    LayoutKernel<<<1, 32>>>(dev_a, dev_b, dev_d);
    CheckHip(hipDeviceSynchronize(), "layout kernel");
    CheckHip(hipMemcpy(d.data(), dev_d, d.size() * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost),
             "copy d");
  };

  // Assumed A/B/D maps: lane l <-> (index l/2, 8 values starting at 8*(l%2)).
  const auto a_at = [&](int row, int k) { return (row * 2 + (k / 8)) * 8 + (k % 8); };

  int failures = 0;
  // 1. Uniform operands: every output must be 16.
  std::fill(a.begin(), a.end(), 1);
  std::fill(b.begin(), b.end(), 1);
  run();
  const int uniform = d[0];
  std::printf("uniform A=B=1        : D[0]=%d (expect 16)\n", uniform);
  failures += uniform != 16;

  // 2. A byte = lane index, B = 1: D row r sums the 16 A bytes feeding it.
  for (int l = 0; l < 32; ++l) {
    for (int j = 0; j < 8; ++j) a[l * 8 + j] = static_cast<std::int8_t>(l);
  }
  std::fill(b.begin(), b.end(), 1);
  run();
  // Row r is fed by lanes 2r and 2r+1, so D[r][*] = 8*2r + 8*(2r+1).
  std::printf("A lane-labelled      : D[0][*]=%d (expect 8), D[15][*]=%d (expect 488)\n",
              d[0], d[(15 * 2) * 8]);
  failures += d[0] != 8 || d[(15 * 2) * 8] != 488;

  // 3. Random int8 operands against the host reference under the assumed map.
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> code(-128, 127);
  int a_mat[16][16];
  int b_mat[16][16];
  for (int row = 0; row < 16; ++row) {
    for (int k = 0; k < 16; ++k) {
      a_mat[row][k] = code(rng);
      a[a_at(row, k)] = static_cast<std::int8_t>(a_mat[row][k]);
    }
  }
  for (int col = 0; col < 16; ++col) {
    for (int k = 0; k < 16; ++k) {
      b_mat[k][col] = code(rng);
      b[a_at(col, k)] = static_cast<std::int8_t>(b_mat[k][col]);
    }
  }
  run();
  double worst = 0.0;
  int worst_row = 0;
  int worst_col = 0;
  for (int row = 0; row < 16; ++row) {
    for (int col = 0; col < 16; ++col) {
      long long ref = 0;
      for (int k = 0; k < 16; ++k) {
        ref += static_cast<long long>(a_mat[row][k]) * b_mat[k][col];
      }
      const int got = d[(row * 2 + (col / 8)) * 8 + (col % 8)];
      const double err = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
      if (err > worst) {
        worst = err;
        worst_row = row;
        worst_col = col;
      }
    }
  }
  std::printf("random int8 A*B      : max |tiled-host| = %.0f at (%d,%d)\n", worst,
              worst_row, worst_col);
  failures += worst != 0.0;
  if (worst != 0.0) {
    std::printf("raw D dump (lane: 8 int32):\n");
    for (int l = 0; l < 32; ++l) {
      std::printf("  %2d:", l);
      for (int j = 0; j < 8; ++j) std::printf(" %6d", d[l * 8 + j]);
      std::printf("\n");
    }
  }
  hipFree(dev_a);
  hipFree(dev_b);
  hipFree(dev_d);
  std::printf("selftest: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

/// Quantise one activation row the way the engine does (Q8_K shape: one fp16
/// scale per 256 weights, int8 values, per-32-group integer sums).
void QuantizeRow(const std::vector<float>& x, int cols, std::int8_t* q, float* scales,
                 int* sums16) {
  const int blocks = cols / 256;
  for (int b = 0; b < blocks; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(x[b * 256 + i]));
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    scales[b] = scale;
    for (int g = 0; g < 16; ++g) {
      int total = 0;
      for (int i = 0; i < 16; ++i) {
        const float quantized = rintf(x[b * 256 + g * 16 + i] / scale);
        const float clipped = std::min(127.0f, std::max(-127.0f, quantized));
        q[b * 256 + g * 16 + i] = static_cast<std::int8_t>(clipped);
        total += static_cast<int>(clipped);
      }
      sums16[b * 16 + g] = total;
    }
  }
}

/// Host mirror of HalfToFloat (the device helper is __device__ only, as in
/// src/hip/kernels.hip).
float HostHalfToFloat(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits >> 15) << 31;
  const std::uint32_t exponent = (bits >> 10) & 0x1F;
  const std::uint32_t mantissa = bits & 0x3FF;
  std::uint32_t value = 0;
  if (exponent == 0) {
    value = sign;
  } else if (exponent == 0x1F) {
    value = sign | 0x7F800000u | (mantissa << 13);
  } else {
    value = sign | ((exponent + 112) << 23) | (mantissa << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &value, 4);
  return out;
}

/// Host mirror of Q4ScaleMin.
void HostQ4ScaleMin(int index, const std::uint8_t* packed, float& scale,
                    float& minimum) {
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

/// Exact double-precision value of the engine dot's mathematical form.
double ReferenceValue(const std::uint8_t* row, int cols, int quant,
                      const std::int8_t* q, const float* scales) {
  double total = 0.0;
  const int blocks = cols / 256;
  for (int b = 0; b < blocks; ++b) {
    const double act_scale = scales[b];
    double block_sum = 0.0;
    if (quant == kQ4K) {
      const auto* blocks_ptr = reinterpret_cast<const BlockQ4K*>(row) + b;
      const double d = HostHalfToFloat(blocks_ptr->d);
      const double dmin = HostHalfToFloat(blocks_ptr->dmin);
      for (int g = 0; g < 8; ++g) {
        float sc = 0.0f;
        float m = 0.0f;
        HostQ4ScaleMin(g, blocks_ptr->scales, sc, m);
        long long sum_qa = 0;
        long long sum_a = 0;
        for (int i = 0; i < 32; ++i) {
          const int index = g * 32 + i;
          const int nib = (blocks_ptr->qs[(g / 2) * 32 + (i % 32)] >>
                           ((g & 1) ? 4 : 0)) & 0x0F;
          const int a = q[b * 256 + index];
          sum_qa += nib * a;
          sum_a += a;
        }
        block_sum += d * sc * static_cast<double>(sum_qa) -
                     dmin * m * static_cast<double>(sum_a);
      }
    } else {
      const auto* blocks_ptr = reinterpret_cast<const BlockQ6K*>(row) + b;
      const double d = HostHalfToFloat(blocks_ptr->d);
      for (int g = 0; g < 16; ++g) {
        const int half = g / 8;
        const int segment = (g % 8) / 2;
        const int lane_base = (g * 16) % 32;
        long long total_codes = 0;
        long long sum_a = 0;
        for (int i = 0; i < 16; ++i) {
          const int lane = lane_base + i;
          const int low = (blocks_ptr->ql[half * 64 + (segment % 2) * 32 + lane] >>
                           ((segment / 2) * 4)) & 0x0F;
          const int high =
              (blocks_ptr->qh[half * 32 + lane] >> (segment * 2)) & 0x03;
          const int a = q[b * 256 + g * 16 + i];
          total_codes += ((high << 4) | low) * a;
          sum_a += a;
        }
        block_sum += d * static_cast<double>(blocks_ptr->scales[g]) *
                     static_cast<double>(total_codes - 32 * sum_a);
      }
    }
    total += block_sum * act_scale;
  }
  return total;
}

struct Buffers {
  std::uint8_t* weights = nullptr;
  std::int8_t* q = nullptr;
  float* scales = nullptr;
  int* sums16 = nullptr;
  std::int32_t* counts = nullptr;
  std::int32_t* pair_slots = nullptr;
  float* y_engine = nullptr;
  float* y_wmma = nullptr;
  std::size_t weight_bytes = 0;
};

struct Stats {
  double ms;
  double tops;
  double gbps;
};

Stats Measure(const std::function<void()>& launch, int reps, double macs,
              double bytes) {
  std::vector<double> times;
  launch();  // warm
  CheckHip(hipDeviceSynchronize(), "warm sync");
  for (int r = 0; r < reps; ++r) {
    hipEvent_t start;
    hipEvent_t stop;
    CheckHip(hipEventCreate(&start), "event");
    CheckHip(hipEventCreate(&stop), "event");
    CheckHip(hipEventRecord(start), "record");
    launch();
    CheckHip(hipEventRecord(stop), "record");
    CheckHip(hipEventSynchronize(stop), "sync");
    float ms = 0.0f;
    CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
    times.push_back(ms);
    hipEventDestroy(start);
    hipEventDestroy(stop);
  }
  const double ms = Median(times);
  return Stats{ms, 2.0 * macs / (ms * 1e9), bytes / (ms * 1e6)};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "selftest") {
    return RunSelftest();
  }
  const int experts = argc > 1 ? std::atoi(argv[1]) : 200;
  const std::string mode = argc > 2 ? argv[2] : "mix32";
  const int reps = argc > 3 ? std::atoi(argv[3]) : 5;

  const Matrix matrices[3] = {
      {"gate", kQ4K, 768, 2560, (2560 / 256) * 144, PaddedStride((2560 / 256) * 144),
       144},
      {"up", kQ6K, 768, 2560, (2560 / 256) * 210, PaddedStride((2560 / 256) * 210),
       210},
      {"down", kQ6K, 2560, 768, (768 / 256) * 210, PaddedStride((768 / 256) * 210),
       210},
  };

  std::printf("== Ling-3.2-air expert GEMM bench: %d buckets, mode %s, %d reps ==\n",
              experts, mode.c_str(), reps);
  std::printf("shapes (GGUF): gate Q4_K 768x2560 (1.106 MB/expert), up Q6_K 768x2560 "
              "(1.613 MB), down Q6_K 2560x768 (1.613 MB)\n");

  // Bucket row counts.
  std::vector<std::int32_t> counts(experts, 0);
  int row_mode = 0;  // 0 = per-bucket counts from `counts`, else uniform R
  int uniform_rows = 0;
  if (mode == "mix32" || mode == "mix256") {
    // chunk 32: 256 pairs over 502 buckets -> ~0.51 pairs/bucket, ~200 non-empty
    // buckets at 1.28 pairs each; chunk 256: 2048 pairs -> ~4 per non-empty
    // bucket. Both are modelled with the measured 1.28-pair mix (chunk 32) or a
    // uniform 4 (chunk 256).
    std::mt19937 rng(11);
    if (mode == "mix32") {
      for (int e = 0; e < experts; ++e) {
        counts[e] = (rng() % 100) < 72 ? 1 : 2;
      }
    } else {
      for (int e = 0; e < experts; ++e) counts[e] = 4;
    }
  } else {
    uniform_rows = std::atoi(mode.c_str());
    for (int e = 0; e < experts; ++e) counts[e] = uniform_rows;
  }
  const int max_rows = *std::max_element(counts.begin(), counts.end());

  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  for (const Matrix& m : matrices) {
    Buffers buf;
    const int blocks = m.cols / 256;
    buf.weight_bytes =
        static_cast<std::size_t>(experts) * m.out_rows * m.row_stride;
    CheckHip(hipMalloc(&buf.weights, buf.weight_bytes), "weights");
    CheckHip(hipMalloc(&buf.q, static_cast<std::size_t>(experts) * kMaxRows * m.cols),
             "q");
    CheckHip(hipMalloc(&buf.scales,
                       static_cast<std::size_t>(experts) * kMaxRows * blocks *
                           sizeof(float)),
             "scales");
    CheckHip(hipMalloc(&buf.sums16,
                       static_cast<std::size_t>(experts) * kMaxRows * (m.cols / 16) *
                           sizeof(int)),
             "sums");
    CheckHip(hipMalloc(&buf.counts, experts * sizeof(std::int32_t)), "counts");
    CheckHip(hipMalloc(&buf.pair_slots,
                       static_cast<std::size_t>(experts) * kMaxRows *
                           sizeof(std::int32_t)),
             "pair_slots");
    CheckHip(hipMalloc(&buf.y_engine,
                       static_cast<std::size_t>(experts) * kMaxRows * m.out_rows *
                           sizeof(float)),
             "y_engine");
    CheckHip(hipMalloc(&buf.y_wmma,
                       static_cast<std::size_t>(experts) * kMaxRows * m.out_rows *
                           sizeof(float)),
             "y_wmma");

    // Synthetic but format-valid weights: a cheap PRNG stream for the code
    // bytes, then the per-block half/scale fields overwritten with sane
    // magnitudes so both kernels see a realistic quant block.
    std::vector<std::uint8_t> host_weights(buf.weight_bytes, 0);
    {
      std::uint32_t state = 0x2468ACE1u;
      for (std::size_t i = 0; i + 4 <= buf.weight_bytes; i += 4) {
        state = state * 1664525u + 1013904223u;
        std::memcpy(&host_weights[i], &state, 4);
      }
      std::uniform_int_distribution<int> tiny(1, 40);
      for (std::size_t row_index = 0;
           row_index < static_cast<std::size_t>(experts) * m.out_rows; ++row_index) {
        std::size_t i = row_index * m.row_stride;
        for (int blk = 0; blk < m.row_bytes / m.block_bytes; ++blk,
                 i += m.block_bytes) {
          const __half d = __float2half(tiny(rng) * 1e-4f);
          if (m.quant == kQ4K) {
            auto* b = reinterpret_cast<BlockQ4K*>(&host_weights[i]);
            const __half dmin = __float2half(tiny(rng) * 1e-4f);
            std::memcpy(&b->d, &d, 2);
            std::memcpy(&b->dmin, &dmin, 2);
            for (int s = 0; s < 12; ++s) {
              b->scales[s] = static_cast<std::uint8_t>(byte_dist(rng));
            }
          } else {
            auto* b = reinterpret_cast<BlockQ6K*>(&host_weights[i]);
            std::memcpy(&b->d, &d, 2);
            for (int s = 0; s < 16; ++s) {
              b->scales[s] = static_cast<std::int8_t>(byte_dist(rng));
            }
          }
        }
      }
    }
    CheckHip(hipMemcpy(buf.weights, host_weights.data(), buf.weight_bytes,
                       hipMemcpyHostToDevice),
             "copy weights");

    std::vector<std::int8_t> host_q(static_cast<std::size_t>(experts) * kMaxRows * m.cols,
                                    0);
    std::vector<float> host_scales(
        static_cast<std::size_t>(experts) * kMaxRows * blocks, 0.0f);
    std::vector<int> host_sums(static_cast<std::size_t>(experts) * kMaxRows * (m.cols / 16),
                               0);
    std::vector<float> host_x(m.cols);
    std::uniform_real_distribution<float> act(-1.0f, 1.0f);
    std::vector<std::int32_t> host_slots(static_cast<std::size_t>(experts) * kMaxRows, 0);
    for (int e = 0; e < experts; ++e) {
      for (int r = 0; r < max_rows; ++r) {
        const int index = e * kMaxRows + r;
        host_slots[index] = index;
        if (r >= counts[e]) continue;  // padding rows stay zero
        for (int i = 0; i < m.cols; ++i) host_x[i] = act(rng);
        QuantizeRow(host_x, m.cols, &host_q[static_cast<std::size_t>(index) * m.cols],
                    &host_scales[static_cast<std::size_t>(index) * blocks],
                    &host_sums[static_cast<std::size_t>(index) * (m.cols / 16)]);
      }
    }
    CheckHip(hipMemcpy(buf.q, host_q.data(),
                       host_q.size() * sizeof(std::int8_t), hipMemcpyHostToDevice),
             "copy q");
    CheckHip(hipMemcpy(buf.scales, host_scales.data(),
                       host_scales.size() * sizeof(float), hipMemcpyHostToDevice),
             "copy scales");
    CheckHip(hipMemcpy(buf.sums16, host_sums.data(), host_sums.size() * sizeof(int),
                       hipMemcpyHostToDevice),
             "copy sums");
    CheckHip(hipMemcpy(buf.counts, counts.data(), experts * sizeof(std::int32_t),
                       hipMemcpyHostToDevice),
             "copy counts");
    CheckHip(hipMemcpy(buf.pair_slots, host_slots.data(),
                       host_slots.size() * sizeof(std::int32_t), hipMemcpyHostToDevice),
             "copy slots");

    const int n_chunks = (m.out_rows + 63) / 64;
    const int engine_y_stride = m.out_rows;
    double macs = 0.0;
    for (int e = 0; e < experts; ++e) {
      macs += static_cast<double>(counts[e]) * m.out_rows * m.cols;
    }

    const auto launch_engine = [&]() {
      dim3 grid(experts, (m.out_rows + (kThreads / 32) - 1) / (kThreads / 32));
      if (m.quant == kQ4K) {
        EngineDotKernel<kQ4K><<<grid, kThreads>>>(buf.weights, buf.counts,
                                                 buf.pair_slots, experts, m.out_rows,
                                                 m.cols, m.row_stride, buf.q, buf.scales,
                                                 buf.sums16, buf.y_engine,
                                                 engine_y_stride);
      } else {
        EngineDotKernel<kQ6K><<<grid, kThreads>>>(buf.weights, buf.counts,
                                                 buf.pair_slots, experts, m.out_rows,
                                                 m.cols, m.row_stride, buf.q, buf.scales,
                                                 buf.sums16, buf.y_engine,
                                                 engine_y_stride);
      }
    };
    const auto launch_wmma = [&]() {
      dim3 grid(n_chunks, experts);
      if (m.quant == kQ4K) {
        if (max_rows <= 16) {
          WmmaExpertGemmKernel<kQ4K, 1><<<grid, kThreads>>>(
              buf.weights, buf.counts, experts, m.out_rows, m.cols, m.row_stride, buf.q,
              buf.scales, buf.sums16, buf.y_wmma, m.out_rows);
        } else {
          WmmaExpertGemmKernel<kQ4K, 2><<<grid, kThreads>>>(
              buf.weights, buf.counts, experts, m.out_rows, m.cols, m.row_stride, buf.q,
              buf.scales, buf.sums16, buf.y_wmma, m.out_rows);
        }
      } else {
        if (max_rows <= 16) {
          WmmaExpertGemmKernel<kQ6K, 1><<<grid, kThreads>>>(
              buf.weights, buf.counts, experts, m.out_rows, m.cols, m.row_stride, buf.q,
              buf.scales, buf.sums16, buf.y_wmma, m.out_rows);
        } else {
          WmmaExpertGemmKernel<kQ6K, 2><<<grid, kThreads>>>(
              buf.weights, buf.counts, experts, m.out_rows, m.cols, m.row_stride, buf.q,
              buf.scales, buf.sums16, buf.y_wmma, m.out_rows);
        }
      }
    };

    const Stats engine = Measure(launch_engine, reps, macs, buf.weight_bytes);
    const Stats wmma = Measure(launch_wmma, reps, macs, buf.weight_bytes);

    // Numerical comparison: both against the exact double reference and each
    // other, over a sample of (row, n) pairs.
    CheckHip(hipMemset(buf.y_engine, 0,
                       static_cast<std::size_t>(experts) * kMaxRows * m.out_rows *
                           sizeof(float)),
             "memset engine");
    CheckHip(hipMemset(buf.y_wmma, 0,
                       static_cast<std::size_t>(experts) * kMaxRows * m.out_rows *
                           sizeof(float)),
             "memset wmma");
    launch_engine();
    launch_wmma();
    CheckHip(hipDeviceSynchronize(), "compare sync");
    std::vector<float> host_engine(
        static_cast<std::size_t>(experts) * kMaxRows * m.out_rows);
    std::vector<float> host_wmma(host_engine.size());
    CheckHip(hipMemcpy(host_engine.data(), buf.y_engine,
                       host_engine.size() * sizeof(float), hipMemcpyDeviceToHost),
             "copy engine y");
    CheckHip(hipMemcpy(host_wmma.data(), buf.y_wmma,
                       host_wmma.size() * sizeof(float), hipMemcpyDeviceToHost),
             "copy wmma y");

    double max_abs = 0.0;
    double max_rel = 0.0;
    double ref_vs_engine = 0.0;
    double ref_vs_wmma = 0.0;
    int samples = 0;
    const int sample_experts = std::min(experts, 4);
    for (int e = 0; e < sample_experts; ++e) {
      for (int r = 0; r < std::min(counts[e], 4); ++r) {
        for (int step = 0; step < 8; ++step) {
          const int n = (step * 97 + 13) % m.out_rows;
          const std::size_t index =
              static_cast<std::size_t>(e) * kMaxRows * m.out_rows +
              static_cast<std::size_t>(r) * m.out_rows + n;
          const int a_index = e * kMaxRows + r;
          const std::uint8_t* row =
              host_weights.data() +
              (static_cast<std::size_t>(e) * m.out_rows + n) * m.row_stride;
          const double ref = ReferenceValue(row, m.cols, m.quant,
                                            &host_q[static_cast<std::size_t>(a_index) *
                                                    m.cols],
                                            &host_scales[static_cast<std::size_t>(
                                                a_index) * blocks]);
          ref_vs_engine = std::max(ref_vs_engine, std::fabs(ref - host_engine[index]));
          ref_vs_wmma = std::max(ref_vs_wmma, std::fabs(ref - host_wmma[index]));
          const double diff = std::fabs(static_cast<double>(host_engine[index]) -
                                        static_cast<double>(host_wmma[index]));
          max_abs = std::max(max_abs, diff);
          const double denom = std::fabs(static_cast<double>(host_engine[index]));
          if (denom > 1e-3) max_rel = std::max(max_rel, diff / denom);
          ++samples;
        }
      }
    }

    std::printf("\n-- %s (%s, N=%d, K=%d, %.3f MB/expert) buckets=%d rows=%s --\n",
                m.name, m.quant == kQ4K ? "Q4_K" : "Q6_K", m.out_rows, m.cols,
                static_cast<double>(static_cast<std::size_t>(m.out_rows) *
                                    m.row_bytes) /
                    (1024.0 * 1024.0),
                experts, mode.c_str());
    std::printf("  engine dot : %8.3f ms  %6.2f TOPS  %6.1f GB/s\n", engine.ms,
                engine.tops, engine.gbps);
    std::printf("  wmma tiled : %8.3f ms  %6.2f TOPS  %6.1f GB/s   speedup %.2fx\n",
                wmma.ms, wmma.tops, wmma.gbps, engine.ms / wmma.ms);
    std::printf("  numerics   : max|engine-wmma| = %.3e, max rel = %.3e "
                "(%d samples); |ref-engine| = %.3e, |ref-wmma| = %.3e\n",
                max_abs, max_rel, samples, ref_vs_engine, ref_vs_wmma);

    hipFree(buf.weights);
    hipFree(buf.q);
    hipFree(buf.scales);
    hipFree(buf.sums16);
    hipFree(buf.counts);
    hipFree(buf.pair_slots);
    hipFree(buf.y_engine);
    hipFree(buf.y_wmma);
  }
  return 0;
}
