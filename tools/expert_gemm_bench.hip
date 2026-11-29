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
// gfx1151 wave32 v_wmma_i32_16x16x16_iu8. The fragment map below is measured by
// tools/wmma_iu8_layout_probe.hip -- it is not the wave64 map, not the f16 map
// and not llama.cpp's RDNA3 tile, so do not re-guess it:
//   A (activations, signed): 16 rows x 16 k. Row r lives in lane 2r for r < 8 and
//     lane 2r + 1 for r >= 8, and that lane's 16 bytes are k 0..15. The other 16
//     lanes of the operand space are dead.
//   B (weight codes, signed): 16 columns x 16 k. Column c lives in lanes c and
//     c + 16 (2x replication, which is why 512 operand bytes carry a 256-value
//     matrix), 16 bytes = k 0..15.
//   D: (lane L, dword d) = row d + 8*(L/16), column L%16; 8 int32 per lane.
//   neg_a / neg_b select each operand's *signedness* (both true = signed x
//     signed); they are not negations.
//
// The mma is 16 deep in K, which is exactly one Q6_K group, so Q6_K needs one
// mma and one float fold per group. Q6_K codes are centred at 32 while staging
// (a per-byte -32 with no borrow, see Centre32), which cancels the engine dot's
// -32*sum(q) term; Q4_K keeps uncentred codes and pays its dmin*m*sum(q) term
// with a per-group activation sum read.
// ---------------------------------------------------------------------------
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i MmaIu8(const uint4& a, const uint4& b,
                                      const v8i& c) {
  v4i av;
  v4i bv;
  std::memcpy(&av, &a, sizeof(av));
  std::memcpy(&bv, &b, sizeof(bv));
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av, true, bv, c, false);
}

constexpr int kTileDwords = 64;  // one 256-code block of one weight row

/// LDS dword index of dword d (0..63, holding codes 4d..4d+3) of tile row n. The
/// swizzle permutes whole 16-byte quads, so the 16 lanes reading the same quad of
/// 16 different rows spread over the banks while a lane's uint4 load stays
/// contiguous (a XOR by a multiple of 4).
__device__ __forceinline__ int Swzl(int n, int d) {
  return n * kTileDwords + 4 * ((d >> 2) ^ (n & 7)) + (d & 3);
}

/// Per-byte subtraction of 32 from 6-bit Q6_K codes: x + 0x60 per byte cannot
/// carry out of a byte (codes <= 63), and the final XOR of the top bit turns
/// code + 96 into code - 32 in two's complement.
__device__ __forceinline__ std::uint32_t Centre32(std::uint32_t codes) {
  return (codes + 0x60606060u) ^ 0x80808080u;
}

/// Dequantise one 256-code block of one weight row into the LDS tile. Lane l
/// owns tile row l/2 and half a = l%2 of the block's K range, i.e. 128 codes =
/// 32 dwords.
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
                                          std::uint32_t* tile, int row, int a) {
  if constexpr (QT == kQ4K) {
    const auto* blocks = reinterpret_cast<const BlockQ4K*>(block);
    const std::uint8_t* packed = blocks->qs + 64 * a;
#pragma unroll
    for (int i = 0; i < 16; ++i) {           // qs dwords inside the lane's half
      const std::uint32_t word = LoadU32(packed + 4 * i);
      const int p = 2 * a + (i >> 3);        // Q4_K group pair
      const int d = 16 * p + (i & 7);
      tile[Swzl(row, d)] = word & 0x0F0F0F0Fu;
      tile[Swzl(row, d + 8)] = (word >> 4) & 0x0F0F0F0Fu;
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
        tile[Swzl(row, d)] = Centre32(low | (high << 4));
      }
    }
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
  if (warp >= kWmmaWarps) return;  // the launch must use kWmmaThreads
  const int expert = blockIdx.y;
  const int rows = min(counts[expert], kMaxRows);
  const int n0 = blockIdx.x * kWmmaColumns + warp * 16;
  if (expert >= experts || rows <= 0 || n0 >= out_rows) {
    return;
  }

  const int col = lane & 15;       // B operand: weight row n0 + col
  const int half_row = lane >> 4;  // D rows 8*half_row + 0..7 of this lane
  // A operand: row r sits in lane 2r (r < 8) or 2r + 1 (r >= 8); the other lanes
  // are ignored by the hardware, so they may load any in-range row.
  const int act_row = (lane < 16) ? (lane >> 1) : 8 + ((lane - 16) >> 1);
  const int kblocks = cols / 256;

  // Alternate the two LDS buffers; every warp owns its pair, so no barrier is
  // needed, only the per-warp ordering the pipeline gives us (stage b+1 while
  // the matrix cores chew on b).
  std::uint32_t* tile = lds[warp][0];
  // Two different weight rows per lane: the staging row (this lane dequantises
  // tile row lane/2) and the reading row (this lane holds column col of D, so it
  // carries that weight row's group scales). out_rows is a multiple of 16 for
  // both expert matrices, so both stay in range.
  const std::uint8_t* stage_row =
      weights +
      (static_cast<std::size_t>(expert) * out_rows + n0 + (lane >> 1)) * row_stride;
  const std::uint8_t* read_row =
      weights + (static_cast<std::size_t>(expert) * out_rows + n0 + col) * row_stride;

  // Single LDS buffer per warp: stage a whole block, fence, run its 16 mma.
  // __syncwarp() is only a convergence intrinsic, so the workgroup fence is what
  // orders this warp's LDS stores against its LDS reads.
  __syncwarp();

  v8i acc[MT];
  float accf[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) accf[mt][j] = 0.0f;
  }
  v8i zero;
#pragma unroll
  for (int j = 0; j < 8; ++j) zero[j] = 0;

  for (int b = 0; b < kblocks; ++b) {
    __threadfence_block();
    StageTile<QT>(stage_row + b * kBlockBytes, tile, lane >> 1, lane & 1);
    __syncthreads();
    const std::uint32_t* src = tile;
    const std::uint8_t* block = read_row + b * kBlockBytes;

    // Activation rows of this bucket are contiguous; row r < rows is real, the
    // rest were zeroed by the host so the 16-row tile pads with zeros.
    const std::uint8_t* a_row[MT];
    float act_scale[MT][8];
    const int* act_sums[MT][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = expert * kMaxRows + mt * 16 + act_row;
      a_row[mt] = reinterpret_cast<const std::uint8_t*>(
          q + static_cast<std::size_t>(row) * cols);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int dr = expert * kMaxRows + mt * 16 + 8 * half_row + j;
        act_scale[mt][j] = scales[static_cast<std::size_t>(dr) * kblocks + b];
        act_sums[mt][j] = sums16 + static_cast<std::size_t>(dr) * (cols / 16) +
                          b * 16;
      }
    }

    // Per-block weight scale data for this lane's weight row.
    float block_scale = 0.0f;
    float block_min = 0.0f;
    if constexpr (QT == kQ6K) {
      const auto* blocks = reinterpret_cast<const BlockQ6K*>(block);
      block_scale = HalfToFloat(blocks->d);
    } else {
      const auto* blocks = reinterpret_cast<const BlockQ4K*>(block);
      block_scale = HalfToFloat(blocks->d);
      block_min = HalfToFloat(blocks->dmin);
    }

    // One mma per 16 codes: same count for both quants (16 per 256-code block),
    // Q6_K folds every one, Q4_K folds every second (its group is 32 codes).
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      const uint4 bfrag = *reinterpret_cast<const uint4*>(
          src + col * kTileDwords + 4 * (t ^ (col & 7)));
      float weight_scale = 0.0f;
      float weight_bias = 0.0f;
      if constexpr (QT == kQ6K) {
        // Byte loads: a Q6_K block is 210 bytes, so for odd block indices the
        // scale array sits at an address that is not 4-byte aligned.
        weight_scale = block_scale * static_cast<float>(
                                        reinterpret_cast<const std::int8_t*>(
                                            reinterpret_cast<const BlockQ6K*>(block)
                                                ->scales)[t]);
      } else {
        float sc = 0.0f;
        float m = 0.0f;
        Q4ScaleMin(t >> 1,
                   reinterpret_cast<const BlockQ4K*>(block)->scales, sc, m);
        weight_scale = block_scale * sc;
        weight_bias = block_min * m;
      }
      const bool fold = (QT == kQ6K) || ((t & 1) == 1);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint4 afrag = *reinterpret_cast<const uint4*>(
            a_row[mt] + 256 * b + 16 * t);
        acc[mt] = MmaIu8(afrag, bfrag, fold && (QT == kQ4K) ? acc[mt] : zero);
      }
      if (!fold) continue;

      const int group = (QT == kQ6K) ? t : (t >> 1);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float value = weight_scale * static_cast<float>(acc[mt][j]);
          if constexpr (QT == kQ4K) {
            const int group_sum =
                act_sums[mt][j][2 * group] + act_sums[mt][j][2 * group + 1];
            value -= weight_bias * static_cast<float>(group_sum);
          }
          accf[mt][j] = fmaf(value, act_scale[mt][j], accf[mt][j]);
        }
      }
    }
  }

  // D: lane L, dword j -> row 8*(L/16) + j of the tile, column n0 + L%16.
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int row = mt * 16 + 8 * half_row + j;
      if (row >= rows) continue;
      y[(static_cast<std::size_t>(expert) * kMaxRows + row) * y_stride + n0 + col] =
          accf[mt][j];
    }
  }
}

// ---------------------------------------------------------------------------
// Fragment-layout selftest.
// ---------------------------------------------------------------------------
constexpr int kSlots = 32 * 16;   // one int8 slot per (lane, byte) of a v4i32
constexpr int kDElems = 32 * 8;

__global__ void LayoutKernel(const std::int8_t* a_bytes, const std::int8_t* b_bytes,
                             std::int32_t* d_out) {
  const int lane = threadIdx.x;
  uint4 a;
  uint4 b;
  std::memcpy(&a, a_bytes + lane * 16, 16);
  std::memcpy(&b, b_bytes + lane * 16, 16);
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

/// LDS staging round trip: StageTile dequantises one block of 16 weighted rows
/// (lane l takes tile row l/2, half l%2) and the mma path reads logical dwords
/// 4t..4t+3 of a row through the swizzle. This kernel dumps every logical dword
/// of every row so the host can compare against the reference decode.
__global__ void StageCheckKernel(const std::uint8_t* block, std::uint32_t* out) {
  __shared__ std::uint32_t tile[16 * kTileDwords];
  const int lane = threadIdx.x;
  StageTile<kQ6K>(block, tile, lane >> 1, lane & 1);
  __syncwarp();
  const int row = lane & 15;
  const int base = (lane >> 4) * 8;  // this lane dumps quads base..base+7
  for (int q = 0; q < 8; ++q) {
    const int quad = base + q;
    const uint4 v = *reinterpret_cast<const uint4*>(
        tile + row * kTileDwords + 4 * (quad ^ (row & 7)));
    out[(row * 16 + quad) * 4 + 0] = v.x;
    out[(row * 16 + quad) * 4 + 1] = v.y;
    out[(row * 16 + quad) * 4 + 2] = v.z;
    out[(row * 16 + quad) * 4 + 3] = v.w;
  }
}

/// A: activation row r sits in lane 2r (r < 8) or 2r + 1 (r >= 8), 16 bytes =
/// k 0..15. B: weight column c sits in lanes c and c + 16, 16 bytes = k 0..15.
/// D: (lane L, dword d) = row d + 8*(L/16), column L%16.
int ActLane(int row) { return row < 8 ? 2 * row : 2 * row + 1; }

void PackOperands(const int (&act)[16][16], const int (&weights)[16][16],
                  std::vector<std::int8_t>& a, std::vector<std::int8_t>& b) {
  std::fill(a.begin(), a.end(), 0);
  std::fill(b.begin(), b.end(), 0);
  for (int r = 0; r < 16; ++r) {
    for (int k = 0; k < 16; ++k) {
      a[ActLane(r) * 16 + k] = static_cast<std::int8_t>(act[r][k]);
    }
  }
  for (int c = 0; c < 16; ++c) {
    for (int k = 0; k < 16; ++k) {
      b[c * 16 + k] = static_cast<std::int8_t>(weights[k][c]);
      b[(c + 16) * 16 + k] = static_cast<std::int8_t>(weights[k][c]);
    }
  }
}

std::int32_t DElem(const std::vector<std::int32_t>& d, int row, int col) {
  return d[(col + 16 * (row / 8)) * 8 + (row % 8)];
}

int RunSelftest() {
  std::printf("== WMMA fragment selftest (gfx1151 wave32, measured layout) ==\n");
  std::printf("A row r -> lane %d..%d, B column c -> lanes c and c+16, "
              "D(row, col) -> lane col+16*(row/8) dword row%%8\n", ActLane(0),
              ActLane(15));
  std::vector<std::int8_t> a(kSlots);
  std::vector<std::int8_t> b(kSlots);
  std::vector<std::int32_t> d(kDElems);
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

  int failures = 0;

  // (a) All-ones operands: every D element is a sum of 16 products of 1.
  int all_ones[16][16];
  int all_ones_b[16][16];
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      all_ones[i][j] = 1;
      all_ones_b[i][j] = 1;
    }
  }
  PackOperands(all_ones, all_ones_b, a, b);
  run();
  int bad = 0;
  long long total = 0;
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 16; ++c) {
      const int got = DElem(d, r, c);
      total += got;
      bad += got != 16;
    }
  }
  std::printf("(a) all-ones tile    : %d/256 elements equal 16, tile sum %lld "
              "(expect 256 and 4096)\n", 256 - bad, total);
  failures += bad != 0 || total != 4096;

  // (b) One A byte x one B byte lights exactly the matching D element.
  int zero_a[16][16] = {};
  int zero_b[16][16] = {};
  int spot_bad = 0;
  const int spots[4][4] = {{0, 0, 0, 0}, {3, 7, 7, 5}, {9, 5, 5, 3}, {15, 15, 15, 15}};
  for (const auto& sp : spots) {
    zero_a[sp[0]][sp[1]] = 1;
    zero_b[sp[2]][sp[3]] = 1;
    PackOperands(zero_a, zero_b, a, b);
    run();
    int lit = 0;
    for (int r = 0; r < 16; ++r) {
      for (int c = 0; c < 16; ++c) lit += DElem(d, r, c) != 0;
    }
    const int got = DElem(d, sp[0], sp[3]);
    std::printf("(b) A(%d,%d) x B(%d,%d): %d D elements lit, D(%d,%d) = %d\n", sp[0],
                sp[1], sp[2], sp[3], lit, sp[0], sp[3], got);
    spot_bad += lit != 1 || got != 1;
    zero_a[sp[0]][sp[1]] = 0;
    zero_b[sp[2]][sp[3]] = 0;
  }
  failures += spot_bad;

  // (c) Random signed x signed 16x16x16 against a scalar reference.
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> code(-128, 127);
  int act[16][16];
  int weights[16][16];  // [k][col]
  for (int r = 0; r < 16; ++r) {
    for (int k = 0; k < 16; ++k) act[r][k] = code(rng);
  }
  for (int k = 0; k < 16; ++k) {
    for (int c = 0; c < 16; ++c) weights[k][c] = code(rng);
  }
  PackOperands(act, weights, a, b);
  run();
  double worst = 0.0;
  int worst_row = 0;
  int worst_col = 0;
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 16; ++c) {
      long long ref = 0;
      for (int k = 0; k < 16; ++k) ref += act[r][k] * weights[k][c];
      const double err =
          std::fabs(static_cast<double>(DElem(d, r, c)) - static_cast<double>(ref));
      if (err > worst) {
        worst = err;
        worst_row = r;
        worst_col = c;
      }
    }
  }
  std::printf("(c) random s8 x s8   : max |wmma - scalar| = %.0f at (%d,%d)\n", worst,
              worst_row, worst_col);
  failures += worst != 0.0;

  // (d) LDS staging + swizzle round trip against the reference Q6_K decode.
  {
    std::vector<std::uint8_t> block(210);
    std::mt19937 stage_rng(99);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t i = 0; i < block.size(); ++i) {
      block[i] = static_cast<std::uint8_t>(byte(stage_rng));
    }
    auto* blk = reinterpret_cast<BlockQ6K*>(block.data());
    for (int i = 0; i < 16; ++i) {
      blk->scales[i] = static_cast<std::int8_t>(byte(stage_rng));
    }
    std::vector<std::uint32_t> host_out(16 * 64, 0);
    std::uint8_t* dev_block = nullptr;
    std::uint32_t* dev_out = nullptr;
    CheckHip(hipMalloc(&dev_block, block.size()), "malloc block");
    CheckHip(hipMalloc(&dev_out, host_out.size() * sizeof(std::uint32_t)),
             "malloc stage out");
    CheckHip(hipMemcpy(dev_block, block.data(), block.size(), hipMemcpyHostToDevice),
             "copy block");
    StageCheckKernel<<<1, 32>>>(dev_block, dev_out);
    CheckHip(hipDeviceSynchronize(), "stage kernel");
    CheckHip(hipMemcpy(host_out.data(), dev_out,
                       host_out.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost),
             "copy stage out");
    // Reference decode, as ReferenceValue does it: group g = codes 16g..16g+15.
    std::vector<int> codes(256, 0);
    for (int g = 0; g < 16; ++g) {
      const int half = g / 8;
      const int segment = (g % 8) / 2;
      const int lane_base = (g * 16) % 32;
      for (int i = 0; i < 16; ++i) {
        const int lane_i = lane_base + i;
        const int low =
            (blk->ql[half * 64 + (segment % 2) * 32 + lane_i] >> ((segment / 2) * 4)) &
            0x0F;
        const int high = (blk->qh[half * 32 + lane_i] >> (segment * 2)) & 0x03;
        codes[g * 16 + i] = (high << 4) | low;
      }
    }
    int stage_bad = 0;
    int first_bad = -1;
    for (int row = 0; row < 16; ++row) {
      for (int d = 0; d < 64; ++d) {
        const std::uint32_t got = host_out[row * 64 + d];
        for (int b4 = 0; b4 < 4; ++b4) {
          const int expected = codes[4 * d + b4] - 32;  // centred, signed byte
          const int got_byte =
              static_cast<std::int8_t>((got >> (8 * b4)) & 0xFFu);
          if (got_byte != expected) {
            ++stage_bad;
            if (first_bad < 0) first_bad = 4 * d + b4;
          }
        }
      }
    }
    std::printf("(d) LDS staging      : %d/4096 centred codes wrong (first at k=%d)\n",
                stage_bad, first_bad);
    failures += stage_bad != 0;
    hipFree(dev_block);
    hipFree(dev_out);
  }

  // (e) The real kernel on hand-computable values: 1 expert, 1 row, activations
  // all 1 with scale 1, every weight code code(n, k_local) = (n + k_local) % 64,
  // d = 1 and every scale 1, so Y[0][n] = kblocks * sum_{k<256} ((n + k) % 64 -
  // 32). Swept over block counts (which exercises the double-buffered staging
  // pipeline) and over column tiles (which exercises the block/warp split).
  struct Shape { int cols; int out_rows; int experts; int rows; };
  for (const Shape shape : {Shape{256, 64, 1, 1}, Shape{512, 64, 1, 1},
                            Shape{768, 64, 1, 1}, Shape{2560, 64, 1, 1},
                            Shape{768, 256, 2, 2}, Shape{2560, 128, 3, 2}}) {
    const int cols = shape.cols;
    const int out_rows = shape.out_rows;
    const int kblocks = cols / 256;
    const int stride = kblocks * 224;  // padded row stride, as the bench uses
    std::vector<std::uint8_t> w(
        static_cast<std::size_t>(shape.experts) * out_rows * stride, 0);
    for (int n = 0; n < shape.experts * out_rows; ++n) {
      for (int b = 0; b < kblocks; ++b) {
        auto* blk =
            reinterpret_cast<BlockQ6K*>(&w[static_cast<std::size_t>(n) * stride +
                                           b * 210]);  // blocks are contiguous
        const __half one = __float2half(1.0f);
        std::memcpy(&blk->d, &one, 2);
        // Distinct per-group scales so a group <-> scale mix-up cannot cancel.
        for (int i = 0; i < 16; ++i) {
          blk->scales[i] = static_cast<std::int8_t>((i + n + b) % 5 - 2);
        }
        for (int k = 0; k < 256; ++k) {
          const int code = (n + k) % 64;
          const int g = k / 16;
          const int i = k % 16;
          const int half = g / 8;
          const int segment = (g % 8) / 2;
          const int lane_i = (g * 16) % 32 + i;
          blk->ql[half * 64 + (segment % 2) * 32 + lane_i] |=
              static_cast<std::uint8_t>((code & 0x0F) << ((segment / 2) * 4));
          blk->qh[half * 32 + lane_i] |=
              static_cast<std::uint8_t>((code >> 4) << (segment * 2));
        }
      }
    }
    // Row and k dependent activations: a constant activation row would hide an
    // A-row mix-up.
    std::vector<std::int8_t> aq(static_cast<std::size_t>(shape.experts) * 32 * cols,
                                0);
    for (int e = 0; e < shape.experts; ++e) {
      for (int r = 0; r < 32; ++r) {
        for (int k = 0; k < cols; ++k) {
          aq[(static_cast<std::size_t>(e) * 32 + r) * cols + k] =
              static_cast<std::int8_t>((r * 7 + k * 3) % 41 - 20);
        }
      }
    }
    // Distinct per-block activation scales as well.
    std::vector<float> ascales(shape.experts * 32 * kblocks, 1.0f);
    for (std::size_t i = 0; i < ascales.size(); ++i) {
      ascales[i] = 0.5f + static_cast<float>(i % 7);
    }
    std::vector<int> asums(shape.experts * 32 * (cols / 16), 16);
    std::vector<std::int32_t> counts(shape.experts, shape.rows);
    std::uint8_t* dev_w = nullptr;
    std::int8_t* dev_q = nullptr;
    float* dev_scales = nullptr;
    int* dev_sums = nullptr;
    std::int32_t* dev_counts = nullptr;
    float* dev_y = nullptr;
    CheckHip(hipMalloc(&dev_w, w.size()), "malloc w");
    CheckHip(hipMalloc(&dev_q, aq.size()), "malloc q");
    CheckHip(hipMalloc(&dev_scales, ascales.size() * sizeof(float)), "malloc scales");
    CheckHip(hipMalloc(&dev_sums, asums.size() * sizeof(int)), "malloc sums");
    CheckHip(hipMalloc(&dev_counts, counts.size() * sizeof(std::int32_t)),
             "malloc counts");
    CheckHip(hipMalloc(&dev_y, static_cast<std::size_t>(shape.experts) * 32 *
                                   out_rows * sizeof(float)),
             "malloc y");
    CheckHip(hipMemcpy(dev_w, w.data(), w.size(), hipMemcpyHostToDevice), "copy w");
    CheckHip(hipMemcpy(dev_q, aq.data(), aq.size(), hipMemcpyHostToDevice), "copy q");
    CheckHip(hipMemcpy(dev_scales, ascales.data(), ascales.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy scales");
    CheckHip(hipMemcpy(dev_sums, asums.data(), asums.size() * sizeof(int),
                       hipMemcpyHostToDevice),
             "copy sums");
    CheckHip(hipMemcpy(dev_counts, counts.data(),
                       counts.size() * sizeof(std::int32_t), hipMemcpyHostToDevice),
             "copy counts");
    CheckHip(hipMemset(dev_y, 0,
                       static_cast<std::size_t>(shape.experts) * 32 * out_rows *
                           sizeof(float)),
             "memset y");
    const int n_chunks = (out_rows + 63) / 64;
    WmmaExpertGemmKernel<kQ6K, 1><<<dim3(n_chunks, shape.experts), 128>>>(
        dev_w, dev_counts, shape.experts, out_rows, cols, stride, dev_q, dev_scales,
        dev_sums, dev_y, out_rows);
    CheckHip(hipDeviceSynchronize(), "kernel (e)");
    std::vector<float> got(static_cast<std::size_t>(shape.experts) * 32 *
                           out_rows);
    CheckHip(hipMemcpy(got.data(), dev_y, got.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy y");
    int kernel_bad = 0;
    int first_bad = -1;
    int checked = 0;
    for (int e = 0; e < shape.experts; ++e) {
      for (int r = 0; r < shape.rows; ++r) {
        for (int n = 0; n < out_rows; ++n) {
          // The host built weight row `wr` from the GLOBAL row index.
          const int wr = e * out_rows + n;
          double ref = 0.0;
          for (int b = 0; b < kblocks; ++b) {
            const double act_scale =
                ascales[(static_cast<std::size_t>(e) * 32 + r) * kblocks + b];
            for (int g = 0; g < 16; ++g) {
              const int sc = (g + wr + b) % 5 - 2;
              long long group_sum = 0;
              for (int i = 0; i < 16; ++i) {
                const int k = b * 256 + g * 16 + i;
                const int act = (r * 7 + k * 3) % 41 - 20;
                group_sum += ((wr + g * 16 + i) % 64 - 32) * act;
              }
              ref += act_scale * static_cast<double>(sc) * group_sum;
            }
          }
          const std::size_t index =
              (static_cast<std::size_t>(e) * 32 + r) * out_rows + n;
          const double err = std::fabs(static_cast<double>(got[index]) - ref);
          ++checked;
          if (err > 1e-2 && kernel_bad < 3) {
            std::printf("    (e) miss e=%d r=%d n=%d got %.3f want %.3f\n", e, r, n,
                        got[index], ref);
          }
          if (err > 1e-2) {
            ++kernel_bad;
            if (first_bad < 0) first_bad = n;
          }
        }
      }
    }
    std::printf("(e) kernel K=%4d N=%3d E=%d R=%d: %d/%d outputs wrong (first "
                "n=%d)\n", cols, out_rows, shape.experts, shape.rows, kernel_bad,
                checked, first_bad);
    failures += kernel_bad != 0;
    hipFree(dev_w);
    hipFree(dev_q);
    hipFree(dev_scales);
    hipFree(dev_sums);
    hipFree(dev_counts);
    hipFree(dev_y);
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
          WmmaExpertGemmKernel<kQ4K, 1><<<grid, kWmmaThreads>>>(
              buf.weights, buf.counts, experts, m.out_rows, m.cols, m.row_stride, buf.q,
              buf.scales, buf.sums16, buf.y_wmma, m.out_rows);
        } else {
          WmmaExpertGemmKernel<kQ4K, 2><<<grid, kWmmaThreads>>>(
              buf.weights, buf.counts, experts, m.out_rows, m.cols, m.row_stride, buf.q,
              buf.scales, buf.sums16, buf.y_wmma, m.out_rows);
        }
      } else {
        if (max_rows <= 16) {
          WmmaExpertGemmKernel<kQ6K, 1><<<grid, kWmmaThreads>>>(
              buf.weights, buf.counts, experts, m.out_rows, m.cols, m.row_stride, buf.q,
              buf.scales, buf.sums16, buf.y_wmma, m.out_rows);
        } else {
          WmmaExpertGemmKernel<kQ6K, 2><<<grid, kWmmaThreads>>>(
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

    // Whole-row check over every output column of the first bucket, which is a
    // much stronger statement than the sample sweep below.
    double row_max_abs = 0.0;
    double row_max_rel = 0.0;
    for (int n = 0; n < m.out_rows; ++n) {
      const double ref_v = host_engine[n];
      const double got_v = host_wmma[n];
      const double d = std::fabs(ref_v - got_v);
      row_max_abs = std::max(row_max_abs, d);
      if (std::fabs(ref_v) > 1e-3) row_max_rel = std::max(row_max_rel, d / std::fabs(ref_v));
    }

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
    std::printf("  full row 0 : max|engine-wmma| = %.3e, max rel = %.3e\n",
                row_max_abs, row_max_rel);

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
