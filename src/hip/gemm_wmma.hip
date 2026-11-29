// Dense chunk GEMM on the tiled int8 path (LING3_GEMM_WMMA).
//
// Y[token][n] = sum_k A[token][k] * W[n][k], with A the chunk's prepared int8
// activations and W one Q8_0/Q4_K/Q5_K/Q6_K row per output unit. A is prepared
// the way the batching GEMM prepares it: one int8 value and one scale per
// 256-value block for the K-quants (plus one integer sum per 32-value group,
// which their `dmin*m*sum(a)` term needs) and per 32 values for Q8_0.
//
// Included by src/hip/kernels.hip and by tools/gemm_bench.hip, so the bench
// compiles this kernel rather than a copy. The includer supplies the GGUF block
// layouts, the prepared-activation buffers below (`g_gemm_q`, `g_gemm_s`,
// `g_gemm_s32`, `g_gemm_sum`, which are device globals: a host cannot take their
// address) and src/hip/wmma_iu8.hip (the fragment map and the LDS staging) first.
//
// One warp owns 16 output columns and 32 activation rows -- the width the
// prepared-activation buffers hold -- so a staged weight tile feeds two 16-row
// MMAs and a weight block is read once per 32 tokens. A warp, not a block, per
// column tile: at the dense projections' widths a 64-column block leaves only
// rows/64 blocks, one wave of blocks on 40 CUs, and the staging then runs at 91
// GB/s instead of the 150-220 the same tile reaches with the expert grid's
// parallelism. The arithmetic is the prepared dot's: int32 accumulation per
// (256-code block, 32-code group) with the per-block/per-group float scales
// applied after it, never inside the integer sum.
#pragma once

constexpr int kGemmWmmaRows = 2 * kTileRows;  // activation rows per block

template <int QT>
__global__ void GemmVwmmaKernel(const std::uint8_t* weights, float* y, int rows,
                                int cols, int row_bytes, int batch, int y_stride) {
  constexpr int kBytes = QT == kQ4K   ? sizeof(BlockQ4K)
                         : QT == kQ5K ? sizeof(BlockQ5K)
                         : QT == kQ8_0 ? 8 * sizeof(BlockQ8_0)  // one 256-code group
                                       : sizeof(BlockQ6K);
  // Q6_K's group is 16 codes, so every mma folds; the others fold every second
  // one and carry the first half's integer accumulation into the second mma, so
  // the folded integer is the exact 32-code sum.
  constexpr bool kPairFold = QT != kQ6K;
  constexpr bool kMinTerm = QT == kQ4K || QT == kQ5K;
  __shared__ std::uint32_t lds[kTileRows * kTileDwords];

  const int lane = threadIdx.x;
  const int col = lane & 15;       // B operand: weight row n0 + col
  const int half_row = lane >> 4;  // D rows 8*half_row + 0..7 of this lane
  // A operand: row r sits in lane 2r (r < 8) or 2r + 1 (r >= 8); the other lanes
  // are ignored by the hardware, so they may load any in-range row.
  const int act_row = (lane < 16) ? (lane >> 1) : 8 + ((lane - 16) >> 1);
  const int n0 = blockIdx.x * kTileRows;
  const bool lane_active = n0 < rows;
  const int n_base = lane_active ? n0 : 0;
  const int m0 = blockIdx.y * kGemmWmmaRows;
  const int kblocks = cols / 256;
  // The prepared buffers are the batching GEMM's, so their row strides are the
  // buffer's, not the matrix's.
  const int scale_stride = kPreparedCols / 256;  // per-256-block scales
  const int group_stride = kPreparedCols / 32;   // per-32 sums and Q8_0 scales

  // This lane's A fragment row per 16-row tile, and the activation row behind
  // each of its D elements. A tail tile clamps instead of reading past the
  // prepared buffer and the clamped results are simply not stored.
  const int act_tok0 = m0 + act_row < batch ? m0 + act_row : batch - 1;
  const int act_tok1 = m0 + kTileRows + act_row < batch ? m0 + kTileRows + act_row
                                                        : batch - 1;
  // The prepared values are kPreparedCols apart, not `cols`: one buffer serves
  // every projection width.
  const std::uint8_t* const a_rows[2] = {
      reinterpret_cast<const std::uint8_t*>(g_gemm_q) + act_tok0 * kPreparedCols,
      reinterpret_cast<const std::uint8_t*>(g_gemm_q) + act_tok1 * kPreparedCols};
  int d_index[2][8];  // clamped activation row of (tile, dword)
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int token = m0 + kTileRows * mt + 8 * half_row + j;
      d_index[mt][j] = token < batch ? token : batch - 1;
    }
  }

  // Two weight rows per lane: the staging row (this lane dequantises tile row
  // lane/2) and the reading row (this lane holds column col of D, so it carries
  // that weight row's block scales).
  const int stage_n = n_base + (lane >> 1) < rows ? n_base + (lane >> 1) : rows - 1;
  const int read_n = n_base + col < rows ? n_base + col : rows - 1;
  const std::uint8_t* const stage_row =
      weights + static_cast<std::size_t>(stage_n) * row_bytes;
  const std::uint8_t* const read_row =
      weights + static_cast<std::size_t>(read_n) * row_bytes;
  std::uint32_t* tile = lds;

  float accf[2][8];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) accf[mt][j] = 0.0f;
  }
  v8i zero;
#pragma unroll
  for (int j = 0; j < 8; ++j) zero[j] = 0;

  for (int b = 0; b < kblocks; ++b) {
    __threadfence_block();
    StageTile<QT>(stage_row + b * kBytes, tile, lane >> 1, lane & 1);
    __syncthreads();
    const std::uint32_t* src = tile;
    const std::uint8_t* block = read_row + b * kBytes;

    // Per-block weight scale data for this lane's weight row.
    float block_scale = 0.0f;
    float block_min = 0.0f;
    if constexpr (QT == kQ6K) {
      block_scale = HalfToFloat(reinterpret_cast<const BlockQ6K*>(block)->d);
    } else if constexpr (QT != kQ8_0) {
      block_scale = HalfToFloat(reinterpret_cast<const BlockQ4K*>(block)->d);
      if constexpr (QT == kQ5K) {
        block_min = HalfToFloat(reinterpret_cast<const BlockQ5K*>(block)->dmin);
      } else {
        block_min = HalfToFloat(reinterpret_cast<const BlockQ4K*>(block)->dmin);
      }
    }

    // One 16-row tile at a time: each reads the same staged weight block, so the
    // staging cost is shared and only the mma and the fold repeat.
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      float act_scale[8];
      if constexpr (QT != kQ8_0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          act_scale[j] =
              g_gemm_s[static_cast<std::size_t>(d_index[mt][j]) * scale_stride + b];
        }
      }
      v8i prev = zero;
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
        } else if constexpr (QT == kQ8_0) {
          // One Q8_0 block per 32 codes, i.e. per pair of mmas: its own d and its
          // own activation scale, so the pair is folded like a K-quant group.
          if ((t & 1) == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              act_scale[j] =
                  g_gemm_s32[static_cast<std::size_t>(d_index[mt][j]) * group_stride +
                             8 * b + (t >> 1)];
            }
          }
          weight_scale =
              HalfToFloat((reinterpret_cast<const BlockQ8_0*>(block) + (t >> 1))->d);
        } else {
          float sc = 0.0f;
          float m = 0.0f;
          Q4ScaleMin(t >> 1,
                     QT == kQ4K ? reinterpret_cast<const BlockQ4K*>(block)->scales
                                : reinterpret_cast<const BlockQ5K*>(block)->scales,
                     sc, m);
          weight_scale = block_scale * sc;
          weight_bias = block_min * m;
        }
        const uint4 afrag = *reinterpret_cast<const uint4*>(
            a_rows[mt] + 256 * b + 16 * t);
        v8i acc;
        if constexpr (kPairFold) {
          acc = MmaIu8(afrag, bfrag, (t & 1) != 0 ? prev : zero);
          prev = acc;
        } else {
          acc = MmaIu8(afrag, bfrag, zero);
        }
        if constexpr (kPairFold) {
          if ((t & 1) == 0) continue;
        }
        const int group = (QT == kQ6K) ? t : (t >> 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float value = weight_scale * static_cast<float>(acc[j]);
          if constexpr (kMinTerm) {
            value -= weight_bias * static_cast<float>(
                                        g_gemm_sum[static_cast<std::size_t>(
                                                       d_index[mt][j]) *
                                                       group_stride +
                                                   b * 8 + group]);
          }
          accf[mt][j] = fmaf(value, act_scale[j], accf[mt][j]);
        }
      }
    }
  }

  if (!lane_active || n0 + col >= rows) return;
  // D: lane L, dword j -> row 8*(L/16) + j of the tile, column n0 + L%16.
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int token = m0 + kTileRows * mt + 8 * half_row + j;
      if (token >= batch) continue;
      y[static_cast<std::size_t>(token) * y_stride + n0 + col] = accf[mt][j];
    }
  }
}
