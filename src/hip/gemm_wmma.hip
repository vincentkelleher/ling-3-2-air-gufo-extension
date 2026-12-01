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
                                int cols, int row_bytes, int batch, int y_stride,
                                int prepared_row) {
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
  // every projection width. `prepared_row` is the buffer row of this launch's first
  // activation row -- a whole norm's quantisation is shared, so the tile reads its own
  // window of it -- and is 0 when this launch quantised its own tile.
  const std::uint8_t* const a_rows[2] = {
      reinterpret_cast<const std::uint8_t*>(g_gemm_q) +
          (prepared_row + act_tok0) * kPreparedCols,
      reinterpret_cast<const std::uint8_t*>(g_gemm_q) +
          (prepared_row + act_tok1) * kPreparedCols};
  int d_index[2][8];  // clamped prepared row of (tile, dword)
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int token = m0 + kTileRows * mt + 8 * half_row + j;
      d_index[mt][j] = prepared_row + (token < batch ? token : batch - 1);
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

// ---------------------------------------------------------------------------
// 2D block tile: one block owns kTile2dCols output columns and both 16-row tiles
// of the 32 prepared activation rows, and each warp owns 16 of those columns.
// The weight tile (kTile2dCols rows x one 256-code K-block) and the activation
// tile (32 rows x one 256-code K-block) are staged in LDS once per K-block and
// read by every warp of the block, so the block's column count -- not the number
// of warps per column -- sets the grid, and the next K-block's staging runs while
// the current one's MMAs do (`kDb`, double buffered).
constexpr int kTile2dWarps = 4;
constexpr int kTile2dThreads = kTile2dWarps * 32;
constexpr int kTile2dCols = kTile2dWarps * kTileRows;  // 64 output columns

template <int QT, bool kDb>
__global__ void GemmTile2dKernel(const std::uint8_t* weights, float* y, int rows,
                                 int cols, int row_bytes, int batch, int y_stride) {
  constexpr int kBytes = QT == kQ4K   ? sizeof(BlockQ4K)
                         : QT == kQ5K ? sizeof(BlockQ5K)
                         : QT == kQ8_0 ? 8 * sizeof(BlockQ8_0)  // one 256-code group
                                       : sizeof(BlockQ6K);
  constexpr bool kPairFold = QT != kQ6K;
  constexpr bool kMinTerm = QT == kQ4K || QT == kQ5K;
  constexpr int kBufs = kDb ? 2 : 1;
  __shared__ std::uint32_t lds_w[kBufs][kTile2dCols * kTileDwords];
  __shared__ std::uint32_t lds_a[kBufs][kGemmWmmaRows * kTileDwords];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col = lane & 15;       // B operand: weight row n0 + 16*warp + col
  const int half_row = lane >> 4;  // D rows 8*half_row + 0..7 of a 16-row tile
  const int act_row = (lane < 16) ? (lane >> 1) : 8 + ((lane - 16) >> 1);
  const int n0 = blockIdx.x * kTile2dCols;
  const int m0 = blockIdx.y * kGemmWmmaRows;
  const int kblocks = cols / 256;
  const int scale_stride = kPreparedCols / 256;  // per-256-block scales
  const int group_stride = kPreparedCols / 32;   // per-32 sums and Q8_0 scales

  // The lane's weight tile row (its output column inside the block) and, for the
  // staging, the weight row it dequantises. A tail tile clamps instead of reading
  // past the matrix.
  const int w_tile_row = kTileRows * warp + col;
  const int stage_n = n0 + (tid >> 1) < rows ? n0 + (tid >> 1) : rows - 1;
  const int read_n = n0 + w_tile_row < rows ? n0 + w_tile_row : rows - 1;
  const std::uint8_t* const stage_row =
      weights + static_cast<std::size_t>(stage_n) * row_bytes;
  const std::uint8_t* const read_row =
      weights + static_cast<std::size_t>(read_n) * row_bytes;

  // This lane's A fragment row inside each 16-row tile, and the activation row
  // behind each of its D elements. The staged activation tile holds rows
  // m0..m0+31, so the fragment row is clamped into it.
  int a_tile[2];
  int d_index[2][8];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int token = m0 + kTileRows * mt + act_row;
    a_tile[mt] = (token < batch ? token : batch - 1) - m0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int t = m0 + kTileRows * mt + 8 * half_row + j;
      d_index[mt][j] = t < batch ? t : batch - 1;
    }
  }

  // Stage one 256-code K-block of the block's weight tile and of the activation
  // tile. The weight staging keeps StageTile's contract (thread -> tile row
  // tid/2, half tid%2), so four warps cover kTile2dCols = 64 rows; the activation
  // copy walks the same swizzle the fragment read uses.
  const auto stage = [&](int buf, int b) {
    if (tid < kTile2dCols * 2) {
      StageTile<QT>(stage_row + b * kBytes, lds_w[buf], tid >> 1, tid & 1);
    }
    std::uint32_t* tile = lds_a[buf];
#pragma unroll
    for (int i = tid; i < kGemmWmmaRows * 16; i += kTile2dThreads) {
      const int row = i >> 4;   // activation row of the tile
      const int quad = i & 15;  // 16-byte quad inside the 256-code block
      const int token = m0 + row < batch ? m0 + row : batch - 1;
      const uint4 v = *reinterpret_cast<const uint4*>(
          g_gemm_q + static_cast<std::size_t>(token) * kPreparedCols + 256 * b +
          16 * quad);
      *reinterpret_cast<uint4*>(tile + Swzl(row, 4 * quad)) = v;
    }
  };

  float accf[2][8];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) accf[mt][j] = 0.0f;
  }
  v8i zero;
#pragma unroll
  for (int j = 0; j < 8; ++j) zero[j] = 0;

  stage(0, 0);
  __syncthreads();
  for (int b = 0; b < kblocks; ++b) {
    const int cur = kDb ? (b & 1) : 0;
    // The other buffer was last read in the previous iteration, which the barrier
    // at the end of it closes, so this staging may start before the MMAs below.
    if (kDb && b + 1 < kblocks) stage(cur ^ 1, b + 1);
    const std::uint32_t* const src = lds_w[cur];
    const std::uint32_t* const atile = lds_a[cur];
    const std::uint8_t* const block = read_row + b * kBytes;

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
            src + Swzl(w_tile_row, 4 * t));
        const uint4 afrag = *reinterpret_cast<const uint4*>(
            atile + Swzl(a_tile[mt], 4 * t));
        float weight_scale = 0.0f;
        float weight_bias = 0.0f;
        if constexpr (QT == kQ6K) {
          weight_scale = block_scale * static_cast<float>(
                                          reinterpret_cast<const std::int8_t*>(
                                              reinterpret_cast<const BlockQ6K*>(block)
                                                  ->scales)[t]);
        } else if constexpr (QT == kQ8_0) {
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
    __syncthreads();
    if (!kDb && b + 1 < kblocks) {
      stage(0, b + 1);
      __syncthreads();
    }
  }

  if (n0 + w_tile_row >= rows) return;
  // D: lane L, dword j -> row 8*(L/16) + j of the tile, column n0 + 16*warp + L%16.
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int token = m0 + kTileRows * mt + 8 * half_row + j;
      if (token >= batch) continue;
      y[static_cast<std::size_t>(token) * y_stride + n0 + w_tile_row] = accf[mt][j];
    }
  }
}

// ---------------------------------------------------------------------------
// Multi-slice tile (LING3_GEMM_128 for kGemm128RowTiles = 8, LING3_GEMM_256 for 16):
// one block owns kTileCols output columns and a whole kRowTiles*16-row activation
// tile, and stages the block's weight rows for one 256-code K-block in LDS once per
// tile. Every warp then loops its share of the tile's 16-row MMA slices over that one
// staged weight tile, so a weight block is read once per tile instead of once per 32
// tokens -- the traffic per tile falls as the slice count rises with the tile's LDS
// footprint unchanged in kind (256 bytes per staged weight row, so 4 KB for 16 rows
// and 8 KB for 32 against the one-warp tile's 4 KB for 16).
//
// The weight tile is the thing that must be shared: the activation slice for a
// 16-row MMA is streamed from global (L2) per fragment, as in the one-warp tile,
// and every warp of the block reads the same fragments, so L1 serves the block.
//
// How the slices are spread decides the accumulator count, and the accumulator count
// decides everything else: a lane holds 8 floats per 16x16 tile, so a block of
// `kGroups * kWarpsPerGroup` warps covering `kRowTiles` slices needs
// 8 * kRowTiles / (kWarpsPerGroup * kPasses) floats per lane. 32 floats (four slices)
// fits; 64 (eight slices per warp) spills (measured: VGPR 192, scratch 1 104 bytes).
// The tile is therefore parametrised by five counts and the shipped values are the
// measured winners (tools/gemm_bench.hip, GEMM_BENCH_128=1 with GEMM_BENCH_128_TILE):
//   kGroups        16-column groups per block, i.e. kGroups*16 columns;
//   kWarpsPerGroup warps per group, so the slices are split that many ways (and as
//                  many threads share one staged row-half, which keeps the staging
//                  time flat as the block grows);
//   kPasses        extra split that sweeps K once per pass instead of using warps:
//                  it keeps the warp count but stages every weight block once per
//                  pass, so it saves nothing on traffic;
//   kRowTiles      16-row MMA slices per tile, i.e. the tile's activation rows/16;
//   kMinBlocks     the `__launch_bounds__` occupancy hint. The hint is what actually
//                  removes the spill's cost: free to choose, the four-slice 128-row
//                  tile still compiles to 192 VGPRs with 588 bytes of scratch and
//                  runs 1.5-2.0x slower than with the hint, which spends 256 VGPRs,
//                  spills 172 bytes and hides them. Asking for eight blocks per CU
//                  falls back to the 192/588 allocation.
constexpr int kGemm128Groups = 2;          // 16-column groups per block
constexpr int kGemm128WarpsPerGroup = 4;   // warps per group: two slices each
constexpr int kGemm128Passes = 1;
constexpr int kGemm128RowTiles = 8;        // 16-row slices per tile -> 128 rows
constexpr int kGemm128MinBlocks = 4;

// The 256-row tile: the same 32-column block and 8 KB weight tile as the 128-row one,
// but sixteen slices instead of eight, so each weight block is read once per 256 tokens.
// Sixteen slices over four live slices per lane needs four warps per group (eight warps,
// 256 threads) rather than two: the alternative -- two warps and two sequential 4-slice
// groups -- re-stages every weight block for the second group and keeps the 128-row
// tile's traffic. Half the threads so the register budget per lane is halved, so the
// launch-bounds hint asks for two blocks per CU instead of four.
constexpr int kGemm256Groups = 2;          // 16-column groups per block
constexpr int kGemm256WarpsPerGroup = 8;   // warps per group: two slices each
constexpr int kGemm256Passes = 1;
constexpr int kGemm256RowTiles = 16;       // 16-row slices per tile -> 256 rows
constexpr int kGemm256MinBlocks = 2;

// The dense Q8_0 weights also exist in D1's structure-of-arrays copy (`RepackQ8_0SoaKernel`:
// every block's fp16 scale in one array and every block's 32 codes at a 32-byte stride).
// That layout is already the B fragment's: 16 consecutive codes of a row are one 16-byte
// aligned quad, so `kPreswz` reads the fragment straight out of global memory (L1, shared
// by the two warps of a group) and the per-32 scale out of the separate array, and the
// kernel then stages nothing, takes no barrier and spends no register on the unpack. The
// arithmetic is unchanged -- same codes, same scale bits, same fold -- so the two paths
// produce the same values.
template <int QT, bool kPreswz, int kGroups = kGemm128Groups,
          int kWarpsPerGroup = kGemm128WarpsPerGroup, int kPasses = kGemm128Passes,
          int kRowTiles = kGemm128RowTiles, int kMinBlocks = kGemm128MinBlocks>
__global__ void __launch_bounds__(kWarpsPerGroup * kGroups * 32, kMinBlocks)
    GemmVwmmaTileKernel(const std::uint8_t* weights, const std::int8_t* codes,
                                   const std::uint16_t* scales, float* y, int rows,
                                   int cols, int row_bytes, int batch, int y_stride,
                                   int prepared_row) {
  static_assert(!kPreswz || QT == kQ8_0, "only the Q8_0 tensors are repacked");
  constexpr int kBytes = QT == kQ4K   ? sizeof(BlockQ4K)
                         : QT == kQ5K ? sizeof(BlockQ5K)
                         : QT == kQ8_0 ? 8 * sizeof(BlockQ8_0)  // one 256-code group
                                       : sizeof(BlockQ6K);
  constexpr bool kPairFold = QT != kQ6K;
  constexpr bool kMinTerm = QT == kQ4K || QT == kQ5K;
  constexpr int kTileCols = kGroups * kTileRows;  // output columns per block
  constexpr int kSlices = kRowTiles;
  constexpr int kSlicesPerWarp = kSlices / (kWarpsPerGroup * kPasses);
  constexpr int kRows = kRowTiles * kTileRows;    // activation rows per tile
  constexpr int kBlockThreads = kGroups * kWarpsPerGroup * 32;
  // One staging unit is 16 of a row-half's 32 dwords, so a staged tile of kTileCols
  // rows is kTileCols*4 units: exactly one per thread for the 128-row tile's four
  // warps, and a two-step loop for the 256-row tile's eight.
  constexpr int kStageUnits = kTileCols * 4;
  static_assert(kRows <= kGemmPreparedRows, "one tile per prepared-row batch");
  __shared__ std::uint32_t lds[kPreswz ? 1 : kTileCols * kTileDwords];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int col = lane & 15;       // B operand: weight row n0 + 16*group + col
  const int half_row = lane >> 4;  // D rows 8*half_row + 0..7 of a 16-row slice
  // A operand: row r sits in lane 2r (r < 8) or 2r + 1 (r >= 8), k = byte index.
  const int act_row = (lane < 16) ? (lane >> 1) : 8 + ((lane - 16) >> 1);
  // This warp's 16 output columns and its share of the tile's slices.
  const int group = (tid >> 5) / kWarpsPerGroup;
  const int shard = (tid >> 5) % kWarpsPerGroup;
  const int n0 = blockIdx.x * kTileCols;
  const int m0 = blockIdx.y * kRows;
  const int kblocks = cols / 256;
  const int scale_stride = kPreparedCols / 256;  // per-256-block scales
  const int group_stride = kPreparedCols / 32;   // per-32 sums and Q8_0 scales

  // Two weight rows per lane: the staging row (a staging unit of the tile's weight
  // block, walked below) and the reading row (this lane holds column col of D, so it
  // carries that weight row's block scales). Tail tiles clamp instead of reading past
  // the matrix.
  const int w_tile_row = kTileRows * group + col;
  const int read_n = n0 + w_tile_row < rows ? n0 + w_tile_row : rows - 1;
  const std::uint8_t* const read_row =
      weights + static_cast<std::size_t>(read_n) * row_bytes;
  // The repacked row: 256 bytes of codes per 256-code block, and one fp16 scale per 32.
  const std::int8_t* const read_codes =
      codes + static_cast<std::size_t>(read_n) * cols;
  const std::uint16_t* const read_scales =
      scales + static_cast<std::size_t>(read_n) * (cols / 32);

  // A pass sweeps K with its own slice set, so at most kSlicesPerWarp slices of
  // accumulators are live.
  for (int pass = 0; pass < kPasses; ++pass) {
    const int slice0 = (pass * kWarpsPerGroup + shard) * kSlicesPerWarp;
    // This lane's A fragment row in each of its slices, and the activation row
    // behind each of its D elements. A tail slice clamps into the prepared buffer
    // and its results are not stored.
    const std::uint8_t* a_rows[kSlicesPerWarp];
    // The prepared-buffer row behind each of this lane's D elements, clamped for a tail tile.
    int act_index[kSlicesPerWarp][8];
#pragma unroll
    for (int mt = 0; mt < kSlicesPerWarp; ++mt) {
      const int token = m0 + kTileRows * (slice0 + mt) + act_row;
      a_rows[mt] = reinterpret_cast<const std::uint8_t*>(g_gemm_q) +
                   static_cast<std::size_t>(prepared_row +
                                            (token < batch ? token : batch - 1)) *
                       kPreparedCols;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int t = m0 + kTileRows * (slice0 + mt) + 8 * half_row + j;
        act_index[mt][j] = prepared_row + (t < batch ? t : batch - 1);
      }
    }

    float accf[kSlicesPerWarp][8];
#pragma unroll
    for (int mt = 0; mt < kSlicesPerWarp; ++mt) {
#pragma unroll
      for (int j = 0; j < 8; ++j) accf[mt][j] = 0.0f;
    }
    v8i zero;
#pragma unroll
    for (int j = 0; j < 8; ++j) zero[j] = 0;

    for (int b = 0; b < kblocks; ++b) {
      if constexpr (!kPreswz) {
        __threadfence_block();
        for (int unit = tid; unit < kStageUnits; unit += kBlockThreads) {
          // Unit -> tile row `unit / 4`, half `(unit / 2) % 2`, part `unit % 2`.
          const int row = unit >> 2;
          const int n = n0 + row < rows ? n0 + row : rows - 1;
          StageTilePart<QT>(weights + static_cast<std::size_t>(n) * row_bytes + b * kBytes,
                            lds, row, (unit >> 1) & 1, unit & 1);
        }
        __syncthreads();
      }
      const std::uint8_t* block = read_row + b * kBytes;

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

      // Step outer, slice inner. The step is one 16-code mma for Q6_K and a *pair* of them
      // for the storages whose group is 32 codes, so the weight fragment and its scale are
      // loaded once per step and reused by every slice of the tile. The (slice, step) order
      // this replaces reloaded the same fragment four times and kept a `prev` accumulator per
      // slice, which is what pushed the kernel to 256 VGPRs with 108 B of spill; here each
      // slice accumulates its pair in place, and with two slices per warp the tile compiles to
      // 255 VGPRs with no scratch at all (measured from the built module's metadata).
      constexpr int kStep = kPairFold ? 2 : 1;
      float act_scale[kSlicesPerWarp][8];
      if constexpr (QT != kQ8_0) {
#pragma unroll
        for (int mt = 0; mt < kSlicesPerWarp; ++mt) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            act_scale[mt][j] =
                g_gemm_s[static_cast<std::size_t>(act_index[mt][j]) * scale_stride + b];
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 16; t += kStep) {
        uint4 bfrag0;
        if constexpr (kPreswz) {
          bfrag0 = *reinterpret_cast<const uint4*>(read_codes + 256 * b + 16 * t);
        } else {
          bfrag0 = *reinterpret_cast<const uint4*>(
              lds + w_tile_row * kTileDwords + 4 * (t ^ (w_tile_row & 7)));
        }
        uint4 bfrag1 = make_uint4(0, 0, 0, 0);
        if constexpr (kPairFold) {
          if constexpr (kPreswz) {
            bfrag1 = *reinterpret_cast<const uint4*>(read_codes + 256 * b + 16 * (t + 1));
          } else {
            bfrag1 = *reinterpret_cast<const uint4*>(
                lds + w_tile_row * kTileDwords + 4 * ((t + 1) ^ (w_tile_row & 7)));
          }
        }
        // The weight scale of the step, which both mma of a pair share: a Q8_0 block is 32
        // codes, a K-quant group is 32 codes, and a Q6_K group is the 16 codes of one mma.
        float weight_scale = 0.0f;
        float weight_bias = 0.0f;
        if constexpr (QT == kQ6K) {
          weight_scale = block_scale * static_cast<float>(
                                          reinterpret_cast<const std::int8_t*>(
                                              reinterpret_cast<const BlockQ6K*>(block)
                                                  ->scales)[t]);
        } else if constexpr (QT == kQ8_0) {
          if constexpr (kPreswz) {
            weight_scale = HalfToFloat(read_scales[8 * b + (t >> 1)]);
          } else {
            weight_scale =
                HalfToFloat((reinterpret_cast<const BlockQ8_0*>(block) + (t >> 1))->d);
          }
#pragma unroll
          for (int mt = 0; mt < kSlicesPerWarp; ++mt) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              act_scale[mt][j] = g_gemm_s32[static_cast<std::size_t>(act_index[mt][j]) *
                                                group_stride +
                                            8 * b + (t >> 1)];
            }
          }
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
        const int group_id = (QT == kQ6K) ? t : (t >> 1);
#pragma unroll
        for (int mt = 0; mt < kSlicesPerWarp; ++mt) {
          const uint4 afrag0 =
              *reinterpret_cast<const uint4*>(a_rows[mt] + 256 * b + 16 * t);
          v8i acc = MmaIu8(afrag0, bfrag0, zero);
          if constexpr (kPairFold) {
            const uint4 afrag1 =
                *reinterpret_cast<const uint4*>(a_rows[mt] + 256 * b + 16 * (t + 1));
            acc = MmaIu8(afrag1, bfrag1, acc);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if constexpr (QT == kQ8_0) {
              // Same association as `DotRow<kQ8_0>`, `GemmWideQ8_0Kernel` and
              // `GemvPreparedKernel<kQ8_0>`: the two scales pair before the integer sum
              // is scaled. Folding the other way round -- `(d * sum) * activation scale`,
              // which is what the tile did -- rounds the big intermediate instead, so a
              // group's term moved by up to an ulp and a row's value depended on which
              // path took it (`tests/operator_gpu_test.cpp`, the Q8_0 fold ladder). The
              // fused multiply keeps this at the old instruction count.
              accf[mt][j] = fmaf(weight_scale * act_scale[mt][j],
                                 static_cast<float>(acc[j]), accf[mt][j]);
            } else {
              float value = weight_scale * static_cast<float>(acc[j]);
              if constexpr (kMinTerm) {
                value -= weight_bias * static_cast<float>(
                                            g_gemm_sum[static_cast<std::size_t>(
                                                           act_index[mt][j]) *
                                                           group_stride +
                                                       b * 8 + group_id]);
              }
              accf[mt][j] = fmaf(value, act_scale[mt][j], accf[mt][j]);
            }
          }
        }
      }
      if constexpr (!kPreswz) {
        __syncthreads();  // every warp is done with the staged tile before it is reused
      }
    }

    if (n0 + w_tile_row >= rows) continue;
    // D: lane L, dword j -> row 8*(L/16) + j of the slice, column n0 + 16*group + L%16.
#pragma unroll
    for (int mt = 0; mt < kSlicesPerWarp; ++mt) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int token = m0 + kTileRows * (slice0 + mt) + 8 * half_row + j;
        if (token >= batch) continue;
        y[static_cast<std::size_t>(token) * y_stride + n0 + w_tile_row] = accf[mt][j];
      }
    }
  }
}
