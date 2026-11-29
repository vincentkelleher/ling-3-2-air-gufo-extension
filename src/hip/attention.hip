#include "src/hip/attention.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::ext::ling3_air::hip {
namespace {

constexpr int kThreads = 128;
/// Threads for the fused chunk kernel: one per latent value, so the latent sum needs no
/// cross-thread reduction (exactly like `LatentSumKernel`'s one thread per value).
constexpr int kChunkThreads = static_cast<int>(kMlaLatent);
/// The softmax reduction keeps `SoftmaxKernel`'s own thread count and reduction tree so
/// the chunk path's probabilities are bit-identical to the per-row path's.
constexpr int kSoftmaxThreads = 128;

__global__ void AbsorbQKernel(const float* q_nope, const float* wk_b, float* q_abs,
                              int heads) {
  const int head = blockIdx.x;
  const int i = threadIdx.x;
  if (head >= heads || i >= static_cast<int>(kMlaLatent)) {
    return;
  }
  const float* q = q_nope + static_cast<std::size_t>(head) * kMlaNope;
  const float* row =
      wk_b + (static_cast<std::size_t>(head) * kMlaLatent + i) * kMlaNope;
  float sum = 0.0f;
  for (std::size_t d = 0; d < kMlaNope; ++d) {
    sum += q[d] * row[d];
  }
  q_abs[static_cast<std::size_t>(head) * kMlaLatent + i] = sum;
}

/// One block per (row, head) of the chunk; `blockIdx.x / heads` is the row.
__global__ void AbsorbQRowsKernel(const float* q_nope, const float* wk_b, float* q_abs,
                                  int heads) {
  const int block = blockIdx.x;
  const int head = block % heads;
  const int i = threadIdx.x;
  if (i >= static_cast<int>(kMlaLatent)) {
    return;
  }
  const float* q = q_nope + static_cast<std::size_t>(block) * kMlaNope;
  const float* row = wk_b + (static_cast<std::size_t>(head) * kMlaLatent + i) * kMlaNope;
  float sum = 0.0f;
  for (std::size_t d = 0; d < kMlaNope; ++d) {
    sum += q[d] * row[d];
  }
  q_abs[static_cast<std::size_t>(block) * kMlaLatent + i] = sum;
}

__global__ void ScoresKernel(const float* q_abs, const float* q_pe,
                             const float* cache, int heads, int cache_len,
                             float* scores) {
  const int head = blockIdx.x;
  if (head >= heads) {
    return;
  }
  const float* qa = q_abs + static_cast<std::size_t>(head) * kMlaLatent;
  const float* qr = q_pe + static_cast<std::size_t>(head) * kMlaRope;
  for (int p = threadIdx.x; p < cache_len; p += blockDim.x) {
    const float* token = cache + static_cast<std::size_t>(p) * kMlaCacheStride;
    float sum = 0.0f;
    for (std::size_t i = 0; i < kMlaLatent; ++i) {
      sum += qa[i] * token[i];
    }
    for (std::size_t j = 0; j < kMlaRope; ++j) {
      sum += qr[j] * token[kMlaLatent + j];
    }
    scores[static_cast<std::size_t>(head) * cache_len + p] = sum * kMlaScoreScale;
  }
}

__global__ void SoftmaxKernel(float* scores, int heads, int cache_len) {
  const int head = blockIdx.x;
  if (head >= heads) {
    return;
  }
  float* row = scores + static_cast<std::size_t>(head) * cache_len;
  __shared__ float warp_buf[32];
  __shared__ float shared_max;
  __shared__ float shared_sum;
  const int warps = static_cast<int>((blockDim.x + 31) / 32);

  // Reduce to one scalar per warp, then to one scalar for the block, and *broadcast* it:
  // after the shuffles only lane 0 holds the warp result, so every lane must read the
  // block-wide value from shared memory. Not doing so made each lane subtract its own
  // score as the max, which collapses a two-position softmax to exactly 0.5/0.5.
  float max_value = -INFINITY;
  for (int p = threadIdx.x; p < cache_len; p += blockDim.x) {
    max_value = fmaxf(max_value, row[p]);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_value = fmaxf(max_value, __shfl_down(max_value, offset));
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) {
    warp_buf[threadIdx.x >> 5] = max_value;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float best = warp_buf[0];
    for (int w = 1; w < warps; ++w) {
      best = fmaxf(best, warp_buf[w]);
    }
    shared_max = best;
  }
  __syncthreads();
  max_value = shared_max;

  float sum = 0.0f;
  for (int p = threadIdx.x; p < cache_len; p += blockDim.x) {
    sum += expf(row[p] - max_value);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) {
    warp_buf[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < warps; ++w) {
      total += warp_buf[w];
    }
    shared_sum = total;
  }
  __syncthreads();

  for (int p = threadIdx.x; p < cache_len; p += blockDim.x) {
    row[p] = expf(row[p] - max_value) / shared_sum;
  }
}

__global__ void LatentSumKernel(const float* probs, const float* cache,
                                int heads, int cache_len, float* latent) {
  const int head = blockIdx.x;
  const int i = threadIdx.x;
  if (head >= heads || i >= static_cast<int>(kMlaLatent)) {
    return;
  }
  const float* row = probs + static_cast<std::size_t>(head) * cache_len;
  float sum = 0.0f;
  for (int p = 0; p < cache_len; ++p) {
    sum += row[p] * cache[static_cast<std::size_t>(p) * kMlaCacheStride + i];
  }
  latent[static_cast<std::size_t>(head) * kMlaLatent + i] = sum;
}

__global__ void ValueAbsorbKernel(const float* latent, const float* wv_b,
                                  const float* gate, float* out, int heads) {
  const int head = blockIdx.x;
  const int o = threadIdx.x;
  if (head >= heads || o >= static_cast<int>(kMlaV)) {
    return;
  }
  const float* src = latent + static_cast<std::size_t>(head) * kMlaLatent;
  const float* row = wv_b + (static_cast<std::size_t>(head) * kMlaV + o) * kMlaLatent;
  float sum = 0.0f;
  for (std::size_t i = 0; i < kMlaLatent; ++i) {
    sum += src[i] * row[i];
  }
  out[static_cast<std::size_t>(head) * kMlaV + o] =
      sum * (1.0f / (1.0f + expf(-gate[head])));
}

/// Scores, softmax, latent sum and value absorb for one (row, head), with the causal limit
/// given by the row's own position. Shared memory holds the row's scores (which becomes the
/// probability row) and the head's latent vector.
__global__ void MlaChunkAttendKernel(const float* q_abs, const float* q_pe,
                                     const float* cache, const float* wv_b,
                                     const float* gate, int heads, int position0,
                                     int max_len, int rows, float* out,
                                     std::size_t out_stride, std::size_t gate_stride) {
  const int block = blockIdx.x;
  const int head = block % heads;
  const int row = block / heads;
  if (row >= rows) {
    return;
  }
  const int len = position0 + row + 1;
  extern __shared__ float shared[];
  float* probs = shared;
  float* latent_values = shared + max_len;

  const float* qa = q_abs + static_cast<std::size_t>(block) * kMlaLatent;
  const float* qr = q_pe + static_cast<std::size_t>(block) * kMlaRope;
  for (int p = threadIdx.x; p < len; p += blockDim.x) {
    const float* token = cache + static_cast<std::size_t>(p) * kMlaCacheStride;
    float sum = 0.0f;
    for (std::size_t i = 0; i < kMlaLatent; ++i) {
      sum += qa[i] * token[i];
    }
    for (std::size_t j = 0; j < kMlaRope; ++j) {
      sum += qr[j] * token[kMlaLatent + j];
    }
    probs[p] = sum * kMlaScoreScale;
  }
  __syncthreads();

  // Softmax over this row, using `SoftmaxKernel`'s reduction: the first
  // `kSoftmaxThreads` threads stride, shuffle within a warp and sum the warps in order, so
  // the probabilities match the per-row path bit for bit. The rest of the block idles here
  // and joins for the latent sum.
  __shared__ float warp_buf[kSoftmaxThreads / 32];
  __shared__ float shared_max;
  __shared__ float shared_sum;
  const bool softmax_lane = threadIdx.x < kSoftmaxThreads;
  float max_value = -INFINITY;
  if (softmax_lane) {
    for (int p = threadIdx.x; p < len; p += kSoftmaxThreads) {
      max_value = fmaxf(max_value, probs[p]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      max_value = fmaxf(max_value, __shfl_down(max_value, offset));
    }
  }
  __syncthreads();
  if (softmax_lane && (threadIdx.x & 31) == 0) {
    warp_buf[threadIdx.x >> 5] = max_value;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float best = warp_buf[0];
    for (int w = 1; w < kSoftmaxThreads / 32; ++w) {
      best = fmaxf(best, warp_buf[w]);
    }
    shared_max = best;
  }
  __syncthreads();
  max_value = shared_max;

  float sum = 0.0f;
  if (softmax_lane) {
    for (int p = threadIdx.x; p < len; p += kSoftmaxThreads) {
      sum += expf(probs[p] - max_value);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down(sum, offset);
    }
  }
  __syncthreads();
  if (softmax_lane && (threadIdx.x & 31) == 0) {
    warp_buf[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < kSoftmaxThreads / 32; ++w) {
      total += warp_buf[w];
    }
    shared_sum = total;
  }
  __syncthreads();
  if (softmax_lane) {
    for (int p = threadIdx.x; p < len; p += kSoftmaxThreads) {
      probs[p] = expf(probs[p] - max_value) / shared_sum;
    }
  }
  __syncthreads();

  // Latent sum: one thread per latent value, accumulated over p in cache order, which is
  // the order `LatentSumKernel` uses.
  {
    const int i = threadIdx.x;
    float acc = 0.0f;
    for (int p = 0; p < len; ++p) {
      acc += probs[p] * cache[static_cast<std::size_t>(p) * kMlaCacheStride + i];
    }
    latent_values[i] = acc;
  }
  __syncthreads();

  if (threadIdx.x < static_cast<int>(kMlaV)) {
    const int o = threadIdx.x;
    const float* wrow =
        wv_b + (static_cast<std::size_t>(head) * kMlaV + o) * kMlaLatent;
    float acc = 0.0f;
    for (std::size_t i = 0; i < kMlaLatent; ++i) {
      acc += latent_values[i] * wrow[i];
    }
    out[static_cast<std::size_t>(row) * out_stride + head * kMlaV + o] =
        acc * (1.0f / (1.0f + expf(-gate[static_cast<std::size_t>(row) * gate_stride + head])));
  }
}

// ---------------------------------------------------------------------------
// Tiled (flash-style) chunk attention (`LING3_MLA_TILED`, tools/mla_bench.hip).
//
// The per-(row, head) kernel re-reads every cache row once per query and once per head,
// which is ~216 GB of L2 traffic per MLA layer at pp2048 and leaves the stage
// bandwidth-bound. One block now owns 16 query rows of one head and keeps the cache in
// LDS tiles of 16 keys, so a cache row is read once for 16 queries: 16x fewer bytes.
//
// Thread map, one block = head x 16 queries x 256 threads:
//   absorb: (r = t/16, ci = t%16) owns 32 of the 512 absorbed query values of row r;
//   scores: (r = t/16, c = t%16) owns the 36 query dims [36c, 36c+36) of row r, so the
//           16 lanes of a group reduce the tile's 16 key scores with an xor butterfly;
//   values: (i4 = t%128, qg = t/128) owns latent columns [4*i4, 4*i4+4) of query rows
//           [8*qg, 8*qg+8), i.e. 32 fp32 accumulators carried across key tiles.
// Accumulation is fp32 in a different order than the per-row path (so the result agrees
// to fp32 noise, not bit for bit), and the online softmax rescales the accumulators by
// exp(m_old - m_new) per tile exactly like a flash kernel.
// ---------------------------------------------------------------------------
constexpr int kTiledQueries = 16;
constexpr int kTiledKeys = 16;
constexpr int kTiledThreads = 256;
constexpr int kTiledDim = static_cast<int>(kMlaLatent + kMlaRope);  // 576, cache stride
constexpr int kTiledScoreDims = kTiledDim / kTiledQueries;         // 36 dims per lane
constexpr int kTiledVecs = static_cast<int>(kMlaLatent) / 4;       // 128 float4 per row

__global__ void MlaTiledAttendKernel(const float* q_nope, const float* q_pe,
                                     const float* wk_b, const float* cache,
                                     const float* wv_b, const float* gate, int heads,
                                     int position0, int cache_len, int rows, float* out,
                                     std::size_t out_stride,
                                     std::size_t gate_stride) {
  const int head = blockIdx.x % heads;
  const int row0 = (blockIdx.x / heads) * kTiledQueries;
  if (row0 >= rows) {
    return;
  }
  const int lane = threadIdx.x;
  extern __shared__ float shared[];
  // The query tile (fp32, [16][576]) becomes the key/value tile of every iteration and
  // then the [16][512] latent result, so one 36 KB buffer serves all three.
  float* tile = shared;
  float* qn = tile + kTiledQueries * kTiledDim;                     // [16][128]
  float* probs = qn + kTiledQueries * static_cast<int>(kMlaNope);    // [16][16]
  float* row_scale = probs + kTiledQueries * kTiledKeys;             // [16]
  float* row_sum = row_scale + kTiledQueries;                        // [16]
  float* row_max = row_sum + kTiledQueries;                          // [16]

  if (lane < kTiledQueries) {
    row_sum[lane] = 0.0f;
    row_max[lane] = -INFINITY;
    row_scale[lane] = 0.0f;
  }

  // Stage the raw query rows, then absorb them into the latent space with `attn_k_b` and
  // copy the rope half of the query next to them: after this the query tile has the
  // cache's own 576-wide layout, so scoring is one flat dot.
  for (int idx = lane; idx < kTiledQueries * static_cast<int>(kMlaNope);
       idx += kTiledThreads) {
    const int r = idx / static_cast<int>(kMlaNope);
    const int d = idx % static_cast<int>(kMlaNope);
    const int source = row0 + r;
    qn[idx] = source < rows
                  ? q_nope[(static_cast<std::size_t>(source) * heads + head) * kMlaNope +
                           d]
                  : 0.0f;
  }
  for (int idx = lane; idx < kTiledQueries * static_cast<int>(kMlaRope);
       idx += kTiledThreads) {
    const int r = idx / static_cast<int>(kMlaRope);
    const int j = idx % static_cast<int>(kMlaRope);
    const int source = row0 + r;
    tile[r * kTiledDim + static_cast<int>(kMlaLatent) + j] =
        source < rows
            ? q_pe[(static_cast<std::size_t>(source) * heads + head) * kMlaRope + j]
            : 0.0f;
  }
  __syncthreads();
  {
    const int r = lane / kTiledQueries;
    const int ci = lane % kTiledQueries;
    const float* qrow = qn + r * static_cast<int>(kMlaNope);
    for (int i = 32 * ci; i < 32 * ci + 32; ++i) {
      const float* w = wk_b + (static_cast<std::size_t>(head) * kMlaLatent + i) * kMlaNope;
      float acc = 0.0f;
#pragma unroll 4
      for (int d = 0; d < static_cast<int>(kMlaNope); d += 4) {
        acc += qrow[d] * w[d] + qrow[d + 1] * w[d + 1] + qrow[d + 2] * w[d + 2] +
               qrow[d + 3] * w[d + 3];
      }
      tile[r * kTiledDim + i] = acc;
    }
  }
  __syncthreads();

  // The block's own query dims in registers, reused by every key tile.
  const int qr_row = lane / kTiledQueries;
  const int qr_chunk = lane % kTiledQueries;
  float qreg[kTiledScoreDims];
#pragma unroll
  for (int i = 0; i < kTiledScoreDims; ++i) {
    qreg[i] = tile[qr_row * kTiledDim + kTiledScoreDims * qr_chunk + i];
  }
  __syncthreads();  // the tile buffer becomes the key/value tile below

  const int i4 = lane % kTiledVecs;  // latent columns [4*i4, 4*i4+4)
  const int qg = lane / kTiledVecs;  // query rows [8*qg, 8*qg+8)
  float acc[8][4];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
  }

  const int tile_rows = rows - row0 < kTiledQueries ? rows - row0 : kTiledQueries;
  const int max_limit = position0 + row0 + tile_rows - 1;
  const float4* key4 = reinterpret_cast<const float4*>(tile + kTiledScoreDims * qr_chunk);
  for (int k0 = 0; k0 <= max_limit; k0 += kTiledKeys) {
    for (int idx = lane; idx < kTiledKeys * kTiledDim; idx += kTiledThreads) {
      const int r = idx / kTiledDim;
      const int d = idx % kTiledDim;
      const int p = k0 + r;
      tile[idx] =
          p < cache_len ? cache[static_cast<std::size_t>(p) * kMlaCacheStride + d] : 0.0f;
    }
    __syncthreads();

    float part[kTiledKeys];
#pragma unroll
    for (int p = 0; p < kTiledKeys; ++p) part[p] = 0.0f;
#pragma unroll
    for (int p = 0; p < kTiledKeys; ++p) {
      const float4* row = key4 + p * (kTiledDim / 4);
#pragma unroll
      for (int i = 0; i < kTiledScoreDims / 4; ++i) {
        const float4 kv = row[i];
        part[p] += qreg[4 * i] * kv.x + qreg[4 * i + 1] * kv.y + qreg[4 * i + 2] * kv.z +
                   qreg[4 * i + 3] * kv.w;
      }
    }
#pragma unroll
    for (int offset = 1; offset < kTiledQueries; offset <<= 1) {
#pragma unroll
      for (int p = 0; p < kTiledKeys; ++p) {
        part[p] += __shfl_xor_sync(0xffffffffffffffffull, part[p], offset);
      }
    }
    if (qr_chunk == 0) {
#pragma unroll
      for (int p = 0; p < kTiledKeys; ++p) {
        probs[qr_row * kTiledKeys + p] = part[p] * kMlaScoreScale;
      }
    }
    __syncthreads();

    // Online softmax: the tile's max joins the running max, the row's probabilities are
    // exp(score - m_new) with the causal mask applied (keys past the row's own position
    // score -inf, i.e. 0), and the running sum is rescaled with the accumulators.
    if (lane < kTiledQueries) {
      const int r = lane;
      const int limit = r < tile_rows ? position0 + row0 + r : -1;
      float tmax = -INFINITY;
#pragma unroll
      for (int p = 0; p < kTiledKeys; ++p) {
        if (k0 + p <= limit) tmax = fmaxf(tmax, probs[r * kTiledKeys + p]);
      }
      if (tmax == -INFINITY) {
        // Every key of this tile is past the row's causal limit: it contributes nothing,
        // so the probabilities must be zeroed rather than left from the previous tile.
        row_scale[r] = 1.0f;
#pragma unroll
        for (int p = 0; p < kTiledKeys; ++p) probs[r * kTiledKeys + p] = 0.0f;
      } else {
        const float m_old = row_max[r];
        const float m_new = fmaxf(m_old, tmax);
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < kTiledKeys; ++p) {
          const float v = k0 + p <= limit ? expf(probs[r * kTiledKeys + p] - m_new) : 0.0f;
          probs[r * kTiledKeys + p] = v;
          sum += v;
        }
        const float scale = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
        row_scale[r] = scale;
        row_sum[r] = row_sum[r] * scale + sum;
        row_max[r] = m_new;
      }
    }
    __syncthreads();

    // Rescale the running latent sums, then add this tile's p.v.
    float scale[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) scale[r] = row_scale[8 * qg + r];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[r][j] *= scale[r];
    }
#pragma unroll
    for (int p = 0; p < kTiledKeys; ++p) {
      const float4 v = *reinterpret_cast<const float4*>(tile + p * kTiledDim + 4 * i4);
      const float* w = probs + 8 * qg * kTiledKeys + p;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float pv = w[r * kTiledKeys];
        acc[r][0] += pv * v.x;
        acc[r][1] += pv * v.y;
        acc[r][2] += pv * v.z;
        acc[r][3] += pv * v.w;
      }
    }
    __syncthreads();
  }

  // Normalise the latent sums into the tile buffer, which the key loop has finished with.
  float* latent = tile;  // [16][512]
  for (int r = 0; r < 8; ++r) {
    const float total = row_sum[8 * qg + r];
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    float4 out4;
    out4.x = acc[r][0] * inv;
    out4.y = acc[r][1] * inv;
    out4.z = acc[r][2] * inv;
    out4.w = acc[r][3] * inv;
    *reinterpret_cast<float4*>(latent + (8 * qg + r) * static_cast<int>(kMlaLatent) +
                               4 * i4) = out4;
  }
  __syncthreads();

  // Value absorb, fused so the latent sum never reaches global memory: lane owns query row
  // `t/16` and outputs `[(t%16)*8, +8)` of that row, over the 512 shared latent values.
  {
    const int r = lane / 16;
    const int o0 = (lane % 16) * 8;
    float sums[8];
#pragma unroll
    for (int o = 0; o < 8; ++o) sums[o] = 0.0f;
    for (int v = 0; v < kTiledVecs; ++v) {
      const float4 lv = *reinterpret_cast<const float4*>(
          latent + r * static_cast<int>(kMlaLatent) + 4 * v);
#pragma unroll
      for (int o = 0; o < 8; ++o) {
        const float4 w = *reinterpret_cast<const float4*>(
            wv_b + (static_cast<std::size_t>(head) * kMlaV + o0 + o) * kMlaLatent + 4 * v);
        sums[o] += lv.x * w.x + lv.y * w.y + lv.z * w.z + lv.w * w.w;
      }
    }
    const int source = row0 + r;
    if (source < rows) {
      const float sig =
          1.0f / (1.0f + expf(-gate[static_cast<std::size_t>(source) * gate_stride + head]));
      float* dst = out + static_cast<std::size_t>(source) * out_stride +
                   static_cast<std::size_t>(head) * kMlaV + o0;
#pragma unroll
      for (int o = 0; o < 8; ++o) dst[o] = sums[o] * sig;
    }
  }
}

// ---------------------------------------------------------------------------
// 32-query tiled chunk attention (`LING3_MLA_TILED32`).
//
// The stage is still L2-bandwidth bound with 16 query rows per block, so the same kernel
// now owns 32 and fetches a cache tile once per 32 queries. The extra rows are carried by
// doubling the block to 512 threads -- two 16-row query groups, one per half of the block,
// both scoring the same key tile -- and not by widening the per-thread tiles, so the
// per-thread register budget (36 query dims, 32 latent accumulators) is the 16-row
// kernel's exactly and no lane spills.
//
// Thread map, one block = head x 32 queries x 512 threads:
//   absorb: (r = t/32, ci = t%32) owns 16 of the 512 absorbed values of query row r,
//           one 16-row group at a time so the 576-wide query tile stays 36 KB;
//   scores: (r = t/16, c = t%16) owns the 36 query dims of row r, so the 16 lanes of a
//           group reduce the tile's 16 key scores with the xor butterfly;
//   values: (i4 = t%128, qg = t/128) owns latent columns [4*i4, +4) of query rows
//           [8*qg, +8): the same 32 fp32 accumulators as the 16-row kernel.
// Each row's scores, softmax and value accumulation run in the same order over the same
// 16-key tiles as in the 16-row kernel, so the output is bit-identical to it.
// ---------------------------------------------------------------------------
constexpr int kTiled32Queries = 32;
constexpr int kTiled32Threads = 512;
constexpr int kTiled32Groups = kTiled32Queries / kTiledQueries;  // 16-row query groups
/// Threads per query row of an absorb group: the group's 16 rows split the block's 512.
constexpr int kTiled32Lanes = kTiled32Threads / kTiledQueries;  // 32
constexpr int kTiled32AbsorbPerLane = static_cast<int>(kMlaLatent) / kTiled32Lanes;  // 16
/// Threads half the block owns: one 16-row group's scores, values and value absorb.
constexpr int kTiled32GroupThreads = kTiled32Threads / kTiled32Groups;  // 256

__global__ void MlaTiled32AttendKernel(const float* q_nope, const float* q_pe,
                                       const float* wk_b, const float* cache,
                                       const float* wv_b, const float* gate, int heads,
                                       int position0, int cache_len, int rows, float* out,
                                       std::size_t out_stride, std::size_t gate_stride,
                                       int vec_stage) {
  const int head = blockIdx.x % heads;
  const int row0 = (blockIdx.x / heads) * kTiled32Queries;
  if (row0 >= rows) {
    return;
  }
  const int lane = threadIdx.x;
  extern __shared__ float shared[];
  // The 16-row query/key tile (36 KB) is staged once per query group and then serves every
  // key tile and finally the 16-row latent result, so one buffer still covers all of them.
  float* tile = shared;
  float* qn = tile + kTiledQueries * kTiledDim;                    // [16][128]
  float* probs = qn + kTiledQueries * static_cast<int>(kMlaNope);   // [32][16]
  float* row_scale = probs + kTiled32Queries * kTiledKeys;          // [32]
  float* row_sum = row_scale + kTiled32Queries;                     // [32]
  float* row_max = row_sum + kTiled32Queries;                       // [32]

  if (lane < kTiled32Queries) {
    row_sum[lane] = 0.0f;
    row_max[lane] = -INFINITY;
    row_scale[lane] = 0.0f;
  }

  const int qr_row = lane / kTiledQueries;    // query row of this lane, 0..31
  const int qr_chunk = lane % kTiledQueries;  // its 36 query dims, 0..15
  float qreg[kTiledScoreDims];
#pragma unroll
  for (int i = 0; i < kTiledScoreDims; ++i) qreg[i] = 0.0f;

  // Absorb both query groups, one at a time: the absorbed query of a group lives in the
  // 576-wide tile until its lanes have taken their dims into registers, and the second
  // group needs the same buffer.
  for (int g = 0; g < kTiled32Groups; ++g) {
    const int base = row0 + g * kTiledQueries;
    // Stage the raw query rows, then copy the rope half of the query into the tile next to
    // where the absorbed values will land: after this the query tile has the cache's own
    // 576-wide layout, so scoring is one flat dot.
    for (int idx = lane; idx < kTiledQueries * static_cast<int>(kMlaNope);
         idx += kTiled32Threads) {
      const int r = idx / static_cast<int>(kMlaNope);
      const int d = idx % static_cast<int>(kMlaNope);
      const int source = base + r;
      qn[idx] = source < rows
                    ? q_nope[(static_cast<std::size_t>(source) * heads + head) * kMlaNope +
                             d]
                    : 0.0f;
    }
    for (int idx = lane; idx < kTiledQueries * static_cast<int>(kMlaRope);
         idx += kTiled32Threads) {
      const int r = idx / static_cast<int>(kMlaRope);
      const int j = idx % static_cast<int>(kMlaRope);
      const int source = base + r;
      tile[r * kTiledDim + static_cast<int>(kMlaLatent) + j] =
          source < rows
              ? q_pe[(static_cast<std::size_t>(source) * heads + head) * kMlaRope + j]
              : 0.0f;
    }
    __syncthreads();
    {
      // The block's 512 threads over the group's 16 rows: 32 lanes per row, 16 of the 512
      // absorbed values each, so the block absorbs a group in the time the 16-row kernel
      // absorbed one.
      const int r = lane / kTiled32Lanes;
      const int ci = lane % kTiled32Lanes;
      const float* qrow = qn + r * static_cast<int>(kMlaNope);
      for (int i = kTiled32AbsorbPerLane * ci; i < kTiled32AbsorbPerLane * ci +
                                                   kTiled32AbsorbPerLane;
           ++i) {
        const float* w =
            wk_b + (static_cast<std::size_t>(head) * kMlaLatent + i) * kMlaNope;
        float acc = 0.0f;
#pragma unroll 4
        for (int d = 0; d < static_cast<int>(kMlaNope); d += 4) {
          acc += qrow[d] * w[d] + qrow[d + 1] * w[d + 1] + qrow[d + 2] * w[d + 2] +
                 qrow[d + 3] * w[d + 3];
        }
        tile[r * kTiledDim + i] = acc;
      }
    }
    __syncthreads();
    // This group's lanes take their own query dims into registers, reused by every key tile.
    // 36 dims = nine 128-bit reads of the tile row (36 floats = 144 B, still 16-byte
    // aligned), which is the whole per-tile prologue this lane has.
    if (qr_row / kTiledQueries == g) {
      const int r = qr_row - g * kTiledQueries;
      const float4* const q4 = reinterpret_cast<const float4*>(
          tile + r * kTiledDim + kTiledScoreDims * qr_chunk);
#pragma unroll
      for (int i = 0; i < kTiledScoreDims / 4; ++i) {
        const float4 v = q4[i];
        qreg[4 * i] = v.x;
        qreg[4 * i + 1] = v.y;
        qreg[4 * i + 2] = v.z;
        qreg[4 * i + 3] = v.w;
      }
    }
    __syncthreads();  // the tile buffer is rewritten by the next group, then by the keys
  }

  const int i4 = lane % kTiledVecs;  // latent columns [4*i4, 4*i4+4)
  const int qg = lane / kTiledVecs;  // query rows [8*qg, 8*qg+8)
  float acc[8][4];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
  }

  const int tile_rows = rows - row0 < kTiled32Queries ? rows - row0 : kTiled32Queries;
  const int max_limit = position0 + row0 + tile_rows - 1;
  const float4* key4 = reinterpret_cast<const float4*>(tile + kTiledScoreDims * qr_chunk);
  for (int k0 = 0; k0 <= max_limit; k0 += kTiledKeys) {
    // One fetch of the key tile for both query groups: this is the traffic the 32-row block
    // halves. A cache row and a tile row are both `kTiledDim` floats wide and 16-byte
    // aligned (576 floats, 2 304 B), so a float4 index maps to the same (row, dim) in both
    // and one 128-bit load stages four elements: 512 threads cover the 16 x 576 tile in 4.5
    // float4 reads each instead of 18 scalar ones, and the staged LDS layout is unchanged.
    if (vec_stage != 0) {
      const float4* const cache4 = reinterpret_cast<const float4*>(cache);
      float4* const tile4 = reinterpret_cast<float4*>(tile);
      constexpr int kVecsPerKey = kTiledDim / 4;  // 144 float4 per row
      for (int v = lane; v < kTiledKeys * kVecsPerKey; v += kTiled32Threads) {
        const int r = v / kVecsPerKey;
        const int c = v % kVecsPerKey;
        const int p = k0 + r;
        tile4[v] = p < cache_len
                       ? cache4[static_cast<std::size_t>(p) * (kMlaCacheStride / 4) + c]
                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    } else {
      // The scalar staging this replaces: one cache load per element per lane.
      for (int idx = lane; idx < kTiledKeys * kTiledDim; idx += kTiled32Threads) {
        const int r = idx / kTiledDim;
        const int d = idx % kTiledDim;
        const int p = k0 + r;
        tile[idx] =
            p < cache_len ? cache[static_cast<std::size_t>(p) * kMlaCacheStride + d] : 0.0f;
      }
    }
    __syncthreads();

    float part[kTiledKeys];
#pragma unroll
    for (int p = 0; p < kTiledKeys; ++p) part[p] = 0.0f;
#pragma unroll
    for (int p = 0; p < kTiledKeys; ++p) {
      const float4* row = key4 + p * (kTiledDim / 4);
#pragma unroll
      for (int i = 0; i < kTiledScoreDims / 4; ++i) {
        const float4 kv = row[i];
        part[p] += qreg[4 * i] * kv.x + qreg[4 * i + 1] * kv.y + qreg[4 * i + 2] * kv.z +
                   qreg[4 * i + 3] * kv.w;
      }
    }
#pragma unroll
    for (int offset = 1; offset < kTiledQueries; offset <<= 1) {
#pragma unroll
      for (int p = 0; p < kTiledKeys; ++p) {
        part[p] += __shfl_xor_sync(0xffffffffffffffffull, part[p], offset);
      }
    }
    if (qr_chunk == 0) {
#pragma unroll
      for (int p = 0; p < kTiledKeys; ++p) {
        probs[qr_row * kTiledKeys + p] = part[p] * kMlaScoreScale;
      }
    }
    __syncthreads();

    // Online softmax, one lane per query row exactly as in the 16-row kernel: the tile's
    // max joins the running max, the row's probabilities are exp(score - m_new) with the
    // causal mask applied, and the running sum is rescaled with the accumulators.
    if (lane < kTiled32Queries) {
      const int r = lane;
      const int limit = r < tile_rows ? position0 + row0 + r : -1;
      float tmax = -INFINITY;
#pragma unroll
      for (int p = 0; p < kTiledKeys; ++p) {
        if (k0 + p <= limit) tmax = fmaxf(tmax, probs[r * kTiledKeys + p]);
      }
      if (tmax == -INFINITY) {
        // Every key of this tile is past the row's causal limit: it contributes nothing,
        // so the probabilities must be zeroed rather than left from the previous tile.
        row_scale[r] = 1.0f;
#pragma unroll
        for (int p = 0; p < kTiledKeys; ++p) probs[r * kTiledKeys + p] = 0.0f;
      } else {
        const float m_old = row_max[r];
        const float m_new = fmaxf(m_old, tmax);
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < kTiledKeys; ++p) {
          const float v = k0 + p <= limit ? expf(probs[r * kTiledKeys + p] - m_new) : 0.0f;
          probs[r * kTiledKeys + p] = v;
          sum += v;
        }
        const float scale = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
        row_scale[r] = scale;
        row_sum[r] = row_sum[r] * scale + sum;
        row_max[r] = m_new;
      }
    }
    __syncthreads();

    // Rescale the running latent sums, then add this tile's p.v.
    float scale[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) scale[r] = row_scale[8 * qg + r];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[r][j] *= scale[r];
    }
#pragma unroll
    for (int p = 0; p < kTiledKeys; ++p) {
      const float4 v = *reinterpret_cast<const float4*>(tile + p * kTiledDim + 4 * i4);
      const float* w = probs + 8 * qg * kTiledKeys + p;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float pv = w[r * kTiledKeys];
        acc[r][0] += pv * v.x;
        acc[r][1] += pv * v.y;
        acc[r][2] += pv * v.z;
        acc[r][3] += pv * v.w;
      }
    }
    __syncthreads();
  }

  // Because the 32-row latent result does not fit the 16-row buffer, the normalise and the
  // value absorb run one 16-row group at a time: the group's lanes write it into the tile,
  // and that half of the block reads it back for the [8]-output dot it already owns.
  for (int g = 0; g < kTiled32Groups; ++g) {
    float* latent = tile;  // [16][512]
    if (qg / 2 == g) {  // the two value groups whose rows [8*qg, +8) this group owns
      const int r0 = kTiledQueries * g;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float total = row_sum[8 * qg + r];
        const float inv = total > 0.0f ? 1.0f / total : 0.0f;
        float4 out4;
        out4.x = acc[r][0] * inv;
        out4.y = acc[r][1] * inv;
        out4.z = acc[r][2] * inv;
        out4.w = acc[r][3] * inv;
        *reinterpret_cast<float4*>(latent + (8 * qg + r - r0) * static_cast<int>(kMlaLatent) +
                                   4 * i4) = out4;
      }
    }
    __syncthreads();
    if (lane / kTiled32GroupThreads == g) {
      const int half = lane % kTiled32GroupThreads;
      const int r = half / kTiledQueries;          // latent row of this group
      const int o0 = (half % kTiledQueries) * 8;   // its 8 value outputs
      float sums[8];
#pragma unroll
      for (int o = 0; o < 8; ++o) sums[o] = 0.0f;
      for (int v = 0; v < kTiledVecs; ++v) {
        const float4 lv = *reinterpret_cast<const float4*>(
            latent + r * static_cast<int>(kMlaLatent) + 4 * v);
#pragma unroll
        for (int o = 0; o < 8; ++o) {
          const float4 w = *reinterpret_cast<const float4*>(
              wv_b + (static_cast<std::size_t>(head) * kMlaV + o0 + o) * kMlaLatent + 4 * v);
          sums[o] += lv.x * w.x + lv.y * w.y + lv.z * w.z + lv.w * w.w;
        }
      }
      const int source = row0 + kTiledQueries * g + r;
      if (source < rows) {
        const float sig =
            1.0f /
            (1.0f + expf(-gate[static_cast<std::size_t>(source) * gate_stride + head]));
        float* dst = out + static_cast<std::size_t>(source) * out_stride +
                     static_cast<std::size_t>(head) * kMlaV + o0;
#pragma unroll
        for (int o = 0; o < 8; ++o) dst[o] = sums[o] * sig;
      }
    }
    __syncthreads();  // before the next group rewrites the tile
  }
}

}  // namespace

void LaunchMlaAbsorbQ(const float* q_nope, const float* wk_b, float* q_abs,
                      std::size_t heads, hipStream_t stream) {
  AbsorbQKernel<<<static_cast<int>(heads), static_cast<int>(kMlaLatent), 0, stream>>>(
      q_nope, wk_b, q_abs, static_cast<int>(heads));
}

void LaunchMlaAbsorbQRows(const float* q_nope, const float* wk_b, float* q_abs,
                          std::size_t rows, std::size_t heads, hipStream_t stream) {
  const int blocks = static_cast<int>(rows * heads);
  AbsorbQRowsKernel<<<blocks, static_cast<int>(kMlaLatent), 0, stream>>>(
      q_nope, wk_b, q_abs, static_cast<int>(heads));
}

void LaunchMlaScores(const float* q_abs, const float* q_pe, const float* cache,
                     std::size_t heads, std::size_t cache_len, float* scores,
                     hipStream_t stream) {
  ScoresKernel<<<static_cast<int>(heads), kThreads, 0, stream>>>(
      q_abs, q_pe, cache, static_cast<int>(heads), static_cast<int>(cache_len),
      scores);
}

void LaunchMlaSoftmax(float* scores, std::size_t heads, std::size_t cache_len,
                      hipStream_t stream) {
  SoftmaxKernel<<<static_cast<int>(heads), kThreads, 0, stream>>>(
      scores, static_cast<int>(heads), static_cast<int>(cache_len));
}

void LaunchMlaLatentSum(const float* probs, const float* cache,
                        std::size_t heads, std::size_t cache_len,
                        float* latent, hipStream_t stream) {
  LatentSumKernel<<<static_cast<int>(heads), static_cast<int>(kMlaLatent), 0,
                    stream>>>(probs, cache, static_cast<int>(heads),
                              static_cast<int>(cache_len), latent);
}

void LaunchMlaValueAbsorb(const float* latent, const float* wv_b,
                          const float* gate, float* out, std::size_t heads,
                          hipStream_t stream) {
  ValueAbsorbKernel<<<static_cast<int>(heads), static_cast<int>(kMlaV), 0, stream>>>(
      latent, wv_b, gate, out, static_cast<int>(heads));
}

void LaunchMlaChunkAttend(const float* q_abs, const float* q_pe, const float* cache,
                          const float* wv_b, const float* gate, std::size_t rows,
                          std::size_t heads, std::size_t position0, float* out,
                          std::size_t out_stride, std::size_t gate_stride,
                          hipStream_t stream) {
  const std::size_t max_len = position0 + rows;
  const std::size_t shared_bytes = (max_len + kMlaLatent) * sizeof(float);
  const int blocks = static_cast<int>(rows * heads);
  MlaChunkAttendKernel<<<blocks, kChunkThreads, shared_bytes, stream>>>(
      q_abs, q_pe, cache, wv_b, gate, static_cast<int>(heads),
      static_cast<int>(position0), static_cast<int>(max_len), static_cast<int>(rows), out,
      out_stride, gate_stride);
}

void LaunchMlaTiledAttend(const float* q_nope, const float* q_pe, const float* wk_b,
                          const float* cache, const float* wv_b, const float* gate,
                          std::size_t rows, std::size_t heads, std::size_t position0,
                          std::size_t cache_len, float* out, std::size_t out_stride,
                          std::size_t gate_stride, hipStream_t stream) {
  const std::size_t q_tiles = (rows + kTiledQueries - 1) / kTiledQueries;
  const std::size_t shared_floats = kTiledQueries * (kTiledDim + static_cast<int>(kMlaNope)) +
                                    kTiledQueries * kTiledKeys + 3 * kTiledQueries;
  MlaTiledAttendKernel<<<static_cast<int>(q_tiles * heads), kTiledThreads,
                         shared_floats * sizeof(float), stream>>>(
      q_nope, q_pe, wk_b, cache, wv_b, gate, static_cast<int>(heads),
      static_cast<int>(position0), static_cast<int>(cache_len), static_cast<int>(rows),
      out, out_stride, gate_stride);
}

void LaunchMlaTiled32Attend(const float* q_nope, const float* q_pe, const float* wk_b,
                            const float* cache, const float* wv_b, const float* gate,
                            std::size_t rows, std::size_t heads, std::size_t position0,
                            std::size_t cache_len, float* out, std::size_t out_stride,
                            std::size_t gate_stride, bool vec_stage, hipStream_t stream) {
  const std::size_t q_tiles = (rows + kTiled32Queries - 1) / kTiled32Queries;
  // 46 KB: the 16-row query/key tile, the 16-row raw query staging, the 32-row
  // probabilities and their three per-row scalars. Under the 48 KB dynamic-LDS default.
  const std::size_t shared_floats = kTiledQueries * (kTiledDim + static_cast<int>(kMlaNope)) +
                                    kTiled32Queries * kTiledKeys + 3 * kTiled32Queries;
  MlaTiled32AttendKernel<<<static_cast<int>(q_tiles * heads), kTiled32Threads,
                           shared_floats * sizeof(float), stream>>>(
      q_nope, q_pe, wk_b, cache, wv_b, gate, static_cast<int>(heads),
      static_cast<int>(position0), static_cast<int>(cache_len), static_cast<int>(rows),
      out, out_stride, gate_stride, vec_stage ? 1 : 0);
}

}  // namespace gufo::ext::ling3_air::hip
