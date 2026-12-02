#include "src/hip/layers.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::ext::ling3_air::hip {
namespace {

constexpr int kThreads = 256;

__global__ void Conv1dStepKernel(const float* x, const float* weight,
                                float* state, float* out, int channels, int slot, float* debug) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  float* slice = state + static_cast<std::size_t>(slot) * 3 * channels;
  const float window[4] = {slice[c], slice[channels + c], slice[2 * channels + c],
                           x[c]};
  // The GGUF stores ssm_conv1d_*.weight as [kernel, 1, channels]: the kernel
  // index is the fastest-varying one, so channel c owns the four consecutive
  // weights weight[c * 4 + k].
  float sum = 0.0f;
  for (int k = 0; k < 4; ++k) {
    sum += weight[c * 4 + k] * window[k];
  }
  if (debug != nullptr && c < 4) {
    for (int k = 0; k < 4; ++k) debug[c * 8 + k] = window[k];
    for (int k = 0; k < 4; ++k) debug[c * 8 + 4 + k] = weight[c * 4 + k];
    debug[c * 8 + 8 - 1] = static_cast<float>(slot);
  }
  out[c] = sum;
  slice[c] = window[1];
  slice[channels + c] = window[2];
  slice[2 * channels + c] = window[3];
}

/// The same four-tap window as `Conv1dStepKernel`, for the KDA step's three streams (q, k, v) at
/// once, with `SiluKernel`'s expression applied to each result. Each stream keeps its own window,
/// its own weight row and its own state slice, and every sum is the one the single-stream kernel
/// computes in the same order -- the three are independent, so fusing them is a launch-count change,
/// not an arithmetic one. It replaces six launches per KDA block (three convs, three silus).
__global__ void Conv1dStep3SiluKernel(const float* xq, const float* xk, const float* xv,
                                      const float* wq, const float* wk, const float* wv,
                                      float* state, float* outq, float* outk, float* outv,
                                      int channels) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const float* sources[3] = {xq, xk, xv};
  const float* weights[3] = {wq, wk, wv};
  float* outputs[3] = {outq, outk, outv};
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    float* slice = state + (static_cast<std::size_t>(s) * 3 + 0) * channels;
    const float window[4] = {slice[c], slice[channels + c], slice[2 * channels + c],
                             sources[s][c]};
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) {
      sum += weights[s][c * 4 + k] * window[k];
    }
    outputs[s][c] = sum / (1.0f + expf(-sum));
    slice[c] = window[1];
    slice[channels + c] = window[2];
    slice[2 * channels + c] = window[3];
  }
}

// The same four-tap window as Conv1dStepKernel, walked over a tile of rows: rows are
// convolved left to right inside the tile, so every row's sum sees the identical window
// values in the identical order and only the three rows before the tile have to be read
// back (from `x`, or from the carried state for the first three rows of the chunk).
__global__ void Conv1dRowsKernel(const float* x, const float* weight, float* state,
                                 float* out, int channels, int rows, int row_tile,
                                 int x_stride, int y_stride, int slot, int silu) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int first = blockIdx.y * row_tile;
  if (c >= channels || first >= rows) {
    return;
  }
  const int last = first + row_tile < rows ? first + row_tile : rows;
  float* slice = state + static_cast<std::size_t>(slot) * 3 * channels;
  const float* w = weight + c * 4;
  auto window_at = [&](int i) -> float {
    if (i >= 0) {
      return x[static_cast<std::size_t>(i) * x_stride + c];
    }
    return slice[static_cast<std::size_t>(i + 3) * channels + c];
  };
  float s0 = window_at(first - 3);
  float s1 = window_at(first - 2);
  float s2 = window_at(first - 1);
  for (int i = first; i < last; ++i) {
    const float v = x[static_cast<std::size_t>(i) * x_stride + c];
    float sum = 0.0f;
    sum += w[0] * s0;
    sum += w[1] * s1;
    sum += w[2] * s2;
    sum += w[3] * v;
    // `LaunchSilu` over the chunk buffer in the same launch: the identical expression on the
    // identical value, with the 16 KB per layer it used to re-read staying in a register.
    out[static_cast<std::size_t>(i) * y_stride + c] =
        silu != 0 ? sum / (1.0f + expf(-sum)) : sum;
    s0 = s1;
    s1 = s2;
    s2 = v;
  }
  if (last == rows) {
    slice[c] = s0;
    slice[channels + c] = s1;
    slice[2 * channels + c] = s2;
  }
}

__global__ void L2NormKernel(const float* x, float* y, int heads, int head_dim,
                             float eps) {
  const int head = blockIdx.x;
  if (head >= heads) {
    return;
  }
  const float* source = x + static_cast<std::size_t>(head) * head_dim;
  float* target = y + static_cast<std::size_t>(head) * head_dim;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    sum += source[i] * source[i];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  __shared__ float warp_sums[32];
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>((blockDim.x + 31) / 32); ++w) {
    total += warp_sums[w];
  }
  const float norm = sqrtf(total);
  const float scale = 1.0f / (norm < eps ? eps : norm);
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    target[i] = source[i] * scale;
  }
}

__global__ void L2NormRowsKernel(const float* x, float* y, int heads, int head_dim,
                                 int row_stride, float eps) {
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const float* source = x + static_cast<std::size_t>(row) * row_stride +
                        static_cast<std::size_t>(head) * head_dim;
  float* target = y + static_cast<std::size_t>(row) * row_stride +
                  static_cast<std::size_t>(head) * head_dim;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    sum += source[i] * source[i];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  __shared__ float warp_sums[32];
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>((blockDim.x + 31) / 32); ++w) {
    total += warp_sums[w];
  }
  const float norm = sqrtf(total);
  const float scale = 1.0f / (norm < eps ? eps : norm);
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    target[i] = source[i] * scale;
  }
}

/// Rotates one pair of dimensions of one head.
__device__ __forceinline__ void RotatePair(float* base, int i, int j, float angle) {
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  const float a = base[i];
  const float b = base[j];
  base[i] = a * cosine - b * sine;
  base[j] = a * sine + b * cosine;
}

__global__ void RopeKernel(float* x, int heads, int head_dim, int n_rot,
                           int position, float freq_base, int neox) {
  const int head = blockIdx.x;
  const int pair = threadIdx.x;
  const int pairs = n_rot / 2;
  if (head >= heads || pair >= pairs) {
    return;
  }
  float* base = x + static_cast<std::size_t>(head) * head_dim;
  // Same frequency layout as llama.cpp: inverse frequency over the rotary
  // dimensions, then multiplied by the position.
  const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(pair) /
                                               static_cast<float>(n_rot));
  const float angle = static_cast<float>(position) * inv_freq;
  if (neox != 0) {
    RotatePair(base, pair, pair + pairs, angle);
  } else {
    RotatePair(base, 2 * pair, 2 * pair + 1, angle);
  }
}

/// The same rotation for `rows` consecutive positions of a prefill chunk: `x` is
/// `[rows][heads][head_dim]` and row `r` is rotated for position `position0 + r`.
__global__ void RopeRowsKernel(float* x, int heads, int head_dim, int n_rot, int position0,
                               float freq_base, int neox) {
  const int head = blockIdx.x % heads;
  const int row = blockIdx.x / heads;
  const int pair = threadIdx.x;
  const int pairs = n_rot / 2;
  if (pair >= pairs) {
    return;
  }
  float* base = x + static_cast<std::size_t>(blockIdx.x) * head_dim;
  const int position = position0 + row;
  // Same frequency layout as `RopeKernel`; the arithmetic is unchanged, only the position
  // differs between rows.
  const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(pair) /
                                               static_cast<float>(n_rot));
  const float angle = static_cast<float>(position) * inv_freq;
  if (neox != 0) {
    RotatePair(base, pair, pair + pairs, angle);
  } else {
    RotatePair(base, 2 * pair, 2 * pair + 1, angle);
  }
}

/// One block per head; thread `j` owns row `j` of the transposed state, so no
/// two threads touch the same floats.
__global__ void DeltaRuleKernel(const float* q, const float* k, const float* v,
                                const float* g, const float* beta, float* state,
                                float* out, int heads, int head_dim,
                                float* debug) {
  const int head = blockIdx.x;
  if (head >= heads || threadIdx.x >= head_dim) {
    return;
  }
  const int j = threadIdx.x;
  extern __shared__ float shared[];  // exp(g) and k for the block
  float* decay = shared;
  float* k_shared = decay + head_dim;

  if (j < head_dim) {
    decay[j] = expf(g[head * head_dim + j]);
    k_shared[j] = k[head * head_dim + j];
  }
  __syncthreads();

  // The state is column-major: element (i, j) lives at (head*head_dim + i)*head_dim + j.
  // Each thread owns one column j and walks i, so threads touch consecutive addresses
  // on every pass. The row-major layout this used to have read 128 floats apart per
  // thread, which made all three passes uncoalesced.
  const std::size_t head_base = static_cast<std::size_t>(head) * head_dim;
  const auto at = [&](int i) {
    return state + (head_base + static_cast<std::size_t>(i)) * head_dim + j;
  };
  if (debug != nullptr && head == 0 && j == 0) {
    for (int i = 0; i < head_dim; ++i) debug[i] = *at(i);                 // pre
    for (int i = 0; i < head_dim; ++i) debug[head_dim + i] = decay[i];    // decay
  }
  for (int i = 0; i < head_dim; ++i) {
    *at(i) *= decay[i];
  }
  if (debug != nullptr && head == 0 && j == 0) {
    for (int i = 0; i < head_dim; ++i) debug[2 * head_dim + i] = *at(i);  // post
  }
  float dot = 0.0f;
  for (int i = 0; i < head_dim; ++i) {
    dot += *at(i) * k_shared[i];
  }
  if (debug != nullptr && head == 0 && j == 0) {
    for (int i = 0; i < head_dim; ++i) debug[3 * head_dim + i] = v[i];
    debug[4 * head_dim] = dot;
    debug[4 * head_dim + 1] = beta[head];
  }
  const float delta = (v[head * head_dim + j] - dot) * beta[head];
  for (int i = 0; i < head_dim; ++i) {
    *at(i) += k_shared[i] * delta;
  }
  const float* q_head = q + static_cast<std::size_t>(head) * head_dim;
  float sum = 0.0f;
  for (int i = 0; i < head_dim; ++i) {
    sum += *at(i) * q_head[i];
  }
  const float result = sum / sqrtf(static_cast<float>(head_dim));
  out[head * head_dim + j] = result;
  if (debug != nullptr && head == 0) {
    debug[7 * head_dim + j] = result;  // what this launch intends to write
  }
}

/// The decode delta rule with a head's state columns split across blocks of 32 threads, and the
/// state walked twice instead of four times.
///
/// The per-head kernel launched one 128-thread block per head -- 32 blocks on 40 CUs -- and read
/// the state twice and wrote it twice on top of that (`*= decay`, then `dot`, then `+= k*delta`,
/// then `q`): six passes over 2.1 MB per layer. Here a block owns 32 consecutive columns, which is
/// one coalesced 128-byte line per state row, so a head is `head_dim / 32` blocks and 35 layers
/// fill 128 blocks; and the decay is folded into the dot's pass while the update is folded into the
/// q read's, which is the same pairing `DeltaRuleChunkKernel` uses for a prefill chunk. Each thread
/// still owns one column and walks `i` ascending, and every value is computed by the shipped
/// kernel's expression -- the decayed value is what the dot multiplies, the updated value is what
/// the q read multiplies -- so the result is bit-identical.
__global__ void DeltaRuleStepWideKernel(const float* q, const float* k, const float* v,
                                        const float* g, const float* beta, float* state,
                                        float* out, int heads, int head_dim,
                                        int col_tile, int n_tiles) {
  const int head = blockIdx.x;
  const int tile = blockIdx.y;
  const int j = tile * col_tile + threadIdx.x;  // this thread's state column
  extern __shared__ float shared[];
  float* k_shared = shared;                     // [head_dim]
  float* q_shared = k_shared + head_dim;        // [head_dim]
  float* decay_shared = q_shared + head_dim;    // [head_dim]
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    k_shared[i] = k[head * head_dim + i];
    q_shared[i] = q[head * head_dim + i];
    decay_shared[i] = expf(g[head * head_dim + i]);
  }
  __syncthreads();
  const float beta_head = beta[head];
  const std::size_t head_base = static_cast<std::size_t>(head) * head_dim;
  const auto at = [&](int i) {
    return state + (head_base + static_cast<std::size_t>(i)) * head_dim + j;
  };
  float dot = 0.0f;
  for (int i = 0; i < head_dim; ++i) {
    float* cell = at(i);
    const float decayed = *cell * decay_shared[i];
    *cell = decayed;
    dot += decayed * k_shared[i];
  }
  const float delta = (v[head * head_dim + j] - dot) * beta_head;
  float sum = 0.0f;
  for (int i = 0; i < head_dim; ++i) {
    float* cell = at(i);
    const float updated = *cell + k_shared[i] * delta;
    *cell = updated;
    sum += updated * q_shared[i];
  }
  out[static_cast<std::size_t>(head) * head_dim + j] =
      sum / sqrtf(static_cast<float>(head_dim));
  (void)n_tiles;
}

/// The delta rule for a whole chunk in one launch: the per-row maths is identical to
/// DeltaRuleKernel (same order, same layout), but the recurrent state stays resident across the
/// chunk's rows instead of being read and written to global memory once per row. Each row does
/// two passes over the state instead of four: the decay and the dot share one pass (the decayed
/// value is written and used for the dot, exactly as the separate passes did), and the update
/// and the q read share the other (the updated value is written and used for the sum).
__global__ void DeltaRuleChunkKernel(const float* q, const float* k, const float* v,
                                     const float* g, const float* beta, float* state,
                                     float* out, int heads, int head_dim, int rows,
                                     int qkv_stride, int g_stride, int out_stride) {
  const int head = blockIdx.x;
  if (head >= heads || threadIdx.x >= head_dim) {
    return;
  }
  const int j = threadIdx.x;
  extern __shared__ float shared[];
  float* decay = shared;
  float* k_shared = decay + head_dim;
  const std::size_t head_base = static_cast<std::size_t>(head) * head_dim;
  const auto at = [&](int i) {
    return state + (head_base + static_cast<std::size_t>(i)) * head_dim + j;
  };
  for (int row = 0; row < rows; ++row) {
    const std::size_t qkv = static_cast<std::size_t>(row) * qkv_stride + head_base;
    __syncthreads();  // previous row's readers are done with the shared arrays
    decay[j] = expf(g[static_cast<std::size_t>(row) * g_stride + head_base + j]);
    k_shared[j] = k[qkv + j];
    __syncthreads();
    float dot = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
      float* cell = at(i);
      const float decayed = *cell * decay[i];
      *cell = decayed;
      dot += decayed * k_shared[i];
    }
    const float beta_row = beta[static_cast<std::size_t>(row) * heads + head];
    const float delta = (v[qkv + j] - dot) * beta_row;
    float sum = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
      float* cell = at(i);
      const float updated = *cell + k_shared[i] * delta;
      *cell = updated;
      sum += updated * q[qkv + i];
    }
    out[static_cast<std::size_t>(row) * out_stride + head_base + j] =
        sum / sqrtf(static_cast<float>(head_dim));
  }
}

/// The chunked (flash-linear-attention) form of the delta rule for a whole chunk.
///
/// `DeltaRuleChunkKernel` walks the chunk's rows in order, so its cost is the dependency
/// latency of 2 x head_dim dependent global accesses per row. This kernel reorders the same
/// recurrence into matmuls over sub-chunks of `kSub` rows: one block per head, thread j owns
/// state column j, and the sub-chunk's coupling is carried by two small Gram matrices instead
/// of by the row order.
///
/// With `cum_r[i]` the decay cumulated inside the sub-chunk and `M` the state at its start:
///   kn[r][i] = k_r[i] e^{-cum_r[i]}      kc[r][i] = k_r[i] e^{cum_r[i]}
///   qc[r][i] = q_r[i] e^{cum_r[i]}
///   A[s][u]  = kn[u] . kc[s]   (u < s)   strictly lower part of the UT transform
///   B[t][u]  = qc[t] . kn[u]   (u <= t)
///   delta[s] = beta_s (v_s - M kc[s] - sum_{u<s} A[s][u] delta[u])
///   o[t]     = (M qc[t] + sum_{u<=t} B[t][u] delta[u]) / sqrt(D)
///   M[j][i] += e^{cum_last[i]} sum_u kn[u][i] delta[u][j]
/// which is the per-token recursion with the intra-sub-chunk part solved in closed form and
/// the inter-sub-chunk part taken from the carried state. The forward substitution for delta
/// is the only sequential step left, and it is `kSub` deep.
///
/// `kSub = 16` is a numeric constraint, not a tuning choice: the model's gate is
/// `sigmoid(x) * kda.gate_lower_bound` with the bound at -5, so 16 rows cumulate to at worst
/// -80 and both `e^{cum}` and `e^{-cum}` stay inside fp32 (|exponent| < 88). At 32 rows the
/// worst case is -160 and `e^{-cum}` overflows, which is why the chunk is not split wider.
__global__ void DeltaRuleChunkwiseKernel(const float* q, const float* k, const float* v,
                                         const float* g, const float* beta, float* state,
                                         float* out, int heads, int head_dim, int rows,
                                         int qkv_stride, int g_stride, int out_stride) {
  constexpr int kSub = 16;
  const int head = blockIdx.x;
  const int j = threadIdx.x;  // state column, one thread per column
  const int dim = head_dim;
  const std::size_t head_base = static_cast<std::size_t>(head) * dim;
  const auto at = [&](int i) {
    return state + (head_base + static_cast<std::size_t>(i)) * dim + j;
  };
  const float inv_sqrt = 1.0f / sqrtf(static_cast<float>(dim));
  extern __shared__ float shared[];
  // The three scaled copies of the sub-chunk are stored transposed (i-major) so a thread
  // reads all 16 rows of one i with four aligned float4 loads.
  float* kn_t = shared;                          // [dim][kSub]  k e^{-cum}
  float* kc_t = kn_t + dim * kSub;               // [dim][kSub]  k e^{cum}
  float* qc_t = kc_t + dim * kSub;               // [dim][kSub]  q e^{cum}
  float* a_ut = qc_t + dim * kSub;               // [kSub][kSub]
  float* b_ut = a_ut + kSub * kSub;              // [kSub][kSub]
  float* delta = b_ut + kSub * kSub;             // [kSub][dim]
  float* scale = delta + kSub * dim;             // [dim]  e^{cum_last}
  float* dot = scale + dim;                      // [kSub][dim]  M kc[s], then delta

  for (int r0 = 0; r0 < rows; r0 += kSub) {
    const int nrows = (rows - r0 < kSub) ? (rows - r0) : kSub;
    // One thread per state column computes the cumulated decay of that column and writes the
    // three scaled copies of the sub-chunk's rows.
    float cum = 0.0f;
    for (int r = 0; r < nrows; ++r) {
      const std::size_t row = static_cast<std::size_t>(r0 + r);
      cum += g[row * g_stride + head_base + j];
      const float up = expf(cum);
      const float down = expf(-cum);
      const std::size_t qkv = row * qkv_stride + head_base;
      const float kk = k[qkv + j];
      kn_t[j * kSub + r] = kk * down;
      kc_t[j * kSub + r] = kk * up;
      qc_t[j * kSub + r] = q[qkv + j] * up;
    }
    scale[j] = expf(cum);
    // A tail shorter than kSub contributes nothing; zero it -- both the scaled rows the two
    // matmul passes read and this column's delta slots the state update multiplies -- so a
    // partial sub-chunk never combines a zeroed row with a stale shared value. `delta` is
    // the one that has to be cleared explicitly: on the first sub-chunk of a launch it holds
    // whatever the previous block left in LDS, and `0 * NaN` in the update would write NaN
    // into this column of the recurrent state. That is why a pass whose row count is not a
    // multiple of `kSub` (the last pass of every serving prompt) produced a per-process
    // decode: the NaN pattern came from the LDS residue, not from the arithmetic.
    for (int r = nrows; r < kSub; ++r) {
      kn_t[j * kSub + r] = 0.0f;
      kc_t[j * kSub + r] = 0.0f;
      qc_t[j * kSub + r] = 0.0f;
      delta[r * dim + j] = 0.0f;
    }
    __syncthreads();

    // dot[s][j] = sum_i M[j][i] kc[s][i]: the sub-chunk's keys against the carried state.
    float acc[kSub];
#pragma unroll
    for (int s = 0; s < kSub; ++s) acc[s] = 0.0f;
    for (int i = 0; i < dim; ++i) {
      const float cell = *at(i);
      const float4 a0 = *reinterpret_cast<const float4*>(kc_t + i * kSub);
      const float4 a1 = *reinterpret_cast<const float4*>(kc_t + i * kSub + 4);
      const float4 a2 = *reinterpret_cast<const float4*>(kc_t + i * kSub + 8);
      const float4 a3 = *reinterpret_cast<const float4*>(kc_t + i * kSub + 12);
      acc[0] += cell * a0.x; acc[1] += cell * a0.y;
      acc[2] += cell * a0.z; acc[3] += cell * a0.w;
      acc[4] += cell * a1.x; acc[5] += cell * a1.y;
      acc[6] += cell * a1.z; acc[7] += cell * a1.w;
      acc[8] += cell * a2.x; acc[9] += cell * a2.y;
      acc[10] += cell * a2.z; acc[11] += cell * a2.w;
      acc[12] += cell * a3.x; acc[13] += cell * a3.y;
      acc[14] += cell * a3.z; acc[15] += cell * a3.w;
    }
#pragma unroll
    for (int s = 0; s < kSub; ++s) dot[s * dim + j] = acc[s];
    __syncthreads();

    // Thread t covers row s = t / (kSub / 2) and the pair of columns u = t % 8, t % 8 + 8:
    // A[s][u] = kn[u] . kc[s] (u < s) and B[t][u] = qc[t] . kn[u] (u <= t).
    {
      const int s = threadIdx.x / (kSub / 2);
      const int u0 = threadIdx.x % (kSub / 2);
      float lower[2] = {0.0f, 0.0f};
      float upper[2] = {0.0f, 0.0f};
      for (int i = 0; i < dim; ++i) {
        const float qc = qc_t[i * kSub + s];
        const float kc = kc_t[i * kSub + s];
        const float kn0 = kn_t[i * kSub + u0];
        const float kn1 = kn_t[i * kSub + u0 + kSub / 2];
        lower[0] += kn0 * kc;
        lower[1] += kn1 * kc;
        upper[0] += qc * kn0;
        upper[1] += qc * kn1;
      }
      if (u0 < s) a_ut[s * kSub + u0] = lower[0];
      if (u0 + kSub / 2 < s) a_ut[s * kSub + u0 + kSub / 2] = lower[1];
      if (u0 <= s) b_ut[s * kSub + u0] = upper[0];
      if (u0 + kSub / 2 <= s) b_ut[s * kSub + u0 + kSub / 2] = upper[1];
    }
    __syncthreads();

    // Forward substitution for the UT transform: one step per row of the sub-chunk, every
    // state column in parallel. Row s reads only delta[u] for u < s, which this thread wrote.
    for (int s = 0; s < nrows; ++s) {
      float sum = dot[s * dim + j];
      for (int u = 0; u < s; ++u) sum += a_ut[s * kSub + u] * delta[u * dim + j];
      const float beta_row = beta[static_cast<std::size_t>(r0 + s) * heads + head];
      const std::size_t qkv = static_cast<std::size_t>(r0 + s) * qkv_stride + head_base;
      delta[s * dim + j] = (v[qkv + j] - sum) * beta_row;
    }
    __syncthreads();

    // Output and state update in one pass: the cell is read for the inter-sub-chunk term
    // before the updated value is written back.
    float dcol[kSub];
#pragma unroll
    for (int u = 0; u < kSub; ++u) dcol[u] = delta[u * dim + j];
    float acc2[kSub];
#pragma unroll
    for (int t = 0; t < kSub; ++t) acc2[t] = 0.0f;
    for (int i = 0; i < dim; ++i) {
      float* cell = at(i);
      const float m = *cell;
      const float4 c0 = *reinterpret_cast<const float4*>(qc_t + i * kSub);
      const float4 c1 = *reinterpret_cast<const float4*>(qc_t + i * kSub + 4);
      const float4 c2 = *reinterpret_cast<const float4*>(qc_t + i * kSub + 8);
      const float4 c3 = *reinterpret_cast<const float4*>(qc_t + i * kSub + 12);
      const float4 n0 = *reinterpret_cast<const float4*>(kn_t + i * kSub);
      const float4 n1 = *reinterpret_cast<const float4*>(kn_t + i * kSub + 4);
      const float4 n2 = *reinterpret_cast<const float4*>(kn_t + i * kSub + 8);
      const float4 n3 = *reinterpret_cast<const float4*>(kn_t + i * kSub + 12);
      acc2[0] += m * c0.x; acc2[1] += m * c0.y;
      acc2[2] += m * c0.z; acc2[3] += m * c0.w;
      acc2[4] += m * c1.x; acc2[5] += m * c1.y;
      acc2[6] += m * c1.z; acc2[7] += m * c1.w;
      acc2[8] += m * c2.x; acc2[9] += m * c2.y;
      acc2[10] += m * c2.z; acc2[11] += m * c2.w;
      acc2[12] += m * c3.x; acc2[13] += m * c3.y;
      acc2[14] += m * c3.z; acc2[15] += m * c3.w;
      float update = 0.0f;
      update += n0.x * dcol[0] + n0.y * dcol[1] + n0.z * dcol[2] + n0.w * dcol[3];
      update += n1.x * dcol[4] + n1.y * dcol[5] + n1.z * dcol[6] + n1.w * dcol[7];
      update += n2.x * dcol[8] + n2.y * dcol[9] + n2.z * dcol[10] + n2.w * dcol[11];
      update += n3.x * dcol[12] + n3.y * dcol[13] + n3.z * dcol[14] + n3.w * dcol[15];
      *cell = (m + update) * scale[i];
    }
    for (int t = 0; t < nrows; ++t) {
      float sum = acc2[t];
      for (int u = 0; u <= t; ++u) sum += b_ut[t * kSub + u] * dcol[u];
      out[static_cast<std::size_t>(r0 + t) * out_stride + head_base + j] = sum * inv_sqrt;
    }
    __syncthreads();
  }
}

__global__ void ArgmaxKernel(const float* x, int count, std::int32_t* result) {
  // Phase 1: each thread's best over its stride, reduced within the warp and
  // then across warps. Ties resolve to the lower index (deterministic).
  __shared__ float best_value[8];
  __shared__ int best_index[8];
  float local_value = -INFINITY;
  int local_index = 0;
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const float value = x[i];
    if (value > local_value) {
      local_value = value;
      local_index = i;
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down(local_value, offset);
    const int other_index = __shfl_down(local_index, offset);
    if (other > local_value) {
      local_value = other;
      local_index = other_index;
    }
  }
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    best_value[warp] = local_value;
    best_index[warp] = local_index;
  }
  __syncthreads();
  const int warps = static_cast<int>(blockDim.x) / 32;
  if (threadIdx.x == 0) {
    int winner = 0;
    for (int w = 1; w < warps; ++w) {
      if (best_value[w] > best_value[winner]) {
        winner = w;
      }
    }
    *result = best_index[winner];
  }
}

__global__ void MulIntoKernel(const float* a, const float* b, float* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = a[i] * b[i];
  }
}

__global__ void AxpyKernel(float* y, const float* z, float scale, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    y[i] += scale * z[i];
  }
}

}  // namespace

void LaunchConv1dStep(const float* x, const float* weight, float* state,
                      std::size_t channels, std::size_t slot, float* out,
                      hipStream_t stream, float* debug) {
  const int blocks = static_cast<int>((channels + kThreads - 1) / kThreads);
  Conv1dStepKernel<<<blocks, kThreads, 0, stream>>>(
      x, weight, state, out, static_cast<int>(channels), static_cast<int>(slot),
      debug);
}

void LaunchConv1dStep3Silu(const float* xq, const float* xk, const float* xv,
                           const float* wq, const float* wk, const float* wv,
                           float* state, float* outq, float* outk, float* outv,
                           std::size_t channels, hipStream_t stream) {
  const int blocks = static_cast<int>((channels + kThreads - 1) / kThreads);
  Conv1dStep3SiluKernel<<<blocks, kThreads, 0, stream>>>(
      xq, xk, xv, wq, wk, wv, state, outq, outk, outv, static_cast<int>(channels));
}

void LaunchConv1dRows(const float* x, const float* weight, float* state,
                      std::size_t channels, std::size_t rows, std::size_t x_stride,
                      std::size_t slot, float* out, std::size_t y_stride,
                      hipStream_t stream, bool silu) {
  // Rows per block: enough tiles to fill the GPU on a chunk, and each tile re-reads only
  // the three rows the tile before it ended on.
  constexpr std::size_t kRowTile = 32;
  const dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
                  static_cast<unsigned>((rows + kRowTile - 1) / kRowTile));
  Conv1dRowsKernel<<<grid, kThreads, 0, stream>>>(
      x, weight, state, out, static_cast<int>(channels), static_cast<int>(rows),
      static_cast<int>(kRowTile), static_cast<int>(x_stride), static_cast<int>(y_stride),
      static_cast<int>(slot), silu ? 1 : 0);
}

void LaunchL2Norm(const float* x, float* y, std::size_t heads,
                  std::size_t head_dim, float eps, hipStream_t stream) {
  L2NormKernel<<<static_cast<int>(heads), 128, 0, stream>>>(
      x, y, static_cast<int>(heads), static_cast<int>(head_dim), eps);
}

void LaunchL2NormRows(const float* x, float* y, std::size_t heads,
                      std::size_t head_dim, std::size_t rows, std::size_t row_stride,
                      float eps, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(rows));
  L2NormRowsKernel<<<grid, 128, 0, stream>>>(
      x, y, static_cast<int>(heads), static_cast<int>(head_dim),
      static_cast<int>(row_stride), eps);
}

void LaunchRope(float* x, std::size_t heads, std::size_t head_dim,
                std::size_t n_rot, std::size_t position, float freq_base,
                bool neox, hipStream_t stream) {
  const int pairs = static_cast<int>(n_rot / 2);
  RopeKernel<<<static_cast<int>(heads), pairs, 0, stream>>>(
      x, static_cast<int>(heads), static_cast<int>(head_dim),
      static_cast<int>(n_rot), static_cast<int>(position), freq_base,
      neox ? 1 : 0);
}

void LaunchRopeRows(float* x, std::size_t rows, std::size_t heads,
                    std::size_t head_dim, std::size_t n_rot, std::size_t position0,
                    float freq_base, bool neox, hipStream_t stream) {
  const int pairs = static_cast<int>(n_rot / 2);
  RopeRowsKernel<<<static_cast<int>(rows * heads), pairs, 0, stream>>>(
      x, static_cast<int>(heads), static_cast<int>(head_dim), static_cast<int>(n_rot),
      static_cast<int>(position0), freq_base, neox ? 1 : 0);
}

void LaunchDeltaRuleStep(const float* q, const float* k, const float* v,
                         const float* g, const float* beta, float* state,
                         float* out, std::size_t heads, std::size_t head_dim,
                         hipStream_t stream, float* debug) {
  const std::size_t shared = 2 * head_dim * sizeof(float);
  DeltaRuleKernel<<<static_cast<int>(heads), static_cast<int>(head_dim),
                    shared, stream>>>(q, k, v, g, beta, state, out,
                                      static_cast<int>(heads),
                                      static_cast<int>(head_dim), debug);
}

void LaunchDeltaRuleStepWide(const float* q, const float* k, const float* v,
                             const float* g, const float* beta, float* state,
                             float* out, std::size_t heads, std::size_t head_dim,
                             hipStream_t stream) {
  constexpr int kColTile = 32;
  const int n_tiles = static_cast<int>((head_dim + kColTile - 1) / kColTile);
  const std::size_t shared = 3 * head_dim * sizeof(float);
  const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(n_tiles));
  DeltaRuleStepWideKernel<<<grid, kColTile, shared, stream>>>(
      q, k, v, g, beta, state, out, static_cast<int>(heads), static_cast<int>(head_dim),
      kColTile, n_tiles);
}

void LaunchDeltaRuleChunk(const float* q, const float* k, const float* v,
                          const float* g, const float* beta, float* state, float* out,
                          std::size_t heads, std::size_t head_dim, std::size_t rows,
                          std::size_t qkv_stride, std::size_t g_stride,
                          std::size_t out_stride, hipStream_t stream) {
  const std::size_t shared = 2 * head_dim * sizeof(float);
  DeltaRuleChunkKernel<<<static_cast<int>(heads), static_cast<int>(head_dim), shared,
                         stream>>>(q, k, v, g, beta, state, out,
                                   static_cast<int>(heads), static_cast<int>(head_dim),
                                   static_cast<int>(rows), static_cast<int>(qkv_stride),
                                   static_cast<int>(g_stride), static_cast<int>(out_stride));
}

void LaunchDeltaRuleChunkwise(const float* q, const float* k, const float* v,
                              const float* g, const float* beta, float* state, float* out,
                              std::size_t heads, std::size_t head_dim, std::size_t rows,
                              std::size_t qkv_stride, std::size_t g_stride,
                              std::size_t out_stride, hipStream_t stream) {
  constexpr int kSub = 16;
  // kn_t, kc_t, qc_t ([dim][kSub] each), a_ut, b_ut ([kSub][kSub]), delta ([kSub][dim]),
  // scale ([dim]) and dot ([kSub][dim]).
  const std::size_t shared =
      (3 * head_dim * kSub + 2 * kSub * kSub + kSub * head_dim + head_dim +
       kSub * head_dim) * sizeof(float);
  DeltaRuleChunkwiseKernel<<<static_cast<int>(heads), static_cast<int>(head_dim), shared,
                             stream>>>(q, k, v, g, beta, state, out,
                                       static_cast<int>(heads), static_cast<int>(head_dim),
                                       static_cast<int>(rows), static_cast<int>(qkv_stride),
                                       static_cast<int>(g_stride),
                                       static_cast<int>(out_stride));
}

void LaunchArgmax(const float* x, std::size_t count, std::int32_t* result,
                  hipStream_t stream) {
  ArgmaxKernel<<<1, kThreads, 0, stream>>>(x, static_cast<int>(count), result);
}

void LaunchMulInto(const float* a, const float* b, float* out, std::size_t count,
                   hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  MulIntoKernel<<<blocks, kThreads, 0, stream>>>(a, b, out, static_cast<int>(count));
}

void LaunchAxpy(float* y, const float* z, float scale, std::size_t count,
                hipStream_t stream) {
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  AxpyKernel<<<blocks, kThreads, 0, stream>>>(y, z, scale, count);
}

}  // namespace gufo::ext::ling3_air::hip
