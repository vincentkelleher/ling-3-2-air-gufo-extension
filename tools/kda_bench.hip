// Standalone microbenchmark and numeric check for the chunkwise KDA delta rule on
// the model's real shapes: heads = 32, head_dim = 128, so one KDA row is 4096 wide
// (kda_inner) and the state is [heads][128][128] fp32, stored column-major
// (state[(head*128 + i)*128 + j] == M[j][i], i the k dimension).
//
// Two kernels:
//   row-sequential -- DeltaRuleChunkKernel copied verbatim from src/hip/layers.hip
//                     (commit ce8b672): one block per head, thread j owns state
//                     column j, 256 rows walked in order, two passes over the state
//                     per row. This is what prefill runs today.
//   chunkwise      -- the flash-linear-attention chunked delta rule: sub-chunks of
//                     C rows, the intra-sub-chunk contribution from the UT transform
//                     (delta = (I + tril(diag(beta) A))^-1 diag(beta) (v - M k')),
//                     the inter-sub-chunk contribution from the carried state, and
//                     every sub-chunk's work as matmuls over the 128x128 state.
//
// Gate range: the model's gate is sigmoid(x) * kda.gate_lower_bound with
// gate_lower_bound = -5, so g in [-5, 0]. Cumulating 16 rows stays >= -80, i.e.
// exp(+-cum) stays inside fp32 (|x| < 88 for both factors), which is why the
// sub-chunk is 16 rows: 32 rows would reach exp(160) and overflow. The synthetic
// data below reproduces that bound (g = -5 * sigmoid(normal), and a worst-case
// variant with every g at -5).
//
// Build: hipcc -O3 --offload-arch=gfx1151 tools/kda_bench.hip -o /work/kdabench
// Usage: kdabench [rows ...]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHeads = 32;    // model attention heads / KDA heads
constexpr int kDim = 128;     // kda.head_dim
constexpr int kInner = kHeads * kDim;  // kda_inner = 4096
constexpr int kSub = 16;      // chunkwise sub-chunk rows
constexpr int kThreads = kDim;

// ---------------------------------------------------------------- reference form

/// Verbatim copy of DeltaRuleChunkKernel from src/hip/layers.hip (ce8b672).
__global__ void RowSequentialKernel(const float* q, const float* k, const float* v,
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
    __syncthreads();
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

// ------------------------------------------------------------------ chunkwise

/// Per head, the whole chunk in one block: thread j owns state column j (the same
/// column the row-sequential kernel walks), and the chunk is processed in sub-chunks
/// of 16 rows whose four matmuls run over all i in parallel.
///
/// With cum_r[i] = sum_{p<=r} g_p[i] inside the sub-chunk and M = state at the
/// sub-chunk start, the exact recursion unfolds to
///   kn[r][i] = k_r[i] e^{-cum_r[i]}      kc[r][i] = k_r[i] e^{cum_r[i]}
///   qc[r][i] = q_r[i] e^{cum_r[i]}
///   A[s][u]  = kn[u] . kc[s]   (u < s)   -- the UT transform's strictly lower part
///   B[t][u]  = qc[t] . kn[u]   (u <= t)
///   delta[s] = beta_s (v_s - M kc[s] - sum_{u<s} A[s][u] delta[u])
///   o[t]     = M qc[t] / sqrt(D) + sum_{u<=t} B[t][u] delta[u] / sqrt(D)
///   M       += e^{cum_last} (kn^T delta)          (row-wise scale, per i)
/// which is the per-token recurrence, reordered: A and B carry the intra-sub-chunk
/// coupling, M carries the state from before the sub-chunk.
__global__ void ChunkwiseKernel(const float* q, const float* k, const float* v,
                                const float* g, const float* beta, float* state,
                                float* out, int heads, int head_dim, int rows,
                                int qkv_stride, int g_stride, int out_stride) {
  const int head = blockIdx.x;
  const int j = threadIdx.x;  // state column
  const int dim = head_dim;
  const int sub = kSub;
  extern __shared__ float shared[];
  // Transposed (i-major) so one thread reads the sub-chunk's 16 values of one i with
  // four aligned float4 loads.
  float* kn_t = shared;                       // [dim][sub]  k e^{-cum}
  float* kc_t = kn_t + dim * sub;             // [dim][sub]  k e^{cum}
  float* qc_t = kc_t + dim * sub;             // [dim][sub]  q e^{cum}
  float* a_ut = qc_t + dim * sub;             // [sub][sub]
  float* b_ut = a_ut + sub * sub;             // [sub][sub]
  float* delta = b_ut + sub * sub;            // [sub][dim]
  float* scale = delta + sub * dim;           // [dim]  e^{cum_last}
  float* dot = scale + dim;                   // [sub][dim]  M kc[s], then delta
  const std::size_t head_base = static_cast<std::size_t>(head) * dim;
  const auto at = [&](int i) {
    return state + (head_base + static_cast<std::size_t>(i)) * dim + j;
  };
  const float inv_sqrt = 1.0f / sqrtf(static_cast<float>(dim));

  for (int r0 = 0; r0 < rows; r0 += sub) {
    const int nrows = (rows - r0 < sub) ? (rows - r0) : sub;
    // 1. cumulative decay and the three scaled copies of the sub-chunk's rows.
    float cum = 0.0f;
    for (int r = 0; r < nrows; ++r) {
      const std::size_t gq = static_cast<std::size_t>(r0 + r);
      cum += g[gq * g_stride + head_base + j];
      const float up = expf(cum);
      const float down = expf(-cum);
      const std::size_t qkv = gq * qkv_stride + head_base;
      const float kk = k[qkv + j];
      kn_t[j * sub + r] = kk * down;
      kc_t[j * sub + r] = kk * up;
      qc_t[j * sub + r] = q[qkv + j] * up;
    }
    // Rows past the end of the chunk contribute nothing; zero them so the update
    // never multiplies a stale (possibly inf) shared value by a zero delta.
    for (int r = nrows; r < sub; ++r) {
      kn_t[j * sub + r] = 0.0f;
      kc_t[j * sub + r] = 0.0f;
      qc_t[j * sub + r] = 0.0f;
    }
    scale[j] = expf(cum);
    __syncthreads();

    // 2. dot[s][j] = sum_i M[j][i] kc[s][i]  (what M k_s is for the sub-chunk).
    float acc[kSub];
#pragma unroll
    for (int s = 0; s < kSub; ++s) acc[s] = 0.0f;
    for (int i = 0; i < dim; ++i) {
      const float cell = *at(i);
      const float4 a0 = *reinterpret_cast<const float4*>(kc_t + i * sub);
      const float4 a1 = *reinterpret_cast<const float4*>(kc_t + i * sub + 4);
      const float4 a2 = *reinterpret_cast<const float4*>(kc_t + i * sub + 8);
      const float4 a3 = *reinterpret_cast<const float4*>(kc_t + i * sub + 12);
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

    // 3. UT transforms: A[s][u] = kn[u].kc[s] (u < s), B[t][u] = qc[t].kn[u] (u <= t).
    //    Thread t covers rows s = t / (sub/2), pair p = t % (sub/2) -> u = p, p + sub/2.
    {
      const int s = threadIdx.x / (kSub / 2);
      const int u0 = threadIdx.x % (kSub / 2);
      float lower[2] = {0.0f, 0.0f};
      float upper[2] = {0.0f, 0.0f};
      for (int i = 0; i < dim; ++i) {
        const float qc = qc_t[i * sub + s];
        const float kc = kc_t[i * sub + s];
        const float kn0 = kn_t[i * sub + u0];
        const float kn1 = kn_t[i * sub + u0 + kSub / 2];
        lower[0] += kn0 * kc;
        lower[1] += kn1 * kc;
        upper[0] += qc * kn0;
        upper[1] += qc * kn1;
      }
      if (u0 < s) a_ut[s * sub + u0] = lower[0];
      if (u0 + kSub / 2 < s) a_ut[s * sub + u0 + kSub / 2] = lower[1];
      if (u0 <= s) b_ut[s * sub + u0] = upper[0];
      if (u0 + kSub / 2 <= s) b_ut[s * sub + u0 + kSub / 2] = upper[1];
    }
    __syncthreads();

    // 4. Forward substitution for the UT transform: one step per row, all 128 columns
    //    in parallel. This is the only sequential part left, and it is 16 deep.
    for (int s = 0; s < nrows; ++s) {
      float sum = dot[s * dim + j];
      for (int u = 0; u < s; ++u) sum += a_ut[s * sub + u] * delta[u * dim + j];
      const float beta_row = beta[static_cast<std::size_t>(r0 + s) * heads + head];
      const std::size_t qkv = static_cast<std::size_t>(r0 + s) * qkv_stride + head_base;
      delta[s * dim + j] = (v[qkv + j] - sum) * beta_row;
    }
    __syncthreads();

    // 5. Output and state update in one pass over the state: read the cell for the
    //    inter-sub-chunk term, then write the updated cell back.
    float dcol[kSub];
#pragma unroll
    for (int u = 0; u < kSub; ++u) dcol[u] = delta[u * dim + j];
    float acc2[kSub];
#pragma unroll
    for (int t = 0; t < kSub; ++t) acc2[t] = 0.0f;
    for (int i = 0; i < dim; ++i) {
      float* cell = at(i);
      const float m = *cell;
      const float4 c0 = *reinterpret_cast<const float4*>(qc_t + i * sub);
      const float4 c1 = *reinterpret_cast<const float4*>(qc_t + i * sub + 4);
      const float4 c2 = *reinterpret_cast<const float4*>(qc_t + i * sub + 8);
      const float4 c3 = *reinterpret_cast<const float4*>(qc_t + i * sub + 12);
      const float4 n0 = *reinterpret_cast<const float4*>(kn_t + i * sub);
      const float4 n1 = *reinterpret_cast<const float4*>(kn_t + i * sub + 4);
      const float4 n2 = *reinterpret_cast<const float4*>(kn_t + i * sub + 8);
      const float4 n3 = *reinterpret_cast<const float4*>(kn_t + i * sub + 12);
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
    // o[t] = acc2[t] + sum_{u<=t} B[t][u] delta[u]
    for (int t = 0; t < nrows; ++t) {
      float sum = acc2[t];
      for (int u = 0; u <= t; ++u) sum += b_ut[t * sub + u] * dcol[u];
      out[static_cast<std::size_t>(r0 + t) * out_stride + head_base + j] = sum * inv_sqrt;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------- harness

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "hip error %s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> row_counts = {32, 64, 128, 256};
  bool worst_case = false;
  for (int a = 1; a < argc; ++a) {
    if (std::string(argv[a]) == "worst") {
      worst_case = true;
    } else {
      row_counts.push_back(std::atoi(argv[a]));
    }
  }
  int device = 0;
  hipDeviceProp_t props{};
  Check(hipGetDeviceProperties(&props, device), "props");
  std::printf("device: %s, %d CUs\n", props.name, props.multiProcessorCount);

  const int max_rows = 256;
  const std::size_t row_floats = static_cast<std::size_t>(max_rows) * kInner;
  std::vector<float> q(row_floats), k(row_floats), v(row_floats), g(row_floats);
  std::vector<float> beta(static_cast<std::size_t>(max_rows) * kHeads);
  std::mt19937 rng(1234);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  for (std::size_t i = 0; i < row_floats; ++i) {
    q[i] = uniform(rng);
    k[i] = uniform(rng);
    v[i] = uniform(rng);
    // The model's gate: sigmoid(x) * -5. "worst" pins every element at the bound, so
    // the sub-chunk's cumulative decay is the extreme case (-80 over 16 rows).
    g[i] = worst_case ? -5.0f : -5.0f / (1.0f + std::exp(-1.5f * normal(rng)));
  }
  for (auto& value : beta) value = 1.0f / (1.0f + std::exp(-normal(rng)));

  const std::size_t state_count = static_cast<std::size_t>(kHeads) * kDim * kDim;
  std::vector<float> state0(state_count);
  for (auto& value : state0) value = 0.1f * uniform(rng);

  float *dq, *dk, *dv, *dg, *db, *ds_ref, *ds_new, *dy_ref, *dy_new;
  Check(hipMalloc(&dq, q.size() * sizeof(float)), "q");
  Check(hipMalloc(&dk, k.size() * sizeof(float)), "k");
  Check(hipMalloc(&dv, v.size() * sizeof(float)), "v");
  Check(hipMalloc(&dg, g.size() * sizeof(float)), "g");
  Check(hipMalloc(&db, beta.size() * sizeof(float)), "beta");
  Check(hipMalloc(&ds_ref, state_count * sizeof(float)), "state ref");
  Check(hipMalloc(&ds_new, state_count * sizeof(float)), "state new");
  Check(hipMalloc(&dy_ref, q.size() * sizeof(float)), "out ref");
  Check(hipMalloc(&dy_new, q.size() * sizeof(float)), "out new");
  Check(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice), "copy q");
  Check(hipMemcpy(dk, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice), "copy k");
  Check(hipMemcpy(dv, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice), "copy v");
  Check(hipMemcpy(dg, g.data(), g.size() * sizeof(float), hipMemcpyHostToDevice), "copy g");
  Check(hipMemcpy(db, beta.data(), beta.size() * sizeof(float), hipMemcpyHostToDevice), "copy beta");

  const std::size_t shared_seq = 2 * kDim * sizeof(float);
  const std::size_t shared_new =
      (3 * kDim * kSub + 2 * kSub * kSub + kSub * kDim + kDim + kSub * kDim) * sizeof(float);
  std::printf("chunkwise: sub-chunk %d rows, %d threads, %.1f KB shared\n", kSub, kThreads,
              static_cast<double>(shared_new) / 1024.0);

  const int reps = 20;
  std::printf("\n%-6s %12s %12s %8s   %10s %10s\n", "rows", "row-seq ms", "chunkwise ms",
              "speedup", "out maxabs", "state maxabs");
  for (const int rows : row_counts) {
    Check(hipMemcpy(ds_ref, state0.data(), state_count * sizeof(float), hipMemcpyHostToDevice), "state");
    Check(hipMemcpy(ds_new, state0.data(), state_count * sizeof(float), hipMemcpyHostToDevice), "state");
    Check(hipMemset(dy_ref, 0, q.size() * sizeof(float)), "memset");
    Check(hipMemset(dy_new, 0, q.size() * sizeof(float)), "memset");
    RowSequentialKernel<<<kHeads, kThreads, shared_seq>>>(
        dq, dk, dv, dg, db, ds_ref, dy_ref, kHeads, kDim, rows, kInner, kInner, kInner);
    ChunkwiseKernel<<<kHeads, kThreads, shared_new>>>(
        dq, dk, dv, dg, db, ds_new, dy_new, kHeads, kDim, rows, kInner, kInner, kInner);
    Check(hipDeviceSynchronize(), "sync");

    const std::size_t out_count = static_cast<std::size_t>(rows) * kInner;
    std::vector<float> out_ref(out_count), out_new(out_count), st_ref(state_count),
        st_new(state_count);
    Check(hipMemcpy(out_ref.data(), dy_ref, out_count * sizeof(float), hipMemcpyDeviceToHost), "out");
    Check(hipMemcpy(out_new.data(), dy_new, out_count * sizeof(float), hipMemcpyDeviceToHost), "out");
    Check(hipMemcpy(st_ref.data(), ds_ref, state_count * sizeof(float), hipMemcpyDeviceToHost), "st");
    Check(hipMemcpy(st_new.data(), ds_new, state_count * sizeof(float), hipMemcpyDeviceToHost), "st");
    double out_abs = 0.0, state_abs = 0.0, state_ref = 0.0, out_ref_max = 0.0;
    for (std::size_t i = 0; i < out_count; ++i) {
      out_abs = std::max(out_abs, std::fabs(static_cast<double>(out_new[i]) - out_ref[i]));
      out_ref_max = std::max(out_ref_max, std::fabs(static_cast<double>(out_ref[i])));
    }
    for (std::size_t i = 0; i < state_count; ++i) {
      state_abs = std::max(state_abs, std::fabs(static_cast<double>(st_new[i]) - st_ref[i]));
      state_ref = std::max(state_ref, std::fabs(static_cast<double>(st_ref[i])));
    }

    double ms_seq = 0.0, ms_new = 0.0;
    for (const bool chunked : {false, true}) {
      std::vector<double> times;
      for (int rep = 0; rep < reps; ++rep) {
        hipEvent_t start, stop;
        Check(hipEventCreate(&start), "event");
        Check(hipEventCreate(&stop), "event");
        Check(hipEventRecord(start), "record");
        if (chunked) {
          ChunkwiseKernel<<<kHeads, kThreads, shared_new>>>(
              dq, dk, dv, dg, db, ds_new, dy_new, kHeads, kDim, rows, kInner, kInner, kInner);
        } else {
          RowSequentialKernel<<<kHeads, kThreads, shared_seq>>>(
              dq, dk, dv, dg, db, ds_ref, dy_ref, kHeads, kDim, rows, kInner, kInner, kInner);
        }
        Check(hipEventRecord(stop), "record");
        Check(hipEventSynchronize(stop), "sync");
        float ms = 0.0f;
        Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
        times.push_back(ms);
        Check(hipEventDestroy(start), "destroy");
        Check(hipEventDestroy(stop), "destroy");
      }
      (chunked ? ms_new : ms_seq) = Median(times);
    }
    std::printf("%-6d %12.3f %12.3f %7.2fx   %10.3e %10.3e  (state rel %.2e, out max %.2e)\n",
                rows, ms_seq, ms_new, ms_seq / ms_new, out_abs, state_abs,
                state_ref > 0.0 ? state_abs / state_ref : 0.0, out_ref_max);
  }
  Check(hipFree(dq), "free");
  Check(hipFree(dk), "free");
  Check(hipFree(dv), "free");
  Check(hipFree(dg), "free");
  Check(hipFree(db), "free");
  Check(hipFree(ds_ref), "free");
  Check(hipFree(ds_new), "free");
  Check(hipFree(dy_ref), "free");
  Check(hipFree(dy_new), "free");
  return 0;
}
