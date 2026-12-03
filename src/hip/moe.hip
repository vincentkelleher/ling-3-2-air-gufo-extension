#include "src/hip/moe.hpp"

#include <cstdio>
#include <cstdlib>

#include "src/hip/layers.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::ext::ling3_air::hip {
namespace {

constexpr int kMaxExperts = 512;
constexpr int kThreads = 256;

/// Counts and scatters (token slot) pairs into per-expert buckets.
__global__ void BuildExpertListsKernel(const std::int32_t* ids, int pairs,
                                       int top_k, int n_expert,
                                       std::int32_t* counts, std::int32_t* cursor,
                                       const std::int32_t* offsets,
                                       std::int32_t* token_slots, int scatter) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) {
    return;
  }
  const int token = p / top_k;
  const int expert = ids[p];
  if (expert < 0 || expert >= n_expert) {
    return;
  }
  if (scatter == 0) {
    atomicAdd(&counts[expert], 1);
  } else {
    const int slot = atomicAdd(&cursor[expert], 1);
    token_slots[offsets[expert] + slot] = p;  // pair index: token*top_k + k
  }
}

/// Exclusive prefix sum of `counts` into `offsets`; `cursor` is the scatter
/// write head and starts at zero because the scatter adds `offsets[expert]`
/// itself. One thread because the table is 512 entries and an ordered scan keeps
/// the bucket order deterministic; the point is that it runs entirely on device.
__global__ void OffsetExpertsKernel(const std::int32_t* counts,
                                    std::int32_t* offsets, std::int32_t* cursor,
                                    int n_expert) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < n_expert) {
    cursor[e] = 0;
  }
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }
  std::int32_t running = 0;
  for (int i = 0; i < n_expert; ++i) {
    offsets[i] = running;
    running += counts[i];
  }
}

/// Sorts each expert's slot range by pair index, so a bucket's order is a function of the
/// chunk's routing rather than of the order the scatter's atomics happened to win. The
/// buckets are tens of pairs wide, so one block per expert ranks every entry by counting
/// the entries below it (the pair indices in a bucket are distinct, so the ranks are a
/// permutation) -- O(count) reads per thread, no shared-memory sort to size. Ranges wider
/// than the LDS staging buffer rank straight from the (L1-resident) device range.
__global__ void CanonicalizeBucketsKernel(const std::int32_t* counts,
                                          const std::int32_t* offsets,
                                          std::int32_t* slots, int n_expert) {
  constexpr int kStagedRows = 2048;
  __shared__ std::int32_t staged[kStagedRows];
  const int expert = blockIdx.x;
  if (expert >= n_expert) {
    return;
  }
  const int begin = offsets[expert];
  const int count = counts[expert];
  if (count <= 1) {
    return;
  }
  // One barrier so the staged copy is complete before any thread ranks against it; the
  // stores read `staged` (or the range itself) and only then touch `slots`.
  const bool in_lds = count <= kStagedRows;
  if (in_lds) {
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
      staged[i] = slots[begin + i];
    }
    __syncthreads();
  }
  const std::int32_t* source = in_lds ? staged : slots + begin;
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const std::int32_t value = source[i];
    int rank = 0;
    for (int j = 0; j < count; ++j) {
      rank += source[j] < value ? 1 : 0;
    }
    slots[begin + rank] = value;
  }
}

__global__ void GatherRowsKernel(const float* src, const std::int32_t* indices,
                                int count, int width, float* dst, int divisor) {
  const int row = blockIdx.y;
  if (row >= count) {
    return;
  }
  const int from = divisor > 1 ? indices[row] / divisor : indices[row];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.x) {
    dst[static_cast<std::size_t>(row) * width + i] =
        src[static_cast<std::size_t>(from) * width + i];
  }
}

__global__ void ScatterAddKernel(float* dst, const std::int32_t* indices,
                                 const float* weight_table, int count, int width,
                                 const float* src, int divisor) {
  const int row = blockIdx.y;
  if (row >= count) {
    return;
  }
  const int to = divisor > 1 ? indices[row] / divisor : indices[row];
  const float weight = divisor > 1 ? weight_table[indices[row]] : weight_table[row];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.x) {
    atomicAdd(&dst[static_cast<std::size_t>(to) * width + i],
              weight * src[static_cast<std::size_t>(row) * width + i]);
  }
}

__global__ void MoeActivateKernel(const float* gate, const float* up, float* act,
                                  int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float g = gate[i];
    act[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

__global__ void MulKernel(float* out, const float* a, const float* b, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = a[i] * b[i];
  }
}

/// Routing runs on one thread: 512 scores, a handful of groups. Making the
/// order explicit keeps tie-breaking identical to the reference.
/// The group and top-k selection, over caller-provided storage so the same code serves the chunk
/// path (shared memory) and the single-row path (thread-local registers/local memory). The order of
/// every comparison is the reference's, which is what keeps the tie-breaking (a lower expert index
/// wins an equal score) intact.
/// One group's top-2 (the router's group score). The scan is sequential inside the group and in the
/// reference's order, so one thread per group computes exactly what one thread per row computed for
/// all eight -- `LING3_ROUTER_GROUPS` is a parallelisation, not a reordering.
__device__ __forceinline__ float RouterGroupScore(const float* scores, int group, int per_group) {
  float first = -1.0f;
  float second = -1.0f;
  for (int k = 0; k < per_group; ++k) {
    const float value = scores[group * per_group + k];
    if (value > first) {
      second = first;
      first = value;
    } else if (value > second) {
      second = value;
    }
  }
  return first + second;
}

__device__ __forceinline__ void RouterBookkeeping(
    const float* scores, const float* unbiased, float* group_score,
    unsigned char* group_kept, int* best_ids, float* best_scores, int n_expert, int n_group,
    int group_used, int top_k, int* row_ids, bool groups_precomputed = false,
    bool kFast = false) {
  const int per_group = n_expert / n_group;
  if (!groups_precomputed) {
    for (int g = 0; g < n_group; ++g) {
      group_score[g] = RouterGroupScore(scores, g, per_group);
    }
  }
  for (int g = 0; g < n_group; ++g) {
    group_kept[g] = 0;
  }
  for (int picked = 0; picked < group_used; ++picked) {
    int best = -1;
    float best_value = -1.0f;
    for (int g = 0; g < n_group; ++g) {
      if (!group_kept[g] && group_score[g] > best_value) {
        best_value = group_score[g];
        best = g;
      }
    }
    if (best < 0) {
      break;
    }
    group_kept[best] = 1;
  }
  // Single pass with a small ordered insert: 512 comparisons instead of top_k passes over 512
  // experts (the old 8-pass scan cost 11% of a token).
  for (int i = 0; i < top_k; ++i) {
    best_ids[i] = -1;
    best_scores[i] = -1.0f;
  }
  // `kFast` keeps the current k-th best in a register: the rejection test is the loop's hot path
  // (every expert that cannot enter the top-k), and `best_scores[top_k - 1]` is a leftover dynamic
  // index -- spilled to scratch when the array lives in thread 0's locals. The cached value is the
  // same value, refreshed after each insertion, so the comparison order is unchanged.
  float kth = best_scores[top_k - 1];
  for (int e = 0; e < n_expert; ++e) {
    if (!group_kept[e / per_group]) {
      continue;
    }
    const float value = scores[e];
    if (value <= (kFast ? kth : best_scores[top_k - 1])) {
      continue;
    }
    int position = top_k - 1;
    while (position > 0 && best_scores[position - 1] < value) {
      best_scores[position] = best_scores[position - 1];
      best_ids[position] = best_ids[position - 1];
      --position;
    }
    best_scores[position] = value;
    best_ids[position] = e;
    if (kFast) {
      kth = best_scores[top_k - 1];
    }
  }
  for (int i = 0; i < top_k; ++i) {
    row_ids[i] = best_ids[i];
  }
}

/// The ordered insert's selection order written as a comparison: a greater score wins, and an
/// equal score goes to the lower expert index. That is what the insert produces -- it walks
/// experts in increasing index and shifts while the entry above is *strictly* smaller, so an expert
/// tying with one already in the list lands after it -- and stating it as a comparison lets a warp
/// reduction pick the same entries in the same order without replaying the sequential writes.
__device__ __forceinline__ bool RouterPrefers(float value, int index, float other_value,
                                             int other_index) {
  return other_value > value ||
         (other_value == value && other_index >= 0 && (index < 0 || other_index < index));
}

/// The same bookkeeping over a warp instead of one thread. Every comparison is the reference's and
/// every result is the same value, so the selection, its order and the weight sum's summation
/// order are unchanged; what changes is that 32 lanes cover the 512-expert scans instead of one
/// thread walking them through a runtime-indexed array. The group picks and the weight sum stay on
/// lane 0: both are a fixed handful of iterations whose order *is* the tie-break, and both are
/// replayed verbatim from the serial form.
__device__ __forceinline__ void RouterBookkeepingWarp(
    const float* scores, const float* unbiased, float* group_score,
    unsigned char* group_kept, int* best_ids, unsigned char* chosen, int n_expert,
    int n_group, int group_used, int top_k, int* row_ids, float* row_weights, float scale) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int per_group = n_expert / n_group;
  // One group per lane, the scan inside the group in the reference's order.
  if (lane < n_group) {
    group_score[lane] = RouterGroupScore(scores, lane, per_group);
  }
  for (int e = lane; e < n_expert; e += 32) {
    chosen[e] = 0;
  }
  __syncwarp();
  if (lane == 0) {
    for (int g = 0; g < n_group; ++g) {
      group_kept[g] = 0;
    }
    for (int picked = 0; picked < group_used; ++picked) {
      int best = -1;
      float best_value = -1.0f;
      for (int g = 0; g < n_group; ++g) {
        if (!group_kept[g] && group_score[g] > best_value) {
          best_value = group_score[g];
          best = g;
        }
      }
      if (best < 0) {
        break;
      }
      group_kept[best] = 1;
    }
    for (int i = 0; i < top_k; ++i) {
      best_ids[i] = -1;
      row_ids[i] = -1;
    }
  }
  __syncwarp();
  // `top_k` passes, each a warp-wide maximum over the experts not yet taken: the scan is spread
  // over the lanes (`e / per_group` is this lane's expert's group, the same test as the serial
  // scan) and the reduction folds with `RouterPrefers`, so each pass yields the entry the ordered
  // insert would have put at this slot. A pass that finds nothing leaves the remaining slots at -1,
  // which is what the serial form does when the kept groups hold fewer than `top_k` experts.
  for (int i = 0; i < top_k; ++i) {
    float value = -1.0f;
    int index = -1;
    for (int e = lane; e < n_expert; e += 32) {
      if (chosen[e] != 0 || group_kept[e / per_group] == 0) {
        continue;
      }
      const float candidate = scores[e];
      if (candidate > value) {
        value = candidate;
        index = e;
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other_value = __shfl_xor_sync(~0ull, value, offset);
      const int other_index = __shfl_xor_sync(~0ull, index, offset);
      if (RouterPrefers(value, index, other_value, other_index)) {
        value = other_value;
        index = other_index;
      }
    }
    if (lane == 0 && index >= 0) {
      chosen[index] = 1;
      best_ids[i] = index;
      row_ids[i] = index;
    }
    __syncwarp();
  }
  if (lane == 0) {
    // The sum in slot order, as the serial form accumulates it: float addition is not associative,
    // so this is where the weights would drift if the order changed.
    float sum = 0.0f;
    for (int i = 0; i < top_k; ++i) {
      sum += best_ids[i] >= 0 ? unbiased[best_ids[i]] : 0.0f;
    }
    const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int i = 0; i < top_k; ++i) {
      row_weights[i] = (best_ids[i] >= 0 ? unbiased[best_ids[i]] : 0.0f) * inverse * scale;
    }
  }
}

/// `kShared` puts the bookkeeping in shared memory instead of thread 0's locals. Both compute the
/// same comparisons in the same order; the difference is where the dynamically indexed arrays live
/// (a local array indexed by a runtime value is spilled to scratch). Shared memory *alone* measured
/// worse on the single-row path (2.42 against 2.25 ms/token, -0.84 % end to end, recorded in
/// notes/optimization-plan.md), so nothing selects it by itself; it is what `kGroups` needs.
/// `kGroups` gives the eight group scans to eight threads (one group each, same order inside the
/// group) instead of leaving all eight to thread 0, and keeps the current k-th best in a register
/// instead of re-reading a dynamically indexed local. It implies the shared-memory bookkeeping,
/// because the threads have to publish their group scores somewhere.
/// `kWarp` gives the whole bookkeeping to warp 0 instead of thread 0: the same comparisons in the
/// same order, with the group scans and the top-k pass spread over 32 lanes through shuffles. This
/// is the shipped single-row form (`LING3_ROUTER_WARP=0` restores `kGroups`, and
/// `LING3_ROUTER_GROUPS=0` on top of that the serial form).
template <bool BATCHED, bool kShared = false, bool kGroups = false, bool kWarp = false>
__global__ void RouterKernel(const float* logits, const float* bias, int n_expert,
                            int n_group, int group_used, int top_k, float scale,
                            int* ids, float* weights, int rows, int logits_stride) {
  // `scores` is the selection score, `unbiased` the weight: the reference selects on
  // sigmoid(logit) + bias and weights with the unbiased sigmoid (llama-graph.cpp:
  // probs = sigmoid(logits); selection_probs = probs + exp_probs_b; the weights are
  // probs[selected]). The bias is a probability-space offset added after the sigmoid,
  // not a logit offset: with logits near -5 a 0.01 bias is 150 % of the score.
  __shared__ float scores[kMaxExperts];
  __shared__ float unbiased[kMaxExperts];
  // The group and top-k bookkeeping lives in shared memory, not in thread 0's locals: every index
  // into it is a runtime value (`group_score[g]`, `best_scores[position]`), and a dynamically
  // indexed local array is spilled to scratch, which is what made this kernel cost 68 ms of the
  // prefill pass -- 1 024 blocks per launch each reading and writing its own local-memory window
  // for a 512-element scan. Shared memory takes the same dynamic index with no spill.
  __shared__ float shared_group_score[16];
  __shared__ unsigned char shared_group_kept[16];
  __shared__ int shared_best_ids[16];
  __shared__ float shared_best_scores[16];
  // `kWarp`'s marks for the experts already taken, one byte per expert.
  __shared__ unsigned char shared_chosen[kMaxExperts];
  // One block per row, so a whole chunk is routed in one launch.
  const int row_index = blockIdx.x;
  if (row_index >= rows) {
    return;
  }
  // The single-row (decode) instantiation has no row indirection at all, so its code is what it
  // was before chunk batching existed.
  const float* row_logits = logits;
  int* row_ids = ids;
  float* row_weights = weights;
  if constexpr (BATCHED) {
    row_logits += static_cast<std::size_t>(row_index) * logits_stride;
    row_ids += static_cast<std::size_t>(row_index) * top_k;
    row_weights += static_cast<std::size_t>(row_index) * top_k;
  }
  for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
    const float probability = 1.0f / (1.0f + expf(-row_logits[e]));
    unbiased[e] = probability;
    scores[e] = probability + (bias == nullptr ? 0.0f : bias[e]);
  }
  __syncthreads();
  if constexpr (kGroups) {
    if (threadIdx.x < static_cast<unsigned>(n_group)) {
      shared_group_score[threadIdx.x] =
          RouterGroupScore(scores, static_cast<int>(threadIdx.x), n_expert / n_group);
    }
    __syncthreads();
  }
  if constexpr (kWarp) {
    if (threadIdx.x < 32u) {
      RouterBookkeepingWarp(scores, unbiased, shared_group_score, shared_group_kept,
                            shared_best_ids, shared_chosen, n_expert, n_group, group_used,
                            top_k, row_ids, row_weights, scale);
    }
    return;
  }
  if (threadIdx.x != 0) {
    return;
  }

  // A chunk puts the bookkeeping in shared memory: every index into it is a runtime value
  // (`group_score[g]`, `best_scores[position]`), and a dynamically indexed local array is spilled
  // to scratch, which cost this kernel 104 ms of the prefill pass (1 024 blocks per launch each
  // reading and writing a local-memory window for a 512-element scan). The single-row decode block
  // measured the locals *faster* -- one block, no parallel work to lose -- so it keeps them.
  float local_group_score[16];
  unsigned char local_group_kept[16];
  int local_best_ids[16];
  float local_best_scores[16];
  float* group_score = local_group_score;
  unsigned char* group_kept = local_group_kept;
  int* best_ids = local_best_ids;
  float* best_scores = local_best_scores;
  if constexpr (BATCHED || kShared || kGroups) {
    group_score = shared_group_score;
    group_kept = shared_group_kept;
    best_ids = shared_best_ids;
    best_scores = shared_best_scores;
  }
  RouterBookkeeping(scores, unbiased, group_score, group_kept, best_ids, best_scores,
                    n_expert, n_group, group_used, top_k, row_ids, kGroups, kShared || kGroups);

  // The weights belong to this row's own selection and to this row's own slots: `ids` and
  // `weights` are the batch base pointers, so indexing them here weighted every row with the
  // chunk's first row's experts and wrote every row's weights into the first row's slots
  // (the selection already went to `row_ids`, which is why the gathered experts were right
  // and the combine was not). Rows after the first were then combined with zero weights, and
  // which row won the first slot depended on block scheduling. Decode (rows == 1) is
  // unaffected: there `row_ids == ids` and `row_weights == weights`.
  float sum = 0.0f;
  for (int i = 0; i < top_k; ++i) {
    sum += unbiased[best_ids[i]];
  }
  const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (int i = 0; i < top_k; ++i) {
    row_weights[i] = unbiased[best_ids[i]] * inverse * scale;
  }
}

}  // namespace

void LaunchRouterSelect(const float* logits, const float* bias,
                        std::size_t n_expert, std::size_t n_group,
                        std::size_t group_used, std::size_t top_k, float scale,
                        std::int32_t* ids, float* weights, std::size_t rows,
                        std::size_t logits_stride, hipStream_t stream) {
  if (rows > 1) {
    RouterKernel<true><<<static_cast<int>(rows), kThreads, 0, stream>>>(
        logits, bias, static_cast<int>(n_expert), static_cast<int>(n_group),
        static_cast<int>(group_used), static_cast<int>(top_k), scale,
        reinterpret_cast<int*>(ids), weights, static_cast<int>(rows),
        static_cast<int>(logits_stride));
  } else {
    // The warp bookkeeping is the default: it measured +2.49 / +2.41 / +2.29 / +1.94 % decode at
    // depth 0/512/2048/8192, 3/3 runs each, and is bit-identical (0 of 157 184 logits differ,
    // tokens identical). `LING3_ROUTER_WARP=0` restores the eight group scans below (+1.58 /
    // +2.00 / +1.30 % over the serial form), and `LING3_ROUTER_GROUPS=0` on top of that the
    // serial form.
    const char* warp_env = std::getenv("LING3_ROUTER_WARP");
    if (warp_env == nullptr || warp_env[0] != '0') {
      RouterKernel<false, false, false, true><<<1, kThreads, 0, stream>>>(
          logits, bias, static_cast<int>(n_expert), static_cast<int>(n_group),
          static_cast<int>(group_used), static_cast<int>(top_k), scale,
          reinterpret_cast<int*>(ids), weights, 1, static_cast<int>(logits_stride));
      return;
    }
    const char* groups_env = std::getenv("LING3_ROUTER_GROUPS");
    if (groups_env == nullptr || groups_env[0] != '0') {
      RouterKernel<false, false, true><<<1, kThreads, 0, stream>>>(
          logits, bias, static_cast<int>(n_expert), static_cast<int>(n_group),
          static_cast<int>(group_used), static_cast<int>(top_k), scale,
          reinterpret_cast<int*>(ids), weights, 1, static_cast<int>(logits_stride));
      return;
    }
    RouterKernel<false><<<1, kThreads, 0, stream>>>(
        logits, bias, static_cast<int>(n_expert), static_cast<int>(n_group),
        static_cast<int>(group_used), static_cast<int>(top_k), scale,
        reinterpret_cast<int*>(ids), weights, 1, static_cast<int>(logits_stride));
  }
}

void LaunchFfn(const void* gate, StorageType gate_type, const void* up,
               StorageType up_type, const void* down, StorageType down_type,
               std::size_t n_embd, std::size_t n_ff, const float* x,
               float weight, float* out, float* expert_gate, float* expert_up,
               float* expert_down, hipStream_t stream) {
  LaunchGemv(gate, gate_type, n_ff, n_embd, x, expert_gate, stream);
  LaunchGemv(up, up_type, n_ff, n_embd, x, expert_up, stream);
  LaunchSilu(expert_gate, expert_gate, n_ff, stream);
  const int blocks = static_cast<int>((n_ff + kThreads - 1) / kThreads);
  MulKernel<<<blocks, kThreads, 0, stream>>>(expert_gate, expert_gate, expert_up,
                                            static_cast<int>(n_ff));
  LaunchGemv(down, down_type, n_embd, n_ff, expert_gate, expert_down, stream);
  LaunchAxpy(out, expert_down, weight, n_embd, stream);
}

void LaunchBuildExpertLists(const std::int32_t* ids, std::size_t tokens,
                            std::size_t top_k, std::size_t n_expert,
                            std::int32_t* counts, std::int32_t* cursor,
                            std::int32_t* offsets, std::int32_t* token_slots,
                            hipStream_t stream,
                            std::vector<std::int32_t>* host_counts,
                            std::vector<std::int32_t>* host_offsets) {
  const int pairs = static_cast<int>(tokens * top_k);
  const int blocks = (pairs + kThreads - 1) / kThreads;

  hipMemsetAsync(counts, 0, n_expert * sizeof(std::int32_t), stream);
  BuildExpertListsKernel<<<blocks, kThreads, 0, stream>>>(
      ids, pairs, static_cast<int>(top_k), static_cast<int>(n_expert), counts,
      cursor, offsets, token_slots, /*scatter=*/0);

  // Prefix sum on the host: 512 entries, and it keeps the order deterministic.
  std::vector<std::int32_t> host_counts_out(n_expert);
  hipMemcpyAsync(host_counts_out.data(), counts, n_expert * sizeof(std::int32_t),
                 hipMemcpyDeviceToHost, stream);
  hipStreamSynchronize(stream);
  std::vector<std::int32_t> offsets_out(n_expert);
  std::int32_t running = 0;
  for (std::size_t e = 0; e < n_expert; ++e) {
    offsets_out[e] = running;
    running += host_counts_out[e];
  }
  if (host_counts != nullptr) *host_counts = host_counts_out;
  if (host_offsets != nullptr) *host_offsets = offsets_out;
  hipMemcpyAsync(offsets, offsets_out.data(), n_expert * sizeof(std::int32_t),
                 hipMemcpyHostToDevice, stream);
  hipMemsetAsync(cursor, 0, n_expert * sizeof(std::int32_t), stream);
  BuildExpertListsKernel<<<blocks, kThreads, 0, stream>>>(
      ids, pairs, static_cast<int>(top_k), static_cast<int>(n_expert), counts,
      cursor, offsets, token_slots, /*scatter=*/1);
}

void LaunchGatherRows(const float* src, const std::int32_t* indices,
                      std::size_t count, std::size_t width, float* dst,
                      hipStream_t stream, std::size_t divisor) {
  if (count == 0) return;
  const dim3 grid((static_cast<unsigned>(width) + kThreads - 1) / kThreads,
                  static_cast<unsigned>(count));
  GatherRowsKernel<<<grid, kThreads, 0, stream>>>(
      src, indices, static_cast<int>(count), static_cast<int>(width), dst,
      static_cast<int>(divisor));
}

void LaunchScatterAdd(float* dst, const std::int32_t* indices,
                      const float* weight_table, std::size_t count,
                      std::size_t width, const float* src, hipStream_t stream,
                      std::size_t divisor) {
  if (count == 0) return;
  const dim3 grid((static_cast<unsigned>(width) + kThreads - 1) / kThreads,
                  static_cast<unsigned>(count));
  ScatterAddKernel<<<grid, kThreads, 0, stream>>>(
      dst, indices, weight_table, static_cast<int>(count), static_cast<int>(width),
      src, static_cast<int>(divisor));
}

/// The grouped gather writes each pair's down result into its own slot, so the
/// combine is one block per chunk row reading all `experts` slots in order.
/// The combine is a running sum over the row's slots, so its order is the stream's, but its
/// *shape* was one float per thread over a 2 560-wide row: four `float4`s per thread and per slot
/// instead, when the width allows it, which is what an L2-resident row of expert outputs wants
/// (the values and their order are unchanged).
__global__ void MoeCombineGroupedKernel(const float* down, const float* weights,
                                        int rows, int experts, int width,
                                        float* out) {
  const int token = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (token >= rows || i >= width) {
    return;
  }
  const float* token_down =
      down + static_cast<std::size_t>(token) * experts * width;
  const float* token_weights = weights + static_cast<std::size_t>(token) * experts;
  const std::size_t base = static_cast<std::size_t>(token) * width + i;
  float sum = out[base];
  for (int slot = 0; slot < experts; ++slot) {
    sum += token_weights[slot] *
           token_down[static_cast<std::size_t>(slot) * width + i];
  }
  out[base] = sum;
}

/// out[i] += sum over slots of weights[slot] * down[slot][i]: the combine step of
/// the routed MoE, in the same slot order the host loop used.
__global__ void MoeCombineKernel(const float* down, const float* weights, int experts,
                                 int width, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width) {
    return;
  }
  float sum = out[i];
  for (int slot = 0; slot < experts; ++slot) {
    sum += weights[slot] * down[static_cast<std::size_t>(slot) * width + i];
  }
  out[i] = sum;
}

void LaunchMoeGather(const void* gate_exps, StorageType gate_type,
                     const void* up_exps, StorageType up_type,
                     const void* down_exps, StorageType down_type,
                     std::size_t n_embd, std::size_t n_ff, const float* x,
                     const std::int32_t* ids, const float* weights,
                     std::size_t n_selected, float* out, float* expert_gate,
                     float* expert_up, float* expert_down, std::int8_t* act_q8,
                     float* act_scales, int* act_sums, std::int8_t* act_x32,
                     float* act_x32_scale, std::int8_t* act_pair32,
                     float* act_pair32_scale, std::int8_t* act_pair_rint,
                     float* act_pair_rint_scale, hipStream_t stream) {
  // Every selected expert is covered by one launch per matrix, with the ids left in
  // device memory. The previous version copied ids and weights to the host and
  // synchronized the stream on every token, then launched the expert FFNs from a host
  // loop -- 35 synchronizations per token, which is why decode and prefill ran at the
  // same speed.
  // The activation is the same for every row of every selected expert, so quantise it
  // once here instead of inside each row's dot (that repetition is what kept the MoE
  // at ~31 GB/s effective).
    LaunchQuantizeActivation(x, n_embd, act_q8, act_scales, act_sums, stream);
  // A Q8_0 matrix rounds its activation per 32 values (what `DotRow<kQ8_0>` does), so the
  // same vector is prepared at that granularity when either of the first two matrices is
  // Q8_0 -- one layer here is -- and the prepared dot then replaces the per-row
  // re-quantisation without changing a value.
  const bool gate_up_q8 = (gate_type == kQ8_0 || up_type == kQ8_0) && act_x32 != nullptr &&
                          act_x32_scale != nullptr;
  if (gate_up_q8) {
    LaunchQuantizeActivations32(x, n_embd, act_x32, act_x32_scale, stream);
  }
  LaunchGemvExpertsPreWide(gate_exps, gate_type, ids, n_selected, n_ff, n_embd, x,
                           act_q8, act_scales, act_sums,
                           gate_up_q8 ? act_x32 : nullptr,
                           gate_up_q8 ? act_x32_scale : nullptr, expert_gate,
                           /*out_stride=*/n_ff, stream);
  LaunchGemvExpertsPreWide(up_exps, up_type, ids, n_selected, n_ff, n_embd, x, act_q8,
                           act_scales, act_sums, gate_up_q8 ? act_x32 : nullptr,
                           gate_up_q8 ? act_x32_scale : nullptr, expert_up,
                           /*out_stride=*/n_ff, stream);
  LaunchSilu(expert_gate, expert_gate, n_selected * n_ff, stream);
  LaunchMulInto(expert_gate, expert_up, expert_gate, n_selected * n_ff, stream);
  // The down matmul's activation differs per slot (each selected expert has its own
  // gated output), so it needs one quantised vector per slot rather than one per token.
    LaunchQuantizeActivationBatch(expert_gate, n_ff, n_selected, act_q8, act_scales,
                                act_sums, stream);
  const bool down_q8 = down_type == kQ8_0 && act_pair32 != nullptr &&
                       act_pair32_scale != nullptr;
  if (down_q8) {
    LaunchQuantizeActivation32Batch(expert_gate, n_ff, n_selected, act_pair32,
                                    act_pair32_scale, stream);
  }
  // Q5_K is the one storage whose per-row dot rounds its activation with `rintf(x / scale)`,
  // so it needs a preparation in that form to stay bit-identical. Two layers of the pinned
  // file have a Q5_K `down` matrix.
  const bool down_q5 = down_type == kQ5K && act_pair_rint != nullptr &&
                       act_pair_rint_scale != nullptr;
  if (down_q5) {
    LaunchQuantizeActivationBatchRint(expert_gate, n_ff, n_selected, act_pair_rint,
                                      act_pair_rint_scale, stream);
  }
  LaunchGemvExpertsPreSlotsWide(down_exps, down_type, ids, n_selected, n_embd, n_ff,
                                expert_gate, act_q8, act_scales, act_sums,
                                down_q8 ? act_pair32 : nullptr,
                                down_q8 ? act_pair32_scale : nullptr,
                                down_q5 ? act_pair_rint : nullptr,
                                down_q5 ? act_pair_rint_scale : nullptr, expert_down,
                                /*out_stride=*/n_embd, stream);
  const int blocks = static_cast<int>((n_embd + kThreads - 1) / kThreads);
  MoeCombineKernel<<<blocks, kThreads, 0, stream>>>(
      expert_down, weights, static_cast<int>(n_selected), static_cast<int>(n_embd), out);
}

void LaunchBuildExpertBuckets(const std::int32_t* ids, std::size_t tokens,
                              std::size_t top_k, std::size_t n_expert,
                              std::int32_t* counts, std::int32_t* cursor,
                              std::int32_t* offsets, std::int32_t* slots,
                              hipStream_t stream) {
  const int pairs = static_cast<int>(tokens * top_k);
  const int blocks = (pairs + kThreads - 1) / kThreads;
  hipMemsetAsync(counts, 0, n_expert * sizeof(std::int32_t), stream);
  BuildExpertListsKernel<<<blocks, kThreads, 0, stream>>>(
      ids, pairs, static_cast<int>(top_k), static_cast<int>(n_expert), counts, cursor,
      offsets, slots, /*scatter=*/0);
  OffsetExpertsKernel<<<(static_cast<int>(n_expert) + kThreads - 1) / kThreads, kThreads,
                        0, stream>>>(counts, offsets, cursor,
                                     static_cast<int>(n_expert));
  BuildExpertListsKernel<<<blocks, kThreads, 0, stream>>>(
      ids, pairs, static_cast<int>(top_k), static_cast<int>(n_expert), counts, cursor,
      offsets, slots, /*scatter=*/1);
  // The scatter's slot order is the atomics' order, which changes with the chunk's shape;
  // sorting every bucket by pair index makes it a function of the routing alone.
  CanonicalizeBucketsKernel<<<static_cast<int>(n_expert), kThreads, 0, stream>>>(
      counts, offsets, slots, static_cast<int>(n_expert));
}

namespace {

/// The gate's crossover. The 32-row bench put the prepared dot ahead below 6 rows, but
/// the 256-row full-pass profile (notes/prefill-gemm-plan.md) measured the legacy gate
/// dot at 8.24 s of a 21.9 s pass (37.6 %) against ~0.4 s for the tiled path, so at the
/// serving width the tiled gate owns every bucket.
constexpr std::size_t kGateWmmaMinRows = 1;

/// One routed matmul over the bucket schedule: the tiled WMMA GEMM for the
/// buckets at or above `min_rows` when `wmma` is set and the shape is eligible,
/// the prepared dot for the rest (and for everything otherwise). The two write
/// the same `y[pair * out_stride + row]`, so the split is per bucket.
void LaunchRoutedMatrix(bool wmma, const void* weights, StorageType type,
                        std::size_t experts, std::size_t out_rows, std::size_t cols,
                        const std::int32_t* counts, const std::int32_t* offsets,
                        const std::int32_t* pair_slots, std::size_t pairs,
                        std::size_t divisor, const std::int8_t* activation,
                        const float* scales, const int* sums,
                        const std::int8_t* activation32, const float* scales32,
                        const float* x, float* y, std::size_t out_stride,
                        std::size_t min_rows, hipStream_t stream) {
  std::size_t dot_min_rows = 0;
  if (wmma) {
    const bool tiled = LaunchGroupedExpertGemmWmma(
        weights, type, experts, out_rows, cols, counts, offsets, pair_slots, pairs,
        divisor, activation, scales, sums, activation32, scales32, y, out_stride,
        min_rows, stream);
    if (tiled) {
      if (min_rows <= 1) {
        return;  // the tiled path owns every non-empty bucket
      }
      dot_min_rows = min_rows;
    }
  }
  if (std::getenv("LING3_ROUTED_TRACE") != nullptr) {
    std::fprintf(stderr, "[routed] dot type=%d cols=%zu min=%zu pairs=%zu\n",
                 static_cast<int>(type), cols, min_rows, pairs);
  }
  LaunchGroupedExpertGemv(weights, type, experts, out_rows, cols, counts, offsets,
                          pair_slots, pairs, divisor, activation, scales, sums, x, y,
                          out_stride, stream, dot_min_rows);
}

bool LaunchMoeGatherGroupedImpl(const void* gate_exps, StorageType gate_type,
                                const void* up_exps, StorageType up_type,
                                const void* down_exps, StorageType down_type,
                                std::size_t n_embd, std::size_t n_ff, const float* x,
                                std::size_t rows, std::size_t top_k,
                                const std::int32_t* ids, const float* weights,
                                std::size_t n_expert, const MoeGroupedWorkspace& work,
                                float* out, bool wmma, hipStream_t stream) {
  if (rows == 0 || top_k == 0) {
    return true;
  }
  const std::size_t pairs = rows * top_k;
  LaunchBuildExpertBuckets(ids, rows, top_k, n_expert, work.counts, work.cursor,
                           work.offsets, work.slots, stream);
  // `LING3_EXPERT_HIST=1` reports the chunk's routed bucket-width histogram: the
  // distribution the expert GEMM's row-tile dispatch is chosen from, and the tile
  // counts that say whether a bucket re-reads its expert's weights.
  if (std::getenv("LING3_EXPERT_HIST") != nullptr) {
    ReportGroupedExpertBuckets(work.counts, n_expert, pairs, stream);
  }
  // One quantisation of the chunk's activations: every gate/up dot of a token
  // shares it, and the prepared integer dot is what the per-row path uses too.
  LaunchQuantizeActivationBatch(x, n_embd, rows, work.act_x, work.act_x_scale,
                                work.act_x_sums, stream);
  // A Q8_0 gate or up matrix rounds its activation per 32 values (what
  // DotRow<kQ8_0> and the per-row path do), so the chunk's activations are also
  // prepared at that granularity. Nothing else reads these buffers.
  if (gate_type == kQ8_0 || up_type == kQ8_0) {
    LaunchQuantizeActivation32Batch(x, n_embd, rows, work.act_x32,
                                    work.act_x_scale32, stream);
  }
  LaunchRoutedMatrix(wmma, gate_exps, gate_type, n_expert, n_ff, n_embd, work.counts,
                     work.offsets, work.slots, pairs, top_k, work.act_x,
                     work.act_x_scale, work.act_x_sums, work.act_x32,
                     work.act_x_scale32, x, work.pair_gate, n_ff, kGateWmmaMinRows,
                     stream);
  LaunchRoutedMatrix(wmma, up_exps, up_type, n_expert, n_ff, n_embd, work.counts,
                     work.offsets, work.slots, pairs, top_k, work.act_x,
                     work.act_x_scale, work.act_x_sums, work.act_x32,
                     work.act_x_scale32, x, work.pair_up, n_ff, /*min_rows=*/1,
                     stream);
  // The gate/up epilogue -- silu(gate) * up, the fp32 product the dot fallback reads, and
  // the down matrix's per-slot quantisation at both granularities -- in one launch. The
  // fused kernel writes the same values as the four launches it replaces, so the codes, the
  // scales and the sums are bit-identical; it is opt-in (`LING3_MOE_FUSE_EPILOGUE=1`)
  // because on pp2048 it measured 821.0 tok/s against 824.1 for the four launches -- the
  // one-warp-per-block shape loses more to the concatenated epilogue's occupancy than the
  // launch count and the two skipped buffer round trips give back (notes/optimization-plan.md
  // P4 results).
  static const bool fuse_epilogue = std::getenv("LING3_MOE_FUSE_EPILOGUE") != nullptr &&
                                    std::atoi(std::getenv("LING3_MOE_FUSE_EPILOGUE")) != 0;
  const bool fused = fuse_epilogue &&
                     LaunchSiluMulQuantizeBatch(
                         work.pair_gate, work.pair_up, work.pair_gate, n_ff, pairs,
                         work.act_pair, work.act_pair_scale, work.act_pair_sums,
                         down_type == kQ8_0 ? work.act_pair32 : nullptr,
                         down_type == kQ8_0 ? work.act_pair_scale32 : nullptr, stream);
  if (!fused) {
    LaunchSilu(work.pair_gate, work.pair_gate, pairs * n_ff, stream);
    LaunchMulInto(work.pair_gate, work.pair_up, work.pair_gate, pairs * n_ff, stream);
    LaunchQuantizeActivationBatch(work.pair_gate, n_ff, pairs, work.act_pair,
                                  work.act_pair_scale, work.act_pair_sums, stream);
    if (down_type == kQ8_0) {
      LaunchQuantizeActivation32Batch(work.pair_gate, n_ff, pairs, work.act_pair32,
                                      work.act_pair_scale32, stream);
    }
  }
  // The down matmul's activation is per pair, so the slot index is the pair itself.
  LaunchRoutedMatrix(wmma, down_exps, down_type, n_expert, n_embd, n_ff, work.counts,
                     work.offsets, work.slots, pairs, /*divisor=*/1, work.act_pair,
                     work.act_pair_scale, work.act_pair_sums, work.act_pair32,
                     work.act_pair_scale32, work.pair_gate, work.pair_down, n_embd,
                     /*min_rows=*/1, stream);
  const dim3 grid(static_cast<unsigned>((n_embd + kThreads - 1) / kThreads),
                  static_cast<unsigned>(rows));
  MoeCombineGroupedKernel<<<grid, kThreads, 0, stream>>>(
      work.pair_down, weights, static_cast<int>(rows), static_cast<int>(top_k),
      static_cast<int>(n_embd), out);
  return true;
}

}  // namespace

bool LaunchMoeGatherGrouped(const void* gate_exps, StorageType gate_type,
                            const void* up_exps, StorageType up_type,
                            const void* down_exps, StorageType down_type,
                            std::size_t n_embd, std::size_t n_ff, const float* x,
                            std::size_t rows, std::size_t top_k,
                            const std::int32_t* ids, const float* weights,
                            std::size_t n_expert, const MoeGroupedWorkspace& work,
                            float* out, hipStream_t stream) {
  return LaunchMoeGatherGroupedImpl(gate_exps, gate_type, up_exps, up_type, down_exps,
                                    down_type, n_embd, n_ff, x, rows, top_k, ids,
                                    weights, n_expert, work, out, /*wmma=*/false,
                                    stream);
}

bool LaunchMoeGatherGroupedWmma(const void* gate_exps, StorageType gate_type,
                                const void* up_exps, StorageType up_type,
                                const void* down_exps, StorageType down_type,
                                std::size_t n_embd, std::size_t n_ff, const float* x,
                                std::size_t rows, std::size_t top_k,
                                const std::int32_t* ids, const float* weights,
                                std::size_t n_expert, const MoeGroupedWorkspace& work,
                                float* out, hipStream_t stream) {
  return LaunchMoeGatherGroupedImpl(gate_exps, gate_type, up_exps, up_type, down_exps,
                                    down_type, n_embd, n_ff, x, rows, top_k, ids,
                                    weights, n_expert, work, out, /*wmma=*/true,
                                    stream);
}

}  // namespace gufo::ext::ling3_air::hip
