// MoE router and expert FFN kernels for the Ling 3.2 Air blocks.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "src/hip/kernels.hpp"

namespace gufo::ext::ling3_air::hip {

/// Router for one token: the selection score is `sigmoid(logit) + bias` and the
/// weight is the unbiased `sigmoid(logit)`; group-limited top-k (each group's
/// score is its two best experts, the best `group_used` groups are kept), then
/// the best `top_k` experts inside them. The selected weights are normalised to
/// sum 1 and multiplied by `scale`. Ties resolve to the lower expert index, as
/// the reference does.
/// `ids` and `weights` hold `top_k` entries.
void LaunchRouterSelect(const float* logits, const float* bias,
                        std::size_t n_expert, std::size_t n_group,
                        std::size_t group_used, std::size_t top_k, float scale,
                        std::int32_t* ids, float* weights, std::size_t rows,
                        std::size_t logits_stride, hipStream_t stream);

/// Turns per-token expert selections into per-expert token lists (the schedule
/// grouped MoE needs): `counts[expert]` and `tokens[offset[expert] .. ]` hold the
/// token slots that selected each expert. `ids` is `[tokens][top_k]`,
/// `cursor`/`counts`/`offsets` are `n_expert` ints of scratch, `tokens` holds
/// `count` pairs. Returns false if the device side could not be read back.
void LaunchBuildExpertLists(const std::int32_t* ids, std::size_t tokens,
                            std::size_t top_k, std::size_t n_expert,
                            std::int32_t* counts, std::int32_t* cursor,
                            std::int32_t* offsets, std::int32_t* token_slots,
                            hipStream_t stream,
                            std::vector<std::int32_t>* host_counts = nullptr,
                            std::vector<std::int32_t>* host_offsets = nullptr);

/// Builds the per-expert buckets entirely on the device: `counts`, exclusive
/// `offsets` (and `cursor` seeded from them) plus the pair slots grouped by
/// expert. Unlike LaunchBuildExpertLists it never reads the device back to the
/// host and never synchronises the stream, so one chunk costs no host round trip.
void LaunchBuildExpertBuckets(const std::int32_t* ids, std::size_t tokens,
                              std::size_t top_k, std::size_t n_expert,
                              std::int32_t* counts, std::int32_t* cursor,
                              std::int32_t* offsets, std::int32_t* slots,
                              hipStream_t stream);

/// Device scratch for the grouped routed MoE over a chunk of `rows` rows. The
/// sizes in the comments use `top_k` selections per row, expert width `n_ff` and
/// hidden width `n_embd`.
struct MoeGroupedWorkspace {
  std::int32_t* counts;   // n_expert
  std::int32_t* cursor;   // n_expert
  std::int32_t* offsets;  // n_expert
  std::int32_t* slots;    // rows * top_k
  float* pair_gate;       // rows * top_k * n_ff
  float* pair_up;         // rows * top_k * n_ff
  float* pair_down;       // rows * top_k * n_embd
  std::int8_t* act_x;     // rows * n_embd
  float* act_x_scale;     // rows * n_embd / 256
  int* act_x_sums;        // rows * n_embd / 256 * 8
  std::int8_t* act_pair;  // rows * top_k * n_ff
  float* act_pair_scale;  // rows * top_k * n_ff / 256
  int* act_pair_sums;     // rows * top_k * n_ff / 256 * 8
  // Q8_0's activation granularity (one scale per 32 values, `DotRow<kQ8_0>`'s):
  // same rows and widths as `act_x`/`act_pair` above.
  std::int8_t* act_x32;          // rows * n_embd
  float* act_x_scale32;          // rows * n_embd / 32
  std::int8_t* act_pair32;       // rows * top_k * n_ff
  float* act_pair_scale32;       // rows * top_k * n_ff / 32
};

/// Grouped routed MoE for a whole chunk: the buckets are built on the device and
/// each weight matrix (gate, up, down) is covered by exactly one launch whose
/// grid walks the bucket list in device memory. Every selected expert's weights
/// are read once per chunk instead of once per row, and the slots are combined
/// into `out` (the chunk's residual, added into) in the same order the per-row
/// path uses, so the result is identical to LaunchMoeGather per row. Q4_K/Q6_K
/// take the prepared integer dot with weight reuse across a bucket; other
/// storages keep the exact float dot the per-row path falls back to. Returns
/// false only if a matrix width is not usable (nothing is launched then).
[[nodiscard]] bool LaunchMoeGatherGrouped(
    const void* gate_exps, StorageType gate_type, const void* up_exps,
    StorageType up_type, const void* down_exps, StorageType down_type,
    std::size_t n_embd, std::size_t n_ff, const float* x, std::size_t rows,
    std::size_t top_k, const std::int32_t* ids, const float* weights,
    std::size_t n_expert, const MoeGroupedWorkspace& work, float* out,
    hipStream_t stream);

/// As LaunchMoeGatherGrouped, with the routed gate/up/down matmuls on the tiled
/// WMMA int8 expert GEMM (`LING3_WMMA_MOE`): up and down take every bucket with at
/// least one row, the Q4_K gate only the buckets at or above its measured
/// crossover (6 rows), and the prepared dot covers whatever the tiled path does
/// not take. Same buckets, same combine; the expert values differ from the dot by
/// the integer accumulation order (1e-4 relative or better, see
/// notes/prefill-gemm-plan.md), so this is not bit-identical.
[[nodiscard]] bool LaunchMoeGatherGroupedWmma(
    const void* gate_exps, StorageType gate_type, const void* up_exps,
    StorageType up_type, const void* down_exps, StorageType down_type,
    std::size_t n_embd, std::size_t n_ff, const float* x, std::size_t rows,
    std::size_t top_k, const std::int32_t* ids, const float* weights,
    std::size_t n_expert, const MoeGroupedWorkspace& work, float* out,
    hipStream_t stream);

/// `dst[i][*] = src[indices[i]][*]` for `count` rows of `width` floats.
void LaunchGatherRows(const float* src, const std::int32_t* indices,
                      std::size_t count, std::size_t width, float* dst,
                      hipStream_t stream, std::size_t divisor = 1);

/// `dst[indices[i]][*] += weight[i] * src[i][*]` for `count` rows of `width`.
void LaunchScatterAdd(float* dst, const std::int32_t* indices,
                      const float* weight_table, std::size_t count,
                      std::size_t width, const float* src, hipStream_t stream,
                      std::size_t divisor = 1);

/// One SwiGLU FFN over `n_embd -> n_ff -> n_embd`, added into `out` with
/// `weight`: `out += weight * down(silu(gate(x)) * up(x))`.
/// `expert_gate`/`expert_up`/`expert_act` are `n_ff` floats of scratch,
/// `expert_down` is `n_embd`.
void LaunchFfn(const void* gate, StorageType gate_type, const void* up,
               StorageType up_type, const void* down, StorageType down_type,
               std::size_t n_embd, std::size_t n_ff, const float* x,
               float weight, float* out, float* expert_gate, float* expert_up,
               float* expert_down, hipStream_t stream);

/// Sums the selected experts: `out += sum_i weights[i] * ffn_i(x)`.
/// Expert `i`'s matrices start at `i * n_ff` rows (gate/up) and `i * n_embd`
/// rows (down), which is the GGUF layout `[in, out, n_expert]`.
/// `act_x32`/`act_x32_scale` (`n_embd` values) and `act_pair32`/`act_pair32_scale`
/// (`n_selected * n_ff` values) are the same activations quantised per 32 values, the
/// granularity a Q8_0 matrix's own blocks use. They are only written and read when a routed
/// matrix is Q8_0 (one layer of this file); the other storages keep the per-256
/// preparation. Passing null keeps every matrix on the per-256/float paths.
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
                     float* act_pair_rint_scale, hipStream_t stream);

}  // namespace gufo::ext::ling3_air::hip
