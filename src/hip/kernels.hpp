// HIP kernels for the Ling 3.2 Air text engine.
//
// The host side stays in plain C++ (this header), so the operator tests and
// the runner share one entry point and no HIP type leaks into host code.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace gufo::ext::ling3_air::hip {

/// Activation rows the prepared-activation buffers (`g_gemm_q` and its scales) hold: a
/// whole prefill chunk (`Engine::kPrefillChunkRows`), so one quantisation of a norm output
/// can serve every projection of that norm (`LING3_FUSED_QUANT`).
inline constexpr int kGemmPreparedRows = 1024;

/// Storage layouts the GEMV kernel implements. These match the GGUF types the
/// pinned quantization uses; `weights.cpp` refuses anything else.
enum StorageType : int {
  kF32 = 0,
  kQ8_0 = 1,
  kQ4K = 2,
  kQ6K = 3,
  kQ5K = 4,
  kQ4_0 = 5,
};

/// Bytes occupied by one row of `cols` weights in `type`.
[[nodiscard]] std::size_t RowBytes(StorageType type, std::size_t cols);

/// y[row] = dot(weights[row], x) for `rows` rows of `cols` weights.
/// One warp per row, one lane per quantized block (stride 32).
void LaunchGemv(const void* weights, StorageType type, std::size_t rows,
                std::size_t cols, const float* x, float* y,
                hipStream_t stream);

/// y[row] = weights[row] * x + bias[row] (bias may be null).
void LaunchGemvAdd(const void* weights, StorageType type, std::size_t rows,
                   std::size_t cols, const float* x, const float* bias, float* y,
                   hipStream_t stream);

/// Quantises one activation vector for the pre-quantised Q4_K dot: a scale per
/// 256-element block and eight integer group sums, the same values DotRow<kQ4K>
/// computes per row.
void LaunchQuantizeActivation(const float* x, std::size_t cols, std::int8_t* q,
                              float* scales, int* sums, hipStream_t stream);

/// Per-slot quantisation: every selected expert has its own activation (the MoE's down
/// matmul), so the values, scales and sums are laid out per slot.
void LaunchQuantizeActivationBatch(const float* x, std::size_t cols, std::size_t slots,
                                   std::int8_t* q, float* scales, int* sums,
                                   hipStream_t stream);

/// The same per-slot layout at Q8_0's granularity: one int8 value and one float
/// scale per 32 values, which is how `DotRow<kQ8_0>` rounds the activation.
void LaunchQuantizeActivation32Batch(const float* x, std::size_t cols,
                                     std::size_t slots, std::int8_t* q,
                                     float* scales, hipStream_t stream);

/// Per-slot 256-value quantisation with `quantised = rintf(x / scale)`, the form
/// `QuantizedActivation` (`DotRow<kQ5K>`) uses; every other prepared quantiser uses
/// `x * (1/scale)`. The two disagree by one code for values on a rounding boundary, so a Q5_K
/// matrix needs its own preparation to stay bit-identical to its per-row dot.
void LaunchQuantizeActivationBatchRint(const float* x, std::size_t cols,
                                       std::size_t slots, std::int8_t* q, float* scales,
                                       hipStream_t stream);

/// Expert GEMV against one pre-quantised activation shared by every slot (gate and up
/// projections). Non-Q4_K storages fall back to LaunchGemvExperts with the float input.
void LaunchGemvExpertsPre(const void* weights, StorageType type,
                          const std::int32_t* ids, std::size_t experts,
                          std::size_t rows_per_expert, std::size_t cols, const float* x,
                          const std::int8_t* q, const float* scales, const int* sums,
                          float* y, std::size_t out_stride, hipStream_t stream);

/// As LaunchGemvExpertsPre, with the dot's (block, group) items spread across the warp:
/// a 2560-wide row is 10 Q4_K blocks, so the block-per-lane loop idles 22 of 32 lanes.
/// `q32`/`scales32` are the same activation quantised once per 32 values, which is the
/// granularity Q8_0's own blocks use; passing them puts a Q8_0 matrix on the prepared dot
/// (bit-identical to `DotRow<kQ8_0>`) instead of the per-row re-quantising one.
void LaunchGemvExpertsPreWide(const void* weights, StorageType type,
                              const std::int32_t* ids, std::size_t experts,
                              std::size_t rows_per_expert, std::size_t cols,
                              const float* x, const std::int8_t* q, const float* scales,
                              const int* sums, const std::int8_t* q32,
                              const float* scales32, float* y, std::size_t out_stride,
                              hipStream_t stream);

/// As LaunchGemvExpertsPreSlots, with the dot's items spread across the warp.
void LaunchGemvExpertsPreSlotsWide(const void* weights, StorageType type,
                                   const std::int32_t* ids, std::size_t experts,
                                   std::size_t rows_per_expert, std::size_t cols,
                                   const float* x, const std::int8_t* q,
                                   const float* scales, const int* sums,
                                   const std::int8_t* q32, const float* scales32,
                                   const std::int8_t* q_rint,
                                   const float* scales_rint, float* y,
                                   std::size_t out_stride, hipStream_t stream);

/// Expert GEMV where each slot has its own quantised activation (the down matmul).
/// Non-Q4_K storages fall back to the float activation with a per-slot stride.
void LaunchGemvExpertsPreSlots(const void* weights, StorageType type,
                               const std::int32_t* ids, std::size_t experts,
                               std::size_t rows_per_expert, std::size_t cols,
                               const float* x, const std::int8_t* q, const float* scales,
                               const int* sums, float* y, std::size_t out_stride,
                               hipStream_t stream);

/// y[slot][row] = dot(weights[ids[slot]][row], x + slot * batch_stride) for every
/// selected expert, in one launch (batch_stride 0 shares one input).
void LaunchGemvExperts(const void* weights, StorageType type,
                       const std::int32_t* ids, std::size_t experts,
                       std::size_t rows_per_expert, std::size_t cols,
                       const float* x, std::size_t batch_stride, float* y,
                       std::size_t out_stride, hipStream_t stream);

/// Batched dot: `y[m][row] = dot(weights[row], x[m])` for up to 8 tokens.
/// Supports F32, Q8_0 and Q4_K; the batch is the prefill dimension.
/// Grouped expert GEMV: one launch for a whole bucket schedule. `counts`,
/// `offsets` and `pair_slots` are the device-side expert buckets built from the
/// chunk's selections (`LaunchBuildExpertBuckets`); the grid is
/// (weight-table expert, row tile), so every id is checked against `experts` on
/// the device. Each pair is `token * top_k + k`; `divisor` maps a pair to its
/// activation row (`top_k` for the gate/up matmuls, 1 for the per-pair down
/// matmul). `activation` holds `int8` rows of `cols` at `divisor`-separated
/// indices with one `scales` entry per 256-value block and one `sums` entry per
/// group. Results are written to `y[pair * out_stride + row]`. Q4_K and Q6_K use
/// the prepared integer dot; every other storage uses the same float `DotRow`
/// the per-row path falls back to (`x` is the chunk's float activation and each
/// pair reads `x + (pair / divisor) * cols`). Returns false when `cols` is not a
/// whole number of 256-value blocks.
[[nodiscard]] bool LaunchGroupedExpertGemv(
    const void* weights, StorageType type, std::size_t experts,
    std::size_t rows_per_expert, std::size_t cols, const std::int32_t* counts,
    const std::int32_t* offsets, const std::int32_t* pair_slots,
    std::size_t pairs, std::size_t divisor, const std::int8_t* activation,
    const float* scales, const int* sums, const float* x, float* y,
    std::size_t out_stride, hipStream_t stream, std::size_t min_rows = 0);

/// Measurement knob (`LING3_EXPERT_HIST=1` in the caller): one `[buckets]` line for
/// a built bucket schedule -- the width histogram in the expert GEMM's row-tile
/// terms (`kTileRows`, `kExpertWmmaTileRows`) and the tile counts those widths add
/// up to. Syncs `stream`, so it is a profiling path only.
void ReportGroupedExpertBuckets(const std::int32_t* counts, std::size_t experts,
                                std::size_t pairs, hipStream_t stream);

/// The same bucket schedule through the tiled 16x16x16 int8 WMMA GEMM
/// (`LING3_WMMA_MOE`): one launch covers every bucket with `count >= min_rows`,
/// weight codes dequantised into swizzled LDS tiles and the prepared dot's
/// per-(block, group) float scaling applied after the integer accumulation.
/// `divisor` maps a pair to its activation row exactly as in
/// LaunchGroupedExpertGemv, and `y` is written at `pair * out_stride`. Not bit
/// identical to the dot (integer accumulation order differs; measured 1e-4
/// relative or better), so the dot stays for the buckets this path loses on.
/// `activation`/`scales`/`sums` are the 256-code preparation the K-quants take;
/// `activation32`/`scales32` are the 32-code one Q8_0 needs, and may be null for
/// the other storages. Returns false when the shape or storage is outside the
/// tiled path; the caller must then cover the whole matrix with
/// LaunchGroupedExpertGemv.
[[nodiscard]] bool LaunchGroupedExpertGemmWmma(
    const void* weights, StorageType type, std::size_t experts,
    std::size_t rows_per_expert, std::size_t cols, const std::int32_t* counts,
    const std::int32_t* offsets, const std::int32_t* pair_slots,
    std::size_t pairs, std::size_t divisor, const std::int8_t* activation,
    const float* scales, const int* sums, const std::int8_t* activation32,
    const float* scales32, float* y, std::size_t out_stride,
    std::size_t min_rows, hipStream_t stream);

/// A whole norm output already quantised into the prepared Q8_0 buffers: `row` is the
/// buffer row that holds the launcher's first activation row, written by
/// `LaunchQuantizeGemmActivations32`. A launcher handed one skips its own per-tile
/// quantiser and reads that window instead, which is what lets a norm that feeds several
/// projections be quantised once (`LING3_FUSED_QUANT`, driven from src/engine.cpp). Only
/// Q8_0 GEMMs read these buffers -- the other storages prepare their own per-launch tile --
/// so a prepared launcher must not be given to one.
struct PreparedActivations {
  bool prepared{false};
  int row{0};
};

/// Quantises `rows` rows of `cols` activations into the prepared Q8_0 buffers, one scale
/// per 32 values: the same per-row arithmetic `QuantizeGemmActivations32Kernel` runs for a
/// single tile, so a row's prepared values do not depend on how many rows were prepared
/// with it.
void LaunchQuantizeGemmActivations32(const float* x, std::size_t rows, std::size_t cols,
                                     std::size_t x_stride, hipStream_t stream);

void LaunchGemm(const void* weights, StorageType type, std::size_t rows,
                std::size_t cols, const float* x, std::size_t batch,
                std::size_t x_stride, float* y, std::size_t y_stride,
                hipStream_t stream);

/// `LaunchGemm` with a 32-token tile: same per-row result bit for bit (same dot order),
/// but each weight block is read once per 32 tokens instead of once per 8. Batches are
/// processed in 32-token slices with the narrow `LaunchGemm` for the tail, and storage
/// types or widths the wide tile does not cover fall back to `LaunchGemm` whole. F32
/// weights (the router and `ssm_beta`) take the tile too: one warp per output row.
void LaunchGemmWide(const void* weights, StorageType type, std::size_t rows,
                    std::size_t cols, const float* x, std::size_t batch,
                    std::size_t x_stride, float* y, std::size_t y_stride,
                    hipStream_t stream, PreparedActivations prepared = {});

/// Tiled int8 GEMM (LING3_GEMM_WMMA) for the chunk projections: the same shapes and the
/// same prepared activations as `LaunchGemmWide`, on the wave32 IU8 matrix cores. A block
/// stages 16 weight rows into LDS per 256-code block, feeds them to two 16-row MMAs (32
/// tokens per weight read) and applies the prepared per-block/per-group float scales after
/// the integer accumulation. Returns false for a storage or shape it does not stage
/// (F32, non-multiple-of-256 widths), and the caller keeps `LaunchGemmWide` for those.
[[nodiscard]] bool LaunchGemmVwmma(const void* weights, StorageType type,
                                   std::size_t rows, std::size_t cols, const float* x,
                                   std::size_t batch, std::size_t x_stride, float* y,
                                   std::size_t y_stride, hipStream_t stream,
                                   PreparedActivations prepared = {});

/// A dense Q8_0 tensor in D1's structure-of-arrays repack (`LaunchRepackQ8_0Soa`): one fp16
/// scale per 32 codes in `scales` (row-major, 32-code blocks) and the codes themselves at a
/// 32-byte stride in `codes`, i.e. 16 consecutive codes of a weight row are one 16-byte
/// aligned quad. That is exactly the B fragment of the tiled GEMM, so a tile that is handed
/// this pair reads its fragments straight from global memory instead of staging the 34-byte
/// GGUF blocks through LDS (`LING3_GEMM_PRESWZ`).
struct PreswzQ8_0 {
  const std::int8_t* codes{nullptr};
  const std::uint16_t* scales{nullptr};
};

/// Tiled int8 GEMM with a 128-row activation tile (LING3_GEMM_128): the same prepared
/// activations and the same fold as `LaunchGemmVwmma`, but a block owns 32 output columns
/// and stages its weight block once per 128 tokens, then runs eight 16-row MMA slices over
/// it, so the weight traffic per token falls 4x. Batches are processed in 128-row slices;
/// `tails` also runs a shorter last slice through the tile instead of the 32-row wide GEMM
/// (`LING3_GEMM_TAILS`, on -- see src/engine.cpp). Returns false for a storage or shape it
/// does not stage, and the caller keeps the wide GEMM for those.
[[nodiscard]] bool LaunchGemmVwmma128(const void* weights, StorageType type,
                                      std::size_t rows, std::size_t cols,
                                      const float* x, std::size_t batch,
                                      std::size_t x_stride, float* y,
                                      std::size_t y_stride, hipStream_t stream,
                                      PreswzQ8_0 preswz = {}, bool tails = false,
                                      PreparedActivations prepared = {});

/// The same tile at 256 activation rows (LING3_GEMM_256): the same 32 output columns, the
/// same weight block staged once, but sixteen 16-row MMA slices over it -- eight warps,
/// four slices per lane -- so the weight traffic per token halves again. Batches are
/// processed in 256-row slices, with `tails` deciding the last one.
[[nodiscard]] bool LaunchGemmVwmma256(const void* weights, StorageType type,
                                      std::size_t rows, std::size_t cols,
                                      const float* x, std::size_t batch,
                                      std::size_t x_stride, float* y,
                                      std::size_t y_stride, hipStream_t stream,
                                      PreswzQ8_0 preswz = {}, bool tails = false,
                                      PreparedActivations prepared = {});

/// Quantizes `cols` activations in 256-wide blocks into `values` (cols int8s)
/// and `scales` (cols/256 floats). Powers the prepared-activation GEMV path.
void LaunchQuantizeActivations(const float* x, std::size_t cols,
                               signed char* values, float* scales,
                               hipStream_t stream);

/// One scale per 32 values (Q8_0 layout): the activation granularity a Q8_0 prepared dot needs.
void LaunchQuantizeActivations32(const float* x, std::size_t cols, signed char* values,
                                 float* scales, hipStream_t stream);

/// K-quant GEMV against activations prepared by LaunchQuantizeActivations.
/// Reproduces the per-row path exactly; Q4_K and Q6_K only.
void LaunchGemvPrepared(const void* weights, StorageType type, std::size_t rows,
                        std::size_t cols, const signed char* values,
                        const float* scales, float* y, hipStream_t stream);

/// `LaunchGemvPrepared` for a Q8_0 matrix with the elementwise epilogue folded into the
/// write: `epi` 0 is the plain dot, 1 writes `aux + sum` (the residual Axpy) and 2 writes
/// `silu(aux) * sum` (the shared expert's gate). Bit-identical to the dot followed by the
/// separate kernel; `aux` may alias `y`.
void LaunchGemvPreparedEpi(const void* weights, std::size_t rows, std::size_t cols,
                           const signed char* values, const float* scales, float* y,
                           const float* aux, int epi, hipStream_t stream);

/// Two rows against one weight read (the D5 verification pass's shared-weight dot): the same
/// per-row arithmetic as `LaunchGemvPrepared` on a Q8_0 matrix, so each output is
/// bit-identical to its single-row launch, with the matrix read once for both rows.
void LaunchGemvPreparedPair(const void* weights, std::size_t rows, std::size_t cols,
                            const signed char* values0, const float* scales0,
                            const signed char* values1, const float* scales1, float* y0,
                            float* y1, hipStream_t stream);

/// The pair above over the repacked (SoA) layout with `v_dot4_i32_i8`, four integer products an
/// instruction: the pair is ALU-bound on twice the integer work per weight byte read, which is what
/// this instruction exists for. Bit-identical to `LaunchGemvPreparedPair` -- both compute the same
/// per-block integer total, and integer addition is associative, so the order cannot change it.
void LaunchGemvPreparedPairDot4(const std::uint16_t* scales, const std::int8_t* codes,
                                std::size_t rows, std::size_t cols,
                                const signed char* values0, const float* scales0,
                                const signed char* values1, const float* scales1,
                                float* y0, float* y1, hipStream_t stream);

/// y = x * rsqrt(mean(x^2) + eps) * weight, one block per row, and the 32-value (Q8_0)
/// activation quantisation of the same row in the same launch: `y`, `values` and `scales`
/// are all bit-identical to `LaunchRmsNorm` followed by `LaunchQuantizeActivations32`.
void LaunchRmsNormQuant32(const float* x, const float* weight, float* y,
                          signed char* values, float* scales, std::size_t rows,
                          std::size_t cols, float eps, hipStream_t stream);

/// y = x * rsqrt(mean(x^2) + eps) * weight, one block per row.
void LaunchRmsNorm(const float* x, const float* weight, float* y,
                   std::size_t rows, std::size_t cols, float eps,
                   hipStream_t stream);

/// Cast a dense F32 matrix to fp16 once at load (the router and gate projections), for
/// `LaunchGemmF16Tile`. `count` is rows * cols.
void LaunchCastF32ToF16(const float* source, std::uint16_t* dest, std::size_t count,
                        hipStream_t stream);

/// Dense fp16 tile GEMM on the fp16 matrix cores: Y[token][row] = sum_k A[token][k] *
/// W[row][k], W the fp16 copy of a dense F32 matrix (`LaunchCastF32ToF16`), one row of
/// `cols` halves per output unit. A 64-row activation tile and 64 output columns per block, 4 warps of
/// four 16-row MMA slices; the arithmetic is fp16 operand / fp32 accumulate. Returns false
/// for a shape the fragment loads do not cover, and the caller keeps its F32 path for it.
bool LaunchGemmF16Tile(const std::uint16_t* weights, const float* x, float* y,
                       std::size_t rows, std::size_t cols, std::size_t batch,
                       std::size_t x_stride, std::size_t y_stride, hipStream_t stream);

/// Rewrites Q8_0 rows into a structure of arrays: one fp16 scale per 32-value block in
/// `scales` (`rows * cols/32` of them) and the int8 codes verbatim in `codes`
/// (`rows * cols` bytes, 32 per block). `codes` must be 16-byte aligned.
void LaunchRepackQ8_0Soa(const void* weights, std::size_t rows, std::size_t cols,
                         std::uint16_t* scales, std::int8_t* codes,
                         hipStream_t stream);

/// The prepared Q8_0 dot over a repacked tensor (`LaunchRepackQ8_0Soa`): four int8
/// products per instruction, bit-identical to `LaunchGemvPrepared` on the same bytes.
void LaunchGemvPreparedDot4(const std::uint16_t* scales, const std::int8_t* codes,
                            std::size_t rows, std::size_t cols,
                            const signed char* values, const float* value_scales,
                            float* y, hipStream_t stream);

/// The same normalisation when the source and destination rows have different strides
/// (the MLA chunk path norms the 512 latent values of a 576-wide `kv_a` row in place).
void LaunchRmsNormRows(const float* x, std::size_t x_stride, const float* weight, float* y,
                       std::size_t y_stride, std::size_t rows, std::size_t cols,
                       float eps, hipStream_t stream);

/// y = x * sigmoid(x)
/// `LaunchRmsNorm` + `LaunchMulSigmoid` + `LaunchQuantizeActivations32` over `[rows][cols]` in one
/// launch, for the KDA output gate's epilogue (one head's channels per row). Bit-identical to the
/// three, with the intermediate staying in registers.
void LaunchRmsNormMulSigmoidQuant32(const float* x, const float* weight, const float* gate,
                                    float* y, signed char* values, float* scales,
                                    std::size_t rows, std::size_t cols, float eps,
                                    hipStream_t stream);

void LaunchSilu(const float* x, float* y, std::size_t count, hipStream_t stream);

/// y = x * sigmoid(gate)
void LaunchSiluMul(const float* x, const float* gate, float* y, std::size_t count,
                   hipStream_t stream);

/// `act[i] = silu(act[i]) * up[i]` in one launch: the same value `LaunchSilu(act)` followed
/// by `LaunchMulInto(act, up, act)` writes (the silu result is a float32 either way, so the
/// store and reload of the two-launch form change nothing), and the shared expert's FFN runs
/// it once per layer.
void LaunchSiluMulInto(float* act, const float* up, std::size_t count,
                       hipStream_t stream);

/// The routed MoE's gate/up epilogue in one launch: `act = silu(gate) * up` (the same fp32
/// value `LaunchSilu` + `LaunchMulInto` write), plus the per-slot quantisation of `act` at
/// both granularities `LaunchQuantizeActivationBatch` (256-value blocks, with the integer
/// group sums) and, when `q32 != nullptr`, `LaunchQuantizeActivation32Batch` (Q8_0's 32
/// values). Every buffer is bit-identical to those four launches; `cols` must be a multiple
/// of 256, and a width that is not returns false with nothing launched.
[[nodiscard]] bool LaunchSiluMulQuantizeBatch(const float* gate, const float* up,
                                              float* act, std::size_t cols,
                                              std::size_t slots, std::int8_t* q,
                                              float* scales, int* sums,
                                              std::int8_t* q32, float* scales32,
                                              hipStream_t stream);

}  // namespace gufo::ext::ling3_air::hip
