// MLA (multi-head latent attention) kernels for the Ling 3.2 Air blocks.
//
// The block keeps a compressed cache: per token, 512 latent values plus the 64
// rope dimensions of the key (`kLatent + kRope = 576` floats). Queries are
// absorbed into the latent space with `attn_k_b` before scoring, and the
// attention output is projected back to 128 values per head with `attn_v_b`.
#pragma once

#include <cstddef>

#include <hip/hip_runtime.h>

namespace gufo::ext::ling3_air::hip {

inline constexpr std::size_t kMlaLatent = 512;
inline constexpr std::size_t kMlaRope = 64;
inline constexpr std::size_t kMlaNope = 128;
inline constexpr std::size_t kMlaV = 128;
inline constexpr std::size_t kMlaCacheStride = kMlaLatent + kMlaRope;
/// `1 / sqrt(128 + 64)`, the score scale llama.cpp uses.
inline constexpr float kMlaScoreScale = 1.0f / 13.856406460551018f;

/// `q_abs[h][i] = sum_d q_nope[h][d] * wk_b[h][i][d]`
/// (`wk_b` is `[heads][kMlaLatent][kMlaNope]`).
void LaunchMlaAbsorbQ(const float* q_nope, const float* wk_b, float* q_abs,
                      std::size_t heads, hipStream_t stream);

/// The same absorb for `rows` queries of one prefill chunk: `q_nope` and `q_abs` are
/// `[rows][heads][...]`, so a layer scores its whole chunk in one launch.
void LaunchMlaAbsorbQRows(const float* q_nope, const float* wk_b, float* q_abs,
                          std::size_t rows, std::size_t heads, hipStream_t stream);

/// Scores of one query against `cache_len` cached tokens, scaled by
/// `kMlaScoreScale`; `scores` holds `heads * cache_len` floats.
/// The same scores with `group` heads sharing each cache row, so the cache is read `heads / group`
/// times instead of `heads` times per layer. Bit-identical to `LaunchMlaScores`.
void LaunchMlaScoresMulti(const float* q_abs, const float* q_pe, const float* cache,
                          std::size_t heads, std::size_t cache_len, int group,
                          float* scores, hipStream_t stream);

/// And the latent sum, same grouping. Bit-identical to `LaunchMlaLatentSum`.
void LaunchMlaLatentSumMulti(const float* probs, const float* cache, std::size_t heads,
                             std::size_t cache_len, int group, float* latent,
                             hipStream_t stream);

void LaunchMlaScores(const float* q_abs, const float* q_pe, const float* cache,
                     std::size_t heads, std::size_t cache_len, float* scores,
                     hipStream_t stream);

/// In-place softmax over each head's `cache_len` scores.
void LaunchMlaSoftmax(float* scores, std::size_t heads, std::size_t cache_len,
                      hipStream_t stream);

/// `latent[h][i] = sum_p probs[h][p] * cache[p][i]` over the 512 latent values.
void LaunchMlaLatentSum(const float* probs, const float* cache,
                        std::size_t heads, std::size_t cache_len,
                        float* latent, hipStream_t stream);

/// The decode latent sum split over position tiles (flash-decoding's combine side): one block per
/// (head, tile) writes a partial 512-vector, a combine kernel sums the tiles. `partials` is the
/// caller's scratch of at least `MlaSplitKPartialsFor(heads)` bytes. Not bit-identical to
/// `LaunchMlaLatentSum` -- the tile order is fp32 noise (max abs 7.6e-08 at cache 8 192,
/// `tools/mla_decode_bench.hip`) -- and 1.93x on the stage at 8 192.
std::size_t MlaSplitKTileFor(std::size_t cache_len);
std::size_t MlaSplitKPartialsFor(std::size_t heads);
void LaunchMlaSplitKLatent(const float* probs, const float* cache, std::size_t heads,
                           std::size_t cache_len, std::size_t tile, float* partials,
                           float* latent, hipStream_t stream);

/// `out[h][o] = sigmoid(gate[h]) * sum_i latent[h][i] * wv_b[h][o][i]`
/// (`wv_b` is `[heads][kMlaV][kMlaLatent]`).
void LaunchMlaValueAbsorb(const float* latent, const float* wv_b,
                          const float* gate, float* out, std::size_t heads,
                          hipStream_t stream);

/// Flash-style attention for the whole prefill chunk: `rows` queries of one layer score
/// against the cache in one launch, one block per (row, head). Row `r` sits at position
/// `position0 + r` and therefore attends to cache positions `0 .. position0 + r` -- the
/// causal mask inside the chunk is the position limit, so no separate mask is applied.
/// Per (row, head) the block runs the same five stages as the per-row helpers
/// (`Scores` -> `Softmax` -> `LatentSum` -> `ValueAbsorb`) with the same accumulation
/// order, and writes `out[row][head][o]` (stride `out_stride` per row) directly, which is
/// the layer's `bgated` row: the per-row path's copy into it disappears.
/// `q_abs` is `[rows][heads][kMlaLatent]`, `q_pe` `[rows][heads][kMlaRope]`, `gate`
/// `[rows][gate_stride]` (the per-row `mla_gate` projection).
void LaunchMlaChunkAttend(const float* q_abs, const float* q_pe, const float* cache,
                          const float* wv_b, const float* gate, std::size_t rows,
                          std::size_t heads, std::size_t position0, float* out,
                          std::size_t out_stride, std::size_t gate_stride,
                          hipStream_t stream);

/// Tiled (flash-style) chunk attention, behind `LING3_MLA_TILED`: one block per (head, 16
/// query rows) instead of one per (row, head), so a cache row is read once per 16 queries
/// instead of once per query -- the stage is L2-bandwidth bound, and that is a 16x cut in
/// the bytes it moves. The
/// block absorbs the query itself (`q_nope` x `attn_k_b`, so `LaunchMlaAbsorbQRows`
/// disappears from the path), then walks key tiles of 16 over the cache up to the last
/// row's causal limit with an online softmax (running max/sum per row), keeping the
/// latent sum and the value absorb inside the block, and writes `out[row][head][o]`
/// exactly like `LaunchMlaChunkAttend`. Accumulation is fp32 in a different order than
/// the per-row path, so the result agrees to fp32 noise rather than bit for bit.
/// `cache_len` is the number of valid cache rows (`position0 + rows`); keys past it are
/// never scored and rows `>= rows` are not written.
void LaunchMlaTiledAttend(const float* q_nope, const float* q_pe, const float* wk_b,
                          const float* cache, const float* wv_b, const float* gate,
                          std::size_t rows, std::size_t heads, std::size_t position0,
                          std::size_t cache_len, float* out, std::size_t out_stride,
                          std::size_t gate_stride, hipStream_t stream);

/// The same tiled attention with 32 query rows per block, behind `LING3_MLA_TILED32`: one
/// block per (head, 32 rows), 512 threads as two 16-row query groups that both score the
/// same 16-key LDS tile, so a cache row is read once per 32 queries instead of once per
/// 16 -- the stage is L2-bandwidth bound and that is half its traffic. The per-thread
/// tiles are the 16-row kernel's (36 query dims, 32 latent accumulators), and each row's
/// scores, softmax and value accumulation run in the same order over the same key tiles,
/// so `out` is bit-identical to `LaunchMlaTiledAttend`'s.
void LaunchMlaTiled32Attend(const float* q_nope, const float* q_pe, const float* wk_b,
                            const float* cache, const float* wv_b, const float* gate,
                            std::size_t rows, std::size_t heads, std::size_t position0,
                            std::size_t cache_len, float* out, std::size_t out_stride,
                            std::size_t gate_stride, bool vec_stage, hipStream_t stream);

/// The same 32-row tiled attention with the two big matmuls on the fp16 matrix cores,
/// behind `LING3_MLA_F16`: `Q.K^T` and `P.V` run as `v_wmma_f32_16x16x16_f16` (see
/// `wmma_f16.hip`) against fp16 operands staged in LDS, and the value absorb runs the same
/// way. The online-softmax max/sum, the row scales and the latent accumulators stay fp32,
/// so this is the fp32 path's arithmetic with fp16 operands: it agrees to fp16 operand
/// rounding (~1e-3 relative on the scores) rather than to fp32 noise.
void LaunchMlaF16Attend(const float* q_nope, const float* q_pe, const float* wk_b,
                        const float* cache, const float* wv_b, const float* gate,
                        std::size_t rows, std::size_t heads, std::size_t position0,
                        std::size_t cache_len, float* out, std::size_t out_stride,
                        std::size_t gate_stride, hipStream_t stream);

}  // namespace gufo::ext::ling3_air::hip
