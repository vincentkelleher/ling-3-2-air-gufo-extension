// Ling 3.2 Air text engine: weights on the GPU, one token per forward.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <memory>
#include <string>

#include "src/config.hpp"
#include "src/weights.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::ext::ling3_air {

struct EngineOptions {
  /// Context the KV latent and position budget is sized for.
  std::uint32_t max_context{4096};
};

/// A loaded model. Create() uploads the mapped GGUF regions as they are (one
/// copy per shard), so tensor pointers are resolved by offset.
class Engine {
 public:
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  [[nodiscard]] static std::unique_ptr<Engine> Create(
      const core::GgufReader& reader, const Ling3Config& config,
      const Ling3Weights& weights, const EngineOptions& options,
      std::string* error);

  /// Runs one token at `position` and writes the vocab logits into `logits`
  /// (device memory, `VocabSize()` floats).
  [[nodiscard]] bool ForwardToken(std::int32_t token, std::uint32_t position,
                                  std::string* error);

  /// The widest chunk one `PrefillChunk` pass may take. The chunk buffers are sized for
  /// it, and the serving runner clamps each prefill step to it. The routed experts read
  /// every selected expert's weights once per pass, so the width is also the expert
  /// traffic per token: at 512 rows a pass already touches 511 of 512 experts, and
  /// halving the pass count halves that traffic.
  static constexpr std::size_t kPrefillChunkRows = 1024;

  /// Runs one step from a caller-supplied embedding (`n_embd` floats, host) instead
  /// of a token id. This is how vision rows enter the trunk: everything after the
  /// embedding lookup is shared with ForwardToken, so positions, caches and logits
  /// behave identically.
  [[nodiscard]] bool ForwardEmbedding(const float* embedding, std::uint32_t position,
                                      std::string* error);

  /// Chunked-path stage 1 (debug): embed `count` tokens into the chunk buffer,
  /// apply block 0's attention RMSNorm over all rows, and copy both out.
  void DebugChunkStage1(const std::int32_t* tokens, std::size_t count, float* host_x,
                        float* host_h);

  /// Chunked-path stage 2 (debug): projects block 0's KDA query both ways, batched
  /// through the GEMM and per row through the GEMV, and returns the largest
  /// absolute difference between the two.
  float DebugChunkProjectionDiff(std::size_t rows);

  /// Runs `count` tokens (up to kPrefillChunkRows) in one pass per block: projections, dense FFN
  /// and shared expert are GEMMs over the chunk; KDA conv/delta, MLA attention and
  /// routed MoE stay per token. With `stop_after_block` set it stops after that
  /// block and leaves the chunk activations in the chunk buffer (for bisecting).
  /// `host_rows`/`host_first`/`host_count` replace `host_count` rows of the chunk's gathered
  /// embeddings with caller-provided ones (a vision tower's rows, whose positions are the image
  /// markers): the pass is otherwise the same batched one, so an image prompt prefills at the
  /// chunk rate instead of at decode speed.
  [[nodiscard]] bool PrefillChunk(const std::int32_t* tokens, std::size_t count,
                                  std::uint32_t start_position,
                                  std::int32_t stop_after_block,
                                  std::string* error,
                                  const float* host_rows = nullptr,
                                  std::size_t host_first = 0,
                                  std::size_t host_count = 0);

  /// Copies `rows` rows of the chunk activation buffer out (debug/bisect).
  void ReadChunkActivations(std::size_t rows, float* host_rows);

  /// Speculative verification: runs `count` tokens from `start_position` in one
  /// chunked pass and reports the greedy argmax at every position. The trunk
  /// state is snapshotted first, so the caller can accept a prefix and rewind with
  /// RestoreState if it rejects any draft. The pass is the full trunk: the head
  /// reads the last block's residual, so stopping inside that block would verify
  /// against a hidden state the token path never produces.
  [[nodiscard]] bool VerifyDrafts(const std::int32_t* tokens, std::size_t count,
                                  std::uint32_t start_position,
                                  std::int32_t* argmax_per_row, std::string* error);

  /// The same pass, also copying every row's full logit row out for exact rejection sampling
  /// (`row_logits` is `count * row_stride` floats, one logit row a verified position). The rows
  /// are the head's own output, so a stochastic sampler sees exactly the distribution the token
  /// path would have produced for that position; the greedy callers pass nullptr.
  [[nodiscard]] bool VerifyDraftsLogits(const std::int32_t* tokens, std::size_t count,
                                        std::uint32_t start_position,
                                        std::int32_t* argmax_per_row, float* row_logits,
                                        std::size_t row_stride, std::string* error);

  /// Snapshots / restores the trunk state (KDA conv+delta, MLA caches).
  ///
  /// `live_rows` caps how much of each MLA cache is copied: only rows `[0, live_rows)` are live
  /// before a verification pass, and the rest is never read again (attention reads
  /// `[0, position]`, and the next append overwrites the row it lands on). A speculative step that
  /// snapshots the whole `max_context` per layer copies ~75 MB of dead rows at depth 0 for nothing.
  /// `RestoreState` mirrors whatever `SnapshotState` captured, so the two cannot disagree.
  void SnapshotState(std::uint32_t live_rows = ~0u);

  /// Fixed-width host checkpoint of the live recurrent buffers and decode outputs.
  static std::size_t ServingBytes(const Ling3Config& config, std::uint32_t context);
  bool SaveServingState(std::span<std::byte> destination);
  bool LoadServingState(std::span<const std::byte> source);
  bool ClearServingState();
  /// Slot zero uses the original allocations. Additional slots have separate
  /// persistent buffers but share the queue, weights and transient activations.
  /// Caller serializes selection and execution as one operation.
  void SelectServingSlot(std::size_t index);
  /// One number per layer of the state the snapshot is meant to cover, for localising an
  /// inexact restore: equal before and after a snapshot+restore round-trip means that
  /// layer's state survived.
  [[nodiscard]] std::vector<double> DebugStateDigest();

  /// Clears the per-token scratch. Used to test whether a restore's residual difference is
  /// stale scratch rather than state.
  void DebugZeroScratch();

  [[nodiscard]] const float* SnapshotData() const;
  [[nodiscard]] std::size_t SnapshotFloats() const;
  void RestoreState();

  /// MTP: predicts the token after `token` given the base model's final hidden
  /// state (the one produced by the last ForwardToken). Mirrors llama.cpp's
  /// graph_mtp: eh_proj(concat(token embedding, hidden)) -> block 42 -> head.
  [[nodiscard]] bool ForwardMtp(std::int32_t token, std::uint32_t position,
                                std::string* error);

  /// Copies the embedding row the first step would compute (debug/test hook).
  void DebugEmbedding(std::int32_t token, float* host_row);

  /// Copies the last step's logits to the host (large: `VocabSize()` floats).
  void ReadLogits(float* host_logits);
  /// Greedy token of the last step, computed on the device.
  std::int32_t Argmax();

  [[nodiscard]] std::uint32_t VocabSize() const;
  [[nodiscard]] std::size_t DeviceBytes() const;

 private:
  /// The shared trunk step: assumes `m.x` already holds this step's embedding.
  [[nodiscard]] bool ForwardFromEmbedded(std::uint32_t position, std::string* error);

  /// Appends block 42's key/value row for each of `rows` positions, so a draft's attention
  /// reads the same context the trunk does instead of the zero rows the cache allocation
  /// leaves behind. The caller fills one `[2 * n_embd]` row of the zip buffer per position:
  /// the raw token embedding in the low `n_embd` columns and `rmsnorm(hidden, nextn.hnorm)`
  /// in the high ones, where `hidden` is the `output_norm`ed final hidden state of the
  /// position *before* the row's own (the reference pairs `h_p` with `x_{p+1}` at MTP
  /// position `p + 1`). `eh_out` receives the block's residual input and `normed_out` its
  /// `attn_norm`ed form: `ForwardMtp` continues the block from those two.
  void WarmMtpRows(std::size_t rows, std::uint32_t position0, float* eh_out,
                   float* normed_out);

  /// Runs the output head on the normalized hidden already in `m.h`: writes
  /// `m.logits` and `m.argmax`. Shared by the token, chunked and verification
  /// paths so their logits are computed by the same kernels in the same order
  /// (the prepared head quantises the activation; the token path uses it).
  void RunOutputHead();

  Engine() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::ext::ling3_air
