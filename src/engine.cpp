#include "src/engine.hpp"

#include <hip/hip_runtime.h>

#include <gufo/ext/gguf_reader.hpp>

#include <sys/mman.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <vector>

#include "src/hip/attention.hpp"
#include "src/hip/kernels.hpp"
#include "src/hip/layers.hpp"
#include "src/hip/moe.hpp"
#include "src/hip/ops.hpp"

namespace gufo::ext::ling3_air {
namespace {

using hip::StorageType;

StorageType Storage(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kQ8_0:
      return hip::kQ8_0;
    case core::GgmlType::kQ4_K:
      return hip::kQ4K;
    case core::GgmlType::kQ6_K:
      return hip::kQ6K;
    case core::GgmlType::kQ5_K:
      return hip::kQ5K;
    case core::GgmlType::kQ4_0:
      return hip::kQ4_0;
    default:
      return hip::kF32;
  }
}

int RawType(core::GgmlType type) {
  return type == core::GgmlType::kF32 ? 0 : 1;
}

}  // namespace


namespace {
/// Writes one block-42 intermediate of one `ForwardMtp` call, so a float64 reference of the
/// MTP block can be diffed stage by stage. Debug only, gated by `LING3_MTP_DUMP=<dir>`;
/// every dump synchronises the stream. The stage names and shapes are the reference's
/// (`tools/mtp_reference.py`) and a `mtp_<position>_meta.txt` sits next to them.
void DumpMtpStage(const std::string& dir, std::uint32_t position, const char* stage,
                  const void* device, std::size_t bytes, hipStream_t stream) {
  if (dir.empty()) {
    return;
  }
  hipStreamSynchronize(stream);
  std::vector<std::uint8_t> host(bytes);
  hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost);
  char path[512];
  std::snprintf(path, sizeof(path), "%s/mtp_%05u_%s.bin", dir.c_str(), position,
                stage);
  if (FILE* file = std::fopen(path, "wb")) {
    std::fwrite(host.data(), 1, host.size(), file);
    std::fclose(file);
  }
}

/// Writes the per-row inputs of the KDA delta step, so the batched and per-token paths can
/// be compared where their state first differs. Debug only, gated by LING3_STATE_TAG.
void DumpKdaInputs(const char* tag, const float* qn, const float* kn, const float* cv,
                   const float* gate, const float* beta, std::size_t inner,
                   std::size_t heads, hipStream_t stream) {
  hipStreamSynchronize(stream);
  std::vector<float> host(4 * inner + heads);
  hipMemcpy(host.data(), qn, inner * sizeof(float), hipMemcpyDeviceToHost);
  hipMemcpy(host.data() + inner, kn, inner * sizeof(float), hipMemcpyDeviceToHost);
  hipMemcpy(host.data() + 2 * inner, cv, inner * sizeof(float), hipMemcpyDeviceToHost);
  hipMemcpy(host.data() + 3 * inner, gate, inner * sizeof(float), hipMemcpyDeviceToHost);
  hipMemcpy(host.data() + 4 * inner, beta, heads * sizeof(float), hipMemcpyDeviceToHost);
  char path[96];
  std::snprintf(path, sizeof(path), "/work/kda_%s.bin", tag);
  FILE* file = std::fopen(path, "wb");
  if (file != nullptr) {
    std::fwrite(host.data(), sizeof(float), host.size(), file);
    std::fclose(file);
  }
}
}  // namespace


namespace {
/// Recurrent state at a named moment, so the two prefill implementations can be compared
/// after the first row. Debug only, gated by LING3_STATE_TAG at the call sites.
void DumpState(const char* tag, const char* when, const float* conv, const float* delta,
               std::size_t conv_floats, std::size_t delta_floats, hipStream_t stream) {
  hipStreamSynchronize(stream);
  std::vector<float> host(conv_floats);
  hipMemcpy(host.data(), conv, conv_floats * sizeof(float), hipMemcpyDeviceToHost);
  char path[128];
  std::snprintf(path, sizeof(path), "/work/st_%s_conv_%s.bin", when, tag);
  if (FILE* file = std::fopen(path, "wb")) {
    std::fwrite(host.data(), sizeof(float), host.size(), file);
    std::fclose(file);
  }
  host.assign(delta_floats, 0.0f);
  hipMemcpy(host.data(), delta, delta_floats * sizeof(float), hipMemcpyDeviceToHost);
  std::snprintf(path, sizeof(path), "/work/st_%s_delta_%s.bin", when, tag);
  if (FILE* file = std::fopen(path, "wb")) {
    std::fwrite(host.data(), sizeof(float), host.size(), file);
    std::fclose(file);
  }
}
}  // namespace

struct Engine::Impl {
  Ling3Config config;
  Ling3Weights weights;
  EngineOptions options;

  std::vector<const std::uint8_t*> host_base;
  std::vector<std::size_t> host_size;
  std::vector<std::uint8_t*> device_base;
  std::size_t device_bytes{0};

  // Activations and small scratch.
  float* x{nullptr};
  float* h{nullptr};
  float* attn_out{nullptr};
  float* ffn_inp{nullptr};
  float* ffn_h{nullptr};
  float* q{nullptr};
  float* k{nullptr};
  float* v{nullptr};
  float* cq{nullptr};
  float* ck{nullptr};
  float* cv{nullptr};
  float* gate_pre{nullptr};
  float* kda_gate{nullptr};
  float* beta_pre{nullptr};
  float* beta{nullptr};
  float* qn{nullptr};
  float* kn{nullptr};
  float* q_abs{nullptr};
  float* q_pe{nullptr};
  float* scores{nullptr};
  float* latent{nullptr};
  /// `LING3_MLA_SPLITK` scratch: one partial 512-vector per (position tile, head).
  float* mla_partials{nullptr};
  std::size_t mla_partials_floats{0};
  /// `LING3_MLA_SPLITK`: the decode latent sum split over position tiles. On by default -- +14.7 %
  /// at depth 8 192, +3.3 % at 2 048, +0.4 % at 512, neutral at depth 0, golden 4/4 and ppl
  /// identical to five decimals (`LING3_MLA_SPLITK=0` restores the per-head walk).
  bool mla_splitk{true};
  float* mla_out{nullptr};
  /// MLA chunk attention (`LING3_MLA_BATCH`): per-row query views, absorbed queries and the
  /// layer's gate, laid out `[row][head][...]` so a layer's attention is one launch per stage.
  float* bq_nope{nullptr};
  float* bq_rope{nullptr};
  float* bq_abs{nullptr};
  float* bmla_gate{nullptr};
  float* kvq{nullptr};
  float* moe_logits{nullptr};
  /// Router logits for a whole prefill chunk: one GEMM instead of a GEMV per token.
  float* moe_logits_batch{nullptr};
  /// Pre-quantised activation for the "prepared" GEMV path: a head with 156k rows
  /// otherwise re-quantises the same 2560 values once per row.
  std::int8_t* moe_q8{nullptr};
  float* moe_scale{nullptr};
  int* moe_sums{nullptr};
  signed char* act_values{nullptr};
  float* act_scales{nullptr};
  /// Scales for the 32-value (Q8_0) activation quantisation used by the prepared projection.
  float* act_scales32{nullptr};
  int* act_sums{nullptr};
  /// Two rows' prepared 32-value activations, for the narrow (speculative verification) GEMM
  /// path that reads a matrix once for both drafted rows.
  signed char* pair_values0{nullptr};
  signed char* pair_values1{nullptr};
  float* pair_scales0{nullptr};
  float* pair_scales1{nullptr};
  std::size_t pair_capacity{0};
  /// `LING3_VERIFY_PAIR=0` sends narrow chunks back to the tiled GEMM.
  bool verify_pair{true};
  /// `LING3_VERIFY_WARM=0` leaves the MTP block's cache rows (and the carry) for the verified
  /// positions to the caller, which then has to re-feed every accepted token. On by default since
  /// 2026-12-05: the narrow pass's state is bit-identical to two token steps in all 86 digest
  /// entries with it (`LING3_VERIFY_STATE_CHECK=1`), which is what lets a caller skip the re-feed.
  bool verify_warm{true};
  float* expert_gate{nullptr};
  float* expert_up{nullptr};
  float* expert_down{nullptr};
  float* logits{nullptr};
  std::int32_t* moe_ids{nullptr};
  float* moe_weights{nullptr};
  std::int32_t* argmax{nullptr};
  float* base_hidden{nullptr};
  float* bx{nullptr};
  float* bh{nullptr};
  float* bq{nullptr};
  float* bk{nullptr};
  float* bv{nullptr};
  float* bgated{nullptr};
  /// Row-indexed KDA buffers for the batched delta rule (state stays resident across rows).
  float* kchg_q{nullptr};
  float* kchg_k{nullptr};
  float* kchg_v{nullptr};
  float* kchg_gate{nullptr};
  float* kchg_out{nullptr};
  float* kchg_beta{nullptr};
  float* kchg_ga{nullptr};
  float* battn{nullptr};
  float* bffnh{nullptr};
  float* bffa{nullptr};
  float* bffb{nullptr};
  float* bffout{nullptr};
  static constexpr int kMaxChunk = static_cast<int>(Engine::kPrefillChunkRows);
  // One norm's quantisation serves every projection of it (`LING3_FUSED_QUANT`), so the
  // prepared-activation buffers have to hold a whole chunk.
  static_assert(Engine::kPrefillChunkRows <=
                    static_cast<std::size_t>(hip::kGemmPreparedRows),
                "the prepared-activation buffers must hold one chunk");
  float* brooter{nullptr};
  std::int32_t* brouter_ids{nullptr};
  float* brouter_w{nullptr};
  std::int32_t* bslots{nullptr};
  std::int32_t* bcounts{nullptr};
  std::int32_t* boffsets{nullptr};
  std::int32_t* bcursor{nullptr};
  float* bgather{nullptr};
  float* bgate{nullptr};
  float* bup{nullptr};
  float* bout{nullptr};
  /// Grouped-MoE scratch: one slot per (row, expert) pair, plus the prepared
  /// activations for the gate/up (per row) and down (per pair) integer dots.
  float* bpair_gate{nullptr};
  float* bpair_up{nullptr};
  float* bpair_down{nullptr};
  std::int8_t* bpair_q8{nullptr};
  float* bpair_scale{nullptr};
  int* bpair_sums{nullptr};
  std::int8_t* bchunk_q8{nullptr};
  float* bchunk_scale{nullptr};
  int* bchunk_sums{nullptr};
  /// The same activations at Q8_0's one-scale-per-32 granularity (per row for the
  /// gate/up, per pair for the down matmul).
  std::int8_t* bchunk_q8_32{nullptr};
  float* bchunk_scale32{nullptr};
  std::int8_t* bpair_q8_32{nullptr};
  float* bpair_scale32{nullptr};
  /// The decode gather's per-32 preparation, which a Q8_0 routed matrix takes. These are views
  /// onto buffers that already exist rather than new allocations: the gate/up preparation is
  /// the norm output's own quantisation (`act_values`/`act_scales32`, rewritten with the same
  /// values) and the down matmul's per-slot one borrows the chunk path's per-32 buffers, which
  /// only a pass with `rows > 1` writes. Adding 8 KB of new device buffers moved everything
  /// allocated after them and cost prefill 0.75 % (measured, twice), so they are views.
  std::int8_t* moe_x32{nullptr};
  float* moe_x32_scale{nullptr};
  std::int8_t* moe_pair32{nullptr};
  float* moe_pair32_scale{nullptr};
  /// The Q5_K down matrix's per-slot preparation in `rintf(x / scale)` form (views onto the
  /// chunk's 256-value buffers, which only a pass with `rows > 1` writes).
  std::int8_t* moe_pair_rint{nullptr};
  float* moe_pair_rint_scale{nullptr};
  /// Measurement only: LING3_MOE_TIMING wraps the routed-MoE stage in events.
  hipEvent_t moe_start{nullptr};
  hipEvent_t moe_stop{nullptr};
  /// Events for the MLA stage's GPU time per chunk (`LING3_MLA_TIMING`), the A/B that says
  /// whether batching the attention actually helped.
  hipEvent_t mla_start{nullptr};
  hipEvent_t mla_stop{nullptr};
  /// `LING3_STEP_TIMING=1`: one event pair around a whole decode step (the embedding launch
  /// in `ForwardToken` through the output head) plus the host wall time of the same window.
  /// The span carries every dispatch bubble; the kernel-busy sum needs a kernel trace
  /// (`rocprofv3`), and span minus that sum is the gap a captured graph could return.
  bool step_timing{false};
  hipEvent_t step_start{nullptr};
  hipEvent_t step_stop{nullptr};
  std::chrono::steady_clock::time_point step_host_start;
  bool step_armed{false};
  long step_tokens{0};
  double step_host_ms{0.0};
  double step_span_ms{0.0};
  float* blogits{nullptr};
  float* snapshot{nullptr};
  std::size_t snapshot_floats{0};
  /// The MLA rows `SnapshotState` copied, so `RestoreState` reads exactly that many.
  std::uint32_t snapshot_rows{0};
  // Built alongside the actual allocations. This is the serialization order.
  std::vector<std::pair<void*, std::size_t>> serving_ranges;
  std::size_t serving_bytes{0};
  std::vector<std::function<void(void*)>> bind_range;
  std::vector<std::vector<void*>> slot_addresses{1};
  std::size_t active_slot{0};
  hipStream_t queue{nullptr};
  /// `LING3_KDA_BETA_ASYNC=1`: a second stream, used only for work that has no dependence on
  /// the main stream's next launches and is joined back with an event. Currently the KDA
  /// `beta` dot, whose whole cost is a latency chain the main stream would otherwise sit
  /// through while the q/k/v and f_a projections are still to run.
  hipStream_t aux{nullptr};
  hipEvent_t aux_ready{nullptr};
  hipEvent_t aux_done{nullptr};
  /// Default on: bit-identical and +2.2..2.4 % decode. `LING3_KDA_BETA_ASYNC=0` keeps `beta`
  /// on the main stream.
  bool kda_beta_async{true};
  /// `LING3_CONV3=0` restores the six separate conv1d + silu launches per KDA block; the fused
  /// form is the default because it is bit-identical and +0.84..+1.30 % on decode.
  bool conv3{true};
  /// `LING3_SHEXP_FUSE=0` restores the shared expert's separate silu*mul and residual Axpy
  /// launches; the folded epilogues are bit-identical.
  bool shexp_fuse{true};
  float* kernel_debug{nullptr};

  std::vector<float*> conv_state;
  std::vector<float*> delta_state;
  std::vector<float*> mla_cache;
  std::vector<float*> k_absorb;
  std::vector<float*> v_absorb;
  bool rope_neox{true};

  /// `LING3_SPEC_DRAFTS=1` also appends block 42's key/value row for every token the trunk
  /// consumes (prompt included), so a draft's attention reads a complete cache. Block 42
  /// owns its own MLA cache and only the MTP pass writes it, so without this the draft
  /// attends over the zero rows the allocation left: measured acceptance 4.4 % before, and
  /// see notes/optimization-plan.md D4 for the after. `LING3_MTP_LEGACY=1` keeps the old
  /// unwarmed behaviour for A/B runs.
  bool mtp_warm{false};
  /// `[kMaxChunk][2 * n_embd]` rows of `[enorm(embedding), hnorm(hidden)]`: the `eh_proj`
  /// input, in the order the reference's `concat(e_norm, h_norm)` produces.
  float* mtp_zip{nullptr};
  /// `LING3_MTP_DUMP=<dir>`: stage dumps of block 42 for the numerical reference.
  std::string mtp_dump_dir;
  /// Set only around `WarmMtpRows` from `ForwardMtp`, so the trunk's own warm rows are not
  /// written over the MTP sample's files.
  bool mtp_dump_active{false};

  /// A dense Q8_0 tensor repacked once at load into a structure of arrays: all per-block
  /// fp16 scales in one array and all 32-byte code blocks at a 32-byte stride, so a decode
  /// warp reads contiguous 16-byte-aligned words instead of 32 bytes 34 apart. The GGUF
  /// mapping stays live for every other path (prefill GEMMs and the knob-off fallback).
  struct SoaQ8_0 {
    const void* source{nullptr};
    std::uint16_t* scales{nullptr};
    std::int8_t* codes{nullptr};
    std::size_t rows{0};
    std::size_t cols{0};
  };
  std::vector<SoaQ8_0> soa;
  std::size_t soa_bytes{0};
  /// `LING3_GEMM_PRESWZ`: the chunk GEMM's Q8_0 projections read the repacked codes/scales
  /// (the same entries `dot4_dense` allocates), so the repack is built when either knob is
  /// on. Values are identical to the staged path.
  bool gemm_preswz{false};
  /// `LING3_EXPERT_Q8_PREP=0` puts a Q8_0 routed matrix back on the per-row
  /// `DotRow<kQ8_0>` dot, i.e. no prepared per-32 activation.
  bool expert_q8_prep{true};
  /// `LING3_DELTA_WIDE=0` returns the decode delta rule to the per-head kernel (32 blocks of
  /// 128 threads, four state passes) instead of the 128-block two-pass form.
  bool delta_wide{true};
  /// `LING3_KDA_FUSE=0` restores the separate norm / gate-multiply / quantise launches of the KDA
  /// output gate's epilogue in the token path (one launch instead of three, and the g_a
  /// projection moves ahead of the delta rule so its result is ready for it).
  bool kda_epi_fuse{true};
  /// `LING3_CONV_SILU=0` leaves the chunk conv kernel's output unactivated (the separate
  /// `LaunchSilu` the chunk path used to run).
  bool conv_silu{true};
  /// `LING3_EMBED_ROWS=0` gathers a chunk's embeddings one launch per row again.
  bool embed_rows{true};
  /// `LING3_DOT4_DENSE`: use the repacked tensors and the `v_dot4` prepared dot. Off reads
  /// the GGUF mapping through `GemvPreparedKernel<kQ8_0>`, which produces the same numbers.
  bool dot4_dense{false};
  /// `LING3_FUSE_NORM_QUANT`: the layer prologue's RMSNorm also produces the 32-value
  /// activation quantisation, replacing three to five re-quantisations of the same vector.
  bool fuse_norm_quant{false};

  /// `LING3_GEMM_F16`: a dense F32 matrix cast once at load to fp16, so the chunk GEMM
  /// path can run it on the fp16 matrix cores (`hip::LaunchGemmF16Tile`). The GGUF mapping
  /// stays live for the token path and for `LING3_GEMM_F16=0`.
  struct HalfF32 {
    const void* source{nullptr};
    std::uint16_t* data{nullptr};
    std::size_t rows{0};
    std::size_t cols{0};
  };
  std::vector<HalfF32> half;
  std::size_t half_bytes{0};
  bool gemm_f16{false};

  [[nodiscard]] const HalfF32* FindHalf(const void* source, std::size_t rows,
                                        std::size_t cols) const {
    for (const auto& entry : half) {
      if (entry.source == source && entry.rows == rows && entry.cols == cols) {
        return &entry;
      }
    }
    return nullptr;
  }

  [[nodiscard]] const SoaQ8_0* FindSoa(const void* source) const {
    for (const auto& entry : soa) {
      if (entry.source == source) {
        return &entry;
      }
    }
    return nullptr;
  }

  /// Decode-path Q8_0 GEMV: the repacked copy with `v_dot4` when the tensor has one and the
  /// knob is on, the GGUF mapping through the prepared kernel otherwise. Both compute the
  /// same per-block integer sums, so the two are bit-identical.
  void DenseQ8Gemv(const Tensor& tensor, std::size_t rows, std::size_t cols,
                   const signed char* values, const float* scales, float* y,
                   hipStream_t stream) {
    const SoaQ8_0* repacked = dot4_dense ? FindSoa(tensor.data) : nullptr;
    if (repacked != nullptr && repacked->rows == rows && repacked->cols == cols) {
      hip::LaunchGemvPreparedDot4(repacked->scales, repacked->codes, rows, cols, values,
                                  scales, y, stream);
      return;
    }
    hip::LaunchGemvPrepared(Dev(tensor), Storage(tensor.type), rows, cols, values, scales,
                            y, stream);
  }

  [[nodiscard]] const void* Dev(const Tensor& tensor) const {
    const auto* pointer = static_cast<const std::uint8_t*>(tensor.data);
    for (std::size_t i = 0; i < host_base.size(); ++i) {
      if (pointer >= host_base[i] && pointer < host_base[i] + host_size[i]) {
        return device_base[i] + (pointer - host_base[i]);
      }
    }
    return nullptr;
  }
};

Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(const core::GgufReader& reader,
                                       const Ling3Config& config,
                                       const Ling3Weights& weights,
                                       const EngineOptions& options,
                                       std::string* error) {
  auto fail = [&](std::string message) -> std::unique_ptr<Engine> {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return nullptr;
  };

  std::unique_ptr<Engine> engine(new Engine());
  engine->impl_ = std::make_unique<Impl>();
  Impl& m = *engine->impl_;
  m.config = config;
  m.options = options;
  if (const char* rope = std::getenv("LING3_ROPE")) {
    m.rope_neox = std::string(rope) != "interleaved";
  }
  if (const char* mtp_dump = std::getenv("LING3_MTP_DUMP")) {
    m.mtp_dump_dir = mtp_dump;
  }
  m.weights = weights;

  // Zero copy: Strix Halo host memory is device-accessible, and hipHostRegister
  // accepts the reader's read-only mapping. Registering it keeps one copy of
  // the weights (the page cache) instead of duplicating 80 GiB into GTT, which
  // is what made an uploading engine thrash swap. tests/../tools/zerocopy_probe
  // measured 238 GB/s warm through the registered mapping versus 223 GB/s for a
  // device copy, so nothing is given up.
  // A reader may hand back regions that start anywhere inside one mapping (Gufo's
  // engine, for instance, registers each shard from its first tensor). hipHostRegister
  // needs a page-aligned start and rejects the range otherwise, so align down and
  // register each mapping once, then offset the device pointer for each region.
  std::map<std::uintptr_t, void*> pinned;
  for (const auto& region : reader.GetMappedRegions()) {
    const auto* data = static_cast<const std::uint8_t*>(region.data);
    if (data == nullptr || region.size == 0) {
      continue;
    }
    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(data);
    const std::uintptr_t aligned_address =
        address & ~static_cast<std::uintptr_t>(4095);
    const std::size_t delta = address - aligned_address;
    void* device = nullptr;
    const auto existing = pinned.find(aligned_address);
    if (existing != pinned.end()) {
      device = existing->second;
    } else {
      void* host = reinterpret_cast<void*>(aligned_address);
      const std::size_t aligned_size = delta + region.size;
      const hipError_t registered =
          hipHostRegister(host, aligned_size, hipHostRegisterMapped);
      if (registered != hipSuccess) {
        // The usual cause on this box is another process holding the GPU's GTT:
        // a 100 GiB registration fails with EINVAL when the device is full.
        return fail(std::string("engine: cannot register a weight shard: ") +
                    hipGetErrorString(registered) + " (region " +
                    std::to_string(region.size / 1048576) + " MiB at " +
                    std::to_string(delta) + " bytes into a page)");
      }
      const hipError_t mapped = hipHostGetDevicePointer(&device, host, 0);
      if (mapped != hipSuccess || device == nullptr) {
        return fail(std::string("engine: cannot map a weight shard: ") +
                    hipGetErrorString(mapped));
      }
      pinned.emplace(aligned_address, device);
    }
    // Prove the registered range is readable end to end: sample four spots on the
    // GPU and compare with the mapped bytes. A partially pinned range would show up
    // much later as NaN activations.
    for (const double fraction : {0.0, 0.33, 0.66, 0.999}) {
      const std::size_t offset = static_cast<std::size_t>(
          fraction * static_cast<double>(region.size - 256));
      std::uint8_t probe[256];
      if (hipMemcpy(probe, static_cast<const std::uint8_t*>(device) + delta + offset,
                    sizeof(probe), hipMemcpyDeviceToHost) != hipSuccess) {
        return fail("engine: cannot read back a weight shard");
      }
      if (std::memcmp(probe, data + offset, sizeof(probe)) != 0) {
        return fail("engine: registered shard reads back differently at offset " +
                    std::to_string(offset));
      }
    }
    m.host_base.push_back(data);
    m.host_size.push_back(region.size);
    m.device_base.push_back(static_cast<std::uint8_t*>(device) + delta);
    m.device_bytes += region.size;
  }

  // With LING3_STATS, sample every MiB of each tensor in blocks 30-32 (the
  // first block that goes NaN) and compare the device bytes with the mapping.
  if (std::getenv("LING3_STATS") != nullptr) {
    for (const auto& info : reader.GetTensors()) {
      const std::string name(info.name);
      const bool interesting = name.rfind("blk.30.", 0) == 0 ||
                               name.rfind("blk.31.", 0) == 0 ||
                               name.rfind("blk.32.", 0) == 0;
      if (!interesting) {
        continue;
      }
      Tensor probe;
      probe.data = info.data;
      const void* device = m.Dev(probe);
      if (device == nullptr) {
        return fail("engine: tensor outside the registered shards: " + name);
      }
      // Compare every byte in 1 MiB chunks for block 31 (2.2 GiB of experts)
      // and sample the others.
      const bool thorough = name.rfind("blk.31.", 0) == 0;
      const std::size_t chunk = 1024 * 1024;
      std::vector<std::uint8_t> buffer(chunk);
      for (std::size_t offset = 0; offset < info.size_bytes; offset += chunk) {
        const std::size_t limit =
            offset + chunk <= info.size_bytes ? chunk : info.size_bytes - offset;
        if (!thorough && offset % (64 * chunk) != 0) {
          continue;
        }
        hipMemcpy(buffer.data(), static_cast<const std::uint8_t*>(device) + offset,
                  limit, hipMemcpyDeviceToHost);
        if (std::memcmp(buffer.data(),
                        static_cast<const std::uint8_t*>(info.data) + offset,
                        limit) != 0) {
          return fail("engine: " + name + " differs at offset " +
                      std::to_string(offset) +
                      (thorough ? " (thorough)" : " (sampled)"));
        }
      }
    }
    std::fprintf(stderr, "engine: block 30-32 tensors read back correctly\n");
  }

  // Refuse storage types without a kernel: reading an unimplemented
  // quantization as floats produced the first NaN hunt (block 31's down_exps is
  // Q5_K in this per-tensor layout).
  for (const auto& info : reader.GetTensors()) {
    const auto type = info.type;
    const bool known = type == core::GgmlType::kF32 || type == core::GgmlType::kF16 ||
                       type == core::GgmlType::kBF16 ||
                       type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ4_0 ||
                       type == core::GgmlType::kQ4_K || type == core::GgmlType::kQ5_K ||
                       type == core::GgmlType::kQ6_K;
    if (!known) {
      return fail(std::string("engine: unsupported storage type ") +
                  std::string(core::ToString(type)) + " in " +
                  std::string(info.name));
    }
  }

  // Every tensor must resolve to a device pointer that reads back the same
  // bytes; a mis-mapped tensor shows up later as NaN activations.
  for (const auto& info : reader.GetTensors()) {
    Tensor probe;
    probe.data = info.data;
    probe.bytes = info.size_bytes;
    const void* device = m.Dev(probe);
    if (device == nullptr) {
      return fail(std::string("engine: tensor outside the registered shards: ") +
                  std::string(info.name));
    }
    std::uint8_t a[64];
    std::uint8_t b[64];
    hipMemcpy(a, device, sizeof(a), hipMemcpyDeviceToHost);
    std::memcpy(b, info.data, sizeof(b));
    if (std::memcmp(a, b, sizeof(a)) != 0) {
      return fail(std::string("engine: tensor maps to the wrong bytes: ") +
                  std::string(info.name));
    }
  }

  // One explicit stream for every kernel and copy: work issued on the implicit
  // stream mixed with blocking copies was not always ordered, which made
  // decoding non-deterministic (see notes/engine-plan.md).
  if (hipStreamCreateWithFlags(&m.queue, hipStreamNonBlocking) != hipSuccess) {
    return fail("engine: cannot create the compute stream");
  }

  const std::size_t n_embd = config.n_embd;
  const std::size_t heads = config.n_head;
  const std::size_t kda_dim = config.n_kda_head_dim;
  const std::size_t kda_inner = config.KdaInner();
  const std::size_t q_dim = heads * config.n_head_dim_mla;
  const std::size_t v_dim = heads * config.n_head_dim_v_mla;
  const std::size_t latent = config.n_lora_kv;
  const std::size_t kv_dim = latent + config.n_rot;
  const std::size_t context = options.max_context;
  // The widest activation the prepared/wide path quantises is the KDA inner width (the
  // output projection reads it) or a feed-forward width (the shared expert and the two
  // dense blocks read their gated activation through the prepared Q8_0 dot).
  const std::size_t act_cols = std::max({static_cast<std::size_t>(config.n_embd),
                                         static_cast<std::size_t>(config.KdaInner()),
                                         static_cast<std::size_t>(config.n_ff)});
  m.pair_capacity = act_cols;
  // Grouped MoE keeps one slot per (chunk row, selected expert).
  const std::size_t grouped_pairs =
      static_cast<std::size_t>(Impl::kMaxChunk) * config.n_expert_used;
  const std::size_t grouped_ff = grouped_pairs * config.n_ff_exp;

  auto alloc = [](float** pointer, std::size_t count) {
    return hipMalloc(reinterpret_cast<void**>(pointer), count * sizeof(float)) ==
           hipSuccess;
  };
  auto alloc_int = [](std::int32_t** pointer, std::size_t count) {
    return hipMalloc(reinterpret_cast<void**>(pointer),
                     count * sizeof(std::int32_t)) == hipSuccess;
  };

  const bool ok =
      alloc(&m.x, n_embd) && alloc(&m.h, n_embd) && alloc(&m.attn_out, n_embd) &&
      alloc(&m.ffn_inp, n_embd) && alloc(&m.ffn_h, n_embd) && alloc(&m.q, q_dim) &&
      alloc(&m.k, kda_inner) && alloc(&m.v, kda_inner) && alloc(&m.cq, kda_inner) &&
      alloc(&m.ck, kda_inner) && alloc(&m.cv, kda_inner) &&
      alloc(&m.gate_pre, kda_inner > q_dim ? kda_inner : q_dim) &&
      alloc(&m.kda_gate, kda_inner) && alloc(&m.beta_pre, heads) &&
      alloc(&m.beta, heads) && alloc(&m.qn, kda_inner) &&
      alloc(&m.kn, kda_inner > v_dim ? kda_inner : v_dim) &&
      alloc(&m.q_abs, heads * latent) && alloc(&m.q_pe, heads * config.n_rot) &&
      alloc(&m.scores, heads * context) && alloc(&m.latent, heads * latent) &&
      (m.mla_partials = nullptr,
       hipMalloc(reinterpret_cast<void**>(&m.mla_partials),
                 hip::MlaSplitKPartialsFor(heads)) == hipSuccess) &&
      alloc(&m.mla_out, v_dim) && alloc(&m.kvq, kv_dim) &&
      alloc(&m.moe_logits, config.n_expert) &&
      alloc(&m.moe_logits_batch, Impl::kMaxChunk * config.n_expert) &&
      hipMalloc(reinterpret_cast<void**>(&m.moe_q8), std::max<std::size_t>(n_embd, static_cast<std::size_t>(config.n_expert_used) * config.n_ff_exp) * sizeof(std::int8_t)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.moe_scale), (std::max<std::size_t>(n_embd, static_cast<std::size_t>(config.n_expert_used) * config.n_ff_exp) / 256) * sizeof(float)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.moe_sums), (std::max<std::size_t>(n_embd, static_cast<std::size_t>(config.n_expert_used) * config.n_ff_exp) / 256) * 8 * sizeof(int)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.act_values), act_cols * sizeof(signed char)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.act_scales), (act_cols / 256) * sizeof(float)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.act_scales32), (act_cols / 32) * sizeof(float)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.act_sums), (act_cols / 256) * 8 * sizeof(int)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.pair_values0), act_cols * sizeof(signed char)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.pair_values1), act_cols * sizeof(signed char)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.pair_scales0), (act_cols / 32) * sizeof(float)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.pair_scales1), (act_cols / 32) * sizeof(float)) == hipSuccess &&
      alloc(&m.expert_gate, 8 * (config.n_ff > config.n_ff_exp ? config.n_ff : config.n_ff_exp)) &&
      alloc(&m.expert_up, 8 * (config.n_ff > config.n_ff_exp ? config.n_ff : config.n_ff_exp)) &&
      alloc(&m.expert_down, 8 * n_embd) && alloc(&m.logits, config.n_vocab) && alloc(&m.base_hidden, n_embd) &&
      alloc_int(&m.moe_ids, config.n_expert_used) &&
      alloc(&m.moe_weights, config.n_expert_used) && alloc_int(&m.argmax, 1) &&
      alloc(&m.kernel_debug, 8 * kda_dim) &&
      alloc(&m.bx, Impl::kMaxChunk * n_embd) && alloc(&m.bh, Impl::kMaxChunk * n_embd) &&
      alloc(&m.bq, Impl::kMaxChunk * q_dim) &&
      alloc(&m.bk, Impl::kMaxChunk * (kda_inner > kv_dim ? kda_inner : kv_dim)) &&
      alloc(&m.bv, Impl::kMaxChunk * kda_inner) &&
      alloc(&m.kchg_q, Impl::kMaxChunk * kda_inner) &&
      alloc(&m.kchg_k, Impl::kMaxChunk * kda_inner) &&
      alloc(&m.kchg_v, Impl::kMaxChunk * kda_inner) &&
      alloc(&m.kchg_gate, Impl::kMaxChunk * kda_inner) &&
      alloc(&m.kchg_out, Impl::kMaxChunk * kda_inner) &&
      alloc(&m.kchg_beta, Impl::kMaxChunk * heads) &&
      alloc(&m.kchg_ga, Impl::kMaxChunk * kda_inner) &&
      alloc(&m.bgated, Impl::kMaxChunk * q_dim) &&
      alloc(&m.bq_nope, Impl::kMaxChunk * heads * config.NopeDim()) &&
      alloc(&m.bq_rope, Impl::kMaxChunk * heads * config.n_rot) &&
      alloc(&m.bq_abs, Impl::kMaxChunk * heads * latent) &&
      alloc(&m.bmla_gate, Impl::kMaxChunk * heads) &&
      alloc(&m.battn, Impl::kMaxChunk * n_embd) && alloc(&m.bffnh, Impl::kMaxChunk * n_embd) &&
      alloc(&m.bffa, Impl::kMaxChunk * config.n_ff) && alloc(&m.bffb, Impl::kMaxChunk * config.n_ff) &&
      alloc(&m.bffout, Impl::kMaxChunk * n_embd) &&
      alloc(&m.brooter, Impl::kMaxChunk * config.n_expert) &&
      alloc_int(&m.brouter_ids, Impl::kMaxChunk * config.n_expert_used) &&
      alloc(&m.brouter_w, Impl::kMaxChunk * config.n_expert_used) &&
      alloc_int(&m.bslots, Impl::kMaxChunk * config.n_expert_used) &&
      alloc_int(&m.bcounts, config.n_expert) &&
      alloc_int(&m.boffsets, config.n_expert) &&
      alloc_int(&m.bcursor, config.n_expert) &&
      alloc(&m.bgather, Impl::kMaxChunk * n_embd) &&
      alloc(&m.bgate, Impl::kMaxChunk * config.n_ff_exp) &&
      alloc(&m.bup, Impl::kMaxChunk * config.n_ff_exp) &&
      alloc(&m.bout, Impl::kMaxChunk * n_embd) &&
      alloc(&m.bpair_gate, grouped_ff) && alloc(&m.bpair_up, grouped_ff) &&
      alloc(&m.bpair_down, grouped_pairs * n_embd) &&
      hipMalloc(reinterpret_cast<void**>(&m.bpair_q8), grouped_ff * sizeof(std::int8_t)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bpair_scale), (grouped_ff / 256) * sizeof(float)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bpair_sums), (grouped_ff / 256) * 8 * sizeof(int)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bchunk_q8), static_cast<std::size_t>(Impl::kMaxChunk) * n_embd * sizeof(std::int8_t)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bchunk_scale), (static_cast<std::size_t>(Impl::kMaxChunk) * n_embd / 256) * sizeof(float)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bchunk_sums), (static_cast<std::size_t>(Impl::kMaxChunk) * n_embd / 256) * 8 * sizeof(int)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bchunk_q8_32), static_cast<std::size_t>(Impl::kMaxChunk) * n_embd * sizeof(std::int8_t)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bchunk_scale32), (static_cast<std::size_t>(Impl::kMaxChunk) * n_embd / 32) * sizeof(float)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bpair_q8_32), grouped_ff * sizeof(std::int8_t)) == hipSuccess &&
      hipMalloc(reinterpret_cast<void**>(&m.bpair_scale32), (grouped_ff / 32) * sizeof(float)) == hipSuccess &&
      alloc(&m.blogits, 8 * static_cast<std::size_t>(config.n_vocab)) &&
      alloc(&m.snapshot, config.n_layer_total *
                             (9 * kda_inner +
                              static_cast<std::size_t>(heads) * kda_dim * kda_dim +
                              options.max_context * kv_dim) +
                             n_embd);
  if (!ok) {
    return fail("engine: device scratch allocation failed");
  }
  {
    const char* spec = std::getenv("LING3_SPEC_DRAFTS");
    const char* legacy = std::getenv("LING3_MTP_LEGACY");
    const bool legacy_on = legacy != nullptr && std::atoi(legacy) != 0;
    m.mtp_warm = config.n_layer_total > config.n_layer && spec != nullptr &&
                 std::atoi(spec) != 0 && !legacy_on;
  }
  // Every `ForwardMtp` call zips one row, whether or not the trunk keeps block 42's cache
  // warm, so the buffer is unconditional (21 MiB) and only the zip's *content* is gated on
  // `mtp_warm`.
  if (!alloc(&m.mtp_zip, 2 * n_embd * Impl::kMaxChunk)) {
    return fail("engine: MTP scratch allocation failed");
  }

  // Position 0 has no previous hidden state to pair its block-42 row with; zero the carry so
  // that row is defined rather than leftover memory (the reference's first MTP row is a
  // boundary artefact too).
  hipMemset(m.base_hidden, 0, n_embd * sizeof(float));

  auto range = [&](auto& address, std::size_t bytes) {
    using Pointer = std::remove_reference_t<decltype(address)>;
    // All referenced fields (including the per-layer vector elements) stay
    // at fixed addresses after engine creation.
    m.bind_range.emplace_back([field = &address](void* ptr) { *field = static_cast<Pointer>(ptr); });
    m.slot_addresses.front().push_back(address);
    m.serving_ranges.emplace_back(address, bytes);
    m.serving_bytes += bytes;
  };
  range(m.argmax, sizeof(*m.argmax));
  range(m.logits, config.n_vocab * sizeof(float));
  range(m.base_hidden, n_embd * sizeof(float));
  m.conv_state.assign(config.n_layer_total, nullptr);
  m.delta_state.assign(config.n_layer_total, nullptr);
  m.mla_cache.assign(config.n_layer_total, nullptr);
  m.k_absorb.assign(config.n_layer_total, nullptr);
  m.v_absorb.assign(config.n_layer_total, nullptr);
  for (std::uint32_t il = 0; il < config.n_layer_total; ++il) {
    if (config.IsKda(il)) {
      if (!alloc(&m.conv_state[il], 9 * kda_inner) ||
          !alloc(&m.delta_state[il], heads * kda_dim * kda_dim)) {
        return fail("engine: KDA state allocation failed");
      }
      range(m.conv_state[il], 9 * kda_inner * sizeof(float));
      range(m.delta_state[il], heads * kda_dim * kda_dim * sizeof(float));
      hipMemset(m.conv_state[il], 0, 9 * kda_inner * sizeof(float));
      hipMemset(m.delta_state[il], 0, heads * kda_dim * kda_dim * sizeof(float));
    } else {
      if (!alloc(&m.mla_cache[il], context * kv_dim)) {
        return fail("engine: MLA cache allocation failed");
      }
      range(m.mla_cache[il], context * kv_dim * sizeof(float));
      hipMemset(m.mla_cache[il], 0, context * kv_dim * sizeof(float));
    }
  }

  if (m.serving_bytes != ServingBytes(config, options.max_context)) {
    return fail("engine: serving cache layout differs from allocated state");
  }
  if (const char* knob = std::getenv("LING3_EXPERT_Q8_PREP")) {
    m.expert_q8_prep = std::atoi(knob) != 0;
  }
  if (const char* knob = std::getenv("LING3_DELTA_WIDE")) {
    m.delta_wide = std::atoi(knob) != 0;
  }
  if (const char* knob = std::getenv("LING3_KDA_FUSE")) {
    m.kda_epi_fuse = std::atoi(knob) != 0;
  }
  if (const char* knob = std::getenv("LING3_CONV_SILU")) {
    m.conv_silu = std::atoi(knob) != 0;
  }
  if (const char* knob = std::getenv("LING3_CONV3")) {
    m.conv3 = std::atoi(knob) != 0;
  }
  if (const char* knob = std::getenv("LING3_SHEXP_FUSE")) {
    m.shexp_fuse = std::atoi(knob) != 0;
  }
  // `LING3_MLA_SPLITK`: the decode latent sum split over position tiles. The shipped form gives
  // each head one block that walks the whole cache, which at 8 192 positions is 16 blocks of a
  // serial 8 192-step chain; the split form is 3.2x on the stage in `tools/mla_decode_bench.hip`
  // and one fp32 tile-order difference (max abs 6.5e-08 on a 512-vector). `=0` restores the
  // per-head walk.
  if (const char* knob = std::getenv("LING3_MLA_SPLITK")) {
    m.mla_splitk = std::atoi(knob) > 0;
  }
  if (const char* knob = std::getenv("LING3_VERIFY_PAIR")) {
    m.verify_pair = std::atoi(knob) != 0;
  }
  if (const char* knob = std::getenv("LING3_VERIFY_WARM")) {
    m.verify_warm = std::atoi(knob) != 0;
  }
  // The KDA `beta` dot is 32 rows x 2 560: one warp a row, 80 dependent loads a lane, 24 us a
  // launch, i.e. 1.03 ms a token of pure latency in front of the delta rule. It reads only this
  // layer's normalised input, so it can run on the auxiliary stream from the norm onward and
  // the main stream joins just before the delta rule consumes `beta`. The rows, the dot and its
  // order are untouched; only the launch moves.
  if (const char* knob = std::getenv("LING3_KDA_BETA_ASYNC")) {
    m.kda_beta_async = std::atoi(knob) != 0;
  }
  // `LING3_DUMP` keeps the serial form because its dumps read `beta` from the host without a join;
  // `LING3_PROFILE` does too, for two reasons: the profiled windows are events on the main stream
  // and would miss the aux work, and the event create/destroy churn of a profiled token over the
  // live aux stream faults the GPU (`RmsNormKernel`, page not present, step 1 -- reproducible with
  // `LING3_PROFILE=1`, clean with `LING3_KDA_BETA_ASYNC=0`).
  m.kda_beta_async = m.kda_beta_async && std::getenv("LING3_DUMP") == nullptr &&
                     std::getenv("LING3_PROFILE") == nullptr;
  if (m.kda_beta_async) {
    if (hipStreamCreateWithFlags(&m.aux, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&m.aux_ready, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&m.aux_done, hipEventDisableTiming) != hipSuccess) {
      return fail("engine: cannot create the auxiliary stream");
    }
  }
  if (const char* knob = std::getenv("LING3_EMBED_ROWS")) {
    m.embed_rows = std::atoi(knob) != 0;
  }
  if (m.expert_q8_prep) {
    m.moe_x32 = m.act_values;
    m.moe_x32_scale = m.act_scales32;
    m.moe_pair32 = m.bchunk_q8_32;
    m.moe_pair32_scale = m.bchunk_scale32;
    m.moe_pair_rint = m.bchunk_q8;
    m.moe_pair_rint_scale = m.bchunk_scale;
  }

  // attn_k_b and attn_v_b are quantized per-head matrices the absorb kernels
  // read as floats; dequantize them once (8 blocks x 2 x 8 MiB).
  for (std::uint32_t il = 0; il < config.n_layer_total; ++il) {
    if (config.IsKda(il)) {
      continue;
    }
    const LayerWeights& layer = weights.layers[il];
    if (!alloc(&m.k_absorb[il], heads * latent * config.NopeDim()) ||
        !alloc(&m.v_absorb[il], heads * config.n_head_dim_v_mla * latent)) {
      return fail("engine: absorb matrix allocation failed");
    }
    // The absorb matrices are read by the attention kernels as floats, so the storage type
    // has to reach the dequantiser: the trunk's `attn_k_b`/`attn_v_b` are Q8_0 and block
    // 42's are Q4_0, and dequantising the Q4_0 bytes as Q8_0 made every draft attend over
    // an absorbed key/value basis of noise (notes/optimization-plan.md D4).
    if (!hip::LaunchDequantize(m.Dev(layer.mla_k_b), Storage(layer.mla_k_b.type),
                               heads * latent * config.NopeDim(), m.k_absorb[il],
                               m.queue) ||
        !hip::LaunchDequantize(m.Dev(layer.mla_v_b), Storage(layer.mla_v_b.type),
                               heads * config.n_head_dim_v_mla * latent,
                               m.v_absorb[il], m.queue)) {
      return fail("engine: the absorb matrices' storage type has no dequantiser");
    }
  }
  // Dense Q8_0 weights get a second, structure-of-arrays copy (3.2 GiB here) that the
  // token path reads coalesced with four int8 products per instruction; see
  // notes/optimization-plan.md D1. The routed expert table is untouched, and the GGUF
  // mapping stays live for the prefill GEMMs and for `LING3_DOT4_DENSE=0`.
  // Measured 2026-11-29: the `v_dot4` decode dot reads 5 % *slower* than the byte-wise
  // prepared dot (the compiler already vectorises that loop and the dense projections are
  // already at ~300 GB/s), so the repack stays opt-in; the fused norm+quantisation is a
  // measured 1-1.7 % win and is on by default. See notes/optimization-plan.md D1.
  m.dot4_dense = std::getenv("LING3_DOT4_DENSE") != nullptr &&
                 std::atoi(std::getenv("LING3_DOT4_DENSE")) != 0;
  m.fuse_norm_quant = true;
  if (const char* knob = std::getenv("LING3_FUSE_NORM_QUANT")) {
    m.fuse_norm_quant = std::atoi(knob) != 0;
  }
  // The router, beta and MLA gate projections are the GGUF's F32 dense matrices: 210 MB
  // re-read every 32 tokens through the F32 wide tile, 0.24 s of the pass. Their fp16 copy
  // is half the bytes and runs on the fp16 matrix cores with a 64-row tile (see
  // `GemmF16TileKernel`); 105 MB of extra device memory.
  m.gemm_f16 = true;
  if (const char* knob = std::getenv("LING3_GEMM_F16")) {
    m.gemm_f16 = std::atoi(knob) != 0;
  }
  // The dense Q8_0 projections take the tiled GEMM's B fragment straight out of D1's
  // structure-of-arrays repack: 16 consecutive codes of a weight row are one 16-byte
  // aligned quad there, and the per-32 fp16 scales are already separated, so the tile no
  // longer stages 34-byte GGUF blocks through LDS. Same codes, same scale bits, same fold.
  // LING3_GEMM_PRESWZ=0 keeps the staged path (and skips the repack's 3.4 GiB).
  m.gemm_preswz = true;
  if (const char* knob = std::getenv("LING3_GEMM_PRESWZ")) {
    m.gemm_preswz = std::atoi(knob) != 0;
  }
  m.step_timing = std::getenv("LING3_STEP_TIMING") != nullptr;
  if (m.step_timing &&
      (hipEventCreateWithFlags(&m.step_start, hipEventDefault) != hipSuccess ||
       hipEventCreateWithFlags(&m.step_stop, hipEventDefault) != hipSuccess)) {
    return fail("engine: cannot create the step-timing events");
  }
  if (m.dot4_dense || m.gemm_preswz) {
    std::vector<const Tensor*> dense;
    for (const LayerWeights& layer : weights.layers) {
      // The attention/SSM projections are D1's decode set; the feed-forward matrices are
      // what the chunk GEMM spends its time on (`LING3_GEMM_PRESWZ`).
      for (const Tensor* tensor :
           {&layer.kda_q, &layer.kda_k, &layer.kda_v, &layer.kda_f_a, &layer.kda_g_a,
            &layer.kda_out, &layer.mla_q, &layer.mla_kv_a, &layer.mla_out,
            &layer.ffn_gate, &layer.ffn_up, &layer.ffn_down, &layer.gate_shexp,
            &layer.up_shexp, &layer.down_shexp}) {
        if (tensor->Valid() && tensor->type == core::GgmlType::kQ8_0) {
          dense.push_back(tensor);
        }
      }
    }
    if (weights.output.Valid() && weights.output.type == core::GgmlType::kQ8_0) {
      dense.push_back(&weights.output);
    }
    for (const Tensor* tensor : dense) {
      Impl::SoaQ8_0 entry;
      entry.source = tensor->data;
      entry.rows = tensor->Rows();
      entry.cols = tensor->Cols();
      const std::size_t blocks = entry.rows * (entry.cols / 32);
      const void* source = m.Dev(*tensor);
      if (source == nullptr ||
          hipMalloc(reinterpret_cast<void**>(&entry.scales),
                    blocks * sizeof(std::uint16_t)) != hipSuccess ||
          hipMalloc(reinterpret_cast<void**>(&entry.codes), blocks * 32) != hipSuccess) {
        return fail("engine: cannot allocate the repacked dense weights");
      }
      m.soa_bytes += blocks * (sizeof(std::uint16_t) + 32);
      hip::LaunchRepackQ8_0Soa(source, entry.rows, entry.cols, entry.scales, entry.codes,
                               m.queue);
      m.soa.push_back(entry);
    }
    if (hipStreamSynchronize(m.queue) != hipSuccess) {
      return fail("engine: the repacked dense weights did not finish loading");
    }
  }
  if (m.gemm_f16) {
    std::vector<const Tensor*> dense;
    for (const LayerWeights& layer : weights.layers) {
      for (const Tensor* tensor : {&layer.gate_inp, &layer.kda_beta, &layer.mla_gate}) {
        if (tensor->Valid() && tensor->type == core::GgmlType::kF32) {
          dense.push_back(tensor);
        }
      }
    }
    for (const Tensor* tensor : dense) {
      Impl::HalfF32 entry;
      entry.source = tensor->data;
      entry.rows = tensor->Rows();
      entry.cols = tensor->Cols();
      const std::size_t count = entry.rows * entry.cols;
      const void* source = m.Dev(*tensor);
      if (source == nullptr ||
          hipMalloc(reinterpret_cast<void**>(&entry.data), count * sizeof(std::uint16_t)) !=
              hipSuccess) {
        return fail("engine: cannot allocate the fp16 dense weights");
      }
      m.half_bytes += count * sizeof(std::uint16_t);
      hip::LaunchCastF32ToF16(static_cast<const float*>(source), entry.data, count,
                              m.queue);
      m.half.push_back(entry);
    }
    if (hipStreamSynchronize(m.queue) != hipSuccess) {
      return fail("engine: the fp16 dense weights did not finish loading");
    }
  }
  if (error != nullptr) {
    error->clear();
  }
  return engine;
}

bool Engine::ForwardToken(std::int32_t token, std::uint32_t position,
                          std::string* error) {
  Impl& m = *impl_;
  if (m.step_timing) {
    // Opened before the first launch so the window covers the whole step, and closed in
    // `ForwardFromEmbedded` after the output head.
    m.step_host_start = std::chrono::steady_clock::now();
    hipEventRecord(m.step_start, m.queue);
    m.step_armed = true;
  }
  hip::LaunchEmbeddingRow(m.Dev(m.weights.token_embd),
                          RawType(m.weights.token_embd.type), m.config.n_vocab,
                          m.config.n_embd, token, m.x, m.queue);
  if (m.mtp_warm) {
    // The block-42 row this position needs; the trunk overwrites m.x below.
    hipMemcpyAsync(m.mtp_zip, m.x, m.config.n_embd * sizeof(float),
                   hipMemcpyDeviceToDevice, m.queue);
  }
  return ForwardFromEmbedded(position, error);
}

bool Engine::ForwardEmbedding(const float* embedding, std::uint32_t position,
                              std::string* error) {
  Impl& m = *impl_;
  if (embedding == nullptr) {
    if (error != nullptr) *error = "ForwardEmbedding: null embedding";
    return false;
  }
  if (hipMemcpy(m.x, embedding, m.config.n_embd * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    if (error != nullptr) *error = "ForwardEmbedding: cannot upload the embedding";
    return false;
  }
  if (m.mtp_warm) {
    hipMemcpyAsync(m.mtp_zip, m.x, m.config.n_embd * sizeof(float),
                   hipMemcpyDeviceToDevice, m.queue);
  }
  return ForwardFromEmbedded(position, error);
}

bool Engine::ForwardFromEmbedded(std::uint32_t position, std::string* error) {
  Impl& m = *impl_;
  const Ling3Config& c = m.config;
  const auto& weights = m.weights;
  const float eps = c.rms_eps;
  const std::size_t n_embd = c.n_embd;
  const std::size_t heads = c.n_head;
  const std::size_t kda_dim = c.n_kda_head_dim;
  const std::size_t kda_inner = c.KdaInner();
  const std::size_t q_dim = heads * c.n_head_dim_mla;
  const std::size_t v_dim = heads * c.n_head_dim_v_mla;
  const std::size_t latent = c.n_lora_kv;
  hipStream_t stream = m.queue;

  auto dev = [&m](const Tensor& tensor) { return m.Dev(tensor); };
  // With the repacked dense weights on, the layer's RMSNorm also produces the 32-value
  // activation quantisation, so the three to five re-quantisations of the same normalised
  // vector that feed Q/K/V/f_a/g_a (and the MLA projections) collapse to one. The quantiser
  // sees the same values, so every consumer's input is unchanged.
  const bool quantize_in_norm = m.fuse_norm_quant;
  const bool stats = std::getenv("LING3_STATS") != nullptr;
  // The dense FFN and the shared expert through the prepared Q8_0 dot instead of
  // `LaunchFfn`'s per-row `DotRow<kQ8_0>`. `LaunchFfn` re-quantises the same activation once
  // per output row (an `ActivationScale` reduction and a divide per 32-value block, then the
  // integer rounding) for 768 or 6 144 rows, where the norm above has already produced the
  // exact Q8_0 values the prepared dot reads. Same values, same per-block expression, same
  // lane order, so the result is bit-identical. LING3_FFN_PREP=0 keeps the old path.
  bool ffn_prepared = true;
  if (const char* knob = std::getenv("LING3_FFN_PREP")) {
    ffn_prepared = std::atoi(knob) != 0;
  }
  // `x` is the residual the FFN adds into and `normed` the prepared activation of it.
  const auto ffn_prepared_matches = [](StorageType gate, StorageType up, StorageType down) {
    return gate == hip::kQ8_0 && up == hip::kQ8_0 && down == hip::kQ8_0;
  };
  if (m.mtp_warm) {
    // Block 42's row for this position: the `hnorm` input is the *previous* position's final
    // hidden state (the carry `m.base_hidden`, part of the snapshot), which is the pairing
    // the reference's MTP graph uses and the one `ForwardMtp` appends for its own row.
    hip::LaunchRmsNormRows(
        m.base_hidden, n_embd,
        static_cast<const float*>(dev(weights.layers[c.n_layer].nextn_hnorm)),
        m.mtp_zip + n_embd, 2 * n_embd, 1, n_embd, eps, stream);
    WarmMtpRows(1, position, m.bffnh, m.bffout);
  }
  std::vector<float> host_row;
  // `LING3_CHUNK_DUMP=1`: the token path's side of the KDA state comparison (layer 0 only), named
  // `t_<stage>_<position>` so a chunked verification's `c_*` dumps can be diffed against it.
  const bool chunk_dump = std::getenv("LING3_CHUNK_DUMP") != nullptr;
  // the layer `LING3_CHUNK_DUMP_LAYER` adds to the layer-0 stage comparison (see PrefillChunk)
  const char* token_dump_layer_env = std::getenv("LING3_CHUNK_DUMP_LAYER");
  const std::uint32_t token_dump_layer =
      token_dump_layer_env != nullptr
          ? static_cast<std::uint32_t>(std::atoi(token_dump_layer_env))
          : 0xffffffffu;
  auto dump_token_stage = [&](const char* name, const float* device, std::size_t count,
                              std::uint32_t position, std::uint32_t layer) {
    if (!chunk_dump) {
      return;
    }
    hipStreamSynchronize(stream);
    std::vector<float> host(count);
    hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
    char path[96];
    std::snprintf(path, sizeof(path), "/work/t_%s_%u_%u.bin", name, layer, position);
    if (FILE* file = std::fopen(path, "wb")) {
      std::fwrite(host.data(), sizeof(float), count, file);
      std::fclose(file);
    }
  };
  auto dump_raw = [&](const char* path, const float* device, std::size_t count) {
    if (std::getenv("LING3_DUMP") == nullptr) {
      return;
    }
    // The kernels run on `stream`; a bare hipMemcpy is ordered only against the default
    // stream, so without this the copy can read a previous block's buffer (and consecutive
    // blocks then dump identical contents, which silently invalidates a per-block diff).
    hipStreamSynchronize(stream);
    std::vector<float> host(count);
    hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
    FILE* file = std::fopen(path, "wb");
    if (file != nullptr) {
      std::fwrite(host.data(), sizeof(float), count, file);
      std::fclose(file);
    }
  };
  auto dump_at = [&](const char* format, const float* device, std::size_t count,
                     std::uint32_t position) {
    if (std::getenv("LING3_DUMP") == nullptr) {
      return;
    }
    char path[128];
    std::snprintf(path, sizeof(path), format, position);
    hipStreamSynchronize(stream);
    std::vector<float> host(count);
    hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
    FILE* file = std::fopen(path, "wb");
    if (file != nullptr) {
      std::fwrite(host.data(), sizeof(float), count, file);
      std::fclose(file);
    }
  };
  auto dump_lp = [&](const char* format, const float* device, std::size_t count,
                     std::uint32_t layer, std::uint32_t position) {
    if (std::getenv("LING3_DUMP_BLOCKS") == nullptr) {
      return;
    }
    char path[128];
    std::snprintf(path, sizeof(path), format, layer, position);
    hipStreamSynchronize(stream);
    std::vector<float> host(count);
    hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
    FILE* file = std::fopen(path, "wb");
    if (file != nullptr) {
      std::fwrite(host.data(), sizeof(float), count, file);
      std::fclose(file);
    }
  };
  auto report_buf = [&](const char* label, const float* device, std::size_t count) {
    if (!stats) {
      return;
    }
    std::vector<float> host(count);
    hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
    double sum = 0.0;
    double maximum = 0.0;
    int nan = 0;
    for (const float value : host) {
      if (value != value) {
        ++nan;
        continue;
      }
      sum += static_cast<double>(value) * value;
      maximum = std::fabs(value) > maximum ? std::fabs(value) : maximum;
    }
    std::fprintf(stderr, "  %s: rms %.5f max %.5f nan %d\n", label,
                 std::sqrt(sum / (count == 0 ? 1 : count)), maximum, nan);
  };
  // `LING3_PROFILE=1` times the per-token groups with events (recorded
  // asynchronously, resolved after the single stream sync) so optimisation work is
  // driven by where the time actually goes.
  const bool profile = std::getenv("LING3_PROFILE") != nullptr;
  // Slots per layer: 0/1/2 bracket the attention, FFN and residue windows, 3/4/5 the KDA
  // sub-stages, 6/7 the routed gather, 8 the router's own dot (so 1 -> 8 is norm + router dot and
  // 8 -> 6 the select), 12 splits the KDA output window into its norm epilogue and the output
  // projection. Room to spare on purpose: adding a mark is a measurement change, not a layout
  // change.
  constexpr int kProfileSlots = 13;
  std::vector<hipEvent_t> profile_events;
  if (profile) {
    profile_events.resize(static_cast<std::size_t>(c.n_layer) * kProfileSlots, nullptr);
    for (auto& event : profile_events) {
      hipEventCreateWithFlags(&event, hipEventDefault);
    }
  }
  auto mark = [&](std::uint32_t layer, int slot) {
    if (profile) {
      hipEventRecord(profile_events[static_cast<std::size_t>(layer) * kProfileSlots + slot], stream);
    }
  };

  auto report = [&](const char* label, std::uint32_t layer) {
    if (!stats) {
      return;
    }
    host_row.resize(n_embd);
    hipMemcpy(host_row.data(), m.x, n_embd * sizeof(float), hipMemcpyDeviceToHost);
    double sum = 0.0;
    double maximum = 0.0;
    int nan = 0;
    for (const float value : host_row) {
      if (value != value) {
        ++nan;
        continue;
      }
      sum += static_cast<double>(value) * value;
      maximum = std::fabs(value) > maximum ? std::fabs(value) : maximum;
    }
    std::fprintf(stderr, "%s %u: rms %.4f max %.4f nan %d\n", label, layer,
                 std::sqrt(sum / n_embd), maximum, nan);
  };

  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    const LayerWeights& layer = weights.layers[il];
    if (il >= 30) {
      report_buf("pre-norm x", m.x, n_embd);
    }
    if (quantize_in_norm) {
      hip::LaunchRmsNormQuant32(m.x, static_cast<const float*>(dev(layer.attn_norm)), m.h,
                                m.act_values, m.act_scales32, 1, n_embd, eps, stream);
    } else {
      hip::LaunchRmsNorm(m.x, static_cast<const float*>(dev(layer.attn_norm)), m.h, 1,
                         n_embd, eps, stream);
    }
    dump_lp("/work/anorm_%u_%u.bin", m.h, n_embd, il, position);
    if (il == 0) {
      dump_token_stage("hn", m.h, n_embd, position, il);
    }
    if (il >= 30) {
      report_buf("post-norm h", m.h, n_embd);
    }

    mark(il, 0);
    if (c.IsKda(il)) {
      if (m.kda_beta_async) {
        // `beta` depends on nothing but this layer's normalised input, so it runs here -- its
        // ~24 us chain hides under the q/k/v and f_a projections -- and the delta rule below
        // joins on `aux_done` before it reads `beta`.
        hipEventRecord(m.aux_ready, stream);
        hipStreamWaitEvent(m.aux, m.aux_ready, 0);
        hip::LaunchGemv(dev(layer.kda_beta), Storage(layer.kda_beta.type), heads, n_embd,
                        m.h, m.beta_pre, m.aux);
        hip::LaunchSigmoid(m.beta_pre, m.beta, heads, m.aux);
        hipEventRecord(m.aux_done, m.aux);
      }
      if (Storage(layer.kda_q.type) == hip::kQ8_0) {
        // Quantise the activation once and reuse it across all rows; the per-row path was the
        // measured bottleneck (35 % of peak bandwidth on a minimal byte count).
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.kda_q, kda_inner, n_embd, m.act_values, m.act_scales32, m.q,
                      stream);
      } else {
        hip::LaunchGemv(dev(layer.kda_q), Storage(layer.kda_q.type), kda_inner, n_embd,
                        m.h, m.q, stream);
      }
      if (Storage(layer.kda_k.type) == hip::kQ8_0) {
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.kda_k, kda_inner, n_embd, m.act_values, m.act_scales32, m.k,
                      stream);
      } else {
        hip::LaunchGemv(dev(layer.kda_k), Storage(layer.kda_k.type), kda_inner,
                        n_embd, m.h, m.k, stream);
      }
      if (Storage(layer.kda_v.type) == hip::kQ8_0) {
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.kda_v, kda_inner, n_embd, m.act_values, m.act_scales32, m.v,
                      stream);
      } else {
        hip::LaunchGemv(dev(layer.kda_v), Storage(layer.kda_v.type), kda_inner,
                        n_embd, m.h, m.v, stream);
      }
      if (il == 0 && std::getenv("LING3_DUMP") != nullptr) {
        auto dump = [&](const char* path, const float* device, std::size_t count) {
          std::vector<float> host(count);
          hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
          FILE* file = std::fopen(path, "wb");
          if (file != nullptr) {
            std::fwrite(host.data(), sizeof(float), count, file);
            std::fclose(file);
          }
        };
        dump("/work/ling3_q0.bin", m.q, kda_inner);
        dump("/work/ling3_h0.bin", m.h, n_embd);
      }
      if (il == 0) {
        dump_at("/work/p_qproj_%u.bin", m.q, kda_inner, position);
        dump_at("/work/p_kproj_%u.bin", m.k, kda_inner, position);
        dump_at("/work/p_vproj_%u.bin", m.v, kda_inner, position);
      }
      mark(il, 3);
      const bool conv_debug =
          il == 0 && std::getenv("LING3_DUMP") != nullptr;
      // q, k and v through one launch with the silu folded in (six launches a block, 210 a
      // token, folded to 35). Each stream's four-tap sum and its silu are the ones the separate
      // kernels compute, in the same order: measured bit-identical (0 of 157 184 logits) and
      // +1.22 / +0.84 / +1.30 / +0.84 % at depth 0/512/2048/8192, 3/3 wins, prefill neutral.
      if (m.conv3 && !conv_debug) {
        hip::LaunchConv1dStep3Silu(m.q, m.k, m.v,
                                   static_cast<const float*>(dev(layer.kda_conv_q)),
                                   static_cast<const float*>(dev(layer.kda_conv_k)),
                                   static_cast<const float*>(dev(layer.kda_conv_v)),
                                   m.conv_state[il], m.cq, m.ck, m.cv, kda_inner, stream);
        mark(il, 9);
      } else {
        hip::LaunchConv1dStep(m.q, static_cast<const float*>(dev(layer.kda_conv_q)),
                              m.conv_state[il], kda_inner, 0, m.cq, stream,
                              conv_debug ? m.kernel_debug : nullptr);
        if (il == 0) {
          dump_at("/work/p_convq_%u.bin", m.kernel_debug, 32, position);
        }
        hip::LaunchSilu(m.cq, m.cq, kda_inner, stream);
        if (il == 0 && std::getenv("LING3_DUMP") != nullptr) {
          std::vector<float> host(kda_inner);
          hipMemcpy(host.data(), m.cq, kda_inner * sizeof(float), hipMemcpyDeviceToHost);
          FILE* file = std::fopen("/work/ling3_cq0.bin", "wb");
          if (file != nullptr) {
            std::fwrite(host.data(), sizeof(float), kda_inner, file);
            std::fclose(file);
          }
        }
        hip::LaunchConv1dStep(m.k, static_cast<const float*>(dev(layer.kda_conv_k)),
                              m.conv_state[il], kda_inner, 1, m.ck, stream,
                              (il == 0 && std::getenv("LING3_DUMP") != nullptr) ? m.kernel_debug : nullptr);
        if (il == 0) {
          dump_at("/work/p_convk_%u.bin", m.kernel_debug, 32, position);
        }
        hip::LaunchSilu(m.ck, m.ck, kda_inner, stream);
        hip::LaunchConv1dStep(m.v, static_cast<const float*>(dev(layer.kda_conv_v)),
                              m.conv_state[il], kda_inner, 2, m.cv, stream,
                              conv_debug ? m.kernel_debug : nullptr);
        if (il == 0) {
          dump_at("/work/p_convv_%u.bin", m.kernel_debug, 32, position);
        }
        hip::LaunchSilu(m.cv, m.cv, kda_inner, stream);
        mark(il, 9);
      }

      if (Storage(layer.kda_f_a.type) == hip::kQ8_0) {
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.kda_f_a, kda_inner, n_embd, m.act_values, m.act_scales32,
                      m.gate_pre, stream);
      } else {
        hip::LaunchGemv(dev(layer.kda_f_a), Storage(layer.kda_f_a.type), kda_inner,
                        n_embd, m.h, m.gate_pre, stream);
      }
      hip::LaunchKdaGate(m.gate_pre, static_cast<const float*>(dev(layer.kda_dt)),
                         static_cast<const float*>(dev(layer.kda_a)), m.kda_gate,
                         kda_inner, kda_dim, c.kda_gate_lower_bound, stream);
      mark(il, 10);
      if (!m.kda_beta_async) {
        hip::LaunchGemv(dev(layer.kda_beta), Storage(layer.kda_beta.type), heads,
                        n_embd, m.h, m.beta_pre, stream);
        hip::LaunchSigmoid(m.beta_pre, m.beta, heads, stream);
        mark(il, 11);
      }
      if (il == 0) {
        dump_token_stage("gate", m.kda_gate, kda_inner, position, il);
        dump_token_stage("beta", m.beta, heads, position, il);
      }

      if (il == 0) {
        dump_token_stage("convq", m.cq, kda_inner, position, il);
        dump_token_stage("convv", m.cv, kda_inner, position, il);
      }
      hip::LaunchL2Norm(m.cq, m.qn, heads, kda_dim, eps, stream);
      hip::LaunchL2Norm(m.ck, m.kn, heads, kda_dim, eps, stream);
      if (il == 0) {
        dump_token_stage("qn", m.qn, kda_inner, position, il);
      }
      if (il == 0) {
        dump_at("/work/p_ck_%u.bin", m.ck, kda_inner, position);
        dump_at("/work/p_cv_%u.bin", m.cv, kda_inner, position);
        dump_at("/work/p_qn_%u.bin", m.qn, kda_inner, position);
        dump_at("/work/p_kn_%u.bin", m.kn, kda_inner, position);
        dump_at("/work/p_gate_%u.bin", m.kda_gate, kda_inner, position);
        dump_at("/work/p_beta_%u.bin", m.beta, heads, position);
      }
      // The output gate's projection reads only this layer's normalised input, so it runs here,
      // before the delta rule, which lets the norm/gate/quantise epilogue below be one launch.
      if (m.kda_epi_fuse) {
        if (Storage(layer.kda_g_a.type) == hip::kQ8_0) {
          m.DenseQ8Gemv(layer.kda_g_a, kda_inner, n_embd, m.act_values, m.act_scales32,
                        m.gate_pre, stream);
        } else {
          hip::LaunchGemv(dev(layer.kda_g_a), Storage(layer.kda_g_a.type), kda_inner,
                          n_embd, m.h, m.gate_pre, stream);
        }
      }
      // `cq` is free after the L2 normalisation; the delta step reads `kn`
      // while writing, so it needs a different buffer.
      mark(il, 4);
      if (il == 1) {
        if (const char* tag = std::getenv("LING3_STATE_TAG")) {
          char itag[32];
          std::snprintf(itag, sizeof(itag), "%s_r%u", tag, position);
          DumpKdaInputs(itag, m.qn, m.kn, m.cv, m.kda_gate, m.beta, kda_inner, heads,
                        stream);
          // The post-norm hidden this row's q/k/v/gate/beta all derive from.
          char hpath[96];
          std::snprintf(hpath, sizeof(hpath), "/work/hid_%s.bin", itag);
          hipStreamSynchronize(stream);
          std::vector<float> hidden(n_embd);
          hipMemcpy(hidden.data(), m.h, n_embd * sizeof(float), hipMemcpyDeviceToHost);
          if (FILE* file = std::fopen(hpath, "wb")) {
            std::fwrite(hidden.data(), sizeof(float), hidden.size(), file);
            std::fclose(file);
          }
          // Every row, so the first drifting row can be named instead of bracketed.
          char when[16];
          std::snprintf(when, sizeof(when), "r%u", position);
          DumpState(tag, when, m.conv_state[il], m.delta_state[il],
                    9 * static_cast<std::size_t>(kda_inner),
                    static_cast<std::size_t>(heads) * kda_dim * kda_dim, stream);
        }
      }
      if (m.kda_beta_async) {
        // The delta rule below is `beta`'s only consumer in this layer.
        hipStreamWaitEvent(stream, m.aux_done, 0);
      }
      float* const delta_debug =
          (il == 0 && std::getenv("LING3_DUMP") != nullptr) ? m.kernel_debug : nullptr;
      if (m.delta_wide && delta_debug == nullptr) {
        hip::LaunchDeltaRuleStepWide(m.qn, m.kn, m.cv, m.kda_gate, m.beta,
                                     m.delta_state[il], m.cq, heads, kda_dim, stream);
      } else {
        hip::LaunchDeltaRuleStep(m.qn, m.kn, m.cv, m.kda_gate, m.beta,
                                 m.delta_state[il], m.cq, heads, kda_dim, stream,
                                 delta_debug);
      }
      if (il == 0) {
        dump_token_stage("delta", m.cq, kda_inner, position, il);
        dump_at("/work/p_kernel_%u.bin", m.kernel_debug, 8 * kda_dim, position);
      }
      if (il == 0) {
        dump_at("/work/p_delta_%u.bin", m.cq, kda_inner, position);
        dump_at("/work/p_state_%u.bin", m.delta_state[il],
                heads * kda_dim * kda_dim, position);
      }
      mark(il, 5);
      if (m.kda_epi_fuse) {
        if (Storage(layer.kda_out.type) == hip::kQ8_0) {
          hip::LaunchRmsNormMulSigmoidQuant32(m.cq,
                                             static_cast<const float*>(dev(layer.kda_o_norm)),
                                             m.gate_pre, m.qn, m.act_values,
                                             m.act_scales32, heads, kda_dim, eps, stream);
          if (il == 0) {
            dump_token_stage("epi", m.qn, kda_inner, position, il);
          }
          mark(il, 12);
          m.DenseQ8Gemv(layer.kda_out, n_embd, kda_inner, m.act_values, m.act_scales32,
                        m.attn_out, stream);
        } else {
          hip::LaunchRmsNormMulSigmoidQuant32(m.cq,
                                             static_cast<const float*>(dev(layer.kda_o_norm)),
                                             m.gate_pre, m.qn, m.act_values,
                                             m.act_scales32, heads, kda_dim, eps, stream);
          mark(il, 12);
          hip::LaunchGemv(dev(layer.kda_out), Storage(layer.kda_out.type), n_embd,
                          kda_inner, m.qn, m.attn_out, stream);
        }
      } else {
      hip::LaunchRmsNorm(m.cq, static_cast<const float*>(dev(layer.kda_o_norm)), m.qn,
                         heads, kda_dim, eps, stream);
      mark(il, 12);
      if (il == 0) {
        dump_raw("/work/d_onorm.bin", m.qn, kda_inner);
      }
      if (Storage(layer.kda_g_a.type) == hip::kQ8_0) {
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.kda_g_a, kda_inner, n_embd, m.act_values, m.act_scales32,
                      m.gate_pre, stream);
      } else {
        hip::LaunchGemv(dev(layer.kda_g_a), Storage(layer.kda_g_a.type), kda_inner,
                        n_embd, m.h, m.gate_pre, stream);
      }
      hip::LaunchMulSigmoid(m.qn, m.gate_pre, kda_inner, stream);
      if (il >= 28) {
        report_buf("kda gate", m.kda_gate, kda_inner);
        report_buf("kda conv q", m.cq, kda_inner);
        report_buf("kda dn out", m.kn, kda_inner);
      }
      if (Storage(layer.kda_out.type) == hip::kQ8_0) {
        hip::LaunchQuantizeActivations32(m.qn, kda_inner, m.act_values, m.act_scales32,
                                         stream);
        m.DenseQ8Gemv(layer.kda_out, n_embd, kda_inner, m.act_values, m.act_scales32,
                      m.attn_out, stream);
      } else {
        hip::LaunchGemv(dev(layer.kda_out), Storage(layer.kda_out.type), n_embd,
                        kda_inner, m.qn, m.attn_out, stream);
      }
      }
      if (il == 0) {
        dump_raw("/work/d0_onorm_gated.bin", m.qn, kda_inner);
        dump_raw("/work/d0_attnout.bin", m.attn_out, n_embd);
      }
      if (il >= 28) {
        report_buf("kda attn", m.attn_out, n_embd);
      }
    } else {
      if (Storage(layer.mla_q.type) == hip::kQ8_0) {
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.mla_q, q_dim, n_embd, m.act_values, m.act_scales32, m.q,
                      stream);
      } else {
        hip::LaunchGemv(dev(layer.mla_q), Storage(layer.mla_q.type), q_dim, n_embd,
                      m.h, m.q, stream);
      }
      hip::LaunchSplitQ(m.q, m.qn, m.q_pe, heads, c.NopeDim(), c.n_rot, stream);
      if (Storage(layer.mla_kv_a.type) == hip::kQ8_0) {
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.mla_kv_a, latent + c.n_rot, n_embd, m.act_values,
                      m.act_scales32, m.kvq, stream);
      } else {
        hip::LaunchGemv(dev(layer.mla_kv_a), Storage(layer.mla_kv_a.type),
                      latent + c.n_rot, n_embd, m.h, m.kvq, stream);
      }
      hip::LaunchRmsNorm(m.kvq, static_cast<const float*>(dev(layer.mla_kv_a_norm)),
                         m.latent, 1, latent, eps, stream);
      hip::LaunchRope(m.q_pe, heads, c.n_rot, c.n_rot, position, c.rope_freq_base,
                      m.rope_neox, stream);
      hip::LaunchRope(m.kvq + latent, 1, c.n_rot, c.n_rot, position,
                      c.rope_freq_base, m.rope_neox, stream);
      hip::LaunchMlaAppend(m.latent, m.kvq + latent, m.mla_cache[il], position,
                           latent, c.n_rot, stream);
      hip::LaunchGemv(dev(layer.mla_gate), Storage(layer.mla_gate.type), heads,
                      n_embd, m.h, m.beta_pre, stream);
      if (il == 5) {
        dump_raw("/work/d5_h.bin", m.h, n_embd);
        dump_raw("/work/d5_q.bin", m.q, q_dim);
        dump_raw("/work/d5_kvq.bin", m.kvq, latent + c.n_rot);
        dump_raw("/work/d5_latnorm.bin", m.latent, latent);
        dump_raw("/work/d5_gate.bin", m.beta_pre, heads);
      }
      hip::LaunchMlaAbsorbQ(m.qn, m.k_absorb[il], m.q_abs, heads, stream);
      if (il == 5) {
        dump_raw("/work/d5_qabs.bin", m.q_abs, heads * latent);
        dump_raw("/work/d5_cache.bin", m.mla_cache[il], latent + c.n_rot);
      }
      // `LING3_MLA_SCORES_MH=<group>`: `group` heads share each cache row, so the decode scores read
      // the cache `heads / group` times instead of `heads` times (bit-identical: every head keeps its
      // own serial 512 + 64 term sum). Default 16 -- the whole head count in one pass -- measured
      // +1.67 % at depth 2048 and +5.17 % at depth 8192, neutral at depth 0/512; `=0` restores the
      // per-head kernel. The latent sum's multi-head form measured -1.25 % (it drops the grid from
      // 16 blocks to 1) and is opt-in only, `LING3_MLA_LATENT_MH=16`.
      const char* scores_mh_env = std::getenv("LING3_MLA_SCORES_MH");
      const int scores_group = scores_mh_env != nullptr ? std::atoi(scores_mh_env) : 16;
      if (scores_group >= 4) {
        hip::LaunchMlaScoresMulti(m.q_abs, m.q_pe, m.mla_cache[il], heads, position + 1,
                                  scores_group > 16 ? 16 : scores_group, m.scores, stream);
      } else {
        hip::LaunchMlaScores(m.q_abs, m.q_pe, m.mla_cache[il], heads, position + 1,
                             m.scores, stream);
      }
      if (il == 5) {
        dump_raw("/work/d5_scores.bin", m.scores, heads * (position + 1));
      }
      if (il == 5) {
        // The row this step appended, so the score kernel can be re-checked on the host.
        dump_raw("/work/d5_row_cur.bin",
                 m.mla_cache[il] +
                     static_cast<std::size_t>(position) * (latent + c.n_rot),
                 latent + c.n_rot);
      }
      hip::LaunchMlaSoftmax(m.scores, heads, position + 1, stream);
      if (il == 5 && std::getenv("LING3_PROBS_TRACE") != nullptr) {
        // Does the output actually depend on the probabilities? Print them where they are made.
        hipStreamSynchronize(stream);
        std::vector<float> probs(heads * (position + 1));
        hipMemcpy(probs.data(), m.scores, probs.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
        std::fprintf(stderr, "[probs] pos=%u h0 p0=%.6f p1=%.6f h1 p0=%.6f p1=%.6f\n",
                     position, probs[0], position > 0 ? probs[1] : 0.0f,
                     probs[position + 1], position > 0 ? probs[position + 2] : 0.0f);
      }
      const char* latent_mh_env = std::getenv("LING3_MLA_LATENT_MH");
      const int latent_group = latent_mh_env != nullptr ? std::atoi(latent_mh_env) : 0;
      if (latent_group >= 4) {
        hip::LaunchMlaLatentSumMulti(m.scores, m.mla_cache[il], heads, position + 1,
                                     latent_group > 16 ? 16 : latent_group, m.latent,
                                     stream);
      } else if (m.mla_splitk && m.mla_partials != nullptr) {
        hip::LaunchMlaSplitKLatent(m.scores, m.mla_cache[il], heads, position + 1,
                                   hip::MlaSplitKTileFor(position + 1), m.mla_partials,
                                   m.latent, stream);
      } else {
        hip::LaunchMlaLatentSum(m.scores, m.mla_cache[il], heads, position + 1,
                                m.latent, stream);
      }
      if (il == 5) {
        report_buf("mla q_abs", m.q_abs, heads * latent);
        report_buf("mla probs", m.scores, heads * (position + 1));
        report_buf("mla latent", m.latent, heads * latent);
      }
      hip::LaunchMlaValueAbsorb(m.latent, m.v_absorb[il], m.beta_pre, m.mla_out,
                                heads, stream);
      if (il == 5) {
        dump_raw("/work/d5_qnope.bin", m.qn, heads * c.NopeDim());
        dump_raw("/work/d5_qpe.bin", m.q_pe, heads * c.n_rot);
        dump_raw("/work/d5_mlaout.bin", m.mla_out, v_dim);
      }
      if (il == 5) {
        report_buf("mla out", m.mla_out, v_dim);
      }
      if (Storage(layer.mla_out.type) == hip::kQ8_0) {
        hip::LaunchQuantizeActivations32(m.mla_out, v_dim, m.act_values, m.act_scales32, stream);
        m.DenseQ8Gemv(layer.mla_out, n_embd, v_dim, m.act_values, m.act_scales32,
                      m.attn_out, stream);
      } else {
        hip::LaunchGemv(dev(layer.mla_out), Storage(layer.mla_out.type), n_embd, v_dim,
                      m.mla_out, m.attn_out, stream);
      }
    }

    // The attention contribution alone, comparable with the reference's `kda_out`/`mla_out`.
    dump_lp("/work/attn_%u_%u.bin", m.attn_out, n_embd, il, position);
    hip::LaunchAxpy(m.x, m.attn_out, 1.0f, n_embd, stream);
    // The norm reads the residual in place. It used to read a device-to-device copy of
    // `m.x` in `m.ffn_inp`, which nothing else ever touched: 42 copies of 10 KB per token
    // for a buffer that was written and read exactly once.
    if (quantize_in_norm) {
      hip::LaunchRmsNormQuant32(m.x, static_cast<const float*>(dev(layer.ffn_norm)),
                                m.ffn_h, m.act_values, m.act_scales32, 1, n_embd, eps,
                                stream);
    } else {
      hip::LaunchRmsNorm(m.x, static_cast<const float*>(dev(layer.ffn_norm)),
                         m.ffn_h, 1, n_embd, eps, stream);
    }

    dump_lp("/work/ffnh_%u_%u.bin", m.ffn_h, n_embd, il, position);
    mark(il, 1);
    if (layer.dense) {
      if (ffn_prepared &&
          ffn_prepared_matches(Storage(layer.ffn_gate.type), Storage(layer.ffn_up.type),
                               Storage(layer.ffn_down.type))) {
        m.DenseQ8Gemv(layer.ffn_gate, c.n_ff, n_embd, m.act_values, m.act_scales32,
                      m.expert_gate, stream);
        m.DenseQ8Gemv(layer.ffn_up, c.n_ff, n_embd, m.act_values, m.act_scales32,
                      m.expert_up, stream);
        hip::LaunchSiluMulInto(m.expert_gate, m.expert_up, c.n_ff, stream);
        hip::LaunchQuantizeActivations32(m.expert_gate, c.n_ff, m.act_values,
                                         m.act_scales32, stream);
        m.DenseQ8Gemv(layer.ffn_down, n_embd, c.n_ff, m.act_values, m.act_scales32,
                      m.expert_down, stream);
        hip::LaunchAxpy(m.x, m.expert_down, 1.0f, n_embd, stream);
      } else {
        hip::LaunchFfn(dev(layer.ffn_gate), Storage(layer.ffn_gate.type),
                       dev(layer.ffn_up), Storage(layer.ffn_up.type),
                       dev(layer.ffn_down), Storage(layer.ffn_down.type), n_embd,
                       c.n_ff, m.ffn_h, 1.0f, m.x, m.expert_gate, m.expert_up,
                       m.expert_down, stream);
      }
    } else {
      if (Storage(layer.gate_inp.type) == hip::kQ8_0) {
        if (!quantize_in_norm) {
          hip::LaunchQuantizeActivations32(m.ffn_h, n_embd, m.act_values, m.act_scales32,
                                           stream);
        }
        m.DenseQ8Gemv(layer.gate_inp, c.n_expert, n_embd, m.act_values, m.act_scales32,
                      m.moe_logits, stream);
      } else {
        hip::LaunchGemv(dev(layer.gate_inp), Storage(layer.gate_inp.type), c.n_expert,
                        n_embd, m.ffn_h, m.moe_logits, stream);
      }
      mark(il, 8);
      hip::LaunchRouterSelect(m.moe_logits,
                              static_cast<const float*>(dev(layer.exp_probs_b)),
                              c.n_expert, c.n_group, c.n_group_used,
                              c.n_expert_used, c.expert_weights_scale, m.moe_ids,
                              m.moe_weights, 1, c.n_expert, stream);
      if ((il == 2 || il == 40) && std::getenv("LING3_ROUTER_TRACE") != nullptr) {
        // Print from the call site: the file dumps in this engine have needed a staging
        // fix or a stream synchronise before telling the truth.
        hipStreamSynchronize(stream);
        std::array<std::int32_t, 8> ids{};
        std::array<float, 8> weights{};
        const std::size_t used = std::min<std::size_t>(c.n_expert_used, 8);
        hipMemcpy(ids.data(), m.moe_ids, used * sizeof(std::int32_t), hipMemcpyDeviceToHost);
        hipMemcpy(weights.data(), m.moe_weights, used * sizeof(float), hipMemcpyDeviceToHost);
        float total = 0.0f;
        for (std::size_t i = 0; i < used; ++i) total += weights[i];
        std::fprintf(stderr, "[router] layer %u pos %u ids", il, position);
        for (std::size_t i = 0; i < used; ++i) std::fprintf(stderr, " %d", ids[i]);
        std::fprintf(stderr, " weight_sum %.4f\n", total);
      }
      dump_lp("/work/moeids_%u_%u.bin", reinterpret_cast<const float*>(m.moe_ids),
              c.n_expert_used, il, position);
      dump_lp("/work/moew_%u_%u.bin", m.moe_weights, c.n_expert_used, il, position);
      dump_lp("/work/moelogits_%u_%u.bin", m.moe_logits, c.n_expert, il, position);
      if (il == 2 || il == 40) {
        char path[64];
        std::snprintf(path, sizeof(path), "/work/moe_ids_%u.bin", il);
        dump_raw(path, reinterpret_cast<const float*>(m.moe_ids),
                 static_cast<std::size_t>(c.n_expert_used) * 4);
        std::snprintf(path, sizeof(path), "/work/moe_logits_%u.bin", il);
        dump_raw(path, m.moe_logits, c.n_expert);
      }
      if (const char* forced = std::getenv("LING3_FORCE_EXPERT")) {
        // Measurement knob: pin every token to one expert so the gather's memory locality is
        // perfect. Changes the output by design; only timings are meaningful.
        const std::int32_t id = static_cast<std::int32_t>(std::atoi(forced));
        std::vector<std::int32_t> forced_ids(static_cast<std::size_t>(c.n_expert_used), id);
        hipMemcpyAsync(m.moe_ids, forced_ids.data(),
                       forced_ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice,
                       stream);
      }
      // The ffn/moe window's own split: 1 -> 6 is the norm and the router, 6 -> 7 the routed
      // gather (gate/up/down, the silu*mul epilogue, the pair quantisation and the combine),
      // 7 -> 2 the shared expert or the dense FFN. Two extra event pairs per layer, so this is a
      // profiling path (it perturbs the window it measures by a few percent, which is why the
      // stage totals above stay the numbers to quote).
      mark(il, 6);
      hip::LaunchMoeGather(dev(layer.gate_exps), Storage(layer.gate_exps.type),
                           dev(layer.up_exps), Storage(layer.up_exps.type),
                           dev(layer.down_exps), Storage(layer.down_exps.type),
                           n_embd, c.n_ff_exp, m.ffn_h, m.moe_ids, m.moe_weights,
                           c.n_expert_used, m.x, m.expert_gate, m.expert_up,
                           m.expert_down, m.moe_q8, m.moe_scale, m.moe_sums, m.moe_x32,
                           m.moe_x32_scale, m.moe_pair32, m.moe_pair32_scale,
                           m.moe_pair_rint, m.moe_pair_rint_scale, stream);
      mark(il, 7);
      if (il == 2) {
        dump_raw("/work/d2_after_gather.bin", m.x, n_embd);
      }
      if (static_cast<std::uint32_t>(il) == token_dump_layer) {
        dump_token_stage("moe", m.x, n_embd, position, il);
      }
      if (ffn_prepared &&
          ffn_prepared_matches(Storage(layer.gate_shexp.type),
                               Storage(layer.up_shexp.type),
                               Storage(layer.down_shexp.type))) {
        if (m.shexp_fuse) {
          // The gate and up dots are two GEMVs over the same prepared activation, and the two
          // elementwise kernels that follow them are 768 and 2 560 elements -- launch latency
          // with almost no work in them. `epi` 2 writes silu(gate row) * up row straight out of
          // the up dot, and `epi` 1 adds the down dot into the residual, so four launches a
          // layer become two. Both epilogues are the same expressions the folded kernels use.
          hip::LaunchGemvPreparedEpi(dev(layer.gate_shexp), c.n_ff_shexp, n_embd,
                                     m.act_values, m.act_scales32, m.expert_gate, nullptr,
                                     /*epi=*/0, stream);
          hip::LaunchGemvPreparedEpi(dev(layer.up_shexp), c.n_ff_shexp, n_embd,
                                     m.act_values, m.act_scales32, m.expert_gate,
                                     m.expert_gate, /*epi=*/2, stream);
          hip::LaunchQuantizeActivations32(m.expert_gate, c.n_ff_shexp, m.act_values,
                                           m.act_scales32, stream);
          hip::LaunchGemvPreparedEpi(dev(layer.down_shexp), n_embd, c.n_ff_shexp,
                                     m.act_values, m.act_scales32, m.x, m.x,
                                     /*epi=*/1, stream);
        } else {
          m.DenseQ8Gemv(layer.gate_shexp, c.n_ff_shexp, n_embd, m.act_values,
                        m.act_scales32, m.expert_gate, stream);
          m.DenseQ8Gemv(layer.up_shexp, c.n_ff_shexp, n_embd, m.act_values,
                        m.act_scales32, m.expert_up, stream);
          hip::LaunchSiluMulInto(m.expert_gate, m.expert_up, c.n_ff_shexp, stream);
          hip::LaunchQuantizeActivations32(m.expert_gate, c.n_ff_shexp, m.act_values,
                                           m.act_scales32, stream);
          m.DenseQ8Gemv(layer.down_shexp, n_embd, c.n_ff_shexp, m.act_values,
                        m.act_scales32, m.expert_down, stream);
          hip::LaunchAxpy(m.x, m.expert_down, 1.0f, n_embd, stream);
        }
      } else {
        hip::LaunchFfn(dev(layer.gate_shexp), Storage(layer.gate_shexp.type),
                       dev(layer.up_shexp), Storage(layer.up_shexp.type),
                       dev(layer.down_shexp), Storage(layer.down_shexp.type), n_embd,
                       c.n_ff_shexp, m.ffn_h, 1.0f, m.x, m.expert_gate, m.expert_up,
                       m.expert_down, stream);
      }
      if (il == 2) {
        dump_raw("/work/d2_after_shared.bin", m.x, n_embd);
      }
      if (static_cast<std::uint32_t>(il) == token_dump_layer) {
        dump_token_stage("shared", m.x, n_embd, position, il);
      }
      if (il == 31) {
        report_buf("x after shared", m.x, n_embd);
      }
    }
    if (il == 0 || static_cast<std::uint32_t>(il) == token_dump_layer) {
      dump_token_stage("attn", m.attn_out, n_embd, position, il);
      dump_token_stage("res", m.x, n_embd, position, il);
    }
    dump_lp("/work/x_%u_%u.bin", m.x, n_embd, il, position);
    if (il == 0) {
      dump_raw("/work/d0_xout.bin", m.x, n_embd);
      dump_raw("/work/d0_ffnh.bin", m.ffn_h, n_embd);
    }
    report("block", il);
    mark(il, 2);
  }

  if (const char* tag = std::getenv("LING3_STATE_TAG")) {
    // Recurrent state after prefill, so the two implementations can be compared at the
    // layer where their outputs first differ.
    hipStreamSynchronize(stream);
    char path[96];
    std::snprintf(path, sizeof(path), "/work/state_conv_%s.bin", tag);
    if (FILE* file = std::fopen(path, "wb")) {
      std::vector<float> host(9 * static_cast<std::size_t>(kda_inner));
      hipMemcpy(host.data(), m.conv_state[1], host.size() * sizeof(float),
                hipMemcpyDeviceToHost);
      std::fwrite(host.data(), sizeof(float), host.size(), file);
      std::fclose(file);
    }
    std::snprintf(path, sizeof(path), "/work/state_delta_%s.bin", tag);
    if (FILE* file = std::fopen(path, "wb")) {
      std::vector<float> host(static_cast<std::size_t>(heads) * kda_dim * kda_dim);
      hipMemcpy(host.data(), m.delta_state[1], host.size() * sizeof(float),
                hipMemcpyDeviceToHost);
      std::fwrite(host.data(), sizeof(float), host.size(), file);
      std::fclose(file);
    }
  }
  report("final", c.n_layer);
  hip::LaunchRmsNorm(m.x, static_cast<const float*>(dev(weights.output_norm)), m.h, 1,
                     n_embd, eps, stream);
  RunOutputHead();
  if (m.mtp_warm) {
    // This position's normalised hidden becomes the next position's `hnorm` input.
    hipMemcpyAsync(m.base_hidden, m.h, n_embd * sizeof(float), hipMemcpyDeviceToDevice,
                   stream);
  }
  dump_at("/work/logits_%u.bin", m.logits, c.n_vocab, position);
  if (m.step_armed) {
    hipEventRecord(m.step_stop, stream);
  }

  // A kernel that never ran leaves the buffers stale and the output silently wrong; these runs were
  // the first to show it (an unachievable launch-bounds config failed without any error surfacing).
  if (const hipError_t launch = hipGetLastError(); launch != hipSuccess) {
    if (error != nullptr) {
      *error = std::string("engine: kernel launch failed: ") + hipGetErrorString(launch);
    }
    m.step_armed = false;
    return false;
  }
  const hipError_t status = hipStreamSynchronize(stream);
  if (m.step_armed) {
    m.step_armed = false;
    const double host_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - m.step_host_start)
                               .count();
    float span_ms = 0.0f;
    hipEventElapsedTime(&span_ms, m.step_start, m.step_stop);
    ++m.step_tokens;
    m.step_host_ms += host_ms;
    m.step_span_ms += span_ms;
    if (m.step_tokens % 8 == 0) {
      std::fprintf(stderr,
                   "step-timing: %ld tokens, host %.2f ms/token, gpu span %.2f "
                   "ms/token, host tail %.2f ms/token\n",
                   m.step_tokens, m.step_host_ms / static_cast<double>(m.step_tokens),
                   m.step_span_ms / static_cast<double>(m.step_tokens),
                   (m.step_host_ms - m.step_span_ms) / static_cast<double>(m.step_tokens));
    }
  }
  if (profile) {
    // Attention spans marks 0->1; everything else in the layer (norm, residual, FFN
    // or MoE, next layer's prologue) spans 1 -> the next layer's mark 0.
    double attention_ms = 0.0;
    double rest_ms = 0.0;
    float elapsed = 0.0f;
    double ffn_ms = 0.0;
    double moe_router_ms = 0.0;   // 1 -> 6: norm, the router's dot and its select
    double moe_norm_ms = 0.0;     // 1 -> 8: just the norm and the router's dot
    double moe_gather_ms = 0.0;
    double conv_silu_ms = 0.0;   // KDA window 3 -> 9: the three conv1d + silu launches
    double gate_proj_ms = 0.0;   // 9 -> 10: the f_a projection, the gate fit and beta
    double beta_ms = 0.0;        // 10 -> 11: the beta GEMV (32 rows) and its sigmoid
    double norm_g_a_ms = 0.0;    // 11 -> 4: the two L2 norms and the g_a projection
    double proj_ms = 0.0;
    double conv_ms = 0.0;
    double delta_ms = 0.0;
    double out_ms = 0.0;
    double out_epi_ms = 0.0;
    double out_proj_ms = 0.0;
    for (std::uint32_t il = 0; il < c.n_layer; ++il) {
      hipEventElapsedTime(&elapsed, profile_events[il * kProfileSlots],
                          profile_events[il * kProfileSlots + 1]);
      attention_ms += elapsed;
      hipEventElapsedTime(&elapsed, profile_events[il * kProfileSlots + 1],
                          profile_events[il * kProfileSlots + 2]);
      ffn_ms += elapsed;
      if (il >= c.n_dense_lead) {
        // Marks 6 and 7 exist only on the MoE blocks of this loop, so a dense block would read the
        // previous layer's timestamps -- accumulate them only where they were recorded
        // (`n_dense_lead` is the trunk's dense prefix).
        float part = 0.0f;
        hipEventElapsedTime(&part, profile_events[il * kProfileSlots + 1],
                            profile_events[il * kProfileSlots + 8]);
        moe_router_ms += part;
        moe_norm_ms += part;
        hipEventElapsedTime(&part, profile_events[il * kProfileSlots + 8],
                            profile_events[il * kProfileSlots + 6]);
        moe_router_ms += part;  // 8 -> 6 is the router's select
        hipEventElapsedTime(&part, profile_events[il * kProfileSlots + 6],
                            profile_events[il * kProfileSlots + 7]);
        moe_gather_ms += part;
      }
      const hipEvent_t next = il + 1 < c.n_layer
                                  ? profile_events[(il + 1) * kProfileSlots]
                                  : profile_events[il * kProfileSlots + 2];
      hipEventElapsedTime(&elapsed, profile_events[il * kProfileSlots + 2], next);
      rest_ms += elapsed;
      if (c.IsKda(il)) {
        float part = 0.0f;
        hipEventElapsedTime(&part, profile_events[il * kProfileSlots + 3],
                            profile_events[il * kProfileSlots + 9]);
        conv_silu_ms += part;
        hipEventElapsedTime(&part, profile_events[il * kProfileSlots + 9],
                            profile_events[il * kProfileSlots + 10]);
        gate_proj_ms += part;
        hipEventElapsedTime(&part, profile_events[il * kProfileSlots + 10],
                            profile_events[il * kProfileSlots + 11]);
        beta_ms += part;
        hipEventElapsedTime(&part, profile_events[il * kProfileSlots + 11],
                            profile_events[il * kProfileSlots + 4]);
        norm_g_a_ms += part;
        hipEventElapsedTime(&elapsed, profile_events[il * kProfileSlots],
                            profile_events[il * kProfileSlots + 3]);
        proj_ms += elapsed;
        hipEventElapsedTime(&elapsed, profile_events[il * kProfileSlots + 3],
                            profile_events[il * kProfileSlots + 4]);
        conv_ms += elapsed;
        hipEventElapsedTime(&elapsed, profile_events[il * kProfileSlots + 4],
                            profile_events[il * kProfileSlots + 5]);
        delta_ms += elapsed;
        hipEventElapsedTime(&elapsed, profile_events[il * kProfileSlots + 5],
                            profile_events[il * kProfileSlots + 1]);
        out_ms += elapsed;
        float tail = 0.0f;
        hipEventElapsedTime(&tail, profile_events[il * kProfileSlots + 5],
                            profile_events[il * kProfileSlots + 12]);
        out_epi_ms += tail;
        hipEventElapsedTime(&tail, profile_events[il * kProfileSlots + 12],
                            profile_events[il * kProfileSlots + 1]);
        out_proj_ms += tail;
      }
    }
    static long tokens_profiled = 0;
    static double attention_total = 0.0;
    static double rest_total = 0.0;
    static double ffn_total = 0.0;
    static double moe_router_total = 0.0;
    static double conv_silu_total = 0.0;
    static double gate_proj_total = 0.0;
    static double beta_total = 0.0;
    static double norm_g_a_total = 0.0;
    static double moe_norm_total = 0.0;
    static double moe_gather_total = 0.0;
    static double proj_total = 0.0;
    static double conv_total = 0.0;
    static double delta_total = 0.0;
    static double out_total = 0.0;
    static double out_epi_total = 0.0;
    static double out_proj_total = 0.0;
    ++tokens_profiled;
    attention_total += attention_ms;
    rest_total += rest_ms;
    ffn_total += ffn_ms;
    moe_router_total += moe_router_ms;
    moe_norm_total += moe_norm_ms;
    conv_silu_total += conv_silu_ms;
    gate_proj_total += gate_proj_ms;
    beta_total += beta_ms;
    norm_g_a_total += norm_g_a_ms;
    moe_gather_total += moe_gather_ms;
    proj_total += proj_ms;
    conv_total += conv_ms;
    delta_total += delta_ms;
    out_total += out_ms;
    out_epi_total += out_epi_ms;
    out_proj_total += out_proj_ms;
    if (tokens_profiled % 8 == 0) {
      std::fprintf(stderr,
                   "profile: %ld tokens, attention %.2f (kda proj %.2f, conv/gate %.2f, "
                   "delta %.2f, norm/out %.2f), ffn/moe %.2f, other %.2f, total %.2f "
                   "ms/token\n",
                   tokens_profiled, attention_total / tokens_profiled,
                   proj_total / tokens_profiled, conv_total / tokens_profiled,
                   delta_total / tokens_profiled, out_total / tokens_profiled,
                   ffn_total / tokens_profiled, rest_total / tokens_profiled,
                   (attention_total + ffn_total + rest_total) / tokens_profiled);
      std::fprintf(stderr,
                   "profile-kda: %ld tokens, conv+silu %.2f, f_a+gate %.2f, beta %.2f, "
                   "norms+g_a %.2f, out norm %.2f, out proj %.2f ms/token\n",
                   tokens_profiled, conv_silu_total / tokens_profiled,
                   gate_proj_total / tokens_profiled, beta_total / tokens_profiled,
                   norm_g_a_total / tokens_profiled, out_epi_total / tokens_profiled,
                   out_proj_total / tokens_profiled);
      std::fprintf(stderr,
                   "profile-moe: %ld tokens, norm+router dot %.2f, router select %.2f, "
                   "routed gather %.2f, shared/dense %.2f ms/token\n",
                   tokens_profiled, moe_norm_total / tokens_profiled,
                   (moe_router_total - moe_norm_total) / tokens_profiled,
                   moe_gather_total / tokens_profiled,
                   (ffn_total - moe_router_total - moe_gather_total) /
                       tokens_profiled);
    }
    for (auto& event : profile_events) {
      hipEventDestroy(event);
    }
  }
  if (status != hipSuccess) {
    if (error != nullptr) {
      *error = std::string("engine: forward failed: ") + hipGetErrorString(status);
    }
    return false;
  }
  return true;
}

void Engine::RunOutputHead() {
  Impl& m = *impl_;
  const Ling3Config& c = m.config;
  const auto& weights = m.weights;
  const std::size_t n_embd = c.n_embd;
  hipStream_t stream = m.queue;
  auto dev = [&m](const Tensor& tensor) { return m.Dev(tensor); };
  // The prepared path quantises the activation to Q8; llama.cpp dequantises the weight and
  // keeps the activation in f32. LING3_HEAD_PLAIN forces the reference-shaped computation so
  // the cost of that approximation can be measured instead of assumed.
  const StorageType head_type = Storage(weights.output.type);
  const bool head_q8 = head_type == hip::kQ8_0;
  const bool head_prepared =
      (head_type == hip::kQ4K || head_type == hip::kQ6K || head_q8) &&
      std::getenv("LING3_HEAD_PLAIN") == nullptr;
  if (head_prepared) {
    // Q8_0 weights carry one scale per 32 values, so their prepared dot needs the 32-value
    // activation quantiser; the K-quants use the 256-value one.
    if (head_q8) {
      hip::LaunchQuantizeActivations32(m.h, n_embd, m.act_values, m.act_scales32, stream);
      m.DenseQ8Gemv(weights.output, c.n_vocab, n_embd, m.act_values, m.act_scales32,
                    m.logits, stream);
    } else {
      hip::LaunchQuantizeActivations(m.h, n_embd, m.act_values, m.act_scales, stream);
      hip::LaunchGemvPrepared(dev(weights.output), head_type, c.n_vocab, n_embd,
                              m.act_values, m.act_scales, m.logits, stream);
    }
  } else {
    hip::LaunchGemv(dev(weights.output), Storage(weights.output.type), c.n_vocab, n_embd,
                    m.h, m.logits, stream);
  }
  hip::LaunchArgmax(m.logits, c.n_vocab, m.argmax, stream);
}

const float* Engine::SnapshotData() const { return impl_->snapshot; }

std::size_t Engine::SnapshotFloats() const { return impl_->snapshot_floats; }

void Engine::DebugZeroScratch() {
  Impl& m = *impl_;
  const std::size_t n_embd = m.config.n_embd;
  const std::size_t kda_inner = m.config.KdaInner();
  const std::size_t heads = m.config.n_head;
  const auto clear = [](float* buffer, std::size_t count) {
    if (buffer != nullptr) {
      hipMemset(buffer, 0, count * sizeof(float));
    }
  };
  for (float* buffer : {m.x, m.h, m.attn_out, m.ffn_inp, m.ffn_h}) {
    clear(buffer, n_embd);
  }
  for (float* buffer : {m.q, m.k, m.v, m.cq, m.ck, m.cv, m.qn, m.kn, m.gate_pre, m.kda_gate}) {
    clear(buffer, kda_inner);
  }
  clear(m.beta_pre, heads);
  clear(m.beta, heads);
  clear(m.latent, heads * m.config.n_lora_kv);
  clear(m.mla_out, heads * m.config.n_head_dim_v_mla);
  clear(m.logits, m.config.n_vocab);
  hipStreamSynchronize(m.queue);
}

std::vector<double> Engine::DebugStateDigest() {
  Impl& m = *impl_;
  std::vector<double> digest;
  // Two entries per layer, so a diff can name the stage: a KDA layer reports its convolution
  // window's state and then its delta-rule state, an MLA layer its cache and then 0.
  digest.reserve(2 * m.config.n_layer_total);
  const auto accumulate = [](const float* device, std::size_t count) {
    std::vector<float> host(count);
    hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
    double sum = 0.0;
    for (const float value : host) {
      sum += static_cast<double>(value) * value;
    }
    return sum;
  };
  for (std::uint32_t il = 0; il < m.config.n_layer_total; ++il) {
    if (m.config.IsKda(il)) {
      const std::size_t conv = 9 * m.config.KdaInner();
      const std::size_t delta = static_cast<std::size_t>(m.config.n_head) *
                                m.config.n_kda_head_dim * m.config.n_kda_head_dim;
      digest.push_back(accumulate(m.conv_state[il], conv));
      digest.push_back(accumulate(m.delta_state[il], delta));
    } else {
      digest.push_back(accumulate(m.mla_cache[il],
                                  m.options.max_context * (m.config.n_lora_kv + m.config.n_rot)));
      digest.push_back(0.0);
    }
  }
  return digest;
}


std::size_t Engine::ServingBytes(const Ling3Config& c, std::uint32_t context) {
  std::size_t floats = static_cast<std::size_t>(c.n_vocab) + c.n_embd;
  for (std::uint32_t il = 0; il < c.n_layer_total; ++il) {
    floats += c.IsKda(il) ? 9ULL * c.KdaInner() +
                  static_cast<std::size_t>(c.n_head) * c.n_kda_head_dim * c.n_kda_head_dim
                : static_cast<std::size_t>(context) * (c.n_lora_kv + c.n_rot);
  }
  return floats * sizeof(float) + sizeof(std::int32_t);
}

void Engine::SelectServingSlot(std::size_t index) {
  Impl& m = *impl_;
  if (index == m.active_slot) return;
  if (index > m.slot_addresses.size()) throw std::logic_error("nonsequential slot allocation");
  if (index == m.slot_addresses.size()) {
    std::vector<void*> ranges(m.serving_ranges.size());
    std::size_t extent = 0;
    for (const auto& range : m.serving_ranges) extent += (range.second + 255) & ~std::size_t(255);
    std::byte* base = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&base), extent) != hipSuccess)
      throw std::runtime_error("could not allocate serving slot state");
    if (hipMemsetAsync(base, 0, extent, m.queue) != hipSuccess || hipStreamSynchronize(m.queue) != hipSuccess) {
      hipFree(base);
      throw std::runtime_error("could not initialize serving slot state");
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      ranges[i] = base + offset;
      offset += (m.serving_ranges[i].second + 255) & ~std::size_t(255);
    }
    m.slot_addresses.push_back(std::move(ranges));
  }
  const auto& addresses = m.slot_addresses[index];
  for (std::size_t i = 0; i < addresses.size(); ++i) {
    m.bind_range[i](addresses[i]);
    m.serving_ranges[i].first = addresses[i];
  }
  m.active_slot = index;
}

bool Engine::SaveServingState(std::span<std::byte> dst) {
  if (dst.size() != impl_->serving_bytes || hipStreamSynchronize(impl_->queue) != hipSuccess)
    return false;
  for (const auto& [device, bytes] : impl_->serving_ranges) {
    if (hipMemcpy(dst.data(), device, bytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
    dst = dst.subspan(bytes);
  }
  return true;
}

bool Engine::LoadServingState(std::span<const std::byte> src) {
  if (src.size() != impl_->serving_bytes || hipStreamSynchronize(impl_->queue) != hipSuccess)
    return false;
  for (const auto& [device, bytes] : impl_->serving_ranges) {
    if (hipMemcpy(device, src.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
    src = src.subspan(bytes);
  }
  return true;
}

bool Engine::ClearServingState() {
  for (const auto& [device, bytes] : impl_->serving_ranges) {
    if (hipMemsetAsync(device, 0, bytes, impl_->queue) != hipSuccess) return false;
  }
  return hipStreamSynchronize(impl_->queue) == hipSuccess;
}

void Engine::SnapshotState(std::uint32_t live_rows) {
  Impl& m = *impl_;
  if (m.snapshot == nullptr) {
    return;
  }
  // Only the live prefix of each cache is copied (see the header): the rows above the position
  // about to be verified are dead until an append reaches them.
  const std::uint64_t context = m.options.max_context;
  const std::uint64_t live = live_rows < context ? live_rows : context;
  std::size_t offset = 0;
  const auto copy_in = [&](const float* source, std::size_t count) {
    hipMemcpyAsync(m.snapshot + offset, source, count * sizeof(float),
                   hipMemcpyDeviceToDevice, m.queue);
    offset += count;
  };
  for (std::uint32_t il = 0; il < m.config.n_layer_total; ++il) {
    if (m.config.IsKda(il)) {
      const std::size_t conv = 9 * m.config.KdaInner();
      const std::size_t delta = static_cast<std::size_t>(m.config.n_head) *
                                m.config.n_kda_head_dim * m.config.n_kda_head_dim;
      copy_in(m.conv_state[il], conv);
      copy_in(m.delta_state[il], delta);
    }
    // The MLA cache is append-only and the pass appends at rows >= `live`, which the next
    // concatenation overwrites before anything reads them -- so the cache needs no copy at all:
    // rollback is the KDA state's copy alone (zero-copy on the cache half, 2026-12-06).
  }
  // The hidden-state carry the block-42 row pairing reads (see WarmMtpRows); a restore that
  // skipped it would append the next position's row from the wrong hidden state.
  copy_in(m.base_hidden, m.config.n_embd);
  m.snapshot_floats = offset;
  m.snapshot_rows = static_cast<std::uint32_t>(live);
  hipStreamSynchronize(m.queue);
}

void Engine::RestoreState() {
  Impl& m = *impl_;
  if (m.snapshot == nullptr || m.snapshot_floats == 0) {
    return;
  }
  // Mirrors SnapshotState's own row count, so a snapshot taken with `live_rows` restores exactly
  // what it captured rather than reading past it.
  const std::uint64_t live = m.snapshot_rows;
  std::size_t offset = 0;
  const auto copy_out = [&](float* target, std::size_t count) {
    hipMemcpyAsync(target, m.snapshot + offset, count * sizeof(float),
                   hipMemcpyDeviceToDevice, m.queue);
    offset += count;
  };
  for (std::uint32_t il = 0; il < m.config.n_layer_total; ++il) {
    if (m.config.IsKda(il)) {
      const std::size_t conv = 9 * m.config.KdaInner();
      const std::size_t delta = static_cast<std::size_t>(m.config.n_head) *
                                m.config.n_kda_head_dim * m.config.n_kda_head_dim;
      copy_out(m.conv_state[il], conv);
      copy_out(m.delta_state[il], delta);
    }
    // (Nothing to restore for the MLA cache: see SnapshotState.)
  }
  copy_out(m.base_hidden, m.config.n_embd);
  hipStreamSynchronize(m.queue);
}

bool Engine::VerifyDrafts(const std::int32_t* tokens, std::size_t count,
                          std::uint32_t start_position,
                          std::int32_t* argmax_per_row, std::string* error) {
  return VerifyDraftsLogits(tokens, count, start_position, argmax_per_row, nullptr, 0,
                            error);
}

bool Engine::VerifyDraftsLogits(const std::int32_t* tokens, std::size_t count,
                                std::uint32_t start_position,
                                std::int32_t* argmax_per_row, float* row_logits,
                                std::size_t row_stride, std::string* error) {
  Impl& m = *impl_;
  const std::size_t n_embd = m.config.n_embd;
  if (count == 0 || count > 8) {
    if (error != nullptr) *error = "engine: verification batch must be 1..8";
    return false;
  }
  // `LING3_SPEC_TIMING=1` reports the three costs a speculative step is made of -- the rollback
  // copy, the verification pass and the head -- so the D5 work is planned from numbers rather than
  // from the shape of the code.
  const bool spec_timing = std::getenv("LING3_SPEC_TIMING") != nullptr;
  const auto now_ms = [] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const double snapshot_begin = now_ms();
  SnapshotState(start_position);
  const double pass_begin = now_ms();
  // Verify through the chunked pass by default: its state update is already batched (the delta
  // rule and the MLA append run once for the whole drafted batch), and with the narrow-batch
  // prepared/pair dots (`LING3_VERIFY_PAIR`, see `PrefillChunk`'s `Gemm`) it measures 45-47 ms for
  // two rows against 62.5 ms for two token steps. Before those dots it was 97 ms, which is why the
  // token path was the default from 2026-12-01 until 2026-12-04. `LING3_VERIFY_SEQ=1` restores the
  // sequential form for A/B; both forms are exact (the mtp test asserts a token and logit delta of
  // exactly 0 against two plain ForwardToken calls).
  const char* seq_env = std::getenv("LING3_VERIFY_SEQ");
  const bool verify_seq = seq_env != nullptr && seq_env[0] != '0';
  if (verify_seq) {
    // Every row goes through the token path, block 42's cache and the carry included, so the
    // state this leaves behind is a token step's by construction. (It used to suppress the MTP
    // warm-up so the caller's re-feed would fill those rows; with `LING3_SPEC_REFEEED=0` there is
    // no re-feed, so the pass has to leave the complete state itself.)
    for (std::size_t row = 0; row < count; ++row) {
      if (!ForwardToken(tokens[row], start_position + static_cast<std::uint32_t>(row),
                        error)) {
        return false;
      }
      // `Argmax()` is the same read the caller makes after a token step: the device argmax this
      // pass just produced, nothing recomputed.
      argmax_per_row[row] = Argmax();
    }
    if (spec_timing) {
      const double end = now_ms();
      std::fprintf(stderr,
                   "[spec] rows %zu at %u (sequential): snapshot %.2f ms, pass %.2f ms, "
                   "total %.2f ms\n",
                   count, start_position, pass_begin - snapshot_begin, end - pass_begin,
                   end - snapshot_begin);
    }
    return true;
  }
  // The full trunk pass, not a stop after the last block's attention: the output
  // head reads the residual after that block's FFN, so the chunk buffer then holds
  // each row's final hidden state. The per-row head is RunOutputHead, the same
  // kernels the token path uses, so a verify row's logits are not merely close to
  // the token path's but identical.
  //
  // The rows are speculative and the caller rolls the pass back, so block 42's cache is
  // left alone: the accepted tokens append their own rows through ForwardToken.
  const bool warm = m.mtp_warm;
  m.mtp_warm = false;
  // The MTP block's cache rows for the verified positions, built from the pass's own hidden states
  // instead of from the caller's re-feed of both accepted tokens (`LING3_VERIFY_WARM=0` keeps the
  // re-feed). The rows are appended *before* the head, so a rejection's snapshot restore takes them
  // back with the rest of the state; the pairing is `ForwardFromEmbedded`'s (row p pairs the token
  // at p with the normalised hidden of p - 1), which is why row 0's hnorm half is taken from the
  // carry before the pass overwrites it.
  const bool verify_warm = m.verify_warm && warm;
  std::size_t mtp_stride = 2 * n_embd;
  auto stage_hnorm = [&](const float* normalized, std::size_t row) {
    hip::LaunchRmsNormRows(normalized, n_embd,
                           static_cast<const float*>(m.Dev(m.weights.layers[m.config.n_layer]
                                                              .nextn_hnorm)),
                           m.mtp_zip + row * mtp_stride + n_embd, mtp_stride, 1, n_embd,
                           m.config.rms_eps, m.queue);
  };
  if (verify_warm) {
    for (std::size_t row = 0; row < count; ++row) {
      hip::LaunchEmbeddingRow(
          m.Dev(m.weights.token_embd), RawType(m.weights.token_embd.type),
          m.config.n_vocab, n_embd, tokens[row], m.mtp_zip + row * mtp_stride, m.queue);
    }
    // Row 0's `hnorm` input is the carry's normalised hidden for the position before the batch.
    stage_hnorm(m.base_hidden, 0);
  }
  const bool verified = PrefillChunk(tokens, count, start_position, -1, error);
  m.mtp_warm = warm;
  if (!verified) {
    return false;
  }
  if (verify_warm) {
    // Rows 1.. pair with the previous verified row's normalised hidden, which the pass left in
    // `m.bx` (final hidden) -- normalise it with `output_norm`, exactly what the token path stores
    // in the carry, then with `nextn.hnorm`.
    for (std::size_t row = 1; row < count; ++row) {
      hip::LaunchRmsNorm(m.bx + (row - 1) * n_embd,
                         static_cast<const float*>(m.Dev(m.weights.output_norm)), m.h, 1,
                         n_embd, m.config.rms_eps, m.queue);
      stage_hnorm(m.h, row);
    }
    WarmMtpRows(count, start_position, m.bffnh, m.bffout);
  }
  const double head_begin = now_ms();
  for (std::size_t row = 0; row < count; ++row) {
    hip::LaunchRmsNorm(m.bx + row * n_embd,
                       static_cast<const float*>(m.Dev(m.weights.output_norm)), m.h, 1,
                       n_embd, m.config.rms_eps, m.queue);
    RunOutputHead();
    if (hipStreamSynchronize(m.queue) != hipSuccess) {
      if (error != nullptr) *error = "engine: verification head failed";
      return false;
    }
    std::int32_t value = -1;
    hipMemcpy(&value, m.argmax, sizeof(value), hipMemcpyDeviceToHost);
    argmax_per_row[row] = value;
    if (row_logits != nullptr) {
      // The head's own row for this position, for exact rejection sampling at temperature > 0:
      // the host builds the target distribution from it with the request's sampler, so the
      // verified distribution is the token path's, not an approximation of it.
      hipMemcpy(row_logits + row * row_stride, m.logits,
                static_cast<std::size_t>(m.config.n_vocab) * sizeof(float),
                hipMemcpyDeviceToHost);
    }
  }
  if (verify_warm) {
    // The carry: `m.h` still holds the last row's `output_norm`ed hidden from the head loop, which
    // is what the token path stores there, so the next position's MTP pairing reads it.
    hipMemcpyAsync(m.base_hidden, m.h, n_embd * sizeof(float), hipMemcpyDeviceToDevice,
                   m.queue);
  }
  if (spec_timing) {
    const double end = now_ms();
    std::fprintf(stderr,
                 "[spec] rows %zu at %u: snapshot %.2f ms, verify pass %.2f ms, head %.2f ms, "
                 "total %.2f ms\n",
                 count, start_position, pass_begin - snapshot_begin, head_begin - pass_begin,
                 end - head_begin, end - snapshot_begin);
  }
  return true;
}

bool Engine::PrefillChunk(const std::int32_t* tokens, std::size_t count,
                          std::uint32_t start_position,
                          std::int32_t stop_after_block, std::string* error,
                          const float* host_rows, std::size_t host_first,
                          std::size_t host_count) {
  Impl& m = *impl_;
  const Ling3Config& c = m.config;
  const auto& weights = m.weights;
  hipStream_t stream = m.queue;
  const std::size_t n_embd = c.n_embd;
  const std::size_t heads = c.n_head;
  const std::size_t latent = c.n_lora_kv;
  const std::size_t kda_dim = c.n_kda_head_dim;
  const std::size_t kda_inner = c.KdaInner();
  const std::size_t q_dim = heads * c.n_head_dim_mla;
  const std::size_t v_dim = heads * c.n_head_dim_v_mla;
  const std::size_t kv_row = latent + c.n_rot;
  const float eps = c.rms_eps;
  auto dev = [&m](const Tensor& tensor) { return m.Dev(tensor); };
  const int M = static_cast<int>(count);
  if (count == 0 || count > static_cast<std::size_t>(Impl::kMaxChunk)) {
    if (error != nullptr) *error = "engine: chunk size out of range";
    return false;
  }
  // Measurement knob (`LING3_CHUNK_TIMING=1`): the pass's host wall against its GPU span,
  // the prefill counterpart of `LING3_STEP_TIMING`'s decode line. The difference is what a
  // HIP graph of the pass could reclaim -- it is host submission plus the dispatch bubbles
  // between launches, not kernel time -- so it is what decides whether capturing the pass
  // pays at all.
  const bool chunk_timing = std::getenv("LING3_CHUNK_TIMING") != nullptr;
  std::chrono::steady_clock::time_point chunk_host_start{};
  if (chunk_timing) {
    if (m.step_start == nullptr) {
      hipEventCreateWithFlags(&m.step_start, hipEventDefault);
      hipEventCreateWithFlags(&m.step_stop, hipEventDefault);
    }
    chunk_host_start = std::chrono::steady_clock::now();
    hipEventRecord(m.step_start, stream);
  }
  // Measurement knob: accumulate the routed-MoE stage's GPU time per chunk.
  const bool moe_timing = std::getenv("LING3_MOE_TIMING") != nullptr;
  double chunk_moe_ms = 0.0;
  if (moe_timing && m.moe_start == nullptr) {
    hipEventCreate(&m.moe_start);
    hipEventCreate(&m.moe_stop);
  }
  // Measurement knob: GPU time of the MLA attention stage per chunk, one event pair per
  // layer so neither path pays a per-row synchronisation.
  const bool mla_timing = std::getenv("LING3_MLA_TIMING") != nullptr;
  double chunk_mla_ms = 0.0;
  if (mla_timing && m.mla_start == nullptr) {
    hipEventCreate(&m.mla_start);
    hipEventCreate(&m.mla_stop);
  }
  // The chunk's dense projections, both FFNs and the router run through the wide GEMM
  // (32 tokens per launch, each weight block read once per 32 rows): every row's value is
  // bit-identical to the 8-row tile (operator suite: 0 of 192 differ at M=32, 0 of 131 072
  // on the 8/64/512/4096 ladder) and it is +36.7 % on pp2048. LING3_GEMM_WIDE=0 restores
  // the 8-row tile.
  const char* gemm_env = std::getenv("LING3_GEMM_WIDE");
  const bool gemm_wide = !(gemm_env != nullptr && gemm_env[0] == '0');
  // LING3_GEMM_WMMA=1 puts the projections the tiled int8 GEMM stages (Q8_0/Q4_K/Q5_K/Q6_K,
  // cols a multiple of 256) on the wave32 IU8 matrix cores, with the same prepared
  // activations and the same float fold as the wide tile; the rest stay on the wide GEMM.
  const char* gemm_wmma_env = std::getenv("LING3_GEMM_WMMA");
  const bool gemm_wmma = gemm_wmma_env != nullptr && gemm_wmma_env[0] == '1';
  // The dense projections take a 128-row activation tile by default: a block stages its
  // weight rows once per 128 tokens and runs eight 16-row MMA slices over them, so weight
  // traffic per token is a quarter of the wide tile's (stage 2.85 -> 1.54 s, pp2048
  // 370 -> 476 tok/s). Every projection of this model wins (bench: 1.24-3.3x for 576..6144
  // rows), so only matrices under 512 rows and batches under one 128-row tile stay on the
  // wide GEMM. LING3_GEMM_128=0 restores the wide tile everywhere.
  const char* gemm_128_env = std::getenv("LING3_GEMM_128");
  const bool gemm_128 = !(gemm_128_env != nullptr && gemm_128_env[0] == '0');
  // LING3_GEMM_256=0 keeps the 128-row tile: the 256-row tile is sixteen 16-row slices over
  // the same staged weight block, four live slices per lane over eight warps, so a weight
  // block is read once per 256 tokens. Every row's value is the 128-row tile's (same
  // accumulators, same fold), and the shapes it does not win keep the 128-row tile.
  const char* gemm_256_env = std::getenv("LING3_GEMM_256");
  const bool gemm_256 = !(gemm_256_env != nullptr && gemm_256_env[0] == '0');
  // The chunk's under-one-tile remainder runs through the tile too (`LING3_GEMM_TAILS=0`
  // restores the 32-row wide GEMM for it): the kernel already predicates its rows and its
  // stores, so a partial tile is a clamped read and a dropped store, where the wide GEMM
  // re-reads every weight block for those rows and pays the integer dot. Worth +6.3 % on
  // pp2048 (823.6 vs 774.9 tok/s, medians of 3 in one session). It moves the last rows of
  // a chunk from the wide dot to the tile, and the two folds agree to the summation order
  // only -- see the Q8_0 fold ladder in tests/operator_gpu_test.cpp for the measured last
  // bits.
  const char* gemm_tails_env = std::getenv("LING3_GEMM_TAILS");
  const bool gemm_tails = !(gemm_tails_env != nullptr && gemm_tails_env[0] == '0');
  // One quantisation per norm (`LING3_FUSED_QUANT`, on): a norm output is quantised once
  // into the prepared per-32 buffer and every projection of that norm reads its own row
  // window of it, instead of each tile of each matrix re-quantising the same rows (the
  // profile's 3 570 `QuantizeGemmActivations32Kernel` launches per pass, 128 ms). `types`
  // is the whole group's storages: a K-quant in it would take the per-256 quantiser, which
  // writes the same buffer rows, so that group keeps its per-tile quantisation. F32 reads
  // the activations directly and needs no preparation.
  const char* fused_quant_env = std::getenv("LING3_FUSED_QUANT");
  const bool fused_quant = !(fused_quant_env != nullptr && fused_quant_env[0] == '0');
  auto PrepareNorm = [&](const float* x, std::size_t batch,
                         std::initializer_list<StorageType> types) {
    if (!fused_quant || batch == 0 ||
        batch > static_cast<std::size_t>(hip::kGemmPreparedRows)) {
      return hip::PreparedActivations{};
    }
    for (StorageType type : types) {
      if (type != hip::kQ8_0 && type != hip::kF32) {
        return hip::PreparedActivations{};
      }
    }
    hip::LaunchQuantizeGemmActivations32(x, batch, n_embd, n_embd, stream);
    return hip::PreparedActivations{true, 0};
  };
  auto Gemm = [&](const void* matrix, StorageType type, std::size_t rows,
                  std::size_t cols, const float* x, std::size_t batch,
                  std::size_t x_stride, float* y, std::size_t y_stride,
                  hipStream_t chunk_stream,
                  hip::PreparedActivations prepared = {}) {
    // A one- or two-row batch is a decode step's shape, not a chunk's: the 128-row tile stages a
    // full B fragment for two rows and measured 0.175 ms a matrix in the speculative verification
    // pass against the prepared dot's 0.036-0.060, i.e. 66 of that pass's 94 ms. `LING3_VERIFY_PAIR`
    // (default on, `=0` restores the tile for narrow batches) runs the prepared dot instead, with
    // the two rows sharing one weight read through `LaunchGemvPreparedPair`. The arithmetic is the
    // prepared dot's, which P2/P3 proved the tile reproduces bit for bit, so the rows are unchanged
    // -- and the pair kernel is bit-identical to two single-row launches on every shape
    // (`tools/pair_gemv_bench.hip`).
    if (m.verify_pair && batch >= 1 && batch <= 8 && type == hip::kQ8_0 && cols % 32 == 0 &&
        cols <= m.pair_capacity) {
      const auto* source = static_cast<const std::uint8_t*>(matrix);
      // Rows are paired; an odd last row runs as a single dot. The two scratch buffers are reused
      // pair by pair, which the stream's ordering makes safe (a pair's quantiser cannot overwrite
      // the previous pair's activation before that pair's dot has read it).
      for (std::size_t i = 0; i < batch; i += 2) {
        hip::LaunchQuantizeActivations32(x + i * x_stride, cols, m.pair_values0,
                                         m.pair_scales0, chunk_stream);
        if (i + 1 < batch) {
          hip::LaunchQuantizeActivations32(x + (i + 1) * x_stride, cols, m.pair_values1,
                                           m.pair_scales1, chunk_stream);
          hip::LaunchGemvPreparedPair(source, rows, cols, m.pair_values0, m.pair_scales0,
                                      m.pair_values1, m.pair_scales1, y + i * y_stride,
                                      y + (i + 1) * y_stride, chunk_stream);
        } else {
          hip::LaunchGemvPrepared(source, type, rows, cols, m.pair_values0, m.pair_scales0,
                                  y + i * y_stride, chunk_stream);
        }
      }
      return;
    }
    // F32 matrices on a narrow batch: the token path's own GEMV, per row, not the fp16 cast copy
    // (`LING3_GEMM_F16`) that the chunk path uses for its throughput. The two are not the same
    // arithmetic -- the fp16 tile rounds its operands -- and that difference is exactly what the
    // verification's state comparison found first: `beta` 3.1e-05 off at layer 0, then the delta
    // state, then every later layer.
    if (batch >= 1 && batch <= 2 && type == hip::kF32 && cols <= m.pair_capacity) {
      for (std::size_t i = 0; i < batch; ++i) {
        hip::LaunchGemv(matrix, type, rows, cols, x + i * x_stride, y + i * y_stride,
                        chunk_stream);
      }
      return;
    }
    if (m.gemm_f16) {
      const Impl::HalfF32* cast = m.FindHalf(matrix, rows, cols);
      if (cast != nullptr &&
          hip::LaunchGemmF16Tile(cast->data, x, y, rows, cols, batch, x_stride, y_stride,
                                 chunk_stream)) {
        return;
      }
    }
    // The repacked Q8_0 code/scale pair, when this matrix has one: the tile reads its B
    // fragments from it instead of staging the GGUF blocks (`LING3_GEMM_PRESWZ`).
    hip::PreswzQ8_0 preswz;
    if (m.gemm_preswz && type == hip::kQ8_0) {
      if (const Impl::SoaQ8_0* repacked = m.FindSoa(matrix);
          repacked != nullptr && repacked->rows == rows && repacked->cols == cols) {
        preswz.codes = repacked->codes;
        preswz.scales = repacked->scales;
      }
    }
    if (gemm_256 && hip::LaunchGemmVwmma256(matrix, type, rows, cols, x, batch, x_stride,
                                           y, y_stride, chunk_stream, preswz,
                                           gemm_tails, prepared)) {
      return;
    }
    if (gemm_128 && hip::LaunchGemmVwmma128(matrix, type, rows, cols, x, batch, x_stride,
                                           y, y_stride, chunk_stream, preswz,
                                           gemm_tails, prepared)) {
      return;
    }
    if (gemm_wmma && hip::LaunchGemmVwmma(matrix, type, rows, cols, x, batch, x_stride, y,
                                         y_stride, chunk_stream, prepared)) {
      return;
    }
    if (gemm_wide) {
      hip::LaunchGemmWide(matrix, type, rows, cols, x, batch, x_stride, y, y_stride,
                          chunk_stream, prepared);
    } else {
      hip::LaunchGemm(matrix, type, rows, cols, x, batch, x_stride, y, y_stride,
                      chunk_stream);
    }
  };

  if (m.embed_rows) {
    // The kernel reads the ids on the device, and `tokens` is the caller's host array, so they are
    // staged into the chunk's router workspace first (4 KB, and `LaunchRouterSelect` overwrites it
    // later in every layer anyway). One 4 KB copy against 1 024 launches.
    hipMemcpyAsync(m.brouter_ids, tokens, static_cast<std::size_t>(M) * sizeof(std::int32_t),
                   hipMemcpyHostToDevice, stream);
    hip::LaunchEmbeddingRows(dev(weights.token_embd), RawType(weights.token_embd.type),
                             c.n_vocab, n_embd, m.brouter_ids, static_cast<std::size_t>(M),
                             m.bx, n_embd, stream);
  } else {
    for (int i = 0; i < M; ++i) {
      hip::LaunchEmbeddingRow(dev(weights.token_embd),
                              RawType(weights.token_embd.type), c.n_vocab, n_embd,
                              tokens[i], m.bx + static_cast<std::size_t>(i) * n_embd,
                              stream);
    }
  }
  // Vision rows: the tower's encodings take the place of the marker tokens' embeddings for the
  // positions the caller names, so the whole prompt goes through the chunked pass. One copy into
  // the chunk buffer, ordered against the gather above by the stream.
  if (host_rows != nullptr && host_count > 0) {
    if (host_first + host_count > static_cast<std::size_t>(M)) {
      if (error != nullptr) *error = "engine: image rows fall outside the chunk";
      return false;
    }
    if (hipMemcpyAsync(m.bx + host_first * n_embd, host_rows,
                       host_count * n_embd * sizeof(float), hipMemcpyHostToDevice,
                       stream) != hipSuccess) {
      if (error != nullptr) *error = "engine: cannot upload the image rows";
      return false;
    }
  }

  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    const LayerWeights& layer = weights.layers[il];
    const bool kda = c.IsKda(il);
    // `LING3_CHUNK_DUMP=1` writes the narrow pass's per-row intermediates under a `c_` prefix, for
    // the layer-0 stage comparison; `LING3_CHUNK_DUMP_LAYER=<il>` adds one more layer -- the first
    // one whose residual drifts when the per-layer `xc_<il>.bin` dumps are diffed against
    // `x_<il>_<pos>.bin`. Both the layer and the position are in the file name, so two layers can
    // be compared from one run.
    const char* chunk_dump_layer_env = std::getenv("LING3_CHUNK_DUMP_LAYER");
    const bool chunk_dump_narrow = std::getenv("LING3_CHUNK_DUMP") != nullptr && M <= 2;
    const bool dump_block =
        chunk_dump_narrow &&
        (il == 0 || (chunk_dump_layer_env != nullptr &&
                     static_cast<std::uint32_t>(std::atoi(chunk_dump_layer_env)) == il));
    auto dump_stage = [&](const char* name, const float* device, std::size_t count) {
      hipStreamSynchronize(stream);
      std::vector<float> host(count);
      hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost);
      char path[96];
      std::snprintf(path, sizeof(path), "/work/c_%s_%u_%u.bin", name, il, start_position);
      if (FILE* file = std::fopen(path, "wb")) {
        std::fwrite(host.data(), sizeof(float), host.size(), file);
        std::fclose(file);
      }
    };
    hip::LaunchRmsNorm(m.bx, static_cast<const float*>(dev(layer.attn_norm)), m.bh, M,
                       n_embd, eps, stream);
    if (il == 0 && chunk_dump_narrow) {
      hipStreamSynchronize(stream);
      std::vector<float> host(n_embd);
      hipMemcpy(host.data(), m.bh, n_embd * sizeof(float), hipMemcpyDeviceToHost);
      char path[96];
      std::snprintf(path, sizeof(path), "/work/c_hn_%u.bin", start_position);
      if (FILE* file = std::fopen(path, "wb")) {
        std::fwrite(host.data(), sizeof(float), host.size(), file);
        std::fclose(file);
      }
    }
    // One quantisation for every projection of this norm (Q/K/V here, the KDA f_a/beta/g_a
    // or the MLA gate below); `m.bh` is not written again until the next layer's norm.
    const hip::PreparedActivations attn_prep =
        kda ? PrepareNorm(m.bh, M, {Storage(layer.kda_q.type), Storage(layer.kda_k.type),
                                    Storage(layer.kda_v.type), Storage(layer.kda_f_a.type),
                                    Storage(layer.kda_beta.type),
                                    Storage(layer.kda_g_a.type)})
            : PrepareNorm(m.bh, M, {Storage(layer.mla_q.type),
                                    Storage(layer.mla_kv_a.type),
                                    Storage(layer.mla_gate.type)});
    if (kda) {
      Gemm(dev(layer.kda_q), Storage(layer.kda_q.type), kda_inner, n_embd,
           m.bh, M, n_embd, m.bq, kda_inner, stream, attn_prep);
      Gemm(dev(layer.kda_k), Storage(layer.kda_k.type), kda_inner, n_embd,
           m.bh, M, n_embd, m.bk, kda_inner, stream, attn_prep);
      Gemm(dev(layer.kda_v), Storage(layer.kda_v.type), kda_inner, n_embd,
           m.bh, M, n_embd, m.bv, kda_inner, stream, attn_prep);
    } else {
      Gemm(dev(layer.mla_q), Storage(layer.mla_q.type), q_dim, n_embd, m.bh,
           M, n_embd, m.bq, q_dim, stream, attn_prep);
      Gemm(dev(layer.mla_kv_a), Storage(layer.mla_kv_a.type), kv_row, n_embd,
           m.bh, M, n_embd, m.bk, kv_row, stream, attn_prep);
    }

    // Batched KDA: one delta-rule launch per chunk so the recurrent state stays resident across
    // rows. Opt-in until measured; the per-row maths is identical.
    // Default: batched (measured +9 % at pp2048 and byte-identical to the per-row path).
    // LING3_KDA_ROW=1 forces the old per-row path for comparison.
    const bool kda_batched = kda && std::getenv("LING3_KDA_ROW") == nullptr;
    if (kda_batched) {
      // The gate, beta and output-gate projections are per chunk, not per row: as per-row GEMVs
      // they re-read ~41 MB of weights for every row (about 92 GB per 32-token chunk), which is
      // what actually limited prefill. One GEMM each reads them once.
      Gemm(dev(layer.kda_f_a), Storage(layer.kda_f_a.type), kda_inner, n_embd,
           m.bh, M, n_embd, m.kchg_gate, kda_inner, stream, attn_prep);
      Gemm(dev(layer.kda_beta), Storage(layer.kda_beta.type), heads, n_embd,
           m.bh, M, n_embd, m.kchg_beta, heads, stream, attn_prep);
      Gemm(dev(layer.kda_g_a), Storage(layer.kda_g_a.type), kda_inner, n_embd,
           m.bh, M, n_embd, m.kchg_ga, kda_inner, stream, attn_prep);
      // The conv, SiLU, L2 norm, gate and beta sigmoid are the same per-row maths over
      // contiguous row-major buffers, so each one is one launch for the chunk: the
      // per-row loop was 10 launches of a few thousand elements per row (0.85 s of the
      // 2420-row pass, essentially all launch overhead). Same per-row fp32 order.
      const std::size_t rows = static_cast<std::size_t>(M);
      hip::LaunchConv1dRows(m.bq, static_cast<const float*>(dev(layer.kda_conv_q)),
                            m.conv_state[il], kda_inner, rows, kda_inner, 0, m.kchg_q,
                            kda_inner, stream, m.conv_silu);
      hip::LaunchConv1dRows(m.bk, static_cast<const float*>(dev(layer.kda_conv_k)),
                            m.conv_state[il], kda_inner, rows, kda_inner, 1, m.kchg_k,
                            kda_inner, stream, m.conv_silu);
      hip::LaunchConv1dRows(m.bv, static_cast<const float*>(dev(layer.kda_conv_v)),
                            m.conv_state[il], kda_inner, rows, kda_inner, 2, m.kchg_v,
                            kda_inner, stream, m.conv_silu);
      if (!m.conv_silu) {
        hip::LaunchSilu(m.kchg_q, m.kchg_q, rows * kda_inner, stream);
        hip::LaunchSilu(m.kchg_k, m.kchg_k, rows * kda_inner, stream);
        hip::LaunchSilu(m.kchg_v, m.kchg_v, rows * kda_inner, stream);
      }
      // `LING3_CHUNK_DUMP=1` writes the narrow pass's per-row intermediates under a `c_` prefix and
      // the token path's own under a `t_` prefix (`LING3_DUMP` cannot be used for this: it forces
      // the six-launch conv for layer 0, which perturbs the run it is meant to observe). One
      // `LING3_VERIFY_STATE_CHECK` run then produces both sides for the same position and rows.
      const bool narrow_dump = dump_block;
      auto dump_row = [&](const char* name, const float* device, std::size_t count) {
        if (narrow_dump) {
          dump_stage(name, device, count);
        }
      };
      if (narrow_dump) {
        dump_row("convq", m.kchg_q, kda_inner);
        dump_row("convv", m.kchg_v, kda_inner);
      }
      hip::LaunchL2NormRows(m.kchg_q, m.kchg_q, heads, kda_dim, rows, kda_inner, eps,
                            stream);
      hip::LaunchL2NormRows(m.kchg_k, m.kchg_k, heads, kda_dim, rows, kda_inner, eps,
                            stream);
      if (narrow_dump) {
        dump_row("qn", m.kchg_q, kda_inner);
      }
      hip::LaunchKdaGateRows(m.kchg_gate, static_cast<const float*>(dev(layer.kda_dt)),
                             static_cast<const float*>(dev(layer.kda_a)), m.kchg_gate, rows,
                             kda_inner, kda_dim, c.kda_gate_lower_bound, stream);
      hip::LaunchSigmoid(m.kchg_beta, m.kchg_beta, rows * heads, stream);
      if (narrow_dump) {
        dump_row("gate", m.kchg_gate, kda_inner);
        dump_row("beta", m.kchg_beta, heads);
      }
      // Chunked delta rule (sub-chunks of 16 rows, UT transform, matmuls over the state)
      // by default: 11x on the stage standalone (`tools/kda_bench.hip`), pp2048 170 ->
      // 219 tok/s, golden 4/4, decode unchanged. LING3_KDA_CHUNKWISE=0 restores the
      // row-sequential kernel.
      const char* kda_chunkwise_env = std::getenv("LING3_KDA_CHUNKWISE");
      const bool kda_chunkwise =
          kda_dim == 128 &&
          !(kda_chunkwise_env != nullptr && kda_chunkwise_env[0] == '0');
      // One or two rows (the speculative verification): the chunkwise delta rule is not
      // bit-identical to the row-sequential one (2026-12-04: with every input to it matching to
      // the bit, its output still differs by 3.7e-09), and the state this pass leaves behind is
      // what the caller keeps. So a narrow batch runs the token path's own delta kernel per row.
      const bool narrow_delta = M <= 2 && m.verify_pair;
      if (narrow_delta) {
        for (int row = 0; row < M; ++row) {
          const std::size_t offset = static_cast<std::size_t>(row) * kda_inner;
          const std::size_t beta_offset = static_cast<std::size_t>(row) * heads;
          if (m.delta_wide) {
            hip::LaunchDeltaRuleStepWide(m.kchg_q + offset, m.kchg_k + offset,
                                         m.kchg_v + offset, m.kchg_gate + offset,
                                         m.kchg_beta + beta_offset, m.delta_state[il],
                                         m.kchg_out + offset, heads, kda_dim, stream);
          } else {
            hip::LaunchDeltaRuleStep(m.kchg_q + offset, m.kchg_k + offset,
                                     m.kchg_v + offset, m.kchg_gate + offset,
                                     m.kchg_beta + beta_offset, m.delta_state[il],
                                     m.kchg_out + offset, heads, kda_dim, stream, nullptr);
          }
        }
      } else if (kda_chunkwise) {
        hip::LaunchDeltaRuleChunkwise(m.kchg_q, m.kchg_k, m.kchg_v, m.kchg_gate,
                                      m.kchg_beta, m.delta_state[il], m.kchg_out, heads,
                                      kda_dim, static_cast<std::size_t>(M), kda_inner,
                                      kda_inner, kda_inner, stream);
      } else {
        hip::LaunchDeltaRuleChunk(m.kchg_q, m.kchg_k, m.kchg_v, m.kchg_gate, m.kchg_beta,
                                  m.delta_state[il], m.kchg_out, heads, kda_dim,
                                  static_cast<std::size_t>(M), kda_inner, kda_inner,
                                  kda_inner, stream);
      }
      // Same maths as the per-row loop, but two launches for the whole chunk: the output-gate
      // normalisation is per head, so it is a (rows x heads) batch, and the sigmoid gate is
      // elementwise over all rows. The copy into `bgated` goes away with it.
      if (narrow_dump) {
        dump_row("delta", m.kchg_out, kda_inner);
      }
      if (M <= 2 && m.verify_pair) {
        // The token path folds the output-gate norm, the sigmoid multiply and the activation
        // quantisation into one kernel (`LaunchRmsNormMulSigmoidQuant32`); the batched form here
        // is a norm launch and a multiply launch. The two are not bit-identical (2026-12-04: the
        // epilogue's output differs by 0.21 with every input to it matching), so a narrow batch
        // runs the token path's kernel per row. The out projection below re-quantises the same
        // floats, which is the value the fused kernel would have produced.
        for (int row = 0; row < M; ++row) {
          const std::size_t offset = static_cast<std::size_t>(row) * kda_inner;
          hip::LaunchRmsNormMulSigmoidQuant32(
              m.kchg_out + offset, static_cast<const float*>(dev(layer.kda_o_norm)),
              m.kchg_ga + offset, m.bgated + offset, m.act_values, m.act_scales32, heads,
              kda_dim, eps, stream);
        }
      } else {
        hip::LaunchRmsNorm(m.kchg_out, static_cast<const float*>(dev(layer.kda_o_norm)),
                           m.bgated, static_cast<std::size_t>(M) * heads, kda_dim, eps,
                           stream);
      }
      if (narrow_dump) {
        dump_row("epi_norm", m.bgated, kda_inner);
      }
      if (narrow_dump) {
        dump_row("epi_gate", m.kchg_ga, kda_inner);
      }
      if (!(M <= 2 && m.verify_pair)) {
        hip::LaunchMulSigmoid(m.bgated, m.kchg_ga, static_cast<std::size_t>(M) * kda_inner,
                              stream);
      }
      if (narrow_dump) {
        dump_row("epi", m.bgated, kda_inner);
      }
    }

    // Batched MLA attention (`LING3_MLA_BATCH=1`): one launch per stage for the whole chunk
    // instead of twelve per row, with the causal mask carried by each row's own position.
    // Every stage keeps the per-row path's arithmetic and reduction order, including the
    // softmax tree (`LaunchMlaChunkAttend`), so the result is expected to be identical.
    // Batched by default: bit-identical to the per-row attention (operator suite
    // "mla chunk attention/absorb rows bit-identical 0"), golden 4/4, and 1.79x on
    // the stage. LING3_MLA_BATCH=0 restores the per-row path.
    const char* mla_env = std::getenv("LING3_MLA_BATCH");
    // A narrow batch (the speculative verification's two rows) runs the token path's per-row MLA
    // instead of the tiled/fp16 chunk attention: the chunk form puts `Q.K^T`, `P.V` and the value
    // absorb on fp16 matrix cores, which rounds its operands, so the state a two-row pass left
    // behind was not two token steps' (layer 5, the first MLA block, drifted by 1.6e-04 per
    // element -- the stage dumps named it). Everything else in this pass was already the token
    // path's arithmetic.
    const bool narrow_mla = M <= 2 && m.verify_pair;
    const bool mla_batched =
        !kda && M > 1 && !narrow_mla && !(mla_env != nullptr && mla_env[0] == '0');
    if (mla_timing && !kda) {
      hipEventRecord(m.mla_start, stream);
    }
    if (mla_batched) {
      const std::size_t rows = static_cast<std::size_t>(M);
      // Normalise the 512 latent values of every kv_a row in place (the rows are 576 wide
      // because the rope dims follow them), rotate those rope dims for the row's own
      // position, then append all rows: the cache rows are independent, so one ordered
      // launch is all the ordering the append needs.
      hip::LaunchRmsNormRows(m.bk, kv_row,
                             static_cast<const float*>(dev(layer.mla_kv_a_norm)), m.bk,
                             kv_row, rows, latent, eps, stream);
      hip::LaunchSplitQRows(m.bq, m.bq_nope, m.bq_rope, rows, heads, c.NopeDim(), c.n_rot,
                            q_dim, stream);
      hip::LaunchRopeRows(m.bq_rope, rows, heads, c.n_rot, c.n_rot, start_position,
                          c.rope_freq_base, m.rope_neox, stream);
      hip::LaunchRopeRows(m.bk + latent, rows, 1, kv_row, c.n_rot, start_position,
                          c.rope_freq_base, m.rope_neox, stream);
      hip::LaunchMlaAppendRows(m.bk, kv_row, m.bk + latent, kv_row, m.mla_cache[il],
                               start_position, rows, latent, c.n_rot, stream);
      // The gate is a projection like the others, so it is a chunk GEMM: for F32 and Q8_0
      // storage `LaunchGemm` runs the GEMV's own dot, so its values match the per-row path.
      Gemm(dev(layer.mla_gate), Storage(layer.mla_gate.type), heads, n_embd,
           m.bh, M, n_embd, m.bmla_gate, heads, stream, attn_prep);
      // Tiled attention by default: one block per (head, 16 query rows) walks key tiles
      // over the cache with an online softmax, absorbing the query first, so
      // `LaunchMlaAbsorbQRows` disappears and the cache is read 16x less often.
      // 3.03x on the stage; golden 4/4; decode unchanged. Same fp32 maths in a different
      // order, so it agrees to fp32 noise rather than bit for bit.
      // LING3_MLA_TILED=0 restores the per-row path.
      const char* mla_tiled_env = std::getenv("LING3_MLA_TILED");
      const bool mla_tiled =
          !(mla_tiled_env != nullptr && mla_tiled_env[0] == '0');
      // 32-query block (default): 512 threads as two 16-row query groups scoring the same
      // 16-key LDS tile, so a cache tile is fetched once per 32 queries instead of once per
      // 16 -- 1.67x on the stage (973 -> 582 ms/pass), bit-identical to the 16-row block.
      // LING3_MLA_TILED32=0 restores the 16-row block.
      const char* mla_tiled32_env = std::getenv("LING3_MLA_TILED32");
      const bool mla_tiled32 =
          mla_tiled && !(mla_tiled32_env != nullptr && mla_tiled32_env[0] == '0');
      // Key-tile staging in 128-bit loads (`LING3_MLA_STAGE4=0` restores the scalar one):
      // 512 threads cover the 16 x 576 tile in 4.5 float4 reads each instead of 18 scalar
      // ones. The staged LDS layout and every value in it are unchanged, so the output is
      // bit-identical.
      const char* mla_stage4_env = std::getenv("LING3_MLA_STAGE4");
      const bool mla_stage4 = !(mla_stage4_env != nullptr && mla_stage4_env[0] == '0');
      // fp16 matrix-core attention (default): the same 32-query block with `Q.K^T`, `P.V`
      // and the value absorb on `v_wmma_f32_16x16x16_f16`, fp16 operand tiles in LDS and
      // the online-softmax state in fp32. 1.39x on the stage (13.41 -> 9.66 ms per layer at
      // cache 2420, tools/mla_bench.hip), pp2048 668.3 -> 696.3 tok/s, decode unchanged (the
      // decode path is per-row, M == 1). LING3_MLA_F16=0 restores the fp32 tiled block.
      const char* mla_f16_env = std::getenv("LING3_MLA_F16");
      const bool mla_f16 =
          mla_tiled32 && !(mla_f16_env != nullptr && mla_f16_env[0] == '0');
      if (mla_f16) {
        hip::LaunchMlaF16Attend(m.bq_nope, m.bq_rope, m.k_absorb[il], m.mla_cache[il],
                                m.v_absorb[il], m.bmla_gate, rows, heads, start_position,
                                start_position + rows, m.bgated, v_dim, heads, stream);
      } else if (mla_tiled32) {
        hip::LaunchMlaTiled32Attend(m.bq_nope, m.bq_rope, m.k_absorb[il], m.mla_cache[il],
                                    m.v_absorb[il], m.bmla_gate, rows, heads,
                                    start_position, start_position + rows, m.bgated, v_dim,
                                    heads, mla_stage4, stream);
      } else if (mla_tiled) {
        hip::LaunchMlaTiledAttend(m.bq_nope, m.bq_rope, m.k_absorb[il], m.mla_cache[il],
                                  m.v_absorb[il], m.bmla_gate, rows, heads, start_position,
                                  start_position + rows, m.bgated, v_dim, heads, stream);
      } else {
        hip::LaunchMlaAbsorbQRows(m.bq_nope, m.k_absorb[il], m.bq_abs, rows, heads, stream);
        // Writes the layer's `bgated` rows directly, which is where the per-row path's
        // `mla_out` copy put them.
        hip::LaunchMlaChunkAttend(m.bq_abs, m.bq_rope, m.mla_cache[il], m.v_absorb[il],
                                  m.bmla_gate, rows, heads, start_position, m.bgated,
                                  v_dim, heads, stream);
      }
    }

    for (int i = 0; i < M; ++i) {
      const std::size_t row = static_cast<std::size_t>(i) * n_embd;
      const std::uint32_t position = start_position + static_cast<std::uint32_t>(i);
      if (kda_batched || mla_batched) {
        continue;
      }
      if (kda) {
        const float* q_row = m.bq + static_cast<std::size_t>(i) * kda_inner;
        const float* k_row = m.bk + static_cast<std::size_t>(i) * kda_inner;
        const float* v_row = m.bv + static_cast<std::size_t>(i) * kda_inner;
        hip::LaunchConv1dStep(q_row, static_cast<const float*>(dev(layer.kda_conv_q)),
                              m.conv_state[il], kda_inner, 0, m.cq, stream);
        hip::LaunchSilu(m.cq, m.cq, kda_inner, stream);
        hip::LaunchConv1dStep(k_row, static_cast<const float*>(dev(layer.kda_conv_k)),
                              m.conv_state[il], kda_inner, 1, m.ck, stream);
        hip::LaunchSilu(m.ck, m.ck, kda_inner, stream);
        hip::LaunchConv1dStep(v_row, static_cast<const float*>(dev(layer.kda_conv_v)),
                              m.conv_state[il], kda_inner, 2, m.cv, stream);
        hip::LaunchSilu(m.cv, m.cv, kda_inner, stream);
        hip::LaunchGemv(dev(layer.kda_f_a), Storage(layer.kda_f_a.type), kda_inner,
                        n_embd, m.bh + row, m.gate_pre, stream);
        hip::LaunchKdaGate(m.gate_pre, static_cast<const float*>(dev(layer.kda_dt)),
                           static_cast<const float*>(dev(layer.kda_a)), m.kda_gate,
                           kda_inner, kda_dim, c.kda_gate_lower_bound, stream);
        hip::LaunchGemv(dev(layer.kda_beta), Storage(layer.kda_beta.type), heads, n_embd,
                        m.bh + row, m.beta_pre, stream);
        hip::LaunchSigmoid(m.beta_pre, m.beta, heads, stream);
        hip::LaunchL2Norm(m.cq, m.qn, heads, kda_dim, eps, stream);
        hip::LaunchL2Norm(m.ck, m.kn, heads, kda_dim, eps, stream);
      if (il == 1) {
        if (const char* tag = std::getenv("LING3_STATE_TAG")) {
          char itag[32];
          std::snprintf(itag, sizeof(itag), "%s_r%u", tag, position);
          DumpKdaInputs(itag, m.qn, m.kn, m.cv, m.kda_gate, m.beta, kda_inner, heads,
                        stream);
          // The post-norm hidden this row's q/k/v/gate/beta all derive from.
          char hpath[96];
          std::snprintf(hpath, sizeof(hpath), "/work/hid_%s.bin", itag);
          hipStreamSynchronize(stream);
          std::vector<float> hidden(n_embd);
          hipMemcpy(hidden.data(),
                    m.bh + static_cast<std::size_t>(position - start_position) * n_embd,
                    n_embd * sizeof(float), hipMemcpyDeviceToHost);
          if (FILE* file = std::fopen(hpath, "wb")) {
            std::fwrite(hidden.data(), sizeof(float), hidden.size(), file);
            std::fclose(file);
          }
          // Every row, so the first drifting row can be named instead of bracketed.
          char when[16];
          std::snprintf(when, sizeof(when), "r%u", position);
          DumpState(tag, when, m.conv_state[il], m.delta_state[il],
                    9 * static_cast<std::size_t>(kda_inner),
                    static_cast<std::size_t>(heads) * kda_dim * kda_dim, stream);
        }
      }
      if (m.delta_wide) {
        hip::LaunchDeltaRuleStepWide(m.qn, m.kn, m.cv, m.kda_gate, m.beta,
                                     m.delta_state[il], m.cq, heads, kda_dim, stream);
      } else {
        hip::LaunchDeltaRuleStep(m.qn, m.kn, m.cv, m.kda_gate, m.beta,
                                 m.delta_state[il], m.cq, heads, kda_dim, stream);
      }
      hip::LaunchRmsNorm(m.cq, static_cast<const float*>(dev(layer.kda_o_norm)), m.qn,
                           heads, kda_dim, eps, stream);
        hip::LaunchGemv(dev(layer.kda_g_a), Storage(layer.kda_g_a.type), kda_inner,
                        n_embd, m.bh + row, m.gate_pre, stream);
        hip::LaunchMulSigmoid(m.qn, m.gate_pre, kda_inner, stream);
        hipMemcpyAsync(m.bgated + static_cast<std::size_t>(i) * kda_inner, m.qn,
                       kda_inner * sizeof(float), hipMemcpyDeviceToDevice, stream);
      } else {
        const float* q_row = m.bq + static_cast<std::size_t>(i) * q_dim;
        float* kv_ptr = m.bk + static_cast<std::size_t>(i) * kv_row;
        hip::LaunchSplitQ(q_row, m.qn, m.q_pe, heads, c.NopeDim(), c.n_rot, stream);
        hip::LaunchRmsNorm(kv_ptr, static_cast<const float*>(dev(layer.mla_kv_a_norm)),
                           m.latent, 1, latent, eps, stream);
        hip::LaunchRope(m.q_pe, heads, c.n_rot, c.n_rot, position, c.rope_freq_base,
                        m.rope_neox, stream);
        hip::LaunchRope(kv_ptr + latent, 1, c.n_rot, c.n_rot, position,
                        c.rope_freq_base, m.rope_neox, stream);
        hip::LaunchMlaAppend(m.latent, kv_ptr + latent, m.mla_cache[il], position, latent,
                             c.n_rot, stream);
        hip::LaunchGemv(dev(layer.mla_gate), Storage(layer.mla_gate.type), heads, n_embd,
                        m.bh + row, m.beta_pre, stream);
        hip::LaunchMlaAbsorbQ(m.qn, m.k_absorb[il], m.q_abs, heads, stream);
        hip::LaunchMlaScores(m.q_abs, m.q_pe, m.mla_cache[il], heads, position + 1,
                             m.scores, stream);
        hip::LaunchMlaSoftmax(m.scores, heads, position + 1, stream);
        // The same latent-sum form the token path runs (`LING3_MLA_SPLITK`), so a verification
        // pass leaves the state a token step leaves; the two forms differ by fp32 tile order.
        if (m.mla_splitk && m.mla_partials != nullptr) {
          hip::LaunchMlaSplitKLatent(m.scores, m.mla_cache[il], heads, position + 1,
                                     hip::MlaSplitKTileFor(position + 1), m.mla_partials,
                                     m.latent, stream);
        } else {
          hip::LaunchMlaLatentSum(m.scores, m.mla_cache[il], heads, position + 1, m.latent,
                                  stream);
        }
        hip::LaunchMlaValueAbsorb(m.latent, m.v_absorb[il], m.beta_pre, m.mla_out, heads,
                                  stream);
        hipMemcpyAsync(m.bgated + static_cast<std::size_t>(i) * v_dim, m.mla_out,
                       v_dim * sizeof(float), hipMemcpyDeviceToDevice, stream);
      }
    }

    if (mla_timing && !kda) {
      hipEventRecord(m.mla_stop, stream);
      hipEventSynchronize(m.mla_stop);
      float elapsed = 0.0f;
      hipEventElapsedTime(&elapsed, m.mla_start, m.mla_stop);
      chunk_mla_ms += elapsed;
    }

    const Tensor& out_weight = kda ? layer.kda_out : layer.mla_out;
    const std::size_t inner = kda ? kda_inner : v_dim;
    Gemm(dev(out_weight), Storage(out_weight.type), n_embd, inner, m.bgated,
         M, inner, m.battn, n_embd, stream);
    if (std::getenv("LING3_DUMP_BLOCKS") != nullptr) {
      // Attention contribution of the chunk's last row: the same quantity the per-token
      // path writes to attn_<block>_<position>.bin, so attention and FFN can be separated.
      std::vector<float> row(n_embd);
      hipStreamSynchronize(stream);
      hipMemcpy(row.data(), m.battn + static_cast<std::size_t>(M - 1) * n_embd,
                n_embd * sizeof(float), hipMemcpyDeviceToHost);
      char path[64];
      std::snprintf(path, sizeof(path), "/work/xca_%u.bin", il);
      FILE* file = std::fopen(path, "wb");
      if (file != nullptr) {
        std::fwrite(row.data(), sizeof(float), n_embd, file);
        std::fclose(file);
      }
    }
    // One add for the whole chunk: both buffers are contiguous, so the per-token loop was
    // 32 launches of a 2 560-element axpy where one launch does all of them.
    if (dump_block) {
      for (const auto& item : {std::pair<const char*, const float*>{"attn", m.battn},
                               std::pair<const char*, const float*>{"preaxpy", m.bx}}) {
        dump_stage(item.first, item.second, static_cast<std::size_t>(M) * n_embd);
      }
    }
    hip::LaunchAxpy(m.bx, m.battn, 1.0f, static_cast<std::size_t>(M) * n_embd, stream);
    if (stop_after_block >= 0 && static_cast<std::int32_t>(il) == stop_after_block) {
      hipStreamSynchronize(stream);
      return true;
    }
    hip::LaunchRmsNorm(m.bx, static_cast<const float*>(dev(layer.ffn_norm)), m.bffnh, M,
                       n_embd, eps, stream);
    // Same for the feed-forward norm: gate and up (or the router and the shared expert's
    // gate/up) read one quantisation of it.
    const hip::PreparedActivations ffn_prep =
        layer.dense ? PrepareNorm(m.bffnh, M, {Storage(layer.ffn_gate.type),
                                               Storage(layer.ffn_up.type)})
                    : PrepareNorm(m.bffnh, M, {Storage(layer.gate_inp.type),
                                               Storage(layer.gate_shexp.type),
                                               Storage(layer.up_shexp.type)});
    if (layer.dense) {
      Gemm(dev(layer.ffn_gate), Storage(layer.ffn_gate.type), c.n_ff, n_embd,
           m.bffnh, M, n_embd, m.bffa, c.n_ff, stream, ffn_prep);
      Gemm(dev(layer.ffn_up), Storage(layer.ffn_up.type), c.n_ff, n_embd,
           m.bffnh, M, n_embd, m.bffb, c.n_ff, stream, ffn_prep);
      hip::LaunchSilu(m.bffa, m.bffa, M * c.n_ff, stream);
      hip::LaunchMulInto(m.bffa, m.bffb, m.bffa, M * c.n_ff, stream);
      Gemm(dev(layer.ffn_down), Storage(layer.ffn_down.type), n_embd, c.n_ff,
           m.bffa, M, c.n_ff, m.bffout, n_embd, stream);
      hip::LaunchAxpy(m.bx, m.bffout, 1.0f, static_cast<std::size_t>(M) * n_embd, stream);
    } else {
      // One router GEMM for the whole chunk instead of a GEMV and a copy per token: the
      // projections for the chunk are already batched, and the router was the last per-token
      // step here.
      Gemm(dev(layer.gate_inp), Storage(layer.gate_inp.type), c.n_expert, n_embd,
           m.bffnh, M, n_embd, m.moe_logits_batch,
           static_cast<std::size_t>(c.n_expert), stream, ffn_prep);
      // One routing launch for the whole chunk (one block per row); the gather stays per row.
      hip::LaunchRouterSelect(m.moe_logits_batch,
                              static_cast<const float*>(dev(layer.exp_probs_b)),
                              c.n_expert, c.n_group, c.n_group_used, c.n_expert_used,
                              c.expert_weights_scale, m.brouter_ids, m.brouter_w,
                              static_cast<std::size_t>(M), c.n_expert, stream);
      if (dump_block && !layer.dense) {
        // The chunk's router ids/weights and its post-FFN norm, the two stages the token path
        // dumps as `moeids_<il>_<pos>.bin`/`moew_<il>_<pos>.bin` and `ffnh_<il>_<pos>.bin`.
        dump_stage("ids", reinterpret_cast<const float*>(m.brouter_ids),
                   static_cast<std::size_t>(M) * c.n_expert_used);
        dump_stage("mw", m.brouter_w, static_cast<std::size_t>(M) * c.n_expert_used);
        dump_stage("ffnh", m.bffnh, static_cast<std::size_t>(M) * n_embd);
      }
      // Grouped expert read: one launch per weight matrix over the chunk, with the
      // (expert, token) buckets built and read on the device. Opt-in: it is 1.5x on
      // prefill but did not reach the 3x the schedule was expected to buy, so the
      // per-row loop stays the default (notes/prefill-design.md). The grouped path is
      // bit-identical to it (same integer dots, same combine order).
      if (moe_timing) {
        hipEventRecord(m.moe_start, stream);
      }
      // Grouped by default: bit-identical to the per-row gather (operator suite worst
      // diff 0), golden 4/4 with and without the knob, 1.53x on pp2048.
      // LING3_GROUPED_MOE=0 restores the per-row loop.
      //
      // A narrow batch (the speculative verification's two rows) takes the per-row gather: its
      // grid spans all sixteen slots times the output columns, while the grouped form launches
      // one tiny grid per (expert, pair) bucket, so eight slots over 1-2-row buckets is 39-41 ms
      // for the pass against the per-row path's 24-25 ms (measured 2026-12-05). The two forms are
      // bit-identical, and the per-row one is the token path's own kernel, so this is also the
      // form whose state comparison is exact by construction.
      const char* grouped_env = std::getenv("LING3_GROUPED_MOE");
      const bool narrow_gather = M <= 2 && m.verify_pair;
      bool grouped =
          M > 1 && !narrow_gather && !(grouped_env != nullptr && grouped_env[0] == '0');
      if (grouped) {
        const hip::MoeGroupedWorkspace work{
            m.bcounts,       m.bcursor,        m.boffsets,
            m.bslots,        m.bpair_gate,     m.bpair_up,
            m.bpair_down,    m.bchunk_q8,      m.bchunk_scale,
            m.bchunk_sums,   m.bpair_q8,       m.bpair_scale,
            m.bpair_sums,    m.bchunk_q8_32,   m.bchunk_scale32,
            m.bpair_q8_32,   m.bpair_scale32};
        // Tiled WMMA int8 expert GEMM: up and down take the whole bucket schedule
        // through the 16x16x16 matrix cores, the Q4_K gate only its buckets at or
        // above the measured 6-row crossover. Not bit-identical to the prepared dot
        // (integer accumulation order): operator grouped case 3.1e-2 abs / 1.2e-4 rel,
        // golden 4/4, decode unchanged, pp2048 71.8 -> 93.9-95.6 tok/s.
        // LING3_WMMA_MOE=0 restores the prepared dot.
        //
        // A narrow batch (the speculative verification's two rows) takes the prepared dot even
        // when the WMMA bucket GEMM is on: the matrix-core form's integer accumulation order is
        // not the prepared dot's, so a bucket that holds both rows would leave a residual that
        // differs from two token steps by an ULP. Everything else in this pass runs the token
        // path's own arithmetic, so this is the last stage that has to as well.
        const char* wmma_env = std::getenv("LING3_WMMA_MOE");
        const bool narrow_moe = M <= 2 && m.verify_pair;
        const auto launch_grouped =
            (!narrow_moe && (wmma_env == nullptr || wmma_env[0] != '0'))
                ? &hip::LaunchMoeGatherGroupedWmma
                : &hip::LaunchMoeGatherGrouped;
        grouped = launch_grouped(
            dev(layer.gate_exps), Storage(layer.gate_exps.type),
            dev(layer.up_exps), Storage(layer.up_exps.type),
            dev(layer.down_exps), Storage(layer.down_exps.type), n_embd,
            c.n_ff_exp, m.bffnh, static_cast<std::size_t>(M), c.n_expert_used,
            m.brouter_ids, m.brouter_w, c.n_expert, work, m.bx, stream);
      }
      if (!grouped) {
        for (int i = 0; i < M; ++i) {
          const std::size_t row = static_cast<std::size_t>(i) * n_embd;
          const std::size_t slot = static_cast<std::size_t>(i) * c.n_expert_used;
          hip::LaunchMoeGather(dev(layer.gate_exps), Storage(layer.gate_exps.type),
                               dev(layer.up_exps), Storage(layer.up_exps.type),
                               dev(layer.down_exps), Storage(layer.down_exps.type),
                               n_embd, c.n_ff_exp, m.bffnh + row,
                               m.brouter_ids + slot, m.brouter_w + slot,
                               c.n_expert_used, m.bx + row, m.expert_gate,
                               m.expert_up, m.expert_down, m.moe_q8, m.moe_scale,
                               m.moe_sums, m.moe_x32, m.moe_x32_scale, m.moe_pair32,
                               m.moe_pair32_scale, m.moe_pair_rint,
                               m.moe_pair_rint_scale, stream);
        }
      }
      if (moe_timing) {
        hipEventRecord(m.moe_stop, stream);
        hipEventSynchronize(m.moe_stop);
        float elapsed = 0.0f;
        hipEventElapsedTime(&elapsed, m.moe_start, m.moe_stop);
        chunk_moe_ms += elapsed;
      }
      if (dump_block) {
        dump_stage("moe", m.bx, static_cast<std::size_t>(M) * n_embd);
      }
      Gemm(dev(layer.gate_shexp), Storage(layer.gate_shexp.type),
           c.n_ff_shexp, n_embd, m.bffnh, M, n_embd, m.bffa, c.n_ff_shexp,
           stream, ffn_prep);
      Gemm(dev(layer.up_shexp), Storage(layer.up_shexp.type), c.n_ff_shexp,
           n_embd, m.bffnh, M, n_embd, m.bffb, c.n_ff_shexp, stream, ffn_prep);
      hip::LaunchSilu(m.bffa, m.bffa, M * c.n_ff_shexp, stream);
      hip::LaunchMulInto(m.bffa, m.bffb, m.bffa, M * c.n_ff_shexp, stream);
      Gemm(dev(layer.down_shexp), Storage(layer.down_shexp.type), n_embd,
           c.n_ff_shexp, m.bffa, M, c.n_ff_shexp, m.bffout, n_embd, stream);
      hip::LaunchAxpy(m.bx, m.bffout, 1.0f, static_cast<std::size_t>(M) * n_embd, stream);
      if (dump_block) {
        dump_stage("shared", m.bx, static_cast<std::size_t>(M) * n_embd);
      }
    }
    if (std::getenv("LING3_DUMP_BLOCKS") != nullptr) {
      // Post-block residual of the chunk's last row: the same quantity the per-token path
      // writes to x_<block>_<position>.bin, so the two paths can be compared directly.
      // (The LING3_CHUNK_BLOCK hook returns before the FFN, so it is not comparable.)
      // Every row of the chunk, so positions can be compared one by one with the
      // per-token path (which writes x_<block>_<position>.bin per position).
      std::vector<float> rows(static_cast<std::size_t>(M) * n_embd);
      hipStreamSynchronize(stream);
      hipMemcpy(rows.data(), m.bx, rows.size() * sizeof(float), hipMemcpyDeviceToHost);
      char path[64];
      std::snprintf(path, sizeof(path), "/work/xc_%u.bin", il);
      FILE* file = std::fopen(path, "wb");
      if (file != nullptr) {
        std::fwrite(rows.data(), sizeof(float), rows.size(), file);
        std::fclose(file);
      }
    }
  }

  if (const char* tag = std::getenv("LING3_STATE_TAG")) {
    // Same dump as the per-token path, so a chunked prefill's recurrent state can be
    // compared with a sequential one at the same position.
    hipStreamSynchronize(stream);
    char path[96];
    std::snprintf(path, sizeof(path), "/work/state_conv_%s.bin", tag);
    if (FILE* file = std::fopen(path, "wb")) {
      std::vector<float> host(9 * static_cast<std::size_t>(kda_inner));
      hipMemcpy(host.data(), m.conv_state[1], host.size() * sizeof(float),
                hipMemcpyDeviceToHost);
      std::fwrite(host.data(), sizeof(float), host.size(), file);
      std::fclose(file);
    }
    std::snprintf(path, sizeof(path), "/work/state_delta_%s.bin", tag);
    if (FILE* file = std::fopen(path, "wb")) {
      std::vector<float> host(static_cast<std::size_t>(heads) * kda_dim * kda_dim);
      hipMemcpy(host.data(), m.delta_state[1], host.size() * sizeof(float),
                hipMemcpyDeviceToHost);
      std::fwrite(host.data(), sizeof(float), host.size(), file);
      std::fclose(file);
    }
  }

  if (m.mtp_warm) {
    // The block-42 rows the token path appends, one per prompt position, with the same
    // `(emb(x_p), hnorm(h_{p-1}))` pairing: row `r` of the chunk carries token `r`'s
    // embedding and the previous row's final hidden state (row 0 takes the carry, which
    // holds the previous pass's last hidden state). Without this a draft's attention sees
    // an empty cache. The hnorm rows are written shifted by one, which is why the hidden
    // staging is normalised into the zip's high halves in two launches.
    hip::LaunchRmsNorm(m.bx, static_cast<const float*>(dev(weights.output_norm)), m.battn,
                       static_cast<std::size_t>(M), n_embd, eps, stream);
    for (int row = 0; row < M; ++row) {
      hip::LaunchEmbeddingRow(dev(weights.token_embd), RawType(weights.token_embd.type),
                              c.n_vocab, n_embd, tokens[row],
                              m.mtp_zip + 2 * static_cast<std::size_t>(row) * n_embd,
                              stream);
    }
    const float* hnorm = static_cast<const float*>(
        dev(weights.layers[c.n_layer].nextn_hnorm));
    hip::LaunchRmsNormRows(m.base_hidden, n_embd, hnorm, m.mtp_zip + n_embd, 2 * n_embd, 1,
                           n_embd, eps, stream);
    if (M > 1) {
      hip::LaunchRmsNormRows(m.battn, n_embd, hnorm, m.mtp_zip + 3 * n_embd, 2 * n_embd,
                             static_cast<std::size_t>(M - 1), n_embd, eps, stream);
    }
    WarmMtpRows(static_cast<std::size_t>(M), start_position, m.bffnh, m.bffout);
  }
  const std::size_t last = static_cast<std::size_t>(M - 1) * n_embd;
  hip::LaunchRmsNorm(m.bx + last, static_cast<const float*>(dev(weights.output_norm)),
                     m.h, 1, n_embd, eps, stream);
  if (m.mtp_warm) {
    hipMemcpyAsync(m.base_hidden, m.h, n_embd * sizeof(float), hipMemcpyDeviceToDevice,
                   stream);
  }
  RunOutputHead();
  if (const hipError_t launch = hipGetLastError(); launch != hipSuccess) {
    if (error != nullptr) {
      *error = std::string("engine: chunked prefill launch failed: ") +
               hipGetErrorString(launch);
    }
    return false;
  }
  const hipError_t status = hipStreamSynchronize(stream);

  if (status != hipSuccess) {
    if (error != nullptr) {
      *error = std::string("engine: chunked prefill failed: ") + hipGetErrorString(status);
    }
    return false;
  }
  if (moe_timing) {
    std::fprintf(stderr, "[moe] rows %d moe_ms %.3f\n", M, chunk_moe_ms);
  }
  if (mla_timing) {
    std::fprintf(stderr, "[mla] rows %d mla_ms %.3f\n", M, chunk_mla_ms);
  }
  if (chunk_timing) {
    const double host_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - chunk_host_start)
                               .count();
    float span_ms = 0.0f;
    hipEventRecord(m.step_stop, stream);
    hipEventSynchronize(m.step_stop);
    hipEventElapsedTime(&span_ms, m.step_start, m.step_stop);
    std::fprintf(stderr,
                 "[chunk] rows %d host_ms %.3f gpu_span_ms %.3f gap_ms %.3f "
                 "(%.2f %% of host)\n",
                 M, host_ms, static_cast<double>(span_ms),
                 host_ms - static_cast<double>(span_ms),
                 100.0 * (host_ms - static_cast<double>(span_ms)) / host_ms);
  }
  return true;
}

void Engine::ReadChunkActivations(std::size_t rows, float* host_rows) {
  hipMemcpy(host_rows, impl_->bx, rows * impl_->config.n_embd * sizeof(float),
            hipMemcpyDeviceToHost);
}

void Engine::WarmMtpRows(std::size_t rows, std::uint32_t position0, float* eh_out,
                         float* normed_out) {
  Impl& m = *impl_;
  const Ling3Config& c = m.config;
  const LayerWeights& layer = m.weights.layers[c.n_layer];  // block 42
  hipStream_t stream = m.queue;
  const std::size_t n_embd = c.n_embd;
  const std::size_t latent = c.n_lora_kv;
  const std::size_t kv_row = latent + c.n_rot;
  auto dev = [&m](const Tensor& tensor) { return m.Dev(tensor); };

  // `enorm` on the embedding half of every zip row; the double stride keeps
  // `[embedding, hidden]`, the order ggml's `concat(e_norm, h_norm)` and `nextn.eh_proj`
  // expect. The callers have already written the `hnorm`ed hidden into the other half.
  hip::LaunchRmsNormRows(m.mtp_zip, 2 * n_embd,
                         static_cast<const float*>(dev(layer.nextn_enorm)), m.mtp_zip,
                         2 * n_embd, rows, n_embd, c.rms_eps, stream);
  if (rows == 1) {
    hip::LaunchGemv(dev(layer.nextn_eh_proj), Storage(layer.nextn_eh_proj.type), n_embd,
                    2 * n_embd, m.mtp_zip, eh_out, stream);
  } else {
    hip::LaunchGemm(dev(layer.nextn_eh_proj), Storage(layer.nextn_eh_proj.type), n_embd,
                    2 * n_embd, m.mtp_zip, rows, 2 * n_embd, eh_out, n_embd, stream);
  }
  hip::LaunchRmsNorm(eh_out, static_cast<const float*>(dev(layer.attn_norm)), normed_out,
                     rows, n_embd, c.rms_eps, stream);
  if (rows == 1) {
    hip::LaunchGemv(dev(layer.mla_kv_a), Storage(layer.mla_kv_a.type), kv_row, n_embd,
                    normed_out, m.bk, stream);
  } else {
    hip::LaunchGemm(dev(layer.mla_kv_a), Storage(layer.mla_kv_a.type), kv_row, n_embd,
                    normed_out, rows, n_embd, m.bk, kv_row, stream);
  }
  hip::LaunchRmsNormRows(m.bk, kv_row,
                         static_cast<const float*>(dev(layer.mla_kv_a_norm)), m.bk,
                         kv_row, rows, latent, c.rms_eps, stream);
  if (m.mtp_dump_active && rows == 1) {
    DumpMtpStage(m.mtp_dump_dir, position0, "kv_norm", m.bk, kv_row * sizeof(float),
                 stream);
  }
  for (std::size_t row = 0; row < rows; ++row) {
    hip::LaunchRope(m.bk + row * kv_row + latent, 1, c.n_rot, c.n_rot,
                    position0 + static_cast<std::uint32_t>(row), c.rope_freq_base,
                    m.rope_neox, stream);
  }
  if (m.mtp_dump_active && rows == 1) {
    DumpMtpStage(m.mtp_dump_dir, position0, "kv_rope", m.bk, kv_row * sizeof(float),
                 stream);
  }
  hip::LaunchMlaAppendRows(m.bk, kv_row, m.bk + latent, kv_row, m.mla_cache[c.n_layer],
                           position0, rows, latent, c.n_rot, stream);
}

bool Engine::ForwardMtp(std::int32_t token, std::uint32_t position,
                        std::string* error) {
  Impl& m = *impl_;
  // `LING3_SPEC_TIMING=1`: what the draft itself costs, beside the verification pass VerifyDrafts
  // reports. A speculative round is draft + verify + rollback, and the plan could only name them.
  const bool mtp_timing = std::getenv("LING3_SPEC_TIMING") != nullptr;
  const auto mtp_now = [] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const double mtp_begin = mtp_now();
  struct MtpTimer {
    bool on;
    double begin;
    std::uint32_t position;
    ~MtpTimer() {
      if (on) {
        std::fprintf(stderr, "[spec] draft at %u: %.2f ms\n", position,
                     (std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count()) -
                         begin);
      }
    }
  } mtp_timer{mtp_timing, mtp_begin, position};
  const Ling3Config& c = m.config;
  const auto& weights = m.weights;
  const LayerWeights& layer = weights.layers[c.n_layer];  // block 42
  hipStream_t stream = m.queue;
  const std::size_t n_embd = c.n_embd;
  const std::size_t heads = c.n_head;
  const std::size_t v_dim = heads * c.n_head_dim_v_mla;
  const float eps = c.rms_eps;
  auto dev = [&m](const Tensor& tensor) { return m.Dev(tensor); };

  // m.h holds the base model's normalised final hidden state for the position before
  // `position`; copy it out because the block's scratch reuses m.h below. The copy goes to
  // m.attn_out and not to the `base_hidden` carry, which the trunk maintains and a rollback
  // restores. The row append and the `eh_proj`/`attn_norm` prologue are shared with the
  // trunk-side warm (WarmMtpRows), so the block's residual input lands in m.x and its
  // normalised form in m.h.
  // `LING3_MTP_DUMP=<dir>`: one file per stage of this call, named by the row's position,
  // for `tools/mtp_reference.py`. The dump drives its own synchronisation, so it cannot
  // change the numbers `State` records (the probe's own stages are unchanged either way).
  const bool dump = !m.mtp_dump_dir.empty();
  auto dump_stage = [&](const char* stage, const void* device, std::size_t bytes) {
    DumpMtpStage(m.mtp_dump_dir, position, stage, device, bytes, stream);
  };
  if (dump) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/mtp_%05u_meta.txt", m.mtp_dump_dir.c_str(),
                  position);
    if (FILE* file = std::fopen(path, "w")) {
      std::fprintf(file,
                   "token %d\nposition %u\nn_embd %zu\nheads %zu\nlatent %zu\n"
                   "n_rot %zu\nkv_row %zu\nn_expert %zu\nn_ff_exp %zu\nn_vocab %zu\n"
                   "eps %.9g\n",
                   token, position, n_embd, heads, static_cast<std::size_t>(c.n_lora_kv),
                   static_cast<std::size_t>(c.n_rot),
                   static_cast<std::size_t>(c.n_lora_kv + c.n_rot),
                   static_cast<std::size_t>(c.n_expert),
                   static_cast<std::size_t>(c.n_ff_exp),
                   static_cast<std::size_t>(c.n_vocab), eps);
      std::fclose(file);
    }
  }

  hipMemcpyAsync(m.attn_out, m.h, n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream);
  hip::LaunchEmbeddingRow(dev(weights.token_embd), RawType(weights.token_embd.type),
                          c.n_vocab, n_embd, token, m.mtp_zip, stream);
  dump_stage("hidden_in", m.attn_out, n_embd * sizeof(float));
  dump_stage("embed", m.mtp_zip, n_embd * sizeof(float));
  hip::LaunchRmsNormRows(m.attn_out, n_embd,
                         static_cast<const float*>(dev(layer.nextn_hnorm)),
                         m.mtp_zip + n_embd, 2 * n_embd, 1, n_embd, eps, stream);
  m.mtp_dump_active = dump;
  WarmMtpRows(1, position, m.x, m.h);
  m.mtp_dump_active = false;
  dump_stage("zip", m.mtp_zip, 2 * n_embd * sizeof(float));
  dump_stage("eh_proj", m.x, n_embd * sizeof(float));
  dump_stage("attn_norm", m.h, n_embd * sizeof(float));

  // Same MLA block as the trunk, on block 42's own weights and cache.
  hip::LaunchGemv(dev(layer.mla_q), Storage(layer.mla_q.type),
                  heads * c.n_head_dim_mla, n_embd, m.h, m.q, stream);
  dump_stage("q", m.q, heads * c.n_head_dim_mla * sizeof(float));
  hip::LaunchSplitQ(m.q, m.qn, m.q_pe, heads, c.NopeDim(), c.n_rot, stream);
  hip::LaunchRope(m.q_pe, heads, c.n_rot, c.n_rot, position, c.rope_freq_base,
                  m.rope_neox, stream);
  hip::LaunchGemv(dev(layer.mla_gate), Storage(layer.mla_gate.type), heads, n_embd,
                  m.h, m.beta_pre, stream);
  hip::LaunchMlaAbsorbQ(m.qn, m.k_absorb[c.n_layer], m.q_abs, heads, stream);
  hip::LaunchMlaScores(m.q_abs, m.q_pe, m.mla_cache[c.n_layer], heads, position + 1,
                       m.scores, stream);
  dump_stage("q_nope", m.qn, heads * c.NopeDim() * sizeof(float));
  dump_stage("q_rope", m.q_pe, heads * c.n_rot * sizeof(float));
  dump_stage("gate_pre", m.beta_pre, heads * sizeof(float));
  dump_stage("q_abs", m.q_abs, heads * c.n_lora_kv * sizeof(float));
  dump_stage("scores", m.scores, heads * (position + 1) * sizeof(float));
  hip::LaunchMlaSoftmax(m.scores, heads, position + 1, stream);
  dump_stage("probs", m.scores, heads * (position + 1) * sizeof(float));
  hip::LaunchMlaLatentSum(m.scores, m.mla_cache[c.n_layer], heads, position + 1,
                          m.latent, stream);
  dump_stage("latent", m.latent, heads * c.n_lora_kv * sizeof(float));
  hip::LaunchMlaValueAbsorb(m.latent, m.v_absorb[c.n_layer], m.beta_pre, m.mla_out,
                            heads, stream);
  dump_stage("mla_out", m.mla_out, v_dim * sizeof(float));
  hip::LaunchGemv(dev(layer.mla_out), Storage(layer.mla_out.type), n_embd, v_dim,
                  m.mla_out, m.attn_out, stream);
  dump_stage("attn_out", m.attn_out, n_embd * sizeof(float));

  hip::LaunchAxpy(m.x, m.attn_out, 1.0f, n_embd, stream);
  // The norm reads the residual in place (see the same change in ForwardFromEmbedded).
  hip::LaunchRmsNorm(m.x, static_cast<const float*>(dev(layer.ffn_norm)),
                     m.ffn_h, 1, n_embd, eps, stream);
  dump_stage("x_resid", m.x, n_embd * sizeof(float));
  dump_stage("ffn_norm", m.ffn_h, n_embd * sizeof(float));
  hip::LaunchGemv(dev(layer.gate_inp), Storage(layer.gate_inp.type), c.n_expert,
                  n_embd, m.ffn_h, m.moe_logits, stream);
  hip::LaunchRouterSelect(m.moe_logits,
                          static_cast<const float*>(dev(layer.exp_probs_b)),
                          c.n_expert, c.n_group, c.n_group_used, c.n_expert_used,
                          c.expert_weights_scale, m.moe_ids, m.moe_weights, 1,
                          c.n_expert, stream);
  dump_stage("moe_logits", m.moe_logits, c.n_expert * sizeof(float));
  dump_stage("moe_ids", m.moe_ids, c.n_expert_used * sizeof(std::int32_t));
  dump_stage("moe_weights", m.moe_weights, c.n_expert_used * sizeof(float));
  hip::LaunchMoeGather(dev(layer.gate_exps), Storage(layer.gate_exps.type),
                       dev(layer.up_exps), Storage(layer.up_exps.type),
                       dev(layer.down_exps), Storage(layer.down_exps.type), n_embd,
                       c.n_ff_exp, m.ffn_h, m.moe_ids, m.moe_weights,
                       c.n_expert_used, m.x, m.expert_gate, m.expert_up,
                       m.expert_down, m.moe_q8, m.moe_scale, m.moe_sums, m.moe_x32,
                       m.moe_x32_scale, m.moe_pair32, m.moe_pair32_scale,
                       m.moe_pair_rint, m.moe_pair_rint_scale, stream);
  dump_stage("expert_gate", m.expert_gate,
             c.n_expert_used * c.n_ff_exp * sizeof(float));
  dump_stage("expert_up", m.expert_up, c.n_expert_used * c.n_ff_exp * sizeof(float));
  dump_stage("expert_down", m.expert_down, c.n_expert_used * n_embd * sizeof(float));
  dump_stage("x_moe", m.x, n_embd * sizeof(float));
  hip::LaunchFfn(dev(layer.gate_shexp), Storage(layer.gate_shexp.type),
                 dev(layer.up_shexp), Storage(layer.up_shexp.type),
                 dev(layer.down_shexp), Storage(layer.down_shexp.type), n_embd,
                 c.n_ff_shexp, m.ffn_h, 1.0f, m.x, m.expert_gate, m.expert_up,
                 m.expert_down, stream);
  dump_stage("x_ffn", m.x, n_embd * sizeof(float));

  hip::LaunchRmsNorm(m.x, static_cast<const float*>(dev(layer.nextn_shared_head_norm)),
                     m.h, 1, n_embd, eps, stream);
  dump_stage("head_norm", m.h, n_embd * sizeof(float));
  // The same head the token path runs: the prepared GEMV quantises `m.h` once instead of
  // re-quantising it per output row, and it is the path the verification and chunked
  // passes use, so a draft's logits are computed by the same kernels as the trunk's.
  RunOutputHead();
  dump_stage("logits", m.logits, c.n_vocab * sizeof(float));
  dump_stage("kv_row", m.mla_cache[c.n_layer],
             static_cast<std::size_t>(position + 1) * (c.n_lora_kv + c.n_rot) *
                 sizeof(float));
  dump_stage("base_hidden", m.base_hidden, n_embd * sizeof(float));
  const hipError_t status = hipStreamSynchronize(stream);

  if (status != hipSuccess) {
    if (error != nullptr) {
      *error = std::string("engine: MTP forward failed: ") + hipGetErrorString(status);
    }
    return false;
  }
  return true;
}

void Engine::DebugChunkStage1(const std::int32_t* tokens, std::size_t count,
                              float* host_x, float* host_h) {
  Impl& m = *impl_;
  const std::size_t n_embd = m.config.n_embd;
  const std::size_t rows = count < 32 ? count : 32;
  for (std::size_t i = 0; i < rows; ++i) {
    hip::LaunchEmbeddingRow(m.Dev(m.weights.token_embd),
                            RawType(m.weights.token_embd.type), m.config.n_vocab,
                            n_embd, tokens[i],
                            m.bx + i * n_embd, m.queue);
  }
  const auto& layer = m.weights.layers[0];
  hip::LaunchRmsNorm(m.bx, static_cast<const float*>(m.Dev(layer.attn_norm)), m.bh,
                     rows, n_embd, m.config.rms_eps, m.queue);
  hipStreamSynchronize(m.queue);
  hipMemcpy(host_x, m.bx, rows * n_embd * sizeof(float), hipMemcpyDeviceToHost);
  hipMemcpy(host_h, m.bh, rows * n_embd * sizeof(float), hipMemcpyDeviceToHost);
}

float Engine::DebugChunkProjectionDiff(std::size_t rows) {
  Impl& m = *impl_;
  const Ling3Config& c = m.config;
  const std::size_t n_embd = c.n_embd;
  const std::size_t inner = c.KdaInner();
  const auto& layer = m.weights.layers[0];
  // Reuse whatever the chunk buffer already holds as the input rows; the caller
  // fills it through DebugChunkStage1.
  hip::LaunchGemm(m.Dev(layer.kda_q), Storage(layer.kda_q.type), inner, n_embd, m.bx,
                  rows, n_embd, m.bq, inner, m.queue);
  std::vector<float> batched(rows * inner), single(inner);
  hipStreamSynchronize(m.queue);
  hipMemcpy(batched.data(), m.bq, rows * inner * sizeof(float), hipMemcpyDeviceToHost);
  float worst = 0.0f;
  for (std::size_t i = 0; i < rows; ++i) {
    hip::LaunchGemv(m.Dev(layer.kda_q), Storage(layer.kda_q.type), inner, n_embd,
                    m.bx + i * n_embd, m.k, m.queue);
    hipStreamSynchronize(m.queue);
    hipMemcpy(single.data(), m.k, inner * sizeof(float), hipMemcpyDeviceToHost);
    for (std::size_t j = 0; j < inner; ++j) {
      const float diff = std::fabs(batched[i * inner + j] - single[j]);
      worst = diff > worst ? diff : worst;
    }
  }
  return worst;
}

void Engine::DebugEmbedding(std::int32_t token, float* host_row) {
  Impl& m = *impl_;
  const std::size_t n_embd = m.config.n_embd;
  hip::LaunchEmbeddingRow(m.Dev(m.weights.token_embd),
                          RawType(m.weights.token_embd.type), m.config.n_vocab,
                          n_embd, token, m.x, m.queue);
  hipStreamSynchronize(m.queue);
  hipMemcpy(host_row, m.x, n_embd * sizeof(float), hipMemcpyDeviceToHost);
}

void Engine::ReadLogits(float* host_logits) {
  hipMemcpy(host_logits, impl_->logits, impl_->config.n_vocab * sizeof(float),
            hipMemcpyDeviceToHost);
}

std::int32_t Engine::Argmax() {
  std::int32_t value = -1;
  hipMemcpy(&value, impl_->argmax, sizeof(value), hipMemcpyDeviceToHost);
  return value;
}

std::uint32_t Engine::VocabSize() const { return impl_->config.n_vocab; }

std::size_t Engine::DeviceBytes() const { return impl_->device_bytes; }

}  // namespace gufo::ext::ling3_air
