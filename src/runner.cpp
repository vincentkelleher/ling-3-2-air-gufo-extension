#include "src/runner.hpp"

#include <hip/hip_runtime.h>

#include <gufo/ext/adapter.hpp>
#include <gufo/ext/registry.hpp>

#include "src/cache/component_resources.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <map>
#include <mutex>
#include <vector>
#include <utility>

#include "src/engine.hpp"
#include "src/preprocess.hpp"
#include "src/sampling_policy.hpp"
#include "src/speculative_policy.hpp"
#include "src/text/chat_prompt.hpp"
#include "src/vision.hpp"

#include <gufo/ext/image.hpp>

namespace gufo::ext::ling3_air {
namespace {

/// Set by the extension at registration: creates one engine per serving slot.
Ling3Runner::EngineFactory g_engine_factory = nullptr;

/// `<|endoftext|>`: the model's other end-of-sequence control token. The
/// tokenizer's EOS is `<|role_end|>`; a runner that stops on neither lets a
/// turn run to `max_tokens` past its answer.
constexpr TextRunnerToken kEndOfText = 156892;

/// Completion signal that is ready as soon as it is constructed: with no cache
/// components there is never a transfer to wait for.
class ReadySignal final : public cache::CompletionSignal {
 public:
  explicit ReadySignal(bool ok) : ok_(ok) {}
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return ok_ ? cache::TransferResult::kSucceeded : cache::TransferResult::kFailed;
  }
 private:
  bool ok_;
};

bool Trace() {
  static const bool enabled = std::getenv("LING3_RUNNER_TRACE") != nullptr;
  return enabled;
}

/// Speculation is opt-in: a server started without LING3_SPEC_DRAFTS=1 decodes one
/// token per step exactly as before. It is not on by default because the verifier
/// costs a second trunk pass over the pair, which measured slower than plain decode.
bool SpecDraftsEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LING3_SPEC_DRAFTS");
    return value != nullptr && std::atoi(value) != 0;
  }();
  return enabled;
}

[[nodiscard]] cache::Completion Ready(bool success = true) {
  return cache::Completion(std::make_unique<ReadySignal>(success));
}

/// The cache owns streams but only requires `Synchronize`: this adapter copies with
/// hipMemcpy on the default stream, so a lease that settles the device is all it needs.
class DeviceStream final : public cache::Stream {
 public:
  /// Nothing to wait for: this adapter's copies are synchronous `hipMemcpy` calls, so
  /// they are already complete when their `Completion` is returned. Touching the device
  /// here also crashed the server on shutdown, when the HIP context may already be gone.
  [[nodiscard]] cache::TransferResult Synchronize() noexcept override { return {}; }
};

/// A slot with no components: it only has to be valid and empty.
class NullSlot final : public cache::Slot {
 public:
  bool loaded{false};
  std::optional<std::size_t> bank;
  [[nodiscard]] bool IsValid() const noexcept override { return true; }
};

/// Adapter with one private-state component: the trunk's snapshot buffer (KDA conv and
/// delta state, the MLA latent caches and their positions). Its bytes are exactly what
/// `Engine::SnapshotState` writes and `RestoreState` reads, so a restore reproduces an
/// uninterrupted run rather than approximating it.
///
/// Copies are synchronous on the default stream. That is correct but serialised; the
/// asynchronous form needs the device stream type behind `cache::Stream`, which is the
/// follow-up rather than the first milestone.
class Ling3ComponentAdapter final : public cache::Adapter,
                                   public Ling3RunnerState::PositionSink {
 public:
  /// Rows one prefill pass covers: the engine's chunk width.
  static constexpr cache::Rows kPassTokens = 32;
  Ling3ComponentAdapter(cache::Identity identity, std::size_t state_bytes,
                        std::uint32_t context)
      : identity_(std::move(identity)), context_(context) {
    component_.id = cache::ComponentId{0};
    component_.layout_version = 2;
    component_.kind = cache::ComponentKind::kPrivateState;
    component_.state_bytes = state_bytes;
  }

  Engine& Bind(cache::Slot& slot) {
    const std::lock_guard lock(execution_);
    if (!engine_) {
      std::string error;
      if (g_engine_factory) engine_ = g_engine_factory(&error);
      if (!engine_) throw std::runtime_error("Ling engine creation failed: " + error);
    }
    auto& bank = static_cast<NullSlot&>(slot).bank;
    if (!bank) {
      engine_->SelectServingSlot(next_bank_);
      bank = next_bank_++;
      if (Trace()) std::fprintf(stderr, "[runner] bank %zu engine %p slot %p\n", *bank,
                                static_cast<void*>(engine_.get()), static_cast<void*>(&slot));
    }
    return *engine_;
  }

  std::unique_lock<std::mutex> LockSlot(const void* slot) override {
    std::unique_lock lock(execution_);
    const auto& bank = static_cast<const NullSlot*>(static_cast<const cache::Slot*>(slot))->bank;
    if (!engine_ || !bank) throw std::logic_error("unbound Ling slot");
    engine_->SelectServingSlot(*bank);
    return lock;
  }

  /// `continuation` tells the host this adapter can restore a padded prefix, which is what
  /// the private-state component makes true: the snapshot holds the whole trunk state.
  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    cache::Capabilities capabilities;
    capabilities.continuation = true;
    return capabilities;
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return {&component_, 1};
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    return std::make_unique<NullSlot>();
  }
  /// A private component reports its logical execution boundary: the position this
  /// slot's state has prefilled to. An empty vector is "incomplete capture positions".
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const std::lock_guard<std::mutex> lock(mutex_);
    cache::ComponentPosition position;
    position.id = component_.id;
    const auto found = positions_.find(const_cast<cache::Slot*>(&slot));
    position.valid_rows = found == positions_.end() ? 0 : found->second;
    return {position};
  }

  void OnPosition(void* slot, std::size_t position) override {
    const std::lock_guard<std::mutex> lock(mutex_);
    positions_[static_cast<cache::Slot*>(slot)] = position;
  }
  /// A pass ending at `boundary` leaves the whole private state there, so a
  /// checkpoint can be retained at any pass end. The host asks before reserving an
  /// aligned prompt target; refusing it would cost every continuation of a prompt
  /// whose length is not a pass multiple. Only sizing uses the answer.
  [[nodiscard]] std::vector<cache::ComponentPosition> PrefillCheckpointPositions(
      const cache::Slot&, cache::Rows boundary) const override {
    if (boundary == 0 || boundary > context_) {
      throw std::invalid_argument("checkpoint boundary outside the context");
    }
    cache::ComponentPosition position;
    position.id = component_.id;
    position.valid_rows = boundary;
    return {position};
  }
  /// One pass covers at most `kPassTokens` rows, so the plan is the ascending
  /// boundaries those passes end on, finishing exactly at `end`.
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(const cache::Slot&,
                                                     cache::Rows first,
                                                     cache::Rows end) const override {
    std::vector<cache::Rows> rows;
    if (end <= first) {
      return rows;
    }
    for (cache::Rows at = first + kPassTokens; at < end; at += kPassTokens) {
      rows.push_back(at);
    }
    rows.push_back(end);
    return rows;
  }
  void BeginRestore(cache::Slot& slot, std::span<const cache::ComponentPosition>) override {
    static_cast<NullSlot&>(slot).loaded = false;
  }

  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot& slot,
                                                 cache::ComponentId,
                                                 std::span<std::byte> payload,
                                                 cache::Stream&) override {
    if (Trace()) {
      std::fprintf(stderr, "[runner] capture slot %p size %zu\n", static_cast<const void*>(&slot),
                   payload.size());
    }
    auto lock = LockSlot(&slot);
    return Ready(engine_->SaveServingState(payload));
  }
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot, cache::ComponentId,
                                              std::span<const std::byte> payload,
                                              cache::Stream&) override {
    auto lock = LockSlot(&slot);
    bool ok = engine_->LoadServingState(payload);
    static_cast<NullSlot&>(slot).loaded = ok;
    if (Trace()) std::fprintf(stderr, "[runner] restore %zu bytes ok=%d\n", payload.size(), ok);
    return Ready(ok);
  }
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                              cache::Rows, cache::Rows,
                                              std::span<std::byte>,
                                              cache::Stream&) override {
    return Ready();
  }
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override {
    return Ready();
  }
  [[nodiscard]] bool Validate(cache::Slot& slot,
                              std::span<const cache::ComponentPosition> positions) override {
    if (!static_cast<NullSlot&>(slot).loaded || positions.size() != 1 ||
        positions[0].id != component_.id || positions[0].valid_rows > context_) return false;
    OnPosition(&slot, positions[0].valid_rows);
    return true;
  }
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    static_cast<NullSlot&>(slot).loaded = false;
    try {
      auto lock = LockSlot(&slot);
      return engine_->ClearServingState();
    } catch (...) { return false; }
  }

 private:
  std::mutex execution_;
  std::size_t next_bank_{0};
  std::unique_ptr<Engine> engine_;

  mutable std::mutex mutex_;
  cache::Identity identity_;
  std::uint32_t context_{0};
  cache::ComponentDescriptor component_{};
  std::map<cache::Slot*, cache::Rows> positions_;
};

/// Encoded image rows and the token spans they replace. The spans keep prefill from
/// ending inside them: rows are injected as embeddings, one per marker token.
class Ling3ImageContext final : public TextPromptContext {
 public:
  std::vector<float> rows;
  std::uint32_t row_width{0};
  std::vector<std::pair<std::size_t, std::size_t>> spans;

  [[nodiscard]] std::size_t PrefillStop(std::size_t position, bool up) const override {
    for (const auto& span : spans) {
      const std::size_t end = span.first + span.second;
      if (position > span.first && position < end) {
        return up ? end : span.first;
      }
    }
    return position;
  }
};

}  // namespace

struct Ling3RunnerState::Impl {
  Engine* engine{nullptr};
  Ling3Config config;
  std::size_t position{0};
  Ling3RunnerState::PositionSink* sink{nullptr};
  void* slot{nullptr};
  std::shared_ptr<const TextPromptContext> context;
  bool hidden_valid{false};
  std::size_t spec_drafts{0};
  std::size_t spec_accepted{0};
  /// The adaptive switch's evidence: an EWMA of a plain step's cost and of a speculative round's,
  /// both in milliseconds, plus the round count that says how much the second one is trusted.
  double plain_step_ms{0.0};
  double spec_round_ms{0.0};
  double acceptance{0.0};
  std::size_t spec_rounds{0};
};

Ling3RunnerState::Ling3RunnerState(Engine& engine, Ling3Config config)
    : impl_(std::make_unique<Impl>()) {
  impl_->engine = &engine;
  impl_->config = config;
}

Ling3RunnerState::~Ling3RunnerState() = default;

void Ling3RunnerState::Invalidate() noexcept {}

std::unique_lock<std::mutex> Ling3RunnerState::LockEngine() {
  return impl_->sink->LockSlot(impl_->slot);
}

Engine& Ling3RunnerState::engine() { return *impl_->engine; }

std::size_t Ling3RunnerState::position() const { return impl_->position; }

bool Ling3RunnerState::hidden_valid() const { return impl_->hidden_valid; }

void Ling3RunnerState::set_hidden_valid(bool value) { impl_->hidden_valid = value; }

void Ling3RunnerState::NoteSpeculation(bool accepted) {
  ++impl_->spec_drafts;
  if (accepted) ++impl_->spec_accepted;
}

bool Ling3RunnerState::SpeculationAllowed() {
  // `LING3_SPEC_ADAPTIVE=0` pins the switch on (the pre-adaptive shape: speculate wherever the
  // position and budget allow), which is what an A/B of the switch itself needs.
  static const bool adaptive = [] {
    const char* value = std::getenv("LING3_SPEC_ADAPTIVE");
    return value == nullptr || std::atoi(value) != 0;
  }();
  if (!adaptive) {
    return true;
  }
  // Price a step before speculating: the first decode step of a request runs plainly and is
  // timed, and a round is judged against it. Until then (and until a round has been measured)
  // speculation is not yet known to pay, so it waits -- one plain step per request.
  if (impl_->plain_step_ms <= 0.0) {
    return false;
  }
  if (impl_->spec_rounds == 0) {
    // Bootstrap: the switch cannot price a round it has never run, so it runs one. That is the
    // only speculation this rule can spend without evidence, and it is what `NoteSpecRound` turns
    // into the evidence afterwards.
    return true;
  }
  // Cost per token of a round is `round / (1 + acceptance)`: an accepted round publishes two
  // tokens, a rejected one publishes one (plus a replayed step). Both terms are measured, so a
  // class of text whose drafts do not land disengages on its own.
  return impl_->spec_round_ms / (1.0 + impl_->acceptance) < impl_->plain_step_ms * 0.99;
}

void Ling3RunnerState::NotePlainStep(double milliseconds) {
  if (!(milliseconds > 0.0)) {
    return;
  }
  impl_->plain_step_ms = impl_->plain_step_ms <= 0.0
                             ? milliseconds
                             : 0.75 * impl_->plain_step_ms + 0.25 * milliseconds;
}

void Ling3RunnerState::NoteSpecRound(double milliseconds, bool accepted) {
  if (!(milliseconds > 0.0)) {
    return;
  }
  ++impl_->spec_rounds;
  impl_->spec_round_ms = impl_->spec_round_ms <= 0.0
                             ? milliseconds
                             : 0.75 * impl_->spec_round_ms + 0.25 * milliseconds;
  const double draw = accepted ? 1.0 : 0.0;
  impl_->acceptance = impl_->spec_rounds == 1 ? draw : 0.75 * impl_->acceptance + 0.25 * draw;
  if (Trace()) {
    std::fprintf(stderr,
                 "[runner] spec round %.2f ms (plain %.2f ms, acceptance %.0f %%)%s\n",
                 impl_->spec_round_ms, impl_->plain_step_ms, 100.0 * impl_->acceptance,
                 accepted ? "" : " (rejected)");
  }
}

void Ling3RunnerState::ReportSpeculation() {
  if (impl_->spec_drafts == 0) return;
  if (Trace()) {
    std::fprintf(stderr, "[runner] spec request drafts=%zu accepted=%zu (%zu%%)\n",
                 impl_->spec_drafts, impl_->spec_accepted,
                 100 * impl_->spec_accepted / impl_->spec_drafts);
  }
  impl_->spec_drafts = 0;
  impl_->spec_accepted = 0;
}

void Ling3RunnerState::set_context(std::shared_ptr<const TextPromptContext> context) {
  impl_->context = std::move(context);
}

std::shared_ptr<const TextPromptContext> Ling3RunnerState::context() const {
  return impl_->context;
}

void Ling3RunnerState::Attach(PositionSink* sink, void* slot) {
  impl_->sink = sink;
  impl_->slot = slot;
}

void Ling3RunnerState::set_position(std::size_t position) {
  impl_->position = position;
  if (impl_->sink != nullptr) {
    impl_->sink->OnPosition(impl_->slot, position);
  }
}

void Ling3Runner::SetEngineFactory(EngineFactory factory) {
  g_engine_factory = factory;
}


struct Ling3Runner::Impl {
  Ling3Config config;
  std::unique_ptr<text::Tokenizer> tokenizer;
  std::string model_id;
  std::uint32_t max_context{0};
  /// Image input: the mmproj path, the encoder built from it, and the reader that owns
  /// the mapping the encoder points into.
  std::string vision_model_path;
  mutable std::mutex vision_mutex;
  mutable std::shared_ptr<const core::GgufReader> mmproj;
  mutable std::unique_ptr<VisionEncoder> vision;
};

Ling3Runner::Ling3Runner(Ling3Config config, std::unique_ptr<text::Tokenizer> tokenizer,
                         std::string model_id, std::uint32_t max_context,
                         std::string vision_model_path)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = config;
  impl_->tokenizer = std::move(tokenizer);
  impl_->model_id = std::move(model_id);
  impl_->max_context = max_context;
  impl_->vision_model_path = std::move(vision_model_path);
}

Ling3Runner::~Ling3Runner() = default;

TextRunnerDescriptor Ling3Runner::Descriptor() const {
  TextRunnerDescriptor descriptor;
  descriptor.model_id = impl_->model_id;
  descriptor.state_abi = "ling3_air/2";
  descriptor.max_context = impl_->max_context;
  descriptor.capabilities.supports_vision = !impl_->vision_model_path.empty();
  descriptor.capabilities.incremental_prefill = false;
  // Each published piece is exactly its token's text: `SelectNext`/`Decode` decode
  // with keep_control, so the control markers are not silently dropped and the
  // host can keep byte-exact piece offsets. That is what lets it accept client
  // `stop` sequences (the host refuses them when this is false).
  descriptor.capabilities.incremental_text_is_exact = true;
  // Decode steps may publish two tokens: one MTP draft verified by the trunk when
  // the gate in DecodeStep is open. The default is one token per step.
  descriptor.capabilities.multi_token_decode = true;


  // One pass covers the chunk the engine's prefill actually batches (PrefillChunk's
  // width); it is not split across layer groups, and one decoder is stepped at a time.
  // Both widths follow the chunk buffers' width: the routed experts read each selected
  // expert's weights once per pass, so a wider pass reads them fewer times per token.
  descriptor.scheduling.pass_tokens = Engine::kPrefillChunkRows;
  // A restored frontier continues the prompt exactly only from a row multiple the
  // chunked kernels can start on: every prefill kernel is row-parameterised (the KDA
  // sub-chunks are 16 rows, the MLA tiles 32, the grouped MoE any count), so a resume
  // at any 32-aligned row is the same arithmetic as a cold pass that ends there.
  // Declaring the full pass width here (1024) made the host refuse every checkpoint a
  // short prompt can produce -- `no_compatible_boundary` on a 72-token checkpoint of a
  // 77-token prompt -- which broke the multi-turn cache restore (`check_http_restore`).
  descriptor.capabilities.prefill_alignment = 32;
  descriptor.scheduling.max_layer_groups = 1;
  descriptor.scheduling.max_yield_decode_width = 1;
  return descriptor;
}

TextRunnerResourceClaim Ling3Runner::ResourceClaim() const {
  TextRunnerResourceClaim claim;
  // The cache grants this much host memory for one session's state; without it the
  // prepared-session pass refuses with budget 0.
  const std::size_t state_bytes = Engine::ServingBytes(impl_->config, impl_->max_context);
  // Budget for the two independently resident banks tested by the HTTP suite.
  claim.state_capacity_bytes = 2 * state_bytes;
  claim.per_request_state_bytes = state_bytes;
  // A prompt token writes one row into each MLA layer's latent cache.
  std::size_t mla_layers = 0;
  for (std::uint32_t il = 0; il < impl_->config.n_layer; ++il) {
    if (!impl_->config.IsKda(il)) {
      ++mla_layers;
    }
  }
  // Retained checkpoints are what the RAM cache budget is sized from; without them the
  // host reports budget_bytes=0 and refuses to prepare sessions.
  // One capture is a whole snapshot, and the cache may hold a few before evicting, so the
  // capacity is several snapshots rather than one (a single-snapshot budget made
  // Reserve() throw bad_alloc on the first capture).
  claim.retained_snapshot_capacity_bytes = 4 * state_bytes;
  claim.retained_snapshot_ceiling_bytes = 16 * state_bytes;
  claim.prompt_state_bytes_per_token =
      mla_layers * static_cast<std::size_t>(impl_->config.n_lora_kv) * sizeof(float);
  return claim;
}

std::vector<TextExecutionPlan> Ling3Runner::SupportedPlans() const {
  return {TextExecutionPlan{}};
}

std::vector<TextRunnerToken> Ling3Runner::Tokenize(std::string_view text) const {
  if (impl_->tokenizer == nullptr) {
    return {};
  }
  return impl_->tokenizer->Encode(std::string(text), /*parse_special=*/true);
}

std::optional<std::vector<TextRunnerToken>> Ling3Runner::RenderAndTokenize(
    const ChatRequest& request) const {
  if (impl_->tokenizer == nullptr) {
    return std::nullopt;
  }
  // The chat template renders one system instruction plus the message turns; tool
  // definitions and images are refused rather than silently dropped.
  if (!request.tools.empty()) {
    return std::nullopt;
  }
  for (const auto& message : request.messages) {
    if (!message.images.empty()) {
      return std::nullopt;
    }
  }
  return impl_->tokenizer->Encode(text::RenderPromptText(request),
                                  /*parse_special=*/true);
}

ext::InitialOutputState Ling3Runner::InitialOutputState(
    const ChatRequest& request) const {
  return text::InitialOutputStateFor(request);
}

ext::ReasoningMarkup Ling3Runner::ReasoningDelimiters() const {
  return text::ReasoningMarkupForModel();
}

ext::ReasoningTags Ling3Runner::ReasoningBudgetTags() const {
  // The tags hold views: keep the markup in static storage so the returned
  // views stay valid after this call.
  static const ext::ReasoningMarkup markup = text::ReasoningMarkupForModel();
  return {markup.open, markup.close, {markup.close}};
}

std::string Ling3Runner::Decode(std::span<const TextRunnerToken> tokens) const {
  if (impl_->tokenizer == nullptr) {
    return {};
  }
  std::vector<text::TokenId> ids(tokens.begin(), tokens.end());
  // The generated text carries the model's markup: the reasoning markers and the
  // tool-call markers are control tokens. Dropping them leaves the host's
  // parsers with reasoning glued to the answer ("= 391.391" with no close).
  return impl_->tokenizer->Decode(ids, /*keep_control=*/true);
}

std::unique_ptr<ComponentCacheResources> Ling3Runner::CreateComponentCacheResources(
    cache::ResourceLedger& ledger, std::size_t) const {
  auto resources = std::make_unique<ComponentCacheResources>();
  // Identity is an opaque byte blob: the model id distinguishes two checkpoints.
  cache::Identity identity(impl_->model_id.begin(), impl_->model_id.end());
  const std::size_t state_bytes = Engine::ServingBytes(impl_->config, impl_->max_context);
  resources->adapter =
      std::make_unique<Ling3ComponentAdapter>(identity, state_bytes, impl_->max_context);
  // The host asks this for the buffer it captures a component into, then takes ownership
  // through `finish`. Host memory is right here: the snapshot is copied device-to-host
  // by the adapter itself.
  // The capture buffer is charged to the ledger the host hands us: a
  // default-constructed ResourceCharge carries no ledger handle, and the host crashed on
  // exactly that ("frontier_capture_refused reason=empty ledger handle").
  cache::ResourceLedger* ledger_ref = &ledger;
  resources->allocate = [ledger_ref](const cache::PayloadRequest& request) {
    auto storage = std::make_shared<std::vector<std::byte>>(request.bytes);
    cache::ResourceReservation reservation =
        ledger_ref->Reserve(request.category, request.bytes);
    cache::ResourceCharge charge = reservation.Convert();
    cache::ComponentCaptureBuffer buffer;
    buffer.bytes = std::span<std::byte>(storage->data(), storage->size());
    buffer.allocation = storage->data();
    buffer.finish = [storage, charge = std::move(charge)]() mutable {
      // PinRows uses owner.get() as the first payload byte. Keep the vector
      // alive, but expose its data, not the address of the vector object.
      return cache::Payload::Committed(std::move(charge),
                                       std::shared_ptr<const void>(storage, storage->data()));
    };
    return buffer;
  };
  // The payload lives in host memory, so it is never device-only, and this adapter
  // never shares append rows (it has none).
  resources->stream = [] { return std::unique_ptr<cache::Stream>(new DeviceStream()); };
  resources->device_only = [](const void*) { return false; };
  resources->share = [](const cache::PayloadRequest&,
                        std::span<const std::byte>) -> std::optional<cache::Payload> {
    return std::nullopt;
  };
  return resources;
}

std::unique_ptr<TextRunnerState> Ling3Runner::BindComponentState(
    cache::Adapter& adapter, cache::Slot& slot) const {
  if (Trace()) {
    std::fprintf(stderr, "[runner] bind slot %p\n", static_cast<const void*>(&slot));
  }
  auto* components = dynamic_cast<Ling3ComponentAdapter*>(&adapter);
  if (components == nullptr) {
    return nullptr;
  }
  auto state = std::make_unique<Ling3RunnerState>(components->Bind(slot), impl_->config);
  state->Attach(components, &slot);
  return state;
}

void Ling3Runner::ReconcileComponentState(TextRunnerState& state,
                                         std::size_t position) const {
  // After the cache restores rows into a slot, the runner must believe it stands where the
  // checkpoint was taken; otherwise it prefills from the wrong place.
  auto& runner_state = static_cast<Ling3RunnerState&>(state);
  runner_state.ReportSpeculation();
  // A restore carries the trunk state but not the scratch holding the last hidden, so
  // the first step after an acquire is plain and re-establishes it.
  runner_state.set_hidden_valid(false);
  runner_state.set_position(position);
}

namespace {
constexpr const char* kImageMarker = "<|image_pad|>";
}  // namespace

std::optional<TextPreparedPrompt> Ling3Runner::PreparePrompt(
    const ChatRequest& request) const {
  std::size_t image_count = 0;
  for (const auto& message : request.messages) {
    image_count += message.images.size();
  }
  if (image_count == 0) {
    auto tokens = RenderAndTokenize(request);
    if (!tokens) {
      return std::nullopt;
    }
    return TextPreparedPrompt{std::move(*tokens), nullptr, 0};
  }
  if (impl_->vision_model_path.empty() || impl_->tokenizer == nullptr) {
    return std::nullopt;
  }
  std::string error;
  std::unique_lock<std::mutex> lock(impl_->vision_mutex);
  if (impl_->vision == nullptr) {
    auto reader = core::GgufReader::OpenFile(impl_->vision_model_path, &error);
    auto encoder = reader ? VisionEncoder::Create(*reader, &error) : nullptr;
    if (encoder == nullptr) {
      if (Trace()) {
        std::fprintf(stderr, "[runner] mmproj: %s\n", error.c_str());
      }
      return std::nullopt;
    }
    impl_->mmproj = std::move(reader);
    impl_->vision = std::move(encoder);
  }
  VisionEncoder& vision = *impl_->vision;
  const std::uint32_t rows_per_image = vision.tokens_per_image();
  const int side = static_cast<int>(vision.image_side());
  const int grid = side / static_cast<int>(vision.Config().patch);

  auto context = std::make_shared<Ling3ImageContext>();
  context->row_width = impl_->config.n_embd;
  // The image markers are CONTROL tokens: they cannot be produced by encoding the literal text,
  // so their id is spliced in and each span is recorded where it is placed. That also removes the
  // fragile "rescan the token list and count markers" step, which is what failed before.
  const auto marker_ids = impl_->tokenizer->Encode(kImageMarker, /*parse_special=*/true);
  if (marker_ids.size() != 1) {
    if (Trace()) {
      std::fprintf(stderr, "[runner] %s resolves to %zu tokens, not 1\n", kImageMarker,
                   marker_ids.size());
    }
    return std::nullopt;
  }
  const auto marker = static_cast<TextRunnerToken>(marker_ids.front());
  std::vector<TextRunnerToken> prepared;
  const auto flush = [&](std::string& pending) {
    if (pending.empty()) {
      return;
    }
    const auto encoded = impl_->tokenizer->Encode(pending, /*parse_special=*/true);
    prepared.insert(prepared.end(), encoded.begin(), encoded.end());
    pending.clear();
  };
  std::string text;
  for (const auto& message : request.messages) {
    text += "<role>";
    text += text::RoleName(message.role);
    text += "</role>";
    for (const auto& part : message.images) {
      if (!part.bytes || part.bytes->empty()) {
        continue;
      }
      core::Image image;
      try {
        image = core::DecodeImage(std::span<const std::uint8_t>(*part.bytes));
      } catch (const std::exception& failure) {
        if (Trace()) {
          std::fprintf(stderr, "[runner] image: %s\n", failure.what());
        }
        return std::nullopt;
      }
      const std::vector<float> chw =
          ResizeToChw(image.pixels.data(), static_cast<int>(image.width),
                      static_cast<int>(image.height), side, ImageNorm{});
      std::vector<float> encoded;
      if (!vision.EncodeImage(chw.data(), static_cast<std::uint32_t>(grid),
                              static_cast<std::uint32_t>(grid), &encoded, &error)) {
        return std::nullopt;
      }
      context->rows.insert(context->rows.end(), encoded.begin(), encoded.end());
      flush(text);
      const std::size_t start = prepared.size();
      for (std::uint32_t row = 0; row < rows_per_image; ++row) {
        prepared.push_back(marker);
      }
      context->spans.emplace_back(start, rows_per_image);
    }
    text += message.content;
    text += "<|role_end|>";
  }
  text::AppendGenerationPrompt(request, &text);
  flush(text);
  if (prepared.empty() || context->row_width == 0) {
    return std::nullopt;
  }
  std::size_t placed = 0;
  for (const auto& span : context->spans) {
    placed += span.second;
  }
  if (placed * context->row_width != context->rows.size()) {
    if (Trace()) {
      std::fprintf(stderr, "[runner] %zu markers placed vs %zu row values\n", placed,
                   context->rows.size());
    }
    return std::nullopt;
  }
  // The rendered prompt does not identify the rows, so they join the cache identity.
  std::uint64_t hash = 1469598103934665603ull;
  for (const float value : context->rows) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    hash = (hash ^ bits) * 1099511628211ull;
  }
  context->cache_identity.resize(sizeof(hash));
  for (std::size_t byte = 0; byte < sizeof(hash); ++byte) {
    context->cache_identity[byte] = static_cast<std::uint8_t>((hash >> (8 * byte)) & 0xFF);
  }
  return TextPreparedPrompt{std::move(prepared), std::move(context), 0};
}

void Ling3Runner::SetPromptContext(TextRunnerState& state,
                                  std::shared_ptr<const TextPromptContext> context) const {
  static_cast<Ling3RunnerState&>(state).set_context(std::move(context));
}

TextPrefillStep Ling3Runner::Prefill(TextRunnerState& state,
                                     std::span<const TextRunnerToken> prompt,
                                     std::size_t offset,
                                     std::size_t max_input_tokens) const {
  TextPrefillStep step;
  auto& runner_state = static_cast<Ling3RunnerState&>(state);
  if (Trace()) {
    std::fprintf(stderr, "[runner] prefill offset %zu max %zu prompt %zu pos %zu\n", offset,
                 max_input_tokens, prompt.size(), runner_state.position());
  }
  // The engine's chunked pass has a fixed width (Engine::kPrefillChunkRows); a larger
  // request would run past it. Clamping here also gives the host the frontier it
  // expects: it simply asks for the next pass, of the scheduler's pass width. This
  // clamp is what used to silently hold the serving path at 32 rows.
  const std::size_t limit = std::min<std::size_t>(max_input_tokens, Engine::kPrefillChunkRows);
  std::size_t end = std::min(prompt.size(), offset + limit);
  // A pass must not end inside an image span: the host rejects that ("stopped prefill inside an
  // indivisible input"), and the rows are only meaningful together, so the span is consumed whole
  // even beyond the token budget.
  if (const auto context = runner_state.context()) {
    if (const auto* images = dynamic_cast<const Ling3ImageContext*>(context.get())) {
      for (const auto& span : images->spans) {
        const std::size_t span_end = span.first + span.second;
        if (span.first < end && end < span_end) {
          end = std::min(prompt.size(), span_end);
        }
      }
    }
  }
  std::vector<std::int32_t> ids(prompt.begin() + offset, prompt.begin() + end);
  // Image rows enter as embeddings. A pass that touches at most one image span supplies those rows
  // to the chunked path and keeps its rate; a pass that straddles two spans keeps the per-row
  // fallback, which is correct for any layout but runs at decode speed.
  const auto image_context = runner_state.context();
  const auto* images = dynamic_cast<const Ling3ImageContext*>(image_context.get());
  if (images != nullptr && !images->spans.empty() && images->row_width > 0) {
    std::size_t touched = 0;
    std::size_t host_first = 0;
    std::size_t host_count = 0;
    const float* host_rows = nullptr;
    std::size_t row_cursor = 0;
    for (const auto& span : images->spans) {
      const std::size_t span_end = span.first + span.second;
      const std::size_t lo = std::max(offset, span.first);
      const std::size_t hi = std::min(end, span_end);
      if (lo < hi) {
        ++touched;
        host_first = lo - offset;
        host_count = hi - lo;
        host_rows = images->rows.data() +
                    (row_cursor + (lo - span.first)) * images->row_width;
      }
      row_cursor += span.second;
    }
    // A span end can extend the pass past the scheduler's width, and the chunked pass has a fixed
    // buffer; anything wider than one chunk keeps the per-row fallback.
    if (touched <= 1 && ids.size() <= Engine::kPrefillChunkRows) {
      std::string error;
      auto lock = runner_state.LockEngine();
      if (!ids.empty() &&
          !runner_state.engine().PrefillChunk(ids.data(), ids.size(),
                                              static_cast<std::uint32_t>(offset), -1,
                                              &error, host_rows, host_first, host_count)) {
        if (Trace()) {
          std::fprintf(stderr, "[runner] image chunk prefill: %s\n", error.c_str());
        }
        step.interrupted = true;
        return step;
      }
      runner_state.set_position(end);
      step.consumed_tokens = ids.size();
      step.decode_ready = end == prompt.size();
      if (!ids.empty()) runner_state.set_hidden_valid(true);
      return step;
    }
    std::string error;
    std::size_t consumed = 0;
    for (std::size_t position = offset; position < end; ++position) {
      std::size_t row = std::numeric_limits<std::size_t>::max();
      std::size_t before = 0;
      for (const auto& span : images->spans) {
        if (position >= span.first && position < span.first + span.second) {
          row = before + (position - span.first);
          break;
        }
        before += span.second;
      }
      const bool ok =
          row == std::numeric_limits<std::size_t>::max()
              ? runner_state.engine().ForwardToken(ids[position - offset], position, &error)
              : runner_state.engine().ForwardEmbedding(
                    images->rows.data() + row * images->row_width, position, &error);
      if (!ok) {
        if (Trace()) {
          std::fprintf(stderr, "[runner] image prefill: %s\n", error.c_str());
        }
        step.interrupted = true;
        return step;
      }
      ++consumed;
    }
    runner_state.set_position(end);
    step.consumed_tokens = consumed;
    step.decode_ready = end == prompt.size();
    if (consumed > 0) runner_state.set_hidden_valid(true);
    return step;
  }
  std::string error;
  auto lock = runner_state.LockEngine();
  if (!ids.empty() &&
      !runner_state.engine().PrefillChunk(ids.data(), ids.size(),
                                          static_cast<std::uint32_t>(offset), -1,
                                          &error)) {
    step.interrupted = true;
    return step;
  }
  runner_state.set_position(end);
  step.consumed_tokens = ids.size();
  step.decode_ready = end == prompt.size();
  // The chunked pass leaves the last row's normalized hidden in the head scratch.
  if (!ids.empty()) runner_state.set_hidden_valid(true);
  return step;
}

TextDecodeSelection Ling3Runner::SelectNext(TextRunnerState& state,
                                            sampling::SamplerState& sampler) const {
  TextDecodeSelection selection;
  auto& runner_state = static_cast<Ling3RunnerState&>(state);
  auto lock = runner_state.LockEngine();
  Engine& engine = runner_state.engine();
  // The host accepts the selection into `sampler` after this returns, so this only
  // reads the sampler's state; accepting here would count a token twice.
  std::vector<float> logits;
  selection.token = SelectStepToken(sampler, static_cast<sampling::TokenId>(engine.Argmax()),
                                    [&] {
                                      // One row per sampled token: the buffer is local so
                                      // two slots selecting at the same time on one runner
                                      // cannot share it. A greedy step never comes here.
                                      logits.resize(engine.VocabSize());
                                      engine.ReadLogits(logits.data());
                                      return std::span<const float>(logits);
                                    });
  const TextRunnerToken single = selection.token;
  if (Trace()) {
    std::fprintf(stderr, "[runner] select pos=%zu token=%d\n", runner_state.position(),
                 single);
  }
  if (runner_state.stop_at_eos() && impl_->tokenizer != nullptr &&
      (single == impl_->tokenizer->Eos() || single == kEndOfText)) {
    // Report the stop with no piece: the terminating control token is not
    // output, and the host maps this to `finish_reason: "stop"`.
    selection.stop = true;
    return selection;
  }
  // Same reason as `Decode`: the piece stream is what the response parser reads,
  // so control tokens must survive it. The turn terminators were handled above
  // and never reach this line.
  if (impl_->tokenizer == nullptr) {
    return selection;
  }
  selection.piece = impl_->tokenizer->Decode(
      std::vector<text::TokenId>{static_cast<text::TokenId>(single)},
      /*keep_control=*/true);
  return selection;
}

void Ling3Runner::AdvanceLocked(Ling3RunnerState& state, TextRunnerToken token) const {
  std::string error;
  if (!state.engine().ForwardToken(static_cast<std::int32_t>(token),
                                   static_cast<std::uint32_t>(state.position()), &error)) {
    throw std::runtime_error(error);
  }
  state.set_position(state.position() + 1);
  state.set_hidden_valid(true);
}

void Ling3Runner::Advance(TextRunnerState& state, TextRunnerToken token) const {
  if (Trace()) {
    std::fprintf(stderr, "[runner] advance token %u\n", static_cast<unsigned>(token));
  }
  auto& runner_state = static_cast<Ling3RunnerState&>(state);
  auto lock = runner_state.LockEngine();
  AdvanceLocked(runner_state, token);
}

TextDecodeStep Ling3Runner::DecodeStep(TextRunnerState& state, std::size_t max_tokens,
                                       sampling::SamplerState& sampler) const {
  auto& runner_state = static_cast<Ling3RunnerState&>(state);
  // A speculative step advances the state twice, so it is refused at the last position the
  // context can hold: the second feed would append rows past the caches' allocation. The
  // adaptive switch (`LING3_SPEC_ADAPTIVE`, on) then decides from measurement: it needs one
  // plain step of this request to price a step, and afterwards it speculates only while the
  // speculative round costs less per token than that plain step.
  const bool can_speculate =
      SpecDraftsEnabled() && max_tokens >= 2 && runner_state.hidden_valid() &&
      runner_state.position() + 2 <= impl_->max_context;
  if (!can_speculate || !runner_state.SpeculationAllowed()) {
    const auto plain_begin = std::chrono::steady_clock::now();
    TextDecodeStep step = TextModelRunner::DecodeStep(state, max_tokens, sampler);
    const double plain_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - plain_begin)
                                .count();
    if (can_speculate) {
      runner_state.NotePlainStep(plain_ms);
    }
    return step;
  }

  const auto round_begin = std::chrono::steady_clock::now();
  auto lock = runner_state.LockEngine();
  Engine& engine = runner_state.engine();
  const auto position = static_cast<std::uint32_t>(runner_state.position());
  const std::size_t vocab = engine.VocabSize();
  TextDecodeStep step;
  // The plain step stops on the turn terminators in `SelectNext`, which returns a stop
  // selection *without* advancing: the terminating control token is neither published nor
  // fed. A step may not carry an embedded stop selection (the host rejects one), so a
  // terminating token ends the step after the selections already published.
  const auto stops = [&](std::int32_t token) {
    return runner_state.stop_at_eos() && impl_->tokenizer != nullptr &&
           (token == impl_->tokenizer->Eos() || token == kEndOfText);
  };
  // The token this step publishes first. A greedy request keeps the device argmax; a sampled one
  // draws it here, through the same `SelectStepToken` `SelectNext` uses, so the distribution is the
  // host's and the copy of the logit row happens only when the sampler needs it.
  std::vector<float> current_row;
  const std::int32_t current = static_cast<std::int32_t>(SelectStepToken(
      sampler, static_cast<sampling::TokenId>(engine.Argmax()), [&] {
        current_row.resize(vocab);
        engine.ReadLogits(current_row.data());
        return std::span<const float>(current_row);
      }));
  // A greedy step is the argmax path: the draft is the head's argmax and acceptance is equality
  // with the trunk's, which keeps the served stream byte-identical to plain decode. Anything else
  // uses the rejection rule.
  const bool greedy = TakesArgmax(sampler, static_cast<sampling::TokenId>(current)) &&
                      sampler.config().can_use_unmodified_argmax();
  if (stops(current)) {
    step.stop = true;
    return step;
  }
  std::string error;
  // The draft reads the trunk's state but must not leave anything behind: block 42's cache row and
  // the scratch it writes belong to a state the verification pass rebuilds. One checkpoint covers
  // the draft's restore and, later, a rejected round's rollback (`VerifyDrafts` takes its own copy
  // of the same state before it runs, and the engine has one snapshot buffer, so the order here is
  // the mtp test's).
  engine.SnapshotState();
  if (!engine.ForwardMtp(current, position, &error)) {
    engine.RestoreState();
    throw std::runtime_error(error);
  }
  std::int32_t draft = engine.Argmax();
  std::vector<float> draft_row;
  double draft_prob = 1.0;
  sampling::SamplingDistribution draft_distribution;
  if (!greedy) {
    // The draft head's own distribution, unconstrained (the target p carries the grammar), drawn
    // with the request's RNG: the proposal and its probability have to come from the same
    // distribution or the acceptance ratio means nothing. The whole distribution is kept for a
    // rejection's residual draw, which subtracts all of q and not just the rejected token.
    draft_row.resize(vocab);
    engine.ReadLogits(draft_row.data());
    sampling::SamplerState draft_sampler = sampler.WithoutConstraint();
    draft_distribution = draft_sampler.Distribution(std::span<const float>(draft_row));
    const sampling::TokenId drawn = draft_distribution.Sample(sampler.mutable_rng_state());
    draft = static_cast<std::int32_t>(drawn);
    draft_prob = draft_distribution.probability(drawn);
  }
  engine.RestoreState();
  const auto emit = [&](std::int32_t token) {
    if (Trace()) {
      std::fprintf(stderr, "[runner] emit pos=%zu token=%d\n", runner_state.position(),
                   token);
    }
    TextDecodeSelection selection;
    selection.token = token;
    const TextRunnerToken single = token;
    selection.piece = Decode(std::span<const TextRunnerToken>(&single, 1));
    step.selections.push_back(selection);
  };
  // One chunked pass verifies the pair {current, draft}: row 0 is the trunk's token at
  // `position + 1`, row 1 its token at `position + 2`, and the pass leaves the state two token
  // steps would (`LING3_VERIFY_WARM` builds block 42's rows and the carry from the pass's own
  // hidden states). A sampled step also needs the two verified logit rows: the acceptance ratio
  // and the residual draw are statements about distributions.
  const std::int32_t pair[2] = {current, draft};
  std::int32_t rows[2] = {0, 0};
  std::vector<float> row_logits;
  bool verified = false;
  if (greedy) {
    verified = engine.VerifyDrafts(pair, 2, position, rows, &error);
  } else {
    row_logits.resize(2 * vocab);
    verified = engine.VerifyDraftsLogits(pair, 2, position, rows, row_logits.data(), vocab,
                                         &error);
  }
  if (!verified) {
    engine.RestoreState();
    throw std::runtime_error(error);
  }
  bool accepted = false;
  std::int32_t replaced = 0;
  if (greedy) {
    accepted = rows[0] == draft;
  } else {
    // p is the request's own distribution at `position + 1`; `current` is the token this step
    // always publishes, so the tentative state accepts it first. The uniform and the residual draw
    // come from the request's sampler, and `CopyDrawStateFrom` publishes the residual draw without
    // accepting history the host has not accepted yet.
    sampling::SamplerState tentative = sampler;
    tentative.Accept(static_cast<sampling::TokenId>(current));
    // `current` is published and accepted by the host below, so `tentative` is the state the next
    // position's distribution is built from.
    const std::span<const float> target(row_logits.data(), vocab);
    const sampling::SamplingDistribution p = tentative.Distribution(target);
    accepted = AcceptDraft(sampler.Uniform(), draft_prob,
                           p.probability(static_cast<sampling::TokenId>(draft)));
    if (!accepted) {
      replaced = static_cast<std::int32_t>(
          SampleRejectionResidual(tentative, target, draft_distribution));
      sampler.CopyDrawStateFrom(tentative);
    }
  }
  step.draft_rounds = 1;
  step.draft_tokens = 1;
  step.draft_accepted_tokens = accepted ? 1 : 0;
  runner_state.NoteSpeculation(accepted);
  if (Trace()) {
    std::fprintf(stderr,
                 "[runner] spec pos=%zu current=%d draft=%d verified=%d accepted=%d\n",
                 position, current, draft, rows[0], accepted ? 1 : 0);
  }
  if (accepted && !stops(draft)) {
    // The pass already fed both rows, so the state is the one two token steps leave: publish both
    // and take the next token from the pass's own row (`engine.Argmax()` is that row's argmax, and
    // a sampled request's next step draws from it).
    emit(current);
    runner_state.set_position(runner_state.position() + 1);
    emit(draft);
    runner_state.set_position(runner_state.position() + 1);
    runner_state.set_hidden_valid(true);
  } else if (accepted) {
    // The draft would have ended the turn, and a terminating token is never published nor fed, so
    // the two rows the pass appended cannot be kept: replay the trunk's own token instead and let
    // this step report the stop.
    engine.RestoreState();
    emit(current);
    AdvanceLocked(runner_state, current);
    step.stop = true;
  } else {
    // A rejected round keeps the trunk's own token and replays it: the pass's state carries the
    // draft's row, which this step never publishes. Greedy replays one token step and is done; the
    // sampled form also publishes the residual draw, which needs the same one step to be fed.
    emit(current);
    engine.RestoreState();
    AdvanceLocked(runner_state, current);
    if (!greedy) {
      if (stops(replaced)) {
        step.stop = true;
      } else {
        emit(replaced);
        AdvanceLocked(runner_state, replaced);
      }
    }
  }
  const double round_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - round_begin)
                              .count();
  runner_state.NoteSpecRound(round_ms, accepted);
  return step;
}

bool Ling3Runner::CanContinue(const TextRunnerState&, std::size_t prompt_tokens) const {
  // Gufo checks prefix identity and boundary first. This query runs before it
  // reconciles the newly bound runner position. All rows and the head output
  // are present, including when the entire prompt was restored.
  return prompt_tokens <= impl_->max_context;
}

std::size_t Ling3Runner::CheckpointPosition(const TextRunnerState& state) const {
  return static_cast<const Ling3RunnerState&>(state).position();
}

}  // namespace gufo::ext::ling3_air
