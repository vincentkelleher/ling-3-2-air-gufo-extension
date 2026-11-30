// End-to-end forward: load the model on the GPU, decode a few tokens and
// report the token ids and the decode rate.
//
// Usage: forward_test [model.gguf] [steps] [start-token]
//   (defaults: $LING3_GGUF, 8 steps, 156891 = <|startoftext|>)

#include <chrono>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <vector>

#include <gufo/ext/gguf_reader.hpp>

#include <cmath>
#include <cstring>

#include <gufo/ext/experimental/ggml_dequant.hpp>

#include "src/config.hpp"
#include "src/engine.hpp"
#include "src/text/tokenizer.hpp"
#include "src/weights.hpp"

int main(int argc, char** argv) {
  namespace ling = gufo::ext::ling3_air;

  std::string model_path;
  if (argc > 1) {
    model_path = argv[1];
  } else if (const char* env = std::getenv("LING3_GGUF")) {
    model_path = env;
  }
  if (model_path.empty()) {
    std::printf("SKIP: set LING3_GGUF or pass the model .gguf path\n");
    return 77;
  }
  const int steps = argc > 2 ? std::atoi(argv[2]) : 8;
  std::string prompt = argc > 3 ? argv[3] : std::string();
  // A file avoids shell quoting for prompts with markers like <|role_end|>.
  if (const char* file = std::getenv("LING3_PROMPT_FILE")) {
    std::ifstream input(file, std::ios::binary);
    if (!input) {
      std::fprintf(stderr, "cannot read %s\n", file);
      return 2;
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    prompt = buffer.str();
  }
  const bool use_prompt = !prompt.empty();

  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "cannot open %s: %s\n", model_path.c_str(), error.c_str());
    return 2;
  }
  ling::Ling3Config config;
  if (!ling::ParseConfig(*reader, &config, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  ling::Ling3Weights weights;
  if (!ling::LoadWeights(*reader, config, &weights, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }

  ling::EngineOptions options;
  options.max_context = 4096;
  if (const char* ctx = std::getenv("LING3_CONTEXT")) {
    options.max_context = static_cast<std::uint32_t>(std::atoi(ctx));
  }
  const auto create_start = std::chrono::steady_clock::now();
  auto engine = ling::Engine::Create(*reader, config, weights, options, &error);
  if (!engine) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - create_start)
          .count();
  std::printf("loaded %.2f GiB of weights in %.1f s (vocab %u)\n",
              engine->DeviceBytes() / 1073741824.0, load_seconds,
              engine->VocabSize());

  std::vector<ling::text::TokenId> prompt_tokens;
  auto tokenizer = ling::text::Tokenizer::CreateFromGguf(*reader, &error);
  if (use_prompt) {
    if (tokenizer == nullptr) {
      std::fprintf(stderr, "tokenizer: %s\n", error.c_str());
      return 1;
    }
    const std::string framed =
        std::getenv("LING3_RAW_PROMPT") != nullptr
            ? prompt
            : ("<role>SYSTEM</role>detailed thinking off<|role_end|>"
               "<role>HUMAN</role>" + prompt +
               "<|role_end|><role>ASSISTANT</role>\n<think" ">");
    prompt_tokens = tokenizer->Encode(framed, /*parse_special=*/true);
    std::printf("prompt: %zu tokens\n", prompt_tokens.size());
    if (std::getenv("LING3_PRINT_PROMPT_IDS") != nullptr) {
      std::printf("prompt ids:");
      for (const auto id : prompt_tokens) std::printf(" %d", static_cast<int>(id));
      std::printf("\n");
    }
  }
  // A restored frontier must continue a prompt exactly: the tokens of a 77-row pass split
  // 64 + 13 have to produce the 77-row pass's logits bit for bit, whether the second half
  // follows the first in the same process or starts from the checkpoint the serving cache
  // would hand back. LING3_PREFILL_SPLIT=1 runs the three-way comparison and exits.
  if (use_prompt && std::getenv("LING3_PREFILL_SPLIT") != nullptr) {
    constexpr std::size_t kSplit = 64;
    if (prompt_tokens.size() <= kSplit) {
      std::printf("SKIP: prompt is %zu tokens, need more than %zu\n",
                  prompt_tokens.size(), kSplit);
      return 77;
    }
    const std::size_t rows = prompt_tokens.size();
    const std::size_t tail = rows - kSplit;
    std::vector<std::int32_t> split_tokens(prompt_tokens.begin(), prompt_tokens.end());
    const auto ids = [&split_tokens](std::size_t at) { return split_tokens.data() + at; };
    std::vector<float> logits(engine->VocabSize());
    const auto hash = [](const std::vector<float>& row) {
      std::uint64_t value = 1469598103934665603ull;
      const auto* bytes = reinterpret_cast<const std::byte*>(row.data());
      for (std::size_t i = 0; i < row.size() * sizeof(float); ++i) {
        value = (value ^ static_cast<std::uint64_t>(bytes[i])) * 1099511628211ull;
      }
      return value;
    };
    std::vector<float> cold;
    std::vector<float> split;
    std::vector<float> restored;
    std::vector<std::byte> checkpoint(ling::Engine::ServingBytes(config, options.max_context));
    std::printf("prefill split: %zu prompt tokens, cold %zu vs %zu+%zu\n", rows, rows,
                kSplit, tail);
    if (!engine->ClearServingState() ||
        !engine->PrefillChunk(ids(0), rows, 0, -1, &error)) {
      std::fprintf(stderr, "cold prefill: %s\n", error.c_str());
      return 1;
    }
    engine->ReadLogits(logits.data());
    cold = logits;
    if (!engine->ClearServingState() ||
        !engine->PrefillChunk(ids(0), kSplit, 0, -1, &error) ||
        !engine->PrefillChunk(ids(kSplit), tail, kSplit, -1, &error)) {
      std::fprintf(stderr, "split prefill: %s\n", error.c_str());
      return 1;
    }
    engine->ReadLogits(logits.data());
    split = logits;
    // The restore-style split: a checkpoint after the first pass, the state cleared and
    // loaded back exactly as the serving cache restores it, then the tail.
    if (!engine->ClearServingState() ||
        !engine->PrefillChunk(ids(0), kSplit, 0, -1, &error) ||
        !engine->SaveServingState(checkpoint) || !engine->ClearServingState() ||
        !engine->LoadServingState(checkpoint) ||
        !engine->PrefillChunk(ids(kSplit), tail, kSplit, -1, &error)) {
      std::fprintf(stderr, "restored split: %s\n", error.c_str());
      return 1;
    }
    engine->ReadLogits(logits.data());
    restored = logits;
    const auto compare = [&cold](const std::vector<float>& other, const char* what) {
      std::size_t differing = 0;
      float worst = 0.0f;
      std::size_t worst_index = 0;
      for (std::size_t i = 0; i < cold.size(); ++i) {
        if (std::memcmp(&cold[i], &other[i], sizeof(float)) != 0) ++differing;
        const float diff = std::fabs(cold[i] - other[i]);
        if (diff > worst) {
          worst = diff;
          worst_index = i;
        }
      }
      std::printf("prefill split: %s %zu of %zu logits differ, worst %.3g (at %zu)\n",
                  what, differing, cold.size(), static_cast<double>(worst),
                  worst_index);
      return differing;
    };
    std::printf("prefill split: cold logits %016llx, split %016llx, restored %016llx\n",
                static_cast<unsigned long long>(hash(cold)),
                static_cast<unsigned long long>(hash(split)),
                static_cast<unsigned long long>(hash(restored)));
    const std::size_t split_differing = compare(split, "64+13");
    const std::size_t restored_differing = compare(restored, "checkpoint 64+13");
    return split_differing == 0 && restored_differing == 0 ? 0 : 1;
  }

  // The embedding row is the engine's only custom dequantization path.
  {
    std::vector<float> device_row(weights.token_embd.Cols() == 0 ? config.n_embd
                                                                 : config.n_embd);
    const std::int32_t probe_token = 1000;
    engine->DebugEmbedding(probe_token, device_row.data());
    std::vector<float> reference(config.n_embd, 0.0f);
    const std::size_t row_bytes =
        weights.token_embd.bytes / static_cast<std::size_t>(config.n_vocab);
    const auto* base = static_cast<const std::uint8_t*>(weights.token_embd.data) +
                       static_cast<std::size_t>(probe_token) * row_bytes;
    std::printf("embedding row %d: %zu bytes/row\n", probe_token, row_bytes);
    double worst = 0.0;
    double magnitude = 0.0;
    if (weights.token_embd.type == gufo::core::GgmlType::kQ8_0) {
      for (std::size_t b = 0; b < config.n_embd / 32; ++b) {
        const auto* block = base + b * 34;
        std::uint16_t bits;
        std::memcpy(&bits, block, sizeof(bits));
        const float d = gufo::quant::Fp16ToFloat(bits);
        for (int j = 0; j < 32; ++j) {
          const float value =
              d * static_cast<float>(static_cast<std::int8_t>(block[2 + j]));
          const std::size_t index = b * 32 + j;
          worst = std::fabs(static_cast<double>(device_row[index]) - value) > worst
                      ? std::fabs(static_cast<double>(device_row[index]) - value)
                      : worst;
          magnitude = std::fabs(value) > magnitude ? std::fabs(value) : magnitude;
        }
      }
    }
    std::printf("embedding check: worst abs error %.3g (values up to %.3g)\n", worst,
                magnitude);
  }

  // Chunked path, stage 1: embeddings plus the M-row RMSNorm, against a host
  // computation from the same embeddings and block 0's norm weight.
  if (use_prompt && std::getenv("LING3_CHUNK_STAGE1") != nullptr) {
    const std::size_t rows = prompt_tokens.size() < 8 ? prompt_tokens.size() : 8;
    std::vector<std::int32_t> ids(rows);
    for (std::size_t i = 0; i < rows; ++i) ids[i] = static_cast<std::int32_t>(prompt_tokens[i]);
    std::vector<float> x(rows * config.n_embd), h(rows * config.n_embd);
    engine->DebugChunkStage1(ids.data(), rows, x.data(), h.data());
    const auto* norm_weight =
        static_cast<const float*>(weights.layers[0].attn_norm.data);
    double worst = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
      double sum = 0.0;
      for (std::size_t i = 0; i < config.n_embd; ++i) {
        const double v = x[r * config.n_embd + i];
        sum += v * v;
      }
      const double scale = 1.0 / std::sqrt(sum / config.n_embd + config.rms_eps);
      for (std::size_t i = 0; i < config.n_embd; ++i) {
        const double expected = x[r * config.n_embd + i] * scale * norm_weight[i];
        const double diff = std::fabs(h[r * config.n_embd + i] - expected);
        worst = diff > worst ? diff : worst;
      }
    }
    std::printf("chunk stage1: %zu rows, norm worst abs diff %.3g\n", rows, worst);
    const float projection = engine->DebugChunkProjectionDiff(rows);
    std::printf("chunk stage2: batched projection vs per-row GEMV worst abs diff %.3g\n",
                projection);
    const double projection_tolerance =
        weights.layers[0].kda_q.type == gufo::core::GgmlType::kQ8_0 ? 0.0 : 1e-4;
    return (worst <= 1e-5 && projection <= projection_tolerance) ? 0 : 1;
  }

  // Bisect hook: run the chunked path up to block N and dump its activations, so
  // they can be compared with the sequential path's per-block dumps.
  if (use_prompt && std::getenv("LING3_CHUNK_BLOCK") != nullptr) {
    const std::int32_t block = std::atoi(std::getenv("LING3_CHUNK_BLOCK"));
    // Chunk the whole prompt so the last-token logits are comparable with the
    // sequential run (except in the bisect case, which stops inside one chunk).
    const auto chunk_start = std::chrono::steady_clock::now();
    std::size_t chunk_size = 8;
    if (const char* env = std::getenv("LING3_CHUNK_SIZE")) {
      chunk_size = static_cast<std::size_t>(std::atoi(env));
    }
    if (chunk_size == 0) chunk_size = 8;
    if (prompt_tokens.size() < chunk_size) chunk_size = prompt_tokens.size();
    std::vector<std::int32_t> ids(chunk_size);
    std::size_t consumed = 0;
    std::size_t chunk = 0;
    while (consumed < prompt_tokens.size()) {
      chunk = prompt_tokens.size() - consumed < chunk_size ? prompt_tokens.size() - consumed
                                                          : chunk_size;
      for (std::size_t i = 0; i < chunk; ++i) {
        ids[i] = static_cast<std::int32_t>(prompt_tokens[consumed + i]);
      }
      if (!engine->PrefillChunk(ids.data(), chunk,
                                static_cast<std::uint32_t>(consumed), block, &error)) {
        std::fprintf(stderr, "chunk: %s\n", error.c_str());
        return 1;
      }
      consumed += chunk;
      if (block >= 0) break;  // bisect mode only runs the first chunk
    }
    std::vector<float> rows(chunk * config.n_embd);
    engine->ReadChunkActivations(chunk, rows.data());
    FILE* file = std::fopen("/work/chunk_x.bin", "wb");
    if (file != nullptr) {
      std::fwrite(rows.data(), sizeof(float), rows.size(), file);
      std::fclose(file);
    }
    if (block < 0) {
      const double seconds = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - chunk_start)
                                 .count();
      std::printf("chunk full: %zu tokens in %.3f s = %.2f tok/s, argmax %d\n",
                  consumed, seconds, consumed / seconds,
                  static_cast<int>(engine->Argmax()));
      std::vector<float> logits(engine->VocabSize());
      engine->ReadLogits(logits.data());
      std::printf("chunk logits: max %.3f\n",
                  *std::max_element(logits.begin(), logits.end()));
      return 0;
    }
    std::printf("chunk block %d: %zu rows dumped\n", block, chunk);
    return 0;
  }

  // The serving runner's exact shape for a prompt: every prompt token goes through the
  // chunked pass, the pass's own argmax is the first published token, and each decode step
  // feeds the token it published. `LING3_DECODE_IDS=1` prints one id per step so two fresh
  // processes can be diffed; the decode step is the only part of this path that is not
  // covered by the prefill-split check.
  if (use_prompt && std::getenv("LING3_DECODE_IDS") != nullptr) {
    std::size_t width = 32;
    if (const char* env = std::getenv("LING3_CHUNK_SIZE")) {
      const long value = std::atol(env);
      if (value > 0) width = static_cast<std::size_t>(value);
    }
    const auto digest = [&engine](const char* when) {
      if (std::getenv("LING3_STATE_DIGEST") == nullptr) return;
      const std::vector<double> values = engine->DebugStateDigest();
      double total = 0.0;
      for (const double value : values) total += value;
      std::printf("state digest %s: sum %.9g", when, total);
      for (std::size_t il : {1, 5, 40}) {
        if (il < values.size()) std::printf(" l%zu %.9g", il, values[il]);
      }
      std::printf("\n");
    };
    digest("before prefill");
    if (std::getenv("LING3_CLEAR_STATE") != nullptr && !engine->ClearServingState()) {
      std::fprintf(stderr, "cannot clear the serving state\n");
      return 1;
    }
    digest("after clear");
    std::vector<std::int32_t> ids(prompt_tokens.begin(), prompt_tokens.end());
    for (std::size_t offset = 0; offset < ids.size(); offset += width) {
      const std::size_t count = std::min(ids.size() - offset, width);
      if (!engine->PrefillChunk(ids.data() + offset, count,
                                static_cast<std::uint32_t>(offset), -1, &error)) {
        std::fprintf(stderr, "decode ids prefill: %s\n", error.c_str());
        return 1;
      }
      char when[32];
      std::snprintf(when, sizeof(when), "after pass at %zu", offset);
      digest(when);
    }
    std::size_t position = ids.size();
    std::int32_t token = engine->Argmax();
    std::printf("decode ids:");
    for (int step = 0; step < steps; ++step) {
      std::printf(" %d", static_cast<int>(token));
      if (!engine->ForwardToken(token, static_cast<std::uint32_t>(position++), &error)) {
        std::fprintf(stderr, "decode ids step %d: %s\n", step, error.c_str());
        return 1;
      }
      token = engine->Argmax();
      char when[32];
      std::snprintf(when, sizeof(when), "after step %d", step);
      digest(when);
    }
    std::printf("\n");
    return 0;
  }

  // An explicit id list, so the same contexts as the llama.cpp reference can be fed.
  // Greedy decode from an explicit id list, so the reference comparison starts from the
  // same context instead of two framings of the same prompt.
  if (const char* ids = std::getenv("LING3_GREEDY_FROM_IDS")) {
    std::size_t position = 0;
    for (const char* p = ids; *p != '\0';) {
      char* end = nullptr;
      const long value = std::strtol(p, &end, 10);
      if (end == p) { if (*p == ',') { ++p; continue; } break; }
      if (!engine->ForwardToken(static_cast<std::int32_t>(value),
                                static_cast<std::uint32_t>(position++), &error)) return 1;
      p = end;
    }
    std::printf("ids");
    for (int step = 0; step < steps; ++step) {
      const std::int32_t next = engine->Argmax();
      std::printf(" %d", static_cast<int>(next));
      if (!engine->ForwardToken(next, static_cast<std::uint32_t>(position++), &error)) return 1;
    }
    std::printf("\n");
    return 0;
  }
  if (const char* ids = std::getenv("LING3_TOKEN_IDS")) {
    std::size_t position = 0;
    for (const char* p = ids; *p != '\0';) {
      char* end = nullptr;
      const long value = std::strtol(p, &end, 10);
      if (end == p) { if (*p == ',') { ++p; continue; } break; }
      if (!engine->ForwardToken(static_cast<std::int32_t>(value),
                                static_cast<std::uint32_t>(position++), &error)) {
        std::fprintf(stderr, "token id: %s\n", error.c_str());
        return 1;
      }
      p = end;
    }
    std::vector<float> logits(engine->VocabSize());
    engine->ReadLogits(logits.data());
    const char* out_path = std::getenv("LING3_FINAL_LOGITS_F32");
    if (out_path == nullptr) { std::fprintf(stderr, "set LING3_FINAL_LOGITS_F32\n"); return 2; }
    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
    std::printf("token ids: %zu steps, argmax %d\n", position, static_cast<int>(engine->Argmax()));
    return out ? 0 : 1;
  }

  // Chunked prefill of an explicit id list: exercises the batched kernels (M > 1)
  // for a fixed prefix and dumps the last row's logits, which is what a perplexity
  // check needs (one position per run, identical ids for both knob settings).
  if (const char* ids = std::getenv("LING3_CHUNK_TOKEN_IDS")) {
    std::vector<std::int32_t> tokens;
    for (const char* p = ids; *p != '\0';) {
      char* end = nullptr;
      const long value = std::strtol(p, &end, 10);
      if (end == p) {
        if (*p == ',') {
          ++p;
          continue;
        }
        break;
      }
      tokens.push_back(static_cast<std::int32_t>(value));
      p = end;
    }
    if (tokens.empty()) {
      std::fprintf(stderr, "LING3_CHUNK_TOKEN_IDS is empty\n");
      return 2;
    }
    // The engine buffers one chunk at a time (ling::Engine::kPrefillChunkRows), and the
    // engine-level expression pins the same width: feed the prefix in those chunks,
    // starting each one at the running position so the state is the plain prefill's.
    for (std::size_t offset = 0; offset < tokens.size();
         offset += ling::Engine::kPrefillChunkRows) {
      const std::size_t count =
          std::min(tokens.size() - offset, ling::Engine::kPrefillChunkRows);
      if (!engine->PrefillChunk(tokens.data() + offset, count,
                                static_cast<std::uint32_t>(offset), -1, &error)) {
        std::fprintf(stderr, "chunk ids: %s\n", error.c_str());
        return 1;
      }
    }
    std::vector<float> logits(engine->VocabSize());
    engine->ReadLogits(logits.data());
    const char* out_path = std::getenv("LING3_FINAL_LOGITS_F32");
    if (out_path == nullptr) {
      std::fprintf(stderr, "set LING3_FINAL_LOGITS_F32\n");
      return 2;
    }
    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
    std::printf("chunk ids: %zu rows, argmax %d\n", tokens.size(),
                static_cast<int>(engine->Argmax()));
    return out ? 0 : 1;
  }
  std::int32_t token = use_prompt ? prompt_tokens.front() : 156891;
  std::vector<ling::text::TokenId> produced;
  std::size_t position = 0;
  const auto start_time = std::chrono::steady_clock::now();
  if (use_prompt && std::getenv("LING3_PREFILL_CHUNK") != nullptr) {
    // Ingest the prompt through the chunked path; decode then continues normally.
    // The pass width defaults to the serving path's 32 and can be widened with
    // LING3_CHUNK_SIZE to measure how the chunk width scales (the engine's buffers
    // hold 256 rows).
    std::size_t chunk_width = 32;
    if (const char* env = std::getenv("LING3_CHUNK_SIZE")) {
      const long value = std::atol(env);
      if (value > 0) chunk_width = static_cast<std::size_t>(value);
    }
    const auto chunk_prefill_start = std::chrono::steady_clock::now();
    std::vector<std::int32_t> ids(prompt_tokens.begin(), prompt_tokens.end() - 1);
    std::size_t consumed = 0;
    while (consumed < ids.size()) {
      const std::size_t chunk = ids.size() - consumed < chunk_width ? ids.size() - consumed
                                                                   : chunk_width;
      if (!engine->PrefillChunk(ids.data() + consumed, chunk,
                                static_cast<std::uint32_t>(consumed), -1, &error)) {
        std::fprintf(stderr, "chunk prefill: %s\n", error.c_str());
        return 1;
      }
      consumed += chunk;
    }
    token = static_cast<std::int32_t>(prompt_tokens.back());
    // Decode continues after the ingested prefix: without this the loop restarts
    // at position 0 and overwrites the cache (which also made decode look faster).
    position = ids.size();
    const double chunk_seconds = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - chunk_prefill_start)
                                     .count();
    std::printf("prefill: %zu tokens in %.3f s = %.2f tok/s\n", ids.size(),
                chunk_seconds, ids.size() / chunk_seconds);
  } else if (use_prompt) {
    for (std::size_t i = 0; i + 1 < prompt_tokens.size(); ++i) {
      if (!engine->ForwardToken(static_cast<std::int32_t>(prompt_tokens[i]),
                                static_cast<std::uint32_t>(position++),
                                &error)) {
        std::fprintf(stderr, "prefill: %s\n", error.c_str());
        return 1;
      }
    }
    token = static_cast<std::int32_t>(prompt_tokens.back());
    const double prefill_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time)
            .count();
    std::printf("prefill: %zu tokens in %.3f s = %.2f tok/s\n",
                prompt_tokens.size() - 1, prefill_seconds,
                prompt_tokens.size() > 1 ? (prompt_tokens.size() - 1) / prefill_seconds
                                         : 0.0);
  }
  // Optional depth: fill the cache with one repeated token before timing, so
  // decode is measured with a long context already in place.
  std::size_t depth = 0;
  if (const char* arg = std::getenv("LING3_DEPTH")) {
    depth = static_cast<std::size_t>(std::atoi(arg));
  }
  for (std::size_t i = 0; i < depth; ++i) {
    if (!engine->ForwardToken(156891, static_cast<std::uint32_t>(position++), &error)) {
      std::fprintf(stderr, "prefill: %s\n", error.c_str());
      return 1;
    }
  }
  // MTP: after a trunk step, block 42 predicts the token *after* the one the
  // trunk just picked. Compare that prediction with what the trunk produces on
  // its next step; agreement is what speculative decoding needs to be exact.
  const bool check_mtp = std::getenv("LING3_MTP") != nullptr;
  std::int32_t mtp_prediction = -1;
  std::size_t mtp_compared = 0;
  std::size_t mtp_agreed = 0;
  const auto decode_start = std::chrono::steady_clock::now();
  for (int step = 0; step < steps; ++step) {
    const auto step_start = std::chrono::steady_clock::now();
    if (!engine->ForwardToken(token, static_cast<std::uint32_t>(position++), &error)) {
      std::fprintf(stderr, "step %d: %s\n", step, error.c_str());
      return 1;
    }
    token = engine->Argmax();
    if (check_mtp) {
      if (mtp_prediction >= 0) {
        ++mtp_compared;
        if (mtp_prediction == token) {
          ++mtp_agreed;
        }
      }
      // Draft from this step's hidden state: block 42 at the next position.
      if (!engine->ForwardMtp(token, static_cast<std::uint32_t>(position), &error)) {
        std::fprintf(stderr, "mtp: %s\n", error.c_str());
        return 1;
      }
      mtp_prediction = engine->Argmax();
    }
    produced.push_back(static_cast<ling::text::TokenId>(token));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - step_start)
                          .count();
    std::printf("step %d: token %d in %.1f ms\n", step, static_cast<int>(token), ms);
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_start)
          .count();
  const double total_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time)
          .count();
  (void)total_seconds;

  std::printf("tokens:");
  for (const auto id : produced) {
    std::printf(" %d", static_cast<int>(id));
  }
  std::printf("\n%.2f tok/s over %d steps (%.3f s)\n", steps / seconds, steps,
              seconds);
  if (check_mtp) {
    std::printf("mtp: %zu of %zu predictions matched the trunk\n", mtp_agreed,
                mtp_compared);
  }
  if (use_prompt && tokenizer != nullptr) {
    std::printf("text: %s\n", tokenizer->Decode(produced, false).c_str());
    std::printf("tokens with control:");
    for (const auto id : produced) {
      const std::string piece = tokenizer->Decode({id}, true);
      std::printf(" [%u]%s", static_cast<unsigned>(id), piece.c_str());
    }
    std::printf("\n");
  }
  {
    std::vector<float> logits(engine->VocabSize());
    engine->ReadLogits(logits.data());
    if (const char* path = std::getenv("LING3_FINAL_LOGITS_F32")) {
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
      out.close();
      if (!out) { std::fprintf(stderr, "cannot write logits to %s\n", path); return 1; }
    }
    std::size_t nan_count = 0;
    float minimum = logits[0];
    float maximum = logits[0];
    for (const float value : logits) {
      if (!(value == value)) {
        ++nan_count;
        continue;
      }
      minimum = value < minimum ? value : minimum;
      maximum = value > maximum ? value : maximum;
    }
    std::vector<std::size_t> order(logits.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                      [&logits](std::size_t a, std::size_t b) {
                        return logits[a] > logits[b];
                      });
    std::printf("logits: nan %zu, min %.3f, max %.3f; top5:", nan_count, minimum,
                maximum);
    for (int i = 0; i < 5; ++i) {
      std::printf(" %zu=%.3f", order[i], logits[order[i]]);
    }
    std::printf("\n");
  }
  return 0;
}
