// Config and weight-map validation against a real GGUF.
//
// Usage: config_test [model.gguf]   (else $LING3_GGUF; without one it skips)

#include <cstdio>
#include <cstdlib>
#include <string>

#include <gufo/ext/gguf_reader.hpp>

#include "src/config.hpp"
#include "src/weights.hpp"

namespace {

std::string ModelPath(int argc, char** argv) {
  if (argc > 1) {
    return argv[1];
  }
  const char* env = std::getenv("LING3_GGUF");
  return env == nullptr ? std::string() : std::string(env);
}

}  // namespace

int main(int argc, char** argv) {
  namespace ling = gufo::ext::ling3_air;
  const std::string model_path = ModelPath(argc, argv);
  if (model_path.empty()) {
    std::printf("SKIP: set LING3_GGUF or pass the model .gguf path\n");
    return 77;
  }

  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "cannot open %s: %s\n", model_path.c_str(),
                 error.c_str());
    return 2;
  }

  ling::Ling3Config config;
  if (!ling::ParseConfig(*reader, &config, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::printf("%s\n", ling::DescribeConfig(config).c_str());

  std::string kinds;
  for (std::uint32_t il = 0; il < config.n_layer_total; ++il) {
    kinds += config.IsKda(il) ? 'K' : 'M';
  }
  std::printf("layers: %s\n", kinds.c_str());

  ling::Ling3Weights weights;
  if (!ling::LoadWeights(*reader, config, &weights, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::printf("%s\n", ling::DescribeWeights(weights).c_str());

  // `LING3_BYTES=1` prints the campaign-2 bytes-per-token/pass accounting: one line per scope, from
  // the mapped tensors the kernels read. `LING3_BYTES_ROWS` sets the pass width (default 2 420, the
  // pp2048 fixture's row count after framing).
  if (const char* bytes_knob = std::getenv("LING3_BYTES");
      bytes_knob != nullptr && std::atoi(bytes_knob) != 0) {
    const char* rows_env = std::getenv("LING3_BYTES_ROWS");
    const std::uint64_t rows =
        rows_env != nullptr && std::atoi(rows_env) > 0 ? std::strtoull(rows_env, nullptr, 10) : 2420;
    std::printf("%s\n", ling::DescribeActiveBytes(config, weights, 1).c_str());
    std::printf("%s\n", ling::DescribeActiveBytes(config, weights, rows).c_str());
    // The MLA cache is the one term that depends on context depth; print it at the depth(s) the
    // per-change gate measures so the join with `LING3_PROFILE` needs no second model of the cache.
    // `LING3_BYTES_DEPTH` is a comma-separated list (0,512,2048,8192,32768 by default).
    const char* depths_env = std::getenv("LING3_BYTES_DEPTH");
    const std::string depths = depths_env == nullptr ? "0,512,2048,8192,32768" : depths_env;
    std::size_t start = 0;
    while (start <= depths.size()) {
      const std::size_t comma = depths.find(',', start);
      const std::string one = depths.substr(start, comma - start);
      if (!one.empty()) {
        std::printf("%s\n", ling::DescribeCacheBytes(config, std::strtoull(one.c_str(), nullptr, 10)).c_str());
      }
      if (comma == std::string::npos) {
        break;
      }
      start = comma + 1;
    }
  }

  int failures = 0;
  const auto check = [&failures](bool condition, const char* what) {
    if (!condition) {
      std::printf("FAIL: %s\n", what);
      ++failures;
    }
  };
  check(config.KdaCount() == 35, "35 KDA blocks");
  check(config.MlaCount() == 8, "7 MLA blocks plus the MLA MTP block");
  check(config.n_layer_total == weights.layers.size(), "one weight set per block");
  check(config.kind[config.n_layer] == ling::LayerKind::kMla,
        "the MTP block is MLA");
  check(weights.layers[config.n_layer].nextn_eh_proj.Valid(),
        "the MTP block has its nextn tensors");
  check(!weights.layers[config.n_layer].dense, "the MTP block is MoE");
  check(config.sampling_top_k == 20, "top_k 20");
  check(config.sampling_temperature > 0.99f && config.sampling_temperature < 1.01f,
        "temperature 1.0");
  check(config.sampling_top_p > 0.94f && config.sampling_top_p < 0.96f, "top_p 0.95");
  check(weights.total_bytes > 70ull * 1024 * 1024 * 1024,
        "the mapped weights are the full model (>70 GiB)");

  std::printf("config: %d failures\n", failures);
  return failures == 0 ? 0 : 1;
}
