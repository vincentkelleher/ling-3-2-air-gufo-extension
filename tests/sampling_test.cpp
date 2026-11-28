// Sampling policy: which steps the runner answers with the engine's argmax, and which
// it hands to the host's `SamplerState`.
//
// The policy is GPU-free (src/sampling_policy.hpp), so this test drives it with
// synthetic logit rows and real `SamplerState`s: no model, no device, and it runs in
// every ctest invocation.
//
// Usage: ling3_air_sampling_test   (no arguments, no fixtures)

#include <cmath>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

#include <gufo/ext/sampling.hpp>

#include "src/sampling_policy.hpp"

namespace {

namespace sampling = gufo::sampling;
namespace ling3 = gufo::ext::ling3_air;

std::size_t g_failures = 0;

void Check(bool condition, const std::string& what) {
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
    return;
  }
  ++g_failures;
  std::printf("FAIL %s\n", what.c_str());
}

/// Counts row fetches, so a fast path that copied the row would show up as a failure.
struct Row {
  std::vector<float> values;
  mutable std::size_t fetches{0};

  [[nodiscard]] std::span<const float> Get() const {
    ++fetches;
    return std::span<const float>(values);
  }
};

void TestGreedyUsesArgmax() {
  sampling::SamplingConfig config;  // temperature 0, no filters: the model's defaults
  sampling::SamplerState sampler(config);
  Row row{{5.0F, 0.0F, 1.0F}};
  Check(ling3::TakesArgmax(sampler, /*argmax=*/0), "temperature 0 takes the argmax");
  const auto token = ling3::SelectStepToken(sampler, /*argmax=*/0, [&] { return row.Get(); });
  Check(token == 0, "temperature 0 returns the argmax unchanged");
  Check(row.fetches == 0, "temperature 0 never copies the logit row");
}

void TestSampledStep() {
  sampling::SamplingConfig config;
  config.temperature = 1.0F;
  config.seed = 1234;
  sampling::SamplerState sampler(config);
  // The row's best token is 2, while the "device argmax" passed in says 0: a sampled
  // step must use the row, not the argmax.
  Row row{{0.0F, 1.0F, 90.0F}};
  Check(!ling3::TakesArgmax(sampler, /*argmax=*/0), "temperature 1 does not take the argmax");
  const auto token = ling3::SelectStepToken(sampler, /*argmax=*/0, [&] { return row.Get(); });
  Check(token == 2, "temperature 1 samples the row's best token");
  Check(row.fetches == 1, "temperature 1 fetches the logit row once");
}

void TestTopKOne() {
  sampling::SamplingConfig config;
  config.temperature = 1.0F;
  config.top_k = 1;
  sampling::SamplerState sampler(config);
  Row row{{0.0F, 1.0F, 90.0F}};
  Check(!ling3::TakesArgmax(sampler, /*argmax=*/0), "top-k 1 at temperature 1 samples");
  const auto token = ling3::SelectStepToken(sampler, /*argmax=*/0, [&] { return row.Get(); });
  Check(token == 2, "top-k 1 keeps the row's best token, not the passed argmax");
}

void TestRepeatPenalty() {
  // temperature 0 still needs the sampler when a penalty is on: the raw argmax is 0, but
  // token 0 is in the history, so the penalised row prefers token 1.
  sampling::SamplingConfig config;
  config.repeat_penalty = 1.5F;
  const sampling::TokenId history[] = {0};
  sampling::SamplerState sampler(config, std::span<const sampling::TokenId>(history));
  Row row{{10.0F, 9.0F}};
  Check(!ling3::TakesArgmax(sampler, /*argmax=*/0),
        "repeat penalty at temperature 0 does not take the raw argmax");
  const auto token = ling3::SelectStepToken(sampler, /*argmax=*/0, [&] { return row.Get(); });
  Check(token == 1, "repeat penalty demotes the repeated token");
}

void TestSeedIsDeterministic() {
  // Two samplers with the same seed and history must agree, which is what makes a
  // temperature>0 request reproducible through the same code path.
  const auto run = [] {
    sampling::SamplingConfig config;
    config.temperature = 1.0F;
    config.seed = 7;
    config.top_k = 4;
    sampling::SamplerState sampler(config);
    Row row{{1.0F, 1.0F, 1.0F, 1.0F, 1.0F}};
    sampling::TokenId tokens[8] = {};
    for (auto& token : tokens) {
      token = ling3::SelectStepToken(sampler, /*argmax=*/0, [&] { return row.Get(); });
      sampler.Accept(token);
    }
    return std::vector<sampling::TokenId>(tokens, tokens + 8);
  };
  Check(run() == run(), "same seed and history give the same sampled tokens");
}

}  // namespace

int main() {
  TestGreedyUsesArgmax();
  TestSampledStep();
  TestTopKOne();
  TestRepeatPenalty();
  TestSeedIsDeterministic();
  std::printf("sampling policy: %zu failures\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
