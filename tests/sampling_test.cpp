// Sampling policy: which steps the runner answers with the engine's argmax, and which
// it hands to the host's `SamplerState`.
//
// The policy is GPU-free (src/sampling_policy.hpp), so this test drives it with
// synthetic logit rows and real `SamplerState`s: no model, no device, and it runs in
// every ctest invocation.
//
// Usage: ling3_air_sampling_test   (no arguments, no fixtures)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

#include <gufo/ext/sampling.hpp>

#include "src/sampling_policy.hpp"
#include "src/speculative_policy.hpp"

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

void TestAcceptanceEdges() {
  // q(d) = 0 can never happen from a real draw, and must never be accepted if it does.
  Check(!ling3::AcceptDraft(0.0, 0.0, 1.0), "a draft with no probability is never accepted");
  // p(d) >= q(d) accepts every uniform draw below 1.
  for (double u = 0.0; u < 1.0; u += 0.125) {
    Check(ling3::AcceptDraft(u, 0.25, 0.25), "p >= q accepts every draw");
  }
  // p(d) = q(d) / 2 accepts half the draws.
  std::size_t accepted = 0;
  for (int i = 0; i < 1000; ++i) {
    const double u = (i + 0.5) / 1000.0;
    if (ling3::AcceptDraft(u, 0.4, 0.2)) ++accepted;
  }
  Check(accepted == 500, "acceptance probability is min(1, p/q)");
}

/// The distributional check: with a draft distribution q, the rule
/// "draw d ~ q, accept with min(1, p/q), else draw from the residual" must publish tokens
/// distributed as the target p -- that is what makes temperature > 0 speculation exact rather
/// than approximate. Empirical frequencies are compared with p over a full row, with a binomial
/// bound per token so the test is a statistic rather than a coincidence.
void TestRejectionSamplingIsExact() {
  sampling::SamplingConfig config;
  config.temperature = 1.0F;
  config.top_k = 12;
  config.seed = 20261205;
  // The target row and a different draft head row, so q != p and rejections actually happen.
  std::vector<float> target_row(64);
  std::vector<float> draft_row(64);
  for (std::size_t i = 0; i < target_row.size(); ++i) {
    target_row[i] = 2.0F * std::cos(0.7F * static_cast<float>(i)) + 0.3F * static_cast<float>(i % 5);
    draft_row[i] = 1.7F * std::sin(0.5F * static_cast<float>(i)) + 0.25F * static_cast<float>(i % 7);
  }
  sampling::SamplerState target(config);
  sampling::SamplerState draft_state = target.WithoutConstraint();
  const sampling::SamplingDistribution p = target.Distribution(std::span<const float>(target_row));
  const sampling::SamplingDistribution q =
      draft_state.Distribution(std::span<const float>(draft_row));
  Check(p.entries().size() >= 2 && q.entries().size() >= 2, "both distributions keep tokens");
  std::vector<std::size_t> counts(target_row.size(), 0);
  constexpr std::size_t kDraws = 400000;
  std::size_t rejections = 0;
  std::uint64_t* rng = target.mutable_rng_state();
  for (std::size_t i = 0; i < kDraws; ++i) {
    const sampling::TokenId drawn = q.Sample(rng);
    const double uniform = sampling::Uniform(rng);
    if (ling3::AcceptDraft(uniform, q.probability(drawn), p.probability(drawn))) {
      ++counts[drawn];
      continue;
    }
    ++rejections;
    const sampling::TokenId residual =
        ling3::SampleRejectionResidual(target, std::span<const float>(target_row), q);
    ++counts[residual];
  }
  double worst_sigma = 0.0;
  double total_variation = 0.0;
  for (std::size_t token = 0; token < counts.size(); ++token) {
    const double expected = p.probability(static_cast<sampling::TokenId>(token));
    const double observed = static_cast<double>(counts[token]) / static_cast<double>(kDraws);
    total_variation += std::fabs(observed - expected);
    // The binomial standard error of this token's frequency, so the bound is a statistic and not
    // a hand-tuned epsilon.
    const double sigma = std::sqrt(expected * (1.0 - expected) / kDraws) + 1e-9;
    worst_sigma = std::max(worst_sigma, std::fabs(observed - expected) / sigma);
  }
  total_variation *= 0.5;
  std::printf("     rejection sampling: %zu of %zu draws rejected, TV %.4f, worst %.2f sigma\n",
              rejections, kDraws, total_variation, worst_sigma);
  Check(rejections > 0, "the rejection branch was exercised");
  Check(worst_sigma < 6.0, "every token's frequency is within 6 sigma of the target p");
  Check(total_variation < 0.01, "total variation from the target p is under 1 %");
}

}  // namespace

int main() {
  TestGreedyUsesArgmax();
  TestSampledStep();
  TestTopKOne();
  TestRepeatPenalty();
  TestSeedIsDeterministic();
  TestAcceptanceEdges();
  TestRejectionSamplingIsExact();
  std::printf("sampling policy: %zu failures\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
