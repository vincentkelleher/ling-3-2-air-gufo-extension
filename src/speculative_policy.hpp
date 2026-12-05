// Speculative acceptance for a stochastic sampler.
//
// Greedy speculation is exact by construction: a draft is published only when the trunk's own
// argmax agrees with it, so every served token is a token the token path would have produced.
// Temperature above zero needs the sampling rule instead, because "the trunk would have drawn
// this draft" is a statement about a distribution, not about one token:
//
//   draw d ~ q (the draft head's own distribution), accept with probability min(1, p(d)/q(d)),
//   and on rejection draw from the residual (p - q)+ / sum((p - q)+).
//
// With p the request's target distribution at that position (the host's `SamplerState` applied to
// the trunk's verified logit row) and q the draft's, the published token is distributed exactly as
// p -- that is what makes the speculation invisible in the served distribution rather than merely
// close to it. The two pieces that can go wrong are the comparison itself and the residual draw, so
// both live here, in one place, with a distributional test in tests/sampling_test.cpp; the runner
// only supplies p and q.
#pragma once

#include <span>
#include <vector>

#include <gufo/ext/sampling.hpp>

namespace gufo::ext::ling3_air {

namespace sampling = ::gufo::sampling;

/// True when the draft is accepted: `u` is a uniform draw in [0, 1), `draft_prob` is q(d) and
/// `target_prob` is p(d). The closed form is `u * q(d) < p(d)`, which is `u < min(1, p/q)` without
/// the division; a zero q(d) (a draft the head cannot draw) never reaches here.
[[nodiscard]] inline bool AcceptDraft(double uniform, double draft_prob,
                                      double target_prob) noexcept {
  return draft_prob > 0.0 && uniform * draft_prob < target_prob;
}

/// The residual draw for a rejected draft: `(p - q)+` normalised, sampled by the host's own
/// sampler so its filtering order and normalisation are the ones the request would have used.
///
/// `q` is the draft's **whole** distribution, not just its mass at the rejected token: `(p - q)+`
/// is only `p`'s complement when the whole proposal is subtracted. Subtracting one token's
/// probability leaves the rest of q's mass in the residual and biases the published distribution --
/// the distributional test in tests/sampling_test.cpp measures 17.8 % total variation for that
/// form against 0.2 % for this one.
[[nodiscard]] inline sampling::TokenId SampleRejectionResidual(
    sampling::SamplerState& tentative, std::span<const float> target_logits,
    const sampling::SamplingDistribution& q) {
  std::vector<sampling::TokenId> ids;
  std::vector<float> probabilities;
  ids.reserve(q.entries().size());
  probabilities.reserve(q.entries().size());
  for (const auto& entry : q.entries()) {
    ids.push_back(entry.token);
    probabilities.push_back(static_cast<float>(entry.value));
  }
  return tentative.SampleResidual(target_logits, std::span<const sampling::TokenId>(ids),
                                  std::span<const float>(probabilities));
}

}  // namespace gufo::ext::ling3_air
