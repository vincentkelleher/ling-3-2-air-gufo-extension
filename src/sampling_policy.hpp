// Per-step sampling policy: argmax or sampler.
//
// The engine's cheap answer is the device argmax, and most requests want exactly that:
// temperature 0 with no constraint, reasoning budget or penalty keeps the greedy path
// byte-identical to what this runner served before sampling existed
// (`SamplingConfig::can_use_unmodified_argmax`). Everything else — temperature above
// zero, a grammar, a reasoning budget, repeat/frequency/presence penalties — is decided
// by the host's `SamplerState` over the full logit row, which the runner copies to the
// host only for those steps.
#pragma once

#include <span>
#include <utility>

#include <gufo/ext/sampling.hpp>

namespace gufo::ext::ling3_air {

/// True when `argmax` is the request's next token without sampling.
///
/// `can_use_unmodified_argmax` is the plain greedy request. `CanSelectArgmax` adds the
/// cases where the sampler's own state already fixes the answer to the raw argmax: a
/// reasoning budget forcing that token, or a grammar that admits it. Both are host
/// decisions; the runner only asks.
[[nodiscard]] bool TakesArgmax(const sampling::SamplerState& sampler,
                               sampling::TokenId argmax);

/// The token for one decode step.
///
/// `row` returns the full-vocabulary logit row of the last forward, and is called only
/// when the sampler owns the step: a greedy request never pays the device-to-host copy.
/// `SamplerState::Sample` applies penalties, temperature, top-k, top-p, min-p and the
/// constraint mask in the host's fixed order, so the filters are not re-implemented
/// here. The host accepts the returned token into the same sampler after `SelectNext`
/// returns, so this must not accept it.
template <typename RowFn>
[[nodiscard]] sampling::TokenId SelectStepToken(sampling::SamplerState& sampler,
                                                sampling::TokenId argmax,
                                                RowFn&& row) {
  if (TakesArgmax(sampler, argmax)) {
    return argmax;
  }
  return sampler.Sample(std::forward<RowFn>(row)());
}

}  // namespace gufo::ext::ling3_air
