#include "src/sampling_policy.hpp"

namespace gufo::ext::ling3_air {

bool TakesArgmax(const sampling::SamplerState& sampler, sampling::TokenId argmax) {
  // `CanSelectArgmax` can throw for an argmax outside a constraint vocabulary; the
  // engine's argmax is always inside the model's, and the constraint's vocabulary is
  // the model's tokenizer, so a throw here would be a host contract violation worth
  // surfacing rather than swallowing.
  return sampler.config().can_use_unmodified_argmax() ||
         sampler.CanSelectArgmax(argmax);
}

}  // namespace gufo::ext::ling3_air
