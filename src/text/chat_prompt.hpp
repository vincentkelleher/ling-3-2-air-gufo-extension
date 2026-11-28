// The prompt text the serving runner tokenizes. It keeps the runner's simplified
// role framing, but the generation prompt comes from the chat template so thinking
// on and off cannot drift apart between the runner and `RenderChat`.
#pragma once

#include <string>

#include <gufo/ext/text.hpp>

namespace gufo::ext::ling3_air::text {

/// The chat template spells roles in upper case.
[[nodiscard]] const char* RoleName(ChatRole role);

/// Appends the generation prompt the request's reasoning mode asks for. With
/// thinking disabled the reasoning span is closed in the prompt, matching
/// `RenderChat`, so the model starts its answer instead of an unrequested thought.
void AppendGenerationPrompt(const ChatRequest& request, std::string* text);

/// Text the runner tokenizes for a request with no images. Everything before the
/// generation prompt is the same for both thinking states, so a disabled-thinking
/// request changes only the trailing suffix and prompt prefixes stay cache-comparable.
[[nodiscard]] std::string RenderPromptText(const ChatRequest& request);

}  // namespace gufo::ext::ling3_air::text
