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

/// The output state the rendered prompt puts the model in: an open reasoning
/// span while thinking is enabled (unset defaults on), and text after a closed
/// span when it is disabled. The host needs this to split `reasoning_content`
/// from `content` and to drop the separator after a close the prompt wrote.
[[nodiscard]] ext::InitialOutputState InitialOutputStateFor(const ChatRequest& request);

/// The model's reasoning framing as the template writes it and the model emits
/// it: `open` starts a thought, `close` ends it. The host's default delimiters
/// are the Qwen-style ones, which never occur in this model's output, so the
/// runner has to report these or reasoning leaks into `content`.
[[nodiscard]] ext::ReasoningMarkup ReasoningMarkupForModel();

/// Text the runner tokenizes for a request with no images. Everything before the
/// generation prompt is the same for both thinking states, so a disabled-thinking
/// request changes only the trailing suffix and prompt prefixes stay cache-comparable.
[[nodiscard]] std::string RenderPromptText(const ChatRequest& request);

}  // namespace gufo::ext::ling3_air::text
