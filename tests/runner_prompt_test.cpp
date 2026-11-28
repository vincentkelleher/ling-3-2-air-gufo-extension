// The runner's prompt framing for the two thinking states. The generation prompt is
// checked on the bytes the runner actually tokenizes, and thinking off may change only
// that trailing suffix: everything before it stays identical so prompt prefixes remain
// cache-comparable.
//
// Host-only: no tokenizer, model, or device is needed.

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include <gufo/ext/text.hpp>

#include "src/text/chat_prompt.hpp"
#include "src/text/chat_template.hpp"

namespace {

namespace text = gufo::ext::ling3_air::text;

std::string Hex(const std::string& value) {
  std::string out;
  const std::size_t start = value.size() > 24 ? value.size() - 24 : 0;
  for (std::size_t i = start; i < value.size(); ++i) {
    char buffer[8];
    std::snprintf(buffer, sizeof(buffer), "%02x ",
                  static_cast<unsigned char>(value[i]));
    out += buffer;
  }
  return out;
}

std::size_t CheckEqual(const std::string& what, const std::string& actual,
                       const std::string& expected) {
  if (actual == expected) {
    std::printf("ok   %s\n", what.c_str());
    return 0;
  }
  std::printf("FAIL %s\n  expected tail: %s\n  actual tail:   %s\n", what.c_str(),
              Hex(expected).c_str(), Hex(actual).c_str());
  return 1;
}

std::size_t CheckTrue(const std::string& what, bool value) {
  if (value) {
    std::printf("ok   %s\n", what.c_str());
    return 0;
  }
  std::printf("FAIL %s\n", what.c_str());
  return 1;
}

}  // namespace

int main() {
  std::size_t failures = 0;

  // Byte literals, so the check does not reason from a displayed spelling.
  const std::string think_open = "\x3c\x74\x68\x69\x6e\x6b\x3e";
  const std::string think_close = "\x3c\x2f\x74\x68\x69\x6e\x6b\x3e";
  const std::string assistant = "<role>ASSISTANT</role>\n";

  const std::string generation_on = assistant + think_open;
  const std::string generation_off = generation_on + think_close;
  failures += CheckEqual("generation prompt, thinking on",
                         text::RenderGenerationPrompt(true), generation_on);
  failures += CheckEqual("generation prompt, thinking off",
                         text::RenderGenerationPrompt(false), generation_off);

  gufo::ext::ChatRequest request;
  request.messages.emplace_back(gufo::ext::ChatRole::kSystem, "sys");
  request.messages.emplace_back(gufo::ext::ChatRole::kUser, "hi");
  const std::string prefix =
      "<role>SYSTEM</role>sys<|role_end|><role>HUMAN</role>hi<|role_end|>";

  // Unset reasoning.enabled keeps the previous behaviour: thinking on.
  const std::string prompt_on = text::RenderPromptText(request);
  failures += CheckEqual("runner prompt, thinking unset defaults on", prompt_on,
                         prefix + generation_on);
  failures += CheckTrue("thinking-on prompt opens the reasoning span",
                        prompt_on.size() >= think_open.size() &&
                            prompt_on.compare(prompt_on.size() - think_open.size(),
                                              think_open.size(), think_open) == 0);

  gufo::ext::ChatRequest thinking_off = request;
  thinking_off.reasoning.enabled = false;
  const std::string prompt_off = text::RenderPromptText(thinking_off);
  failures += CheckEqual("runner prompt, thinking off", prompt_off,
                         prefix + generation_off);

  // The disabled-thinking prompt is the enabled one plus the close marker: the
  // generation suffix is the only difference, so the cache prefix is untouched.
  failures += CheckTrue("thinking off changes only the generation suffix",
                        prompt_off == prompt_on + think_close);

  // AppendGenerationPrompt is the same framing the image path uses after its
  // interleaved marker flush.
  std::string appended_on = prefix;
  text::AppendGenerationPrompt(request, &appended_on);
  std::string appended_off = prefix;
  text::AppendGenerationPrompt(thinking_off, &appended_off);
  failures += CheckEqual("appended generation prompt, thinking on", appended_on,
                         prompt_on);
  failures += CheckEqual("appended generation prompt, thinking off", appended_off,
                         prompt_off);

  // The runner and the standalone template share one generation prompt.
  text::ChatTemplateOptions options;
  options.enable_thinking = false;
  const std::string rendered = text::RenderChat({}, options);
  failures += CheckTrue(
      "RenderChat uses the same disabled-thinking generation prompt",
      rendered.size() >= generation_off.size() &&
          rendered.compare(rendered.size() - generation_off.size(),
                           generation_off.size(), generation_off) == 0);

  // The host splits reasoning from content by the state the prompt left the
  // model in, so it has to follow the same switch as the suffix.
  failures += CheckTrue("initial state, thinking unset opens reasoning",
                        text::InitialOutputStateFor(request) ==
                            gufo::ext::InitialOutputState::kThought);
  failures += CheckTrue("initial state, thinking off is text after the close",
                        text::InitialOutputStateFor(thinking_off) ==
                            gufo::ext::InitialOutputState::kTextAfterThought);
  gufo::ext::ChatRequest thinking_on = request;
  thinking_on.reasoning.enabled = true;
  failures += CheckTrue("initial state, thinking on opens reasoning",
                        text::InitialOutputStateFor(thinking_on) ==
                            gufo::ext::InitialOutputState::kThought);

  // The host splits reasoning from content by these delimiters. Its default
  // Qwen-style pair never occurs in this model's output, so reasoning used to
  // land in `content`.
  const gufo::ext::ReasoningMarkup markup = text::ReasoningMarkupForModel();
  failures += CheckTrue("reasoning open marker is the template's open marker",
                        markup.open == think_open);
  failures += CheckTrue("reasoning close marker is the template's close marker",
                        markup.close == think_close);

  if (failures == 0) {
    std::printf("runner prompt: thinking on/off framing matches\n");
  } else {
    std::printf("runner prompt: %zu failure(s)\n", failures);
  }
  return failures == 0 ? 0 : 1;
}
