#include "src/text/chat_prompt.hpp"

#include "src/text/chat_template.hpp"

namespace gufo::ext::ling3_air::text {

const char* RoleName(ChatRole role) {
  switch (role) {
    case ChatRole::kSystem:
      return "SYSTEM";
    case ChatRole::kDeveloper:
      return "SYSTEM";
    case ChatRole::kUser:
      return "HUMAN";
    case ChatRole::kAssistant:
      return "ASSISTANT";
    case ChatRole::kTool:
      return "TOOL";
  }
  return "HUMAN";
}

void AppendGenerationPrompt(const ChatRequest& request, std::string* text) {
  text->append(RenderGenerationPrompt(request.reasoning.enabled.value_or(true)));
}

std::string RenderPromptText(const ChatRequest& request) {
  std::string text;
  for (const auto& message : request.messages) {
    text += "<role>";
    text += RoleName(message.role);
    text += "</role>";
    text += message.content;
    text += "<|role_end|>";
  }
  AppendGenerationPrompt(request, &text);
  return text;
}

}  // namespace gufo::ext::ling3_air::text
