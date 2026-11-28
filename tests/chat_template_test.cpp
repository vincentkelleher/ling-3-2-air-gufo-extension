// Chat-template conformance against fixtures rendered by the reference
// template (tools/ref_chat.py).
//
// Usage: chat_template_test [cases.json]

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <gufo/ext/json.hpp>

#include "src/text/chat_template.hpp"

namespace {

namespace text = gufo::ext::ling3_air::text;
using gufo::json::Value;

std::string ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

text::ChatTurn ParseTurn(const Value& entry) {
  text::ChatTurn turn;
  turn.role = entry.member_str("role");
  if (const auto* parts = entry.find("parts"); parts != nullptr) {
    for (const auto& part : parts->items()) {
      text::ChatPart out;
      out.image = part.contains("image");
      out.text = part.member_str("text");
      turn.parts.push_back(std::move(out));
    }
  }
  turn.thought = entry.member_str("thought");
  if (const auto* calls = entry.find("tool_calls"); calls != nullptr) {
    for (const auto& call : calls->items()) {
      text::ChatToolCall parsed;
      parsed.name = call.member_str("name");
      if (const auto* args = call.find("arguments"); args != nullptr) {
        for (const auto& arg : args->items()) {
          const auto& triple = arg.items();
          if (triple.size() < 2) {
            continue;
          }
          text::ChatToolArgument out;
          out.name = triple[0].str();
          out.value = triple[1].str();
          out.is_string = triple.size() < 3 || triple[2].as_bool(true);
          parsed.arguments.push_back(std::move(out));
        }
      }
      turn.tool_calls.push_back(std::move(parsed));
    }
  }
  return turn;
}

// Cuts one rendered `<tool_call>` body back into the structure the model's own
// dialect encodes: a function name, then `<arg_key>`/`<arg_value>` pairs. The wire
// form carries no type, so `is_string` is information the renderer drops on purpose.
std::vector<text::ChatToolCall> ParseToolCalls(const std::string& rendered) {
  std::vector<text::ChatToolCall> calls;
  const auto body_starts = [&rendered](std::size_t from) {
    return rendered.find("<tool_call>", from);
  };
  for (std::size_t start = body_starts(0); start != std::string::npos;
       start = body_starts(start + 1)) {
    const std::size_t close = rendered.find("</tool_call>", start);
    if (close == std::string::npos) {
      break;
    }
    const std::string body =
        rendered.substr(start + std::string("<tool_call>").size(),
                         close - start - std::string("<tool_call>").size());
    text::ChatToolCall call;
    const std::size_t first_newline = body.find('\n');
    call.name = body.substr(0, first_newline);
    std::size_t cursor = first_newline == std::string::npos ? body.size() : first_newline;
    while (cursor < body.size()) {
      const std::size_t key = body.find("\n<arg_key>", cursor);
      if (key == std::string::npos) {
        break;
      }
      const std::size_t key_end = body.find("</arg_key>", key);
      const std::size_t value = body.find("\n<arg_value>", key_end);
      const std::size_t value_end = body.find("</arg_value>", value);
      if (key_end == std::string::npos || value == std::string::npos ||
          value_end == std::string::npos) {
        break;
      }
      text::ChatToolArgument argument;
      argument.name = body.substr(key + std::string("\n<arg_key>").size(),
                                  key_end - key - std::string("\n<arg_key>").size());
      argument.value = body.substr(value + std::string("\n<arg_value>").size(),
                                   value_end - value -
                                       std::string("\n<arg_value>").size());
      call.arguments.push_back(std::move(argument));
      cursor = value_end;
    }
    calls.push_back(std::move(call));
  }
  return calls;
}

std::string Show(const std::string& value) {
  std::string out;
  for (const char ch : value) {
    if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else if (static_cast<unsigned char>(ch) < 0x20 ||
               static_cast<unsigned char>(ch) >= 0x7F) {
      char buffer[8];
      std::snprintf(buffer, sizeof(buffer), "\\x%02x",
                    static_cast<unsigned char>(ch));
      out += buffer;
    } else {
      out.push_back(ch);
    }
    if (out.size() > 400) {
      out += "...";
      break;
    }
  }
  return out;
}

std::size_t CheckContains(const std::string& haystack, const std::string& needle,
                          const std::string& what) {
  if (haystack.find(needle) != std::string::npos) {
    std::printf("ok   %s\n", what.c_str());
    return 0;
  }
  std::printf("FAIL %s\n  missing: %s\n  in: %s\n", what.c_str(), Show(needle).c_str(),
              Show(haystack).c_str());
  return 1;
}

std::size_t CheckAbsent(const std::string& haystack, const std::string& needle,
                        const std::string& what) {
  if (haystack.find(needle) == std::string::npos) {
    std::printf("ok   %s\n", what.c_str());
    return 0;
  }
  std::printf("FAIL %s\n  unexpected: %s\n", what.c_str(), Show(needle).c_str());
  return 1;
}

// What the template puts on the wire for reasoning and tool calls, checked on the byte
// form itself rather than only through the Jinja fixtures: the model's marker is the
// seven-byte `<think` + `>`, and a rendered call must read back into the same name and
// arguments it was given.
std::size_t CheckReasoningAndToolCalls() {
  using text::ChatPart;
  using text::ChatToolArgument;
  using text::ChatToolCall;
  using text::ChatTurn;
  std::size_t failures = 0;
  // Written split so this file's own markers cannot be mistaken for the model's.
  const std::string think_open = "<think" ">";
  const std::string think_close = "</think" ">";
  // The Qwen-family spelling this model does not use, kept whole here so the absence
  // check below has something to find if the renderer ever switches dialects.
  const std::string wrong_open = "<think" "ing>";

  text::ChatTemplateOptions options;
  // A separate thought field is framed as reasoning, then the answer.
  {
    std::vector<ChatTurn> turns;
    ChatTurn user;
    user.role = "user";
    user.parts.push_back(ChatPart{"why?", false});
    turns.push_back(user);
    ChatTurn assistant;
    assistant.role = "assistant";
    assistant.parts.push_back(ChatPart{"because", false});
    assistant.thought = "the reason";
    turns.push_back(assistant);
    const std::string rendered = text::RenderChatWithoutGeneration(turns, options);
    failures += CheckContains(rendered, "\n" + think_open + "the reason" + think_close + "because",
                              "an assistant thought is rendered inside the reasoning markers");
    // Pinned so the absence check is not vacuous: the prompt really carries the
    // reasoning instruction and the thinking span, in this dialect only.
    failures += CheckContains(rendered, "detailed thinking on",
                              "the system preamble still asks for detailed thinking");
    failures += CheckAbsent(rendered, wrong_open,
                            "the marker is `<think` + `>`, not `<think` + `ing>`");
  }
  // The same reasoning spelled inline in the content is split out by the template.
  {
    std::vector<ChatTurn> turns;
    ChatTurn user;
    user.role = "user";
    user.parts.push_back(ChatPart{"why?", false});
    turns.push_back(user);
    ChatTurn assistant;
    assistant.role = "assistant";
    assistant.parts.push_back(ChatPart{think_open + "inline" + think_close + "answer", false});
    turns.push_back(assistant);
    const std::string rendered = text::RenderChatWithoutGeneration(turns, options);
    failures += CheckContains(rendered, "\n" + think_open + "inline" + think_close + "answer",
                              "inline reasoning is re-framed with the same markers");
  }
  // Without preservation, an earlier turn's reasoning is dropped but the markers stay.
  {
    text::ChatTemplateOptions dropped;
    dropped.preserve_thinking = false;
    std::vector<ChatTurn> turns;
    ChatTurn user;
    user.role = "user";
    user.parts.push_back(ChatPart{"first", false});
    turns.push_back(user);
    ChatTurn assistant;
    assistant.role = "assistant";
    assistant.parts.push_back(ChatPart{"done", false});
    assistant.thought = "secret reasoning";
    turns.push_back(assistant);
    ChatTurn again;
    again.role = "user";
    again.parts.push_back(ChatPart{"second", false});
    turns.push_back(again);
    const std::string rendered = text::RenderChatWithoutGeneration(turns, dropped);
    failures += CheckAbsent(rendered, "secret reasoning",
                            "unpreserved reasoning does not appear in the prompt");
    failures += CheckContains(rendered, "\n" + think_open + think_close + "done",
                              "an unpreserved turn keeps an empty reasoning span");
  }
  // Tool calls: the rendered dialect, and the same call read back.
  {
    std::vector<ChatTurn> turns;
    ChatTurn user;
    user.role = "user";
    user.parts.push_back(ChatPart{"weather in Paris?", false});
    turns.push_back(user);
    ChatTurn assistant;
    assistant.role = "assistant";
    assistant.parts.push_back(ChatPart{"checking", false});
    ChatToolCall call;
    call.name = "get_weather";
    call.arguments.push_back(ChatToolArgument{"city", "Paris", true});
    call.arguments.push_back(ChatToolArgument{"units", "{\"celsius\":true}", false});
    assistant.tool_calls.push_back(call);
    turns.push_back(assistant);
    const std::string rendered = text::RenderChatWithoutGeneration(turns, options);
    failures += CheckContains(
        rendered,
        "checking\n<tool_call>get_weather\n<arg_key>city</arg_key>\n"
        "<arg_value>Paris</arg_value>\n<arg_key>units</arg_key>\n"
        "<arg_value>{\"celsius\":true}</arg_value>\n</tool_call>",
        "a tool call renders in the model's dialect");
    const auto parsed = ParseToolCalls(rendered);
    if (parsed.size() != 1) {
      std::printf("FAIL tool call parse-back found %zu calls\n", parsed.size());
      ++failures;
    } else {
      bool same = parsed[0].name == call.name &&
                  parsed[0].arguments.size() == call.arguments.size();
      for (std::size_t i = 0; same && i < call.arguments.size(); ++i) {
        same = parsed[0].arguments[i].name == call.arguments[i].name &&
               parsed[0].arguments[i].value == call.arguments[i].value;
      }
      if (same) {
        std::printf("ok   a rendered tool call reads back as the same name and arguments\n");
      } else {
        std::printf("FAIL a rendered tool call reads back as the same name and arguments\n");
        ++failures;
      }
    }
  }
  // Several calls in one turn, and the tool response framing they answer with.
  {
    std::vector<ChatTurn> turns;
    ChatTurn user;
    user.role = "user";
    user.parts.push_back(ChatPart{"two lookups", false});
    turns.push_back(user);
    ChatTurn assistant;
    assistant.role = "assistant";
    for (const char* name : {"first", "second"}) {
      ChatToolCall call;
      call.name = name;
      call.arguments.push_back(ChatToolArgument{"k", "v", true});
      assistant.tool_calls.push_back(call);
    }
    turns.push_back(assistant);
    ChatTurn tool;
    tool.role = "tool";
    tool.parts.push_back(ChatPart{"result", false});
    turns.push_back(tool);
    const std::string rendered = text::RenderChatWithoutGeneration(turns, options);
    const auto parsed = ParseToolCalls(rendered);
    if (parsed.size() == 2 && parsed[0].name == "first" && parsed[1].name == "second") {
      std::printf("ok   two tool calls in one turn read back in order\n");
    } else {
      std::printf("FAIL two tool calls in one turn read back in order\n");
      ++failures;
    }
    failures += CheckContains(rendered, "<role>OBSERVATION</role>\n<tool_response>\nresult\n</tool_response>",
                              "a tool result is framed as the response the model expects");
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cases_path =
      argc > 1 ? argv[1] : LING3_FIXTURES_DIR "/chat_cases.json";
  const auto fixture = gufo::json::parse(ReadFile(cases_path));
  const auto* cases = fixture.find("cases");
  if (cases == nullptr || !cases->is_array()) {
    std::fprintf(stderr, "%s: no cases array\n", cases_path.c_str());
    return 2;
  }

  std::size_t failures = CheckReasoningAndToolCalls();
  std::size_t checked = 0;
  for (const auto& entry : cases->items()) {
    const auto* turns_value = entry.find("turns");
    if (turns_value == nullptr) {
      continue;
    }
    std::vector<text::ChatTurn> turns;
    for (const auto& turn : turns_value->items()) {
      turns.push_back(ParseTurn(turn));
    }
    text::ChatTemplateOptions options;
    options.enable_thinking = entry.find("enable_thinking") == nullptr ||
                              entry.find("enable_thinking")->as_bool(true);
    options.preserve_thinking = entry.find("preserve_thinking") == nullptr ||
                                entry.find("preserve_thinking")->as_bool(true);
    options.add_vision_id = entry.find("add_vision_id") != nullptr &&
                            entry.find("add_vision_id")->as_bool(false);
    if (const auto* tools = entry.find("tools"); tools != nullptr) {
      for (const auto& tool : tools->items()) {
        options.tool_definitions.push_back(tool.str());
      }
    }
    ++checked;
    const std::string actual = text::RenderChat(turns, options);
    const std::string expected = entry.member_str("expected");
    if (actual == expected) {
      continue;
    }
    ++failures;
    if (failures <= 6) {
      std::size_t first = 0;
      while (first < expected.size() && first < actual.size() &&
             expected[first] == actual[first]) {
        ++first;
      }
      auto hex = [](const std::string& text) {
        std::string out;
        const std::size_t start = text.size() > 14 ? text.size() - 14 : 0;
        for (std::size_t i = start; i < text.size(); ++i) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "%02x ", static_cast<unsigned char>(text[i]));
          out += buffer;
        }
        return out;
      };
      std::printf("  tail expected: %s\n  tail actual:   %s\n", hex(expected).c_str(),
                  hex(actual).c_str());
      std::printf("MISMATCH %s at byte %zu (len %zu vs %zu)\n  expected: %s\n  actual:   %s\n",
                  entry.member_str("name").c_str(), first, expected.size(),
                  actual.size(),
                  Show(expected.substr(first > 40 ? first - 40 : 0, 120)).c_str(),
                  Show(actual.substr(first > 40 ? first - 40 : 0, 120)).c_str());
    }
  }

  std::printf("chat template: %zu fixture cases, plus reasoning-marker and tool-call "
              "checks: %zu failures\n",
              checked, failures);
  return failures == 0 ? 0 : 1;
}
