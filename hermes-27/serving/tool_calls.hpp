#pragma once

#include <nlohmann/json.hpp>

#include <cctype>
#include <set>
#include <string>
#include <string_view>

namespace hermes_tool_calls {
using json = nlohmann::json;

struct ParseResult {
  bool found = false;
  std::string content;
  json calls = json::array();
  std::string error;
};

inline bool starts_with(std::string_view text, std::size_t at,
                        std::string_view prefix) {
  return at <= text.size() && text.substr(at, prefix.size()) == prefix;
}

inline void skip_space(std::string_view text, std::size_t& at) {
  while (at < text.size() &&
         std::isspace(static_cast<unsigned char>(text[at]))) ++at;
}

inline void trim_right(std::string& text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back()))) text.pop_back();
}

inline bool valid_function_name(std::string_view name) {
  if (name.empty() || name.size() > 64) return false;
  for (unsigned char c : name)
    if (!std::isalnum(c) && c != '_' && c != '-') return false;
  return true;
}

inline const json* function_definition(const json& tools,
                                       std::string_view name) {
  if (!tools.is_array()) return nullptr;
  for (const auto& tool : tools) {
    if (tool.is_object() && tool.contains("function") &&
        tool["function"].is_object() && tool["function"].contains("name") &&
        tool["function"]["name"].is_string() &&
        tool["function"]["name"].get_ref<const std::string&>() == name)
      return &tool["function"];
  }
  return nullptr;
}

inline bool matches_schema_type(const json& value, std::string_view type) {
  if (type == "string") return value.is_string();
  if (type == "integer") return value.is_number_integer();
  if (type == "number") return value.is_number();
  if (type == "boolean") return value.is_boolean();
  if (type == "object") return value.is_object();
  if (type == "array") return value.is_array();
  if (type == "null") return value.is_null();
  return true;
}

inline bool decode_argument(std::string_view raw, const json* schema,
                            json& value, std::string& error) {
  if (schema && schema->is_object() && schema->contains("type") &&
      (*schema)["type"].is_string() && (*schema)["type"] == "string") {
    value = std::string(raw);
    return true;
  }
  bool string_union = false;
  if (schema && schema->is_object() && schema->contains("type") &&
      (*schema)["type"].is_array()) {
    for (const auto& item : (*schema)["type"])
      if (item.is_string() && item == "string") {
        string_union = true;
        break;
      }
  }
  try {
    value = json::parse(raw);
  } catch (...) {
    if (!schema || !schema->is_object() || !schema->contains("type") ||
        string_union) {
      value = std::string(raw);
      return true;
    }
    error = "non-string tool parameter is not valid JSON";
    return false;
  }
  if (schema && schema->is_object() && schema->contains("type")) {
    const auto& type = (*schema)["type"];
    bool matches = true;
    if (type.is_string()) {
      matches = matches_schema_type(value, type.get_ref<const std::string&>());
    } else if (type.is_array()) {
      matches = false;
      for (const auto& item : type) {
        if (item.is_string() &&
            matches_schema_type(value, item.get_ref<const std::string&>())) {
          matches = true;
          break;
        }
      }
    }
    if (!matches) {
      if (string_union) {
        value = std::string(raw);
        return true;
      }
      error = "tool parameter does not match its declared JSON Schema type";
      return false;
    }
  }
  return true;
}

inline ParseResult parse_generated(std::string_view text, const json& tools,
                                   std::string_view id_prefix) {
  ParseResult result;
  const auto first = text.find("<tool_call>");
  if (first == std::string_view::npos) {
    result.content.assign(text);
    return result;
  }
  result.found = true;
  result.content.assign(text.substr(0, first));
  trim_right(result.content);
  if (text.size() > 1024 * 1024) {
    result.error = "tool-call response exceeds 1 MiB";
    return result;
  }

  std::size_t at = first;
  std::size_t call_index = 0;
  while (at < text.size()) {
    skip_space(text, at);
    if (!starts_with(text, at, "<tool_call>")) {
      result.error = "unexpected text after Qwen tool call";
      return result;
    }
    at += std::string_view("<tool_call>").size();
    skip_space(text, at);
    if (!starts_with(text, at, "<function=")) {
      result.error = "Qwen tool call lacks function tag";
      return result;
    }
    at += std::string_view("<function=").size();
    const std::size_t name_end = text.find('>', at);
    if (name_end == std::string_view::npos) {
      result.error = "unterminated Qwen function tag";
      return result;
    }
    const std::string name(text.substr(at, name_end - at));
    if (!valid_function_name(name)) {
      result.error = "invalid Qwen function name";
      return result;
    }
    const json* definition = function_definition(tools, name);
    if (!definition) {
      result.error = "Qwen response called a function absent from tools";
      return result;
    }
    at = name_end + 1;
    json arguments = json::object();
    std::set<std::string> names;
    for (;;) {
      skip_space(text, at);
      if (starts_with(text, at, "</function>")) {
        at += std::string_view("</function>").size();
        break;
      }
      if (!starts_with(text, at, "<parameter=")) {
        result.error = "unexpected content inside Qwen function tag";
        return result;
      }
      at += std::string_view("<parameter=").size();
      const std::size_t parameter_end = text.find('>', at);
      if (parameter_end == std::string_view::npos) {
        result.error = "unterminated Qwen parameter tag";
        return result;
      }
      const std::string parameter(text.substr(at, parameter_end - at));
      if (parameter.empty() || parameter.find_first_of("\r\n") != std::string::npos ||
          !names.insert(parameter).second) {
        result.error = "invalid or duplicate Qwen parameter name";
        return result;
      }
      at = parameter_end + 1;
      if (starts_with(text, at, "\r\n")) at += 2;
      else if (starts_with(text, at, "\n")) ++at;
      else {
        result.error = "Qwen parameter tag must end with a newline";
        return result;
      }
      std::size_t close = text.find("\n</parameter>", at);
      std::size_t close_len = std::string_view("\n</parameter>").size();
      const std::size_t crlf_close = text.find("\r\n</parameter>", at);
      if (close == std::string_view::npos ||
          (crlf_close != std::string_view::npos && crlf_close < close)) {
        close = crlf_close;
        close_len = std::string_view("\r\n</parameter>").size();
      }
      if (close == std::string_view::npos) {
        result.error = "unterminated Qwen parameter value";
        return result;
      }
      const std::string_view raw = text.substr(at, close - at);
      const json* schema = nullptr;
      if (definition->contains("parameters") &&
          (*definition)["parameters"].is_object() &&
          (*definition)["parameters"].contains("properties") &&
          (*definition)["parameters"]["properties"].is_object() &&
          (*definition)["parameters"]["properties"].contains(parameter))
        schema = &(*definition)["parameters"]["properties"][parameter];
      json value;
      if (!decode_argument(raw, schema, value, result.error)) return result;
      arguments[parameter] = std::move(value);
      at = close + close_len;
    }
    skip_space(text, at);
    if (!starts_with(text, at, "</tool_call>")) {
      result.error = "Qwen function tag lacks tool-call close";
      return result;
    }
    at += std::string_view("</tool_call>").size();
    result.calls.push_back({
      {"id", "call_" + std::string(id_prefix) + "_" + std::to_string(call_index++)},
      {"type", "function"},
      {"function", {{"name", name}, {"arguments", arguments.dump()}}}
    });
    skip_space(text, at);
    if (at == text.size()) break;
    if (!starts_with(text, at, "<tool_call>")) {
      result.error = "Qwen tool-call template does not allow text after a call";
      return result;
    }
  }
  if (result.calls.empty()) result.error = "empty Qwen tool-call response";
  return result;
}
}  // namespace hermes_tool_calls
