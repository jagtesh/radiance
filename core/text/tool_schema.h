#pragma once

#include <nlohmann/json_fwd.hpp>
#include <string>

namespace rad {

/* Admission-only helpers for strict tool grammars. Unsupported assertions throw
 * rather than silently admitting values outside the requested schema. */
nlohmann::ordered_json strict_tool_schema(const nlohmann::ordered_json& schema);
std::string strict_tool_string(const nlohmann::ordered_json& schema,
                               const std::string& closing_tag);
void strict_tool_json_literals(const nlohmann::ordered_json& schema);

}  // namespace rad
