#include "tool_schema.h"

#include <nlohmann/json.hpp>
#include <json-schema-to-grammar.h>
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace rad {
namespace {
using json = nlohmann::ordered_json;

bool annotation(const std::string& key) {
    static const std::set<std::string> keys = {
        "$schema", "$id", "title", "description", "default", "examples",
        "deprecated", "readOnly", "writeOnly"
    };
    return keys.count(key) != 0;
}

[[noreturn]] void refuse(const std::string& reason) {
    throw std::invalid_argument("strict tool schema: " + reason);
}

bool has_type(const json& types, const std::string& type) {
    return types == type || (types.is_array() && std::find(types.begin(), types.end(), type) != types.end());
}

bool typed(const json& value, const json& types) {
    if (types.is_null()) return true;
    return (value.is_string() && has_type(types, "string")) ||
           (value.is_boolean() && has_type(types, "boolean")) ||
           (value.is_null() && has_type(types, "null")) ||
           (value.is_object() && has_type(types, "object")) ||
           (value.is_array() && has_type(types, "array")) ||
           (value.is_number() && has_type(types, "number")) ||
           (value.is_number_integer() && has_type(types, "integer"));
}

json expand(const json& schema, const json& root, std::set<std::string>& refs, int depth, size_t& work) {
    if (depth > 64) refuse("schema/reference nesting exceeds 64 levels");
    if (++work > 10000) refuse("expanded schema exceeds 10000 nodes");
    if (schema.is_boolean()) return schema;
    if (!schema.is_object()) refuse("expected an object or boolean schema");
    if (schema.contains("$ref")) {
        if (!schema["$ref"].is_string()) refuse("$ref must be a string");
        const std::string ref = schema["$ref"];
        if (!ref.starts_with("#/")) refuse("only local #/ references are supported");
        for (const auto& [key, _] : schema.items())
            if (key != "$ref" && !annotation(key)) refuse("assertions beside $ref are not supported");
        if (!refs.insert(ref).second) refuse("recursive $ref is not supported");
        json resolved = expand(root.at(json::json_pointer(ref.substr(1))), root, refs, depth + 1, work);
        refs.erase(ref);
        return resolved;
    }
    static const std::set<std::string> supported = {
        "type", "properties", "required", "additionalProperties", "items",
        "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "enum", "const", "anyOf"
    };
    json out = schema;
    out.erase("$defs"); out.erase("definitions");
    for (const auto& [key, value] : schema.items()) {
        if (key == "$defs" || key == "definitions" || annotation(key)) continue;
        if (!supported.count(key)) refuse("unsupported assertion " + key);
        if (key == "properties") {
            if (!value.is_object()) refuse("properties must be an object");
            for (const auto& [name, child] : value.items())
                out[key][name] = expand(child, root, refs, depth + 1, work);
        } else if (key == "items" || key == "additionalProperties") {
            out[key] = expand(value, root, refs, depth + 1, work);
        } else if (key == "anyOf") {
            if (!value.is_array() || value.empty()) refuse("anyOf must be a nonempty array");
            for (const auto& [other, _] : schema.items())
                if (other != "anyOf" && other != "$defs" && other != "definitions" && !annotation(other))
                    refuse("assertions beside anyOf are not supported");
            for (size_t i = 0; i < value.size(); ++i) out[key][i] = expand(value[i], root, refs, depth + 1, work);
        }
    }
    const json types = out.value("type", json());
    if (out.contains("type") && (types.is_null() || (types.is_array() && types.empty())))
        refuse("type must name at least one JSON type");
    const std::vector<json> type_list = types.is_array() ? types.get<std::vector<json>>() : std::vector<json>{types};
    for (const auto& type : type_list) {
        if (types.is_array() && type.is_null()) refuse("a type array must contain type names");
        if (!type.is_null() && (!type.is_string() ||
            !std::set<std::string>{"object","array","string","number","integer","boolean","null"}.count(type.get<std::string>())))
            refuse("unknown type");
    }
    for (const char* key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}) {
        if (out.contains(key) && (types != "integer" || !out[key].is_number_integer()))
            refuse(std::string(key) + " currently requires an integer schema and integer bound");
        if (out.contains(key) && out[key].is_number_unsigned() &&
            out[key].get<uint64_t>() > (uint64_t)std::numeric_limits<int64_t>::max())
            refuse(std::string(key) + " exceeds the supported signed 64-bit range");
    }
    for (const char* key : {"minItems", "maxItems", "minLength", "maxLength"}) {
        if (out.contains(key) && (!out[key].is_number_integer() || out[key].get<int64_t>() < 0 || out[key].get<int64_t>() > 200000))
            refuse(std::string(key) + " must be an integer in [0, 200000]");
        if (out.contains(key) && types != (std::string(key).find("Items") != std::string::npos ? "array" : "string"))
            refuse(std::string(key) + " requires an explicit array/string type");
    }
    if (out.contains("items") && types != "array") refuse("items requires an explicit array type");
    if ((out.contains("properties") || out.contains("required") || out.contains("additionalProperties")) &&
        !types.is_null() && types != "object") refuse("object assertions require an object type");
    if (out.contains("properties") || out.contains("required") || out.contains("additionalProperties") || types == "object") {
        if (types.is_null()) out["type"] = "object";
        if (!out.contains("properties")) out["properties"] = json::object();
        if (out.contains("required")) {
            if (!out["required"].is_array()) refuse("required must be an array");
            for (const auto& key : out["required"])
                if (!key.is_string() || !out["properties"].contains(key.get<std::string>()))
                    refuse("required contains an undeclared property");
        }
        out["additionalProperties"] = false;
    }
    if (out.contains("const") || out.contains("enum")) {
        for (const auto& [key, _] : out.items())
            if (key != "const" && key != "enum" && key != "type" && !annotation(key))
                refuse("assertions combined with enum/const are not supported");
        if (out.contains("const") && out.contains("enum")) refuse("const and enum together are not supported");
        const json values = out.contains("const") ? json::array({out["const"]}) : out["enum"];
        if (!values.is_array() || values.empty()) refuse("enum must be a nonempty array");
        for (const auto& value : values) if (!typed(value, types)) refuse("enum/const value conflicts with type");
    }
    return out;
}

}  // namespace

nlohmann::ordered_json strict_tool_schema(const nlohmann::ordered_json& schema) {
    std::set<std::string> refs;
    size_t work = 0;
    return expand(schema, schema, refs, 0, work);
}

std::string strict_tool_string(const nlohmann::ordered_json& schema, const std::string& closing_tag) {
    using json = nlohmann::ordered_json;
    std::vector<std::string> values;
    if (schema.contains("anyOf")) {
        common_schema_info info;
        for (const auto& branch : schema["anyOf"])
            if (info.resolves_to_string(branch)) values.push_back(strict_tool_string(branch, closing_tag));
        if (values.empty()) refuse("no string alternative can be represented in tagged arguments");
    } else if (schema.contains("const") || schema.contains("enum")) {
        const json choices = schema.contains("const") ? json::array({schema["const"]}) : schema["enum"];
        for (const auto& value : choices) {
            if (!value.is_string()) continue; // select only the representable string alternatives
            const std::string text = value;
            if (text.starts_with("<![CDATA[") || text.ends_with("]]>") ||
                (!text.empty() && (text.front()=='\n' || text.front()=='\r' || text.back()=='\n' || text.back()=='\r')))
                refuse("string enum/const has a boundary that the tagged value parser normalizes");
            if (!closing_tag.empty() && text.find(closing_tag) != std::string::npos)
                refuse("string enum/const contains the argument closing delimiter");
            values.push_back(gbnf_format_literal(text));
        }
        if (values.empty()) refuse("enum/const has no string alternative");
    } else {
        for (const auto& [key, _] : schema.items())
            if (key != "type" && !annotation(key))
                refuse("tagged strings support type, enum and const; unsupported assertion " + key);
        return "until-suffix";
    }
    std::string result = "(";
    for (const auto& value : values) { if (result.size() > 1) result += " | "; result += value; }
    return result + ")";
}

void strict_tool_json_literals(const nlohmann::ordered_json& schema) {
    using json = nlohmann::ordered_json;
    auto literal = [&](auto&& self, const json& value) -> void {
        if (value.is_string() && value.get<std::string>().find('<') != std::string::npos)
            refuse("a JSON enum/const containing '<' cannot be embedded safely in tagged arguments");
        if (value.is_object()) for (const auto& [key, child] : value.items()) {
            if (key.find('<') != std::string::npos) refuse("a JSON constant key contains '<'");
            self(self, child);
        }
        if (value.is_array()) for (const auto& child : value) self(self, child);
    };
    auto walk = [&](auto&& self, const json& node) -> void {
        if (!node.is_object()) return;
        if (node.contains("const")) literal(literal, node["const"]);
        if (node.contains("enum")) literal(literal, node["enum"]);
        if (node.contains("properties")) for (const auto& [key, child] : node["properties"].items()) {
            if (key.find('<') != std::string::npos) refuse("a JSON property name contains '<'");
            self(self, child);
        }
        if (node.contains("items")) self(self, node["items"]);
        if (node.contains("anyOf")) for (const auto& child : node["anyOf"]) self(self, child);
    };
    walk(walk, schema);
}

}  // namespace rad
