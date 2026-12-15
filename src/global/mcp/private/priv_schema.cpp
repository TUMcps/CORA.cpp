// priv_schema - the JSON schema of the arguments of a tool of the MCP server
//
// An object schema: each property with its JSON type and its description, the required ones
// listed, no other property allowed.
//
// Syntax:
//           schema = priv_schema(properties);
//           schema = priv_schema(properties, required);
//
// Inputs:
//           properties - {name, JSON type ("string", "integer", "number"), description} each
//           required - the names of the properties a call needs; optional, default: none
//
// Outputs:
//           schema - {type: "object", properties, required, additionalProperties: false}
//
// See also: priv.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "global/mcp/private/priv.h"

#include <array>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The properties as a JSON object: each name with its type and description.
Json aux_properties(const std::vector<std::array<std::string, 3>> &properties) {
    Json listed = Json::object();
    for (const auto &[name, type, description] : properties) {
        listed.set(name, Json::object().set("type", type).set("description", description));
    }
    return listed;
}

/// The names as a JSON array.
Json aux_names(const std::vector<std::string> &names) {
    Json list = Json::array();
    for (const std::string &name : names) {
        list.push(name);
    }
    return list;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Json priv_schema(const std::vector<std::array<std::string, 3>> &properties,
                 const std::vector<std::string> &required) {
    // 1. result: an object of these properties alone, the required ones listed
    return Json::object()
        .set("type", "object")
        .set("properties", aux_properties(properties))
        .set("required", aux_names(required))
        .set("additionalProperties", false);
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
