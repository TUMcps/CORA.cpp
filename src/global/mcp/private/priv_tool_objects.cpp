// priv_tool_objects - the tool objects of the MCP server: the live objects by name
//
// The objects that the source gives at the time of the call (a C++ program's list at its call of
// serve, the variables of a Python session), each with its name, its class and its header,
// "Zonotope (dimension 2, 3 generators)".
//
// Syntax:
//           tool = priv_tool_objects(source);
//
// Inputs:
//           source - what gives the objects by name
//
// Outputs:
//           tool - the tool objects: {} -> {count, objects: [{name, type, header}]}
//
// See also: priv.h, priv_tool_inspect

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "global/mcp/private/priv.h"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The objects with their classes and headers.
Json aux_objects(const Objects &objects) {
    Json list = Json::array();
    for (const auto &[name, object] : objects) {
        const std::string header = object.header();
        list.push(Json::object()
                      .set("name", name)
                      .set("type", header.substr(0, header.find(" (")))
                      .set("header", header));
    }
    return Json::object().set("count", static_cast<int64_t>(objects.size())).set("objects", list);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_objects(std::function<Objects()> source) {
    // 1. result: the tool, without arguments, on the objects of the moment
    return {"objects",
            "The CORA++ objects of the running program or session, by name, each with its class "
            "and header, e.g. \"Z: Zonotope (dimension 2, 3 generators)\". Read one with inspect.",
            priv_schema({}),
            [source = std::move(source)](const Json &) { return aux_objects(source()); }};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
