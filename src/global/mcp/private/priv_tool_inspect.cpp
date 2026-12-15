// priv_tool_inspect - the tool inspect of the MCP server: one live object by name
//
// The object of the name among those the source gives at the time of the call: its header, the
// block that printing it shows (plain) and its JSON object (kind, type, summary and the fields).
// An unknown name raises Error::wrong_value with the names there are.
//
// Syntax:
//           tool = priv_tool_inspect(source);
//
// Inputs:
//           source - what gives the objects by name
//
// Outputs:
//           tool - the tool inspect: {name} -> {name, header, display, json}
//
// See also: priv.h, priv_tool_objects, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "global/mcp/private/priv.h"

#include <functional>
#include <string>
#include <utility>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The object of a name with its three forms; an unknown name raises Error::wrong_value.
Json aux_inspect(const Objects &objects, const Json &arguments) {
    const Json name = priv_argument(arguments, "name");
    std::string names;
    for (const auto &[n, object] : objects) {
        if (name.kind == Json::Kind::string && n == name.text) {
            return Json::object()
                .set("name", n)
                .set("header", object.header())
                .set("display", object.display())
                .set("json", object.json());
        }
        names += (names.empty() ? "" : ", ") + n;
    }
    CORA_FAIL(Error::wrong_value, "no object named '" + name.text + "'; the objects: " +
                                      (names.empty() ? std::string("none") : names));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_inspect(std::function<Objects()> source) {
    // 1. result: the tool, on the objects of the moment
    return {
        "inspect",
        "One CORA++ object of the running program or session by its name: its header, the "
        "block that printing it shows, and its JSON (class, summary and every field).",
        priv_schema({{"name", "string", "the name of the object, as objects lists it"}}, {"name"}),
        [source = std::move(source)](const Json &arguments) {
            return aux_inspect(source(), arguments);
        }};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
