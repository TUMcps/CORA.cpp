// call - the result of a tool of the MCP server, as tools/call returns it
//
// The tool's value becomes the content of the result: a string as plain text, a JSON object as
// its compact text and as structuredContent. An error the tool raises becomes a result with
// isError, its text the plain block of the error and its structuredContent the record of the
// message (kind, id, call, text, help), so that the assistant reads what went wrong; an unknown
// tool raises Error::wrong_value with the names of the tools.
//
// Syntax:
//           result = server.call(name, arguments);
//
// Inputs:
//           name - any string: the name of a tool, "search"
//           arguments - its arguments, a JSON object; null for none
//
// Outputs:
//           result - {content: [{type: "text", text}], structuredContent, isError}
//
// See also: cora/global/mcp.h, handle, basic

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"

#include <exception>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The tool of a name; an unknown one raises Error::wrong_value with the names of the tools.
const Tool &aux_tool(const std::vector<Tool> &tools, const std::string &name) {
    std::string names;
    for (const Tool &t : tools) {
        if (t.name == name) {
            return t;
        }
        names += (names.empty() ? "" : ", ") + t.name;
    }
    CORA_FAIL(Error::wrong_value, "unknown tool '" + name + "'; the tools: " + names);
}

/// A result: its text as content, and the value as structuredContent if it is an object.
Json aux_result(const std::string &text, const Json &value, bool error) {
    Json content = Json::array();
    content.push(Json::object().set("type", "text").set("text", text));
    Json result = Json::object().set("content", content);
    if (value.kind == Json::Kind::object) {
        result.set("structuredContent", value);
    }
    return result.set("isError", error);
}

/// The result of a tool's value: a string as plain text, an object as its compact text.
Json aux_value(const Json &value) {
    return aux_result(value.kind == Json::Kind::string ? value.text : value.dump(), value, false);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Json Server::call(const std::string &name, const Json &arguments) {
    // 1. the tool of the name
    const Tool &tool = aux_tool(tools_, name);
    // 2. its value, or the record of the error it raised
    try {
        return aux_value(tool.function(arguments.is_null() ? Json::object() : arguments));
    } catch (const Error &e) {
        return aux_result(e.what(), Json::parse(e.record().json()), true);
    } catch (const std::exception &e) {
        return aux_result(e.what(), Json::object().set("kind", "error").set("text", e.what()),
                          true);
    }
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
