// basic - the small functions of the MCP server: adding a tool, listing the tools
//
// See also: server, call

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/mcp.h"

#include <utility>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

// ========================================  add_tool  ======================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// Appends a tool, or replaces the one of its name in its place.
void Server::add_tool(Tool tool) {
    for (Tool &t : tools_) {
        if (t.name == tool.name) {
            t = std::move(tool);
            return;
        }
    }
    tools_.push_back(std::move(tool));
}


// ==========================================  tools  ========================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The tools as tools/list gives them: name, description and inputSchema.
Json Server::tools() const {
    Json list = Json::array();
    for (const Tool &t : tools_) {
        list.push(Json::object()
                      .set("name", t.name)
                      .set("description", t.description)
                      .set("inputSchema", t.input_schema));
    }
    return list;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
