// priv_argument - one argument of a call of a tool of the MCP server
//
// The member of the arguments, or null if the call leaves it out or the arguments are no object.
//
// Syntax:
//           value = priv_argument(arguments, key);
//
// Inputs:
//           arguments - the arguments of the call, a JSON object
//           key - any string: the name of the argument
//
// Outputs:
//           value - its value, null if absent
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

#include <string>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

Json priv_argument(const Json &arguments, const std::string &key) {
    // 1. the member, or null
    const Json *value = arguments.kind == Json::Kind::object ? arguments.find(key) : nullptr;
    return value ? *value : Json();
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
