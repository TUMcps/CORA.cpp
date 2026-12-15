// object - an object as the MCP server shows it, given by its three forms
//
// An object of the library becomes one through its record (the template constructor of mcp.h);
// an object of Python through the three functions that give its header, its block and its JSON
// (repr, str and to_json), so that the server reads both alike when a tool asks.
//
// Syntax:
//           object = Object(header, display, json);
//
// Inputs:
//           header - what gives "Zonotope (dimension 2, 3 generators)"
//           display - what gives the block that printing the object shows
//           json - what gives its JSON text
//
// Outputs:
//           object - the object
//
// See also: cora/global/mcp.h, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/mcp.h"

#include <functional>
#include <string>
#include <utility>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

Object::Object(std::function<std::string()> header, std::function<std::string()> display,
               std::function<std::string()> json)
    : header_(std::move(header)), display_(std::move(display)), json_(std::move(json)) {}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
