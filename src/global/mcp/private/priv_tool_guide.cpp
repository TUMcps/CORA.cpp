// priv_tool_guide - the tool guide of the MCP server: AGENTS.md
//
// The guide for AI assistants that scripts/gen_agents_guide.py writes from the help registry: how
// to ask the library, the rules (an enclosure is no exact result, algorithms through alg, sets
// from sets), the classes of each module and one example per module. It is the AGENTS.md of the
// first data folder that has one; none raises Error::file_not_found with the folders searched.
//
// Syntax:
//           tool = priv_tool_guide(folders);
//
// Inputs:
//           folders - the data folders, searched in order
//
// Outputs:
//           tool - the tool guide: {} -> the text of AGENTS.md
//
// See also: priv.h, scripts/gen_agents_guide.py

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

#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The text of the guide; Error::file_not_found with the folders searched if none has it.
Json aux_guide(const std::vector<std::string> &folders) {
    const std::string path = priv_find_file(folders, "AGENTS.md");
    if (path.empty()) {
        std::string searched;
        for (const std::string &folder : folders) {
            searched += (searched.empty() ? "" : ", ") + folder;
        }
        CORA_FAIL(Error::file_not_found,
                  "AGENTS.md is in none of the data folders (" +
                      (searched.empty() ? std::string("none") : searched) +
                      "); start the server with --data <folder of AGENTS.md>");
    }
    return priv_read_file(path);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_guide(const std::vector<std::string> &folders) {
    // 1. result: the tool, without arguments
    return {
        "guide",
        "The guide of CORA++ for AI assistants (AGENTS.md): how to ask the library, the rules "
        "(an enclosure is no exact result, algorithms are chosen through alg, sets are composed "
        "from sets), the classes of each module and one example per module. Read it first.",
        priv_schema({}), [folders](const Json &) { return aux_guide(folders); }};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
