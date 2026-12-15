// priv_source_ref - the ref of the GitHub links of the MCP tool source
//
// A release links its tag, the version itself ("v2027.0.0"); a development version (.devN) the
// commit that CMake recorded at configure time, else the branch main.
//
// Syntax:
//           ref = priv_source_ref(version, commit);
//
// Inputs:
//           version - any string: the version of the library, "v2027.0.0.dev1"
//           commit - any string: the commit of the build, "" if CMake found none
//
// Outputs:
//           ref - {ref, kind}: the tag "release", the commit "commit" or "main" "branch"
//
// See also: priv.h, priv_tool_source

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/mcp/private/priv.h"

#include <array>
#include <string>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

std::array<std::string, 2> priv_source_ref(const std::string &version, const std::string &commit) {
    // 1. a release: its tag
    if (version.find(".dev") == std::string::npos) {
        return {version, "release"};
    }
    // 2. result: a development version at its commit, else main
    return commit.empty() ? std::array<std::string, 2>{"main", "branch"}
                          : std::array<std::string, 2>{commit, "commit"};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
