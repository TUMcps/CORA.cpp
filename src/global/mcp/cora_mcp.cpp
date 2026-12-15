// cora_mcp - the program cora-mcp: the MCP server of CORA++ on stdio
//
// An MCP client starts it and talks to it over stdin and stdout; the arguments are those of
// program (cora-mcp --help). The build puts it in <build>/bin, the installation in <prefix>/bin,
// beside share/cora with the guide, the docs and the examples it serves.
//
// Syntax:
//           cora-mcp [--language cpp|python] [--python PATH] [--data DIR]...
//
// See also: cora/global/mcp.h, program

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/mcp.h"

#include <string>
#include <vector>


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    // 1. the server with the options of the arguments, until the client closes stdin
    return cora::mcp::program(std::vector<std::string>(argv + 1, argv + argc));
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
