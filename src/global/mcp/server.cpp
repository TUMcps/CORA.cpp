// server - the MCP server with its tools
//
// The tools search, help, guide, examples, source and run, and with a source of objects the tools
// objects and inspect, in this order (the order of tools/list). The data folders of the guide, the
// docs and the examples are resolved once: the folders of the options that exist, else share/cora
// beside the program and in the installation.
//
// Syntax:
//           server = Server();
//           server = Server(options);
//           server = Server(options, source);
//
// Inputs:
//           options - the language of help's calls, the Python of run, the data folders;
//             optional, default: Options{}
//           source - what gives the objects by name at each call; optional, default: none (no
//             tools objects and inspect)
//
// Outputs:
//           server - the server
//
// See also: cora/global/mcp.h, handle, call

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/mcp.h"
#include "global/mcp/private/priv.h"

#include <functional>
#include <utility>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

Server::Server(Options options, const std::function<Objects()> &source)
    : options_(std::move(options)) {
    // 1. the data folders that exist, once
    options_.data = priv_data_folders(options_.data);
    // 2. the tools of every server
    tools_ = {priv_tool_search(),
              priv_tool_help(options_.language),
              priv_tool_guide(options_.data),
              priv_tool_examples(options_.data, options_.language),
              priv_tool_source(options_.data),
              priv_tool_run(options_.python)};
    // 3. the tools of the objects, if there are objects
    if (source) {
        tools_.push_back(priv_tool_objects(source));
        tools_.push_back(priv_tool_inspect(source));
    }
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
