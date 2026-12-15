// priv_find_file - a file of the data folders of the MCP server
//
// The path of `relative` in the first folder that has it as a regular file.
//
// Syntax:
//           path = priv_find_file(folders, relative);
//
// Inputs:
//           folders - the data folders, searched in order
//           relative - any string: the path inside a folder, "AGENTS.md", "examples/index.md"
//
// Outputs:
//           path - the file, "" if no folder has it
//
// See also: priv.h, priv_data_folders

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/mcp/private/priv.h"

#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

std::string priv_find_file(const std::vector<std::string> &folders, const std::string &relative) {
    // 1. the first folder that has the file
    for (const std::string &folder : folders) {
        const std::filesystem::path path = std::filesystem::path(folder) / relative;
        std::error_code error;
        if (std::filesystem::is_regular_file(path, error)) {
            return path.string();
        }
    }
    // 2. none has it
    return "";
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
