// priv_read_file - the content of a file of the data folders of the MCP server
//
// The bytes of the file as they are (UTF-8 text: the guide, the index, the examples).
//
// Syntax:
//           text = priv_read_file(path);
//
// Inputs:
//           path - any string: the file
//
// Outputs:
//           text - its content; Error::file_not_found if it cannot be read
//
// See also: priv.h, priv_find_file

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "global/mcp/private/priv.h"

#include <fstream>
#include <ios>
#include <iterator>
#include <string>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

std::string priv_read_file(const std::string &path) {
    // 1. the file, in binary so that its line ends stay
    std::ifstream file(path, std::ios::binary);
    // 2. one that cannot be read is an error
    if (!file) {
        CORA_FAIL(Error::file_not_found, "cannot read " + path);
    }
    // 3. result: every byte of it
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
