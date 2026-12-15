// priv_example_index - the examples of the data folders of the MCP server, from their index
//
// examples/index.md (written by scripts/gen_examples_index.py from the docstrings of the
// examples) has one line per example, "- [python/example_x.py](python/example_x.py): summary";
// each becomes an entry with its path inside examples/, its language (the folder) and its summary.
//
// Syntax:
//           examples = priv_example_index(folders);
//
// Inputs:
//           folders - the data folders, searched in order
//
// Outputs:
//           examples - a JSON array of {path, language, summary}; empty if no folder has the index
//
// See also: priv.h, priv_tool_examples, scripts/gen_examples_index.py

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "global/mcp/private/priv.h"

#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Appends the entry if it is one.
void aux_add(Json &examples, const Json &entry) {
    if (!entry.is_null()) {
        examples.push(entry);
    }
}

/// The entry of a line "- [path](path): summary" (a CR at its end dropped); null for another line.
Json aux_entry(std::string line) {
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    const std::size_t close = line.find("](");
    const std::size_t colon = line.find("): ");
    if (line.rfind("- [", 0) != 0 || close == std::string::npos || colon == std::string::npos) {
        return Json();
    }
    const std::string path = line.substr(3, close - 3);
    return Json::object()
        .set("path", path)
        .set("language", path.substr(0, path.find('/')))
        .set("summary", line.substr(colon + 3));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Json priv_example_index(const std::vector<std::string> &folders) {
    // 1. the index of the first folder that has one
    const std::string path = priv_find_file(folders, "examples/index.md");
    std::istringstream index(path.empty() ? "" : priv_read_file(path));
    Json examples = Json::array();
    // 2. the entry of each line of an example
    for (std::string line; std::getline(index, line);) {
        aux_add(examples, aux_entry(line));
    }
    // 3. result
    return examples;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
