// priv_doc_index - the project docs of the data folders of the MCP server, from their index
//
// docs/index.md (written by scripts/gen_docs_index.py from the first paragraph of each doc) has
// one line per doc, "- [contributing](CONTRIBUTING.md) (contributor): summary", its link relative
// to docs/; each becomes an entry with the short name, the path inside the data folder (the path
// in the repository: "docs/CONTRIBUTING.md", "README.md"), the audience and the summary.
//
// Syntax:
//           docs = priv_doc_index(folders);
//
// Inputs:
//           folders - the data folders, searched in order
//
// Outputs:
//           docs - a JSON array of {name, path, audience, summary}; empty if no folder has the
//             index
//
// See also: priv.h, priv_tool_guide, priv_example_index, scripts/gen_docs_index.py

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "global/mcp/private/priv.h"

#include <cstddef>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entry of a line "- [name](link) (audience): summary"; null for another line.
Json aux_entry(const std::string &line) {
    const std::size_t close = line.find("](");
    const std::size_t link_end = line.find(") (", close == std::string::npos ? 0 : close);
    const std::size_t colon = line.find("): ", link_end == std::string::npos ? 0 : link_end + 3);
    if (line.rfind("- [", 0) != 0 || close == std::string::npos || link_end == std::string::npos ||
        colon == std::string::npos) {
        return Json();
    }
    // the link is relative to docs/; the path is the one inside the data folder
    const std::filesystem::path link(line.substr(close + 2, link_end - close - 2));
    return Json::object()
        .set("name", line.substr(3, close - 3))
        .set("path", (std::filesystem::path("docs") / link).lexically_normal().generic_string())
        .set("audience", line.substr(link_end + 3, colon - link_end - 3))
        .set("summary", line.substr(colon + 3));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Json priv_doc_index(const std::vector<std::string> &folders) {
    // 1. the index of the first folder that has one, its line ends as LF
    const std::string path = priv_find_file(folders, "docs/index.md");
    std::istringstream index(path.empty() ? "" : priv_newlines(priv_read_file(path)));
    Json docs = Json::array();
    // 2. the entry of each line of a doc
    for (std::string line; std::getline(index, line);) {
        const Json entry = aux_entry(line);
        if (!entry.is_null()) {
            docs.push(entry);
        }
    }
    // 3. result
    return docs;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
