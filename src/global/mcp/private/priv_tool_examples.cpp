// priv_tool_examples - the tool examples of the MCP server: the list, or the source of one
//
// Without a name, the entries of examples/index.md (path, language, summary) whose path or summary
// holds every word of the query (case ignored), of one language if asked. With a name, the source
// of that example: its path ("python/example_linear_reach_01_5dim.py") or its name without the
// folder and extension, in the language of the call, else in the server's. An unknown name raises
// Error::wrong_value.
//
// Syntax:
//           tool = priv_tool_examples(folders, language);
//
// Inputs:
//           folders - the data folders, searched in order
//           language - the language of a name without folder when a call names none
//
// Outputs:
//           tool - the tool examples: {query, language} -> {count, examples: [{path, language,
//             summary}]}; {name, language} -> the source of the example
//
// See also: priv.h, priv_example_index, scripts/gen_examples_index.py

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/message.h"
#include "global/mcp/private/priv.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The text in lower case.
std::string aux_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

/// The string argument `key`, "" if absent.
std::string aux_text(const Json &arguments, const std::string &key) {
    const Json value = priv_argument(arguments, key);
    return value.kind == Json::Kind::string ? value.text : "";
}

/// The entries whose path or summary holds every word of the query, of the language if given.
Json aux_list(const Json &index, const std::string &query, const std::string &language) {
    Json examples = Json::array();
    for (const Json &e : index.items) {
        const std::string text = aux_lower(e["path"].text + " " + e["summary"].text);
        std::istringstream words(aux_lower(query));
        bool all = language.empty() || e["language"].text == language;
        for (std::string w; all && words >> w;) {
            all = text.find(w) != std::string::npos;
        }
        if (all) {
            examples.push(e);
        }
    }
    return Json::object()
        .set("count", static_cast<int64_t>(examples.size()))
        .set("examples", examples);
}

/// The source of the example of a name: its path, or its stem in the language.
Json aux_source(const std::vector<std::string> &folders, const Json &index, const std::string &name,
                const std::string &language) {
    for (const Json &e : index.items) {
        const std::string &path = e["path"].text;
        const std::string stem =
            path.substr(path.find('/') + 1, path.rfind('.') - path.find('/') - 1);
        if (path == name || (stem == name && e["language"].text == language)) {
            return priv_read_file(priv_find_file(folders, "examples/" + path));
        }
    }
    CORA_FAIL(Error::wrong_value, "no example '" + name + "' in " + language +
                                      "; call examples without a name for the list");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_examples(const std::vector<std::string> &folders, Language language) {
    // 1. the list, or the source of one, from the index of the data folders
    const std::string fallback = language == Language::cpp ? "cpp" : "python";
    const auto examples = [folders, fallback](const Json &arguments) {
        const Json index = priv_example_index(folders);
        const std::string name = aux_text(arguments, "name");
        const std::string asked = aux_text(arguments, "language");
        return name.empty() ? aux_list(index, aux_text(arguments, "query"), asked)
                            : aux_source(folders, index, name, asked.empty() ? fallback : asked);
    };
    // 2. result: the tool with its arguments
    return {
        "examples",
        "The examples shipped with CORA++, in Python and C++: without a name, the list with a "
        "one-line summary each (filtered by the words of query and by language); with a name, "
        "the source of that example. Start from an example: it runs as it is.",
        priv_schema({{"name", "string",
                      "an example: its path, e.g. \"python/example_linear_reach_01_5dim.py\", or "
                      "its name, e.g. \"example_linear_reach_01_5dim\""},
                     {"query", "string", "words that the path or summary holds, e.g. \"reach\""},
                     {"language", "string", "\"python\" or \"cpp\""}}),
        examples};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
