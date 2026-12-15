// priv_tool_search - the tool search of the MCP server: names of help by words and filters
//
// The index holds every name of help (help_names) with its kind, module, class, summary, guarantee
// and differentiability, read from help_json at the first call and kept. A name matches when its
// name or summary holds every word of the query (case ignored) and it passes the filters; the
// names whose name holds every word come first, an exact name before them, then the order of
// help_names. The result counts all matches and lists at most `limit` of them.
//
// Syntax:
//           tool = priv_tool_search();
//
// Outputs:
//           tool - the tool search: {query, kind, module, class, guarantee, limit} ->
//             {count, results: [{name, kind, module, class, summary, guarantee, differentiable}]}
//
// See also: priv.h, cora/global/help.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "global/mcp/private/priv.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Index -------------------------------------------------------------------------------------------

/// The index: built once, by the first call.
struct Index {
    /// Guards the building.
    std::once_flag built;
    /// The entries, in the order of help_names.
    std::vector<Json> entries;
};

/// The text in lower case.
std::string aux_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

/// The page of help_json of a name; an empty object if help has none.
Json aux_page(const std::string &name) {
    try {
        return help_json(name);
    } catch (const Error &) {
        return Json::object();
    }
}

/// The entry of a name: its kind, module, class, summary, guarantee and differentiability.
Json aux_entry(const std::string &name) {
    const Json page = aux_page(name);
    const auto member = [&page](const char *key) {
        const Json *value = page.find(key);
        return value ? *value : Json();
    };
    return Json::object()
        .set("name", name)
        .set("kind", member("kind"))
        .set("module", member("module"))
        .set("class", member("member_of"))
        .set("summary", member("summary"))
        .set("guarantee", member("guarantee"))
        .set("differentiable", member("differentiable"));
}


// Search ------------------------------------------------------------------------------------------

/// Whether an entry passes the filters of the arguments: each given one equals its field.
bool aux_passes(const Json &entry, const Json &arguments) {
    for (const char *key : {"kind", "module", "class", "guarantee"}) {
        const Json wanted = priv_argument(arguments, key);
        if (wanted.kind == Json::Kind::string && entry[key].text != wanted.text) {
            return false;
        }
    }
    return true;
}

/// How an entry matches the words: 0 the exact name, 1 every word in the name, 2 every word in
/// the name or the summary, 3 no match.
int aux_rank(const Json &entry, const std::string &query, const std::vector<std::string> &words) {
    const std::string name = aux_lower(entry["name"].text);
    const std::string summary = aux_lower(entry["summary"].text);
    bool in_name = true, anywhere = true;
    for (const std::string &w : words) {
        in_name = in_name && name.find(w) != std::string::npos;
        anywhere =
            anywhere && (name.find(w) != std::string::npos || summary.find(w) != std::string::npos);
    }
    return name == query ? 0 : in_name ? 1 : anywhere ? 2 : 3;
}

/// The result of a search of the index.
Json aux_search(const std::vector<Json> &entries, const Json &arguments) {
    const Json query = priv_argument(arguments, "query");
    const Json limit = priv_argument(arguments, "limit");
    const std::string lowered = aux_lower(query.kind == Json::Kind::string ? query.text : "");
    std::vector<std::string> words;
    std::istringstream split(lowered);
    for (std::string w; split >> w;) {
        words.push_back(w);
    }
    // the matches by rank, in the order of the index within one rank
    std::vector<std::pair<int, std::size_t>> matches;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const int rank = aux_rank(entries[i], lowered, words);
        if (rank < 3 && aux_passes(entries[i], arguments)) {
            matches.emplace_back(rank, i);
        }
    }
    std::sort(matches.begin(), matches.end());
    const int64_t most =
        limit.kind == Json::Kind::number ? std::clamp<int64_t>(limit.integer(), 1, 500) : 20;
    Json results = Json::array();
    for (std::size_t k = 0; k < matches.size() && static_cast<int64_t>(k) < most; ++k) {
        results.push(entries[matches[k].second]);
    }
    return Json::object()
        .set("count", static_cast<int64_t>(matches.size()))
        .set("results", results);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_search() {
    // 1. the index, shared by the copies of the tool and built at the first call
    auto index = std::make_shared<Index>();
    const auto search = [index](const Json &arguments) {
        std::call_once(index->built, [&index] {
            for (const std::string &name : help_names()) {
                index->entries.push_back(aux_entry(name));
            }
        });
        return aux_search(index->entries, arguments);
    };
    // 2. result: the tool with its arguments
    return {
        "search",
        "Find classes, functions and methods of CORA++ by words of their name or summary, with "
        "filters. Each result has its kind, module, class, one-line summary, guarantee (exact, "
        "outer = an enclosure, inner, or null: not stated) and differentiability. Read a result "
        "with the tool help.",
        priv_schema(
            {{"query", "string", "words that the name or summary holds, e.g. \"reduce\""},
             {"kind", "string", "only this kind: \"function\" or \"class\""},
             {"module", "string", "only this module: \"sets\", \"dynamics\", \"nn\", ..."},
             {"class", "string", "only the methods of this class, e.g. \"Zonotope\""},
             {"guarantee", "string", "only this guarantee: \"exact\", \"outer\" or \"inner\""},
             {"limit", "integer", "the most results to list (default 20)"}}),
        search};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
