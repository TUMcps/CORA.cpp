// priv_tool_guide - the tool guide of the MCP server: AGENTS.md and the project docs, by level
//
// Three levels, so that a long doc never floods the assistant's context. Without a name: the text
// of AGENTS.md (the guide for AI assistants that scripts/gen_agents_guide.py writes from the help
// registry), followed by the list of the project docs of docs/index.md (name, audience, size,
// summary). With a name: a short doc (at most 150 lines) whole, a longer one as its table of
// contents (each heading with its level and the size of its section in lines). With a name and a
// section: that section with its subsections, the section matched on its heading (case ignored;
// an exact heading first, else a unique prefix). An unknown name or section raises
// Error::wrong_value with the valid choices; a guide or doc that no data folder has raises
// Error::file_not_found with the folders searched. Headings inside fenced code are no headings.
//
// Syntax:
//           tool = priv_tool_guide(folders);
//
// Inputs:
//           folders - the data folders, searched in order
//
// Outputs:
//           tool - the tool guide: {} -> AGENTS.md and the list of the docs; {name} -> the doc,
//             or {name, path, audience, summary, lines, sections: [{level, heading, lines}]};
//             {name, section} -> the text of the section
//
// See also: priv.h, priv_doc_index, scripts/gen_agents_guide.py, scripts/gen_docs_index.py

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "global/mcp/private/priv.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Files -------------------------------------------------------------------------------------------

/// The longest doc that comes back whole; a longer one comes as its table of contents.
constexpr int64_t whole_lines = 150;

/// The text of a file of the data folders, its line ends as LF; Error::file_not_found with the
/// folders searched if none has it.
std::string aux_file(const std::vector<std::string> &folders, const std::string &relative) {
    const std::string path = priv_find_file(folders, relative);
    if (path.empty()) {
        std::string searched;
        for (const std::string &folder : folders) {
            searched += (searched.empty() ? "" : ", ") + folder;
        }
        CORA_FAIL(Error::file_not_found,
                  relative + " is in none of the data folders (" +
                      (searched.empty() ? std::string("none") : searched) +
                      "); start the server with --data <folder of AGENTS.md>");
    }
    return priv_newlines(priv_read_file(path));
}

/// The lines of a text.
std::vector<std::string> aux_lines(const std::string &text) {
    std::vector<std::string> lines;
    std::istringstream stream(text);
    for (std::string line; std::getline(stream, line);) {
        lines.push_back(line);
    }
    return lines;
}

/// The text in lower case.
std::string aux_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}


// Sections ----------------------------------------------------------------------------------------

/// A heading of a doc: its level, its text, its first line and the end of its section.
struct Section {
    int64_t level;
    std::string heading;
    std::size_t first, end;
};

/// The level of a heading line "## text" (1 to 6); 0 for another line.
int64_t aux_level(const std::string &line) {
    const std::size_t hashes = line.find_first_not_of('#');
    return hashes >= 1 && hashes <= 6 && hashes < line.size() && line[hashes] == ' '
               ? static_cast<int64_t>(hashes)
               : 0;
}

/// The headings outside fenced code, each section up to the next heading of its level or above.
std::vector<Section> aux_sections(const std::vector<std::string> &lines) {
    std::vector<Section> sections;
    bool fenced = false;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        fenced = lines[i].rfind("```", 0) == 0 || lines[i].rfind("~~~", 0) == 0 ? !fenced : fenced;
        const int64_t level = fenced ? 0 : aux_level(lines[i]);
        if (level > 0) {
            sections.push_back({level, lines[i].substr(static_cast<std::size_t>(level) + 1), i, 0});
        }
    }
    // each section ends where a heading of its level or above starts, the last at the end
    for (std::size_t s = 0; s < sections.size(); ++s) {
        std::size_t next = s + 1;
        while (next < sections.size() && sections[next].level > sections[s].level) {
            ++next;
        }
        sections[s].end = next < sections.size() ? sections[next].first : lines.size();
    }
    return sections;
}

/// The headings of the sections, for an error.
std::string aux_headings(const std::vector<Section> &sections) {
    std::string headings;
    for (const Section &s : sections) {
        headings += (headings.empty() ? "\"" : ", \"") + s.heading + "\"";
    }
    return headings;
}

/// The section of a heading: an exact one (case ignored) first, else a unique prefix;
/// Error::wrong_value with the headings for none or several.
const Section &aux_match(const std::vector<Section> &sections, const std::string &asked,
                         const std::string &name) {
    const std::string wanted = aux_lower(asked);
    std::vector<const Section *> prefixed;
    for (const Section &s : sections) {
        if (aux_lower(s.heading) == wanted) {
            return s;
        }
        if (aux_lower(s.heading).rfind(wanted, 0) == 0) {
            prefixed.push_back(&s);
        }
    }
    if (prefixed.size() == 1) {
        return *prefixed.front();
    }
    CORA_FAIL(Error::wrong_value, "no single section '" + asked + "' in the doc " + name + " (" +
                                      std::to_string(prefixed.size()) +
                                      " match); the sections: " + aux_headings(sections));
}


// Levels ------------------------------------------------------------------------------------------

/// The entry of a doc of the index; Error::wrong_value with the names for an unknown one.
Json aux_doc(const Json &index, const std::string &name) {
    std::string names;
    for (const Json &d : index.items) {
        if (d["name"].text == name) {
            return d;
        }
        names += (names.empty() ? "" : ", ") + d["name"].text;
    }
    CORA_FAIL(Error::wrong_value,
              "no doc '" + name + "'; the docs: " + (names.empty() ? std::string("none") : names));
}

/// Level 1: AGENTS.md, then the list of the docs with their audience, size and summary.
Json aux_overview(const std::vector<std::string> &folders, const Json &index) {
    std::string text = aux_file(folders, "AGENTS.md");
    if (!index.items.empty()) {
        text += "\n## Project docs\n\n`guide {\"name\": \"<doc>\"}` gives a doc whole if it has at "
                "most " +
                std::to_string(whole_lines) +
                " lines, else its table of contents; `guide {\"name\": \"<doc>\", \"section\": "
                "\"<heading>\"}` gives one section with its subsections.\n\n";
    }
    for (const Json &d : index.items) {
        const std::size_t lines = aux_lines(aux_file(folders, d["path"].text)).size();
        text += "- `" + d["name"].text + "` (" + d["audience"].text + ", " + std::to_string(lines) +
                " lines): " + d["summary"].text + "\n";
    }
    return text;
}

/// Level 2: a short doc whole, a longer one as its table of contents.
Json aux_contents(const std::vector<std::string> &folders, const Json &doc) {
    const std::string text = aux_file(folders, doc["path"].text);
    const std::vector<std::string> lines = aux_lines(text);
    if (static_cast<int64_t>(lines.size()) <= whole_lines) {
        return text;
    }
    Json sections = Json::array();
    for (const Section &s : aux_sections(lines)) {
        sections.push(Json::object()
                          .set("level", s.level)
                          .set("heading", s.heading)
                          .set("lines", static_cast<int64_t>(s.end - s.first)));
    }
    return Json::object()
        .set("name", doc["name"])
        .set("path", doc["path"])
        .set("audience", doc["audience"])
        .set("summary", doc["summary"])
        .set("lines", static_cast<int64_t>(lines.size()))
        .set("sections", sections);
}

/// Level 3: the section of a heading with its subsections.
Json aux_section(const std::vector<std::string> &folders, const Json &doc,
                 const std::string &asked) {
    const std::vector<std::string> lines = aux_lines(aux_file(folders, doc["path"].text));
    const std::vector<Section> sections = aux_sections(lines);
    const Section &s = aux_match(sections, asked, doc["name"].text);
    std::string text;
    for (std::size_t i = s.first; i < s.end; ++i) {
        text += lines[i] + "\n";
    }
    return text;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_guide(const std::vector<std::string> &folders) {
    // 1. the level of the arguments: none, a doc, or a section of a doc
    const auto guide = [folders](const Json &arguments) {
        const Json index = priv_doc_index(folders);
        const Json name = priv_argument(arguments, "name");
        const Json section = priv_argument(arguments, "section");
        if (name.kind != Json::Kind::string) {
            return aux_overview(folders, index);
        }
        const Json doc = aux_doc(index, name.text);
        return section.kind == Json::Kind::string ? aux_section(folders, doc, section.text)
                                                  : aux_contents(folders, doc);
    };
    // 2. result: the tool with its arguments
    return {
        "guide",
        "The guide of CORA++ for AI assistants and the project docs. Without arguments: AGENTS.md "
        "(how to ask the library, the rules: an enclosure is no exact result, algorithms are "
        "chosen through alg, sets are composed from sets; the classes of each module, one example "
        "per module), then the list of the docs (readme, contributing, architecture, ...) with a "
        "summary each. Read it first. With name: a short doc whole, a long one as its table of "
        "contents (headings, levels, lines); with name and section: that section.",
        priv_schema({{"name", "string", "a doc of the list, e.g. \"contributing\""},
                     {"section", "string",
                      "a heading of the doc (case ignored, a unique prefix is enough), e.g. "
                      "\"Build and test\"; it comes with its subsections"}}),
        guide};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
