// priv_tool_source - the tool source of the MCP server: the code of a name, or a file of the code
//
// With a name of help ("Zonotope.reduce", also "Zonotope::reduce"), its declarations (the header
// below include/, the lines of the docstring comment and the declaration, their text) and the
// source files that implement it (their path in the repository and whole text), as the records
// of help name them (scripts/gen_docs.cpp); a class gives its declaration and the files of its
// constructors. With a path under src/ or include/cora/ ("src/sets/zonotope/reduce.cpp"), that
// file whole. The files are read from the data folders (share/cora/src of the build and the
// installation, src/ and include/ of the Python package), the include/ beside an installation's
// share/, then the repository the library was built from; a file none of them has comes without
// text. Each file has its GitHub link at the ref of the version: the tag of a release, else the
// commit of the build, else main. An unknown name raises Error::wrong_value with the closest one, a
// path outside src/ and include/cora/ or with .. Error::wrong_value, a missing file
// Error::file_not_found.
//
// Syntax:
//           tool = priv_tool_source(folders);
//
// Inputs:
//           folders - the data folders, searched in order
//
// Outputs:
//           tool - the tool source: {name} -> {name, ref, ref_kind, declarations: [{header,
//             lines, url, text}], implementations: [{path, url, text}]}; {path} -> {path, ref,
//             ref_kind, url, text}
//
// See also: priv.h, priv_source_ref, src/global/doc_index.h, scripts/cmake/mcp.cmake

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/version.h"
#include "global/doc_index.h"
#include "global/help_text.h"
#include "global/mcp/private/priv.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

// the commit of the build and the repository it was built from (set by scripts/cmake/mcp.cmake)
#ifndef CORACPP_GIT_COMMIT
#define CORACPP_GIT_COMMIT ""
#endif
#ifndef CORACPP_SOURCE_DIR
#define CORACPP_SOURCE_DIR ""
#endif

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Files -------------------------------------------------------------------------------------------

/// The start of the GitHub links.
const std::string repository_url = "https://github.com/TUMcps/CORA.cpp/blob/";

/// The folders that hold a file of the repository's path: src/ in the data folders and the
/// repository; include/ there and beside the share/ of an installation.
std::vector<std::string> aux_roots(const std::vector<std::string> &folders, bool header) {
    std::vector<std::string> roots = folders;
    for (const std::string &folder : folders) {
        if (header) {
            roots.push_back(
                (std::filesystem::path(folder) / ".." / "..").lexically_normal().string());
        }
    }
    if (!std::string(CORACPP_SOURCE_DIR).empty()) {
        roots.emplace_back(CORACPP_SOURCE_DIR);
    }
    return roots;
}

/// The text of a file of the repository's path; null if no root has it.
Json aux_text(const std::vector<std::string> &folders, const std::string &path) {
    const std::string found =
        priv_find_file(aux_roots(folders, path.rfind("include/", 0) == 0), path);
    return found.empty() ? Json() : Json(priv_newlines(priv_read_file(found)));
}

/// The lines first to last of a text, each with its line end.
std::string aux_lines(const std::string &text, int first, int last) {
    std::istringstream in(text);
    std::string out;
    int k = 1;
    for (std::string line; std::getline(in, line); ++k) {
        out += k >= first && k <= last ? line + "\n" : "";
    }
    return out;
}

/// A file of the repository: its path, link and text.
Json aux_file(const std::vector<std::string> &folders, const std::string &ref,
              const std::string &path) {
    return Json::object()
        .set("path", path)
        .set("url", repository_url + ref + "/" + path)
        .set("text", aux_text(folders, path));
}

/// The declaration of a record: its header, lines, link and text.
Json aux_declaration(const std::vector<std::string> &folders, const std::string &ref,
                     const detail::DocRecord &r) {
    const std::string path = std::string("include/") + r.header;
    const Json text = aux_text(folders, path);
    Json lines = Json::array();
    lines.push(static_cast<int64_t>(r.first));
    lines.push(static_cast<int64_t>(r.last));
    return Json::object()
        .set("header", r.header)
        .set("lines", lines)
        .set("url", repository_url + ref + "/" + path + "#L" + std::to_string(r.first) + "-L" +
                        std::to_string(r.last))
        .set("text", text.is_null() ? text : Json(aux_lines(text.text, r.first, r.last)));
}


// Names and paths ---------------------------------------------------------------------------------

/// The records of a name: of a class also its constructors'; an unknown name, or a topic or
/// module, raises Error::wrong_value.
std::vector<const detail::DocRecord *> aux_records(const std::string &asked, std::string &name) {
    const detail::Resolved found = detail::resolve(asked, "source");
    if (found.kind == "several") {
        std::string names;
        for (const std::string &c : found.candidates) {
            names += (names.empty() ? "" : ", ") + c;
        }
        CORA_FAIL(Error::wrong_value, "\"" + asked + "\" is a method of several classes: " + names);
    }
    if (found.kind != "class" && found.kind != "function") {
        CORA_FAIL(Error::wrong_value, "\"" + asked + "\" is a " + found.kind +
                                          ", not a class or function; call search for the names");
    }
    name = found.name;
    std::vector<const detail::DocRecord *> records = detail::records_of(name);
    if (found.kind == "class") {
        const std::string simple = name.substr(name.rfind('.') + 1);
        for (const detail::DocRecord *r : detail::records_of(name + "." + simple)) {
            records.push_back(r);
        }
    }
    return records;
}

/// The code of a name: its declarations and the files that implement it, each file once.
Json aux_name(const std::vector<std::string> &folders, const std::array<std::string, 2> &ref,
              const std::string &asked) {
    std::string name;
    Json declarations = Json::array(), implementations = Json::array();
    std::vector<std::string> seen;
    for (const detail::DocRecord *r : aux_records(asked, name)) {
        declarations.push(aux_declaration(folders, ref[0], *r));
        std::istringstream sources(r->sources);
        for (std::string path; std::getline(sources, path);) {
            if (std::find(seen.begin(), seen.end(), path) == seen.end()) {
                seen.push_back(path);
                implementations.push(aux_file(folders, ref[0], path));
            }
        }
    }
    return Json::object()
        .set("name", name)
        .set("ref", ref[0])
        .set("ref_kind", ref[1])
        .set("declarations", declarations)
        .set("implementations", implementations);
}

/// A whole file of src/ or include/cora/; another path, or one with .., raises
/// Error::wrong_value, a missing file Error::file_not_found.
Json aux_path(const std::vector<std::string> &folders, const std::array<std::string, 2> &ref,
              const std::string &path) {
    // 1. a relative path below src/ or include/cora/, without .. and backslashes
    const bool inside = path.rfind("src/", 0) == 0 || path.rfind("include/cora/", 0) == 0;
    bool climbs = path.find('\\') != std::string::npos || path.find(':') != std::string::npos;
    std::istringstream parts(path);
    for (std::string part; std::getline(parts, part, '/');) {
        climbs = climbs || part == ".." || part == ".";
    }
    if (!inside || climbs) {
        CORA_FAIL(Error::wrong_value,
                  "the path \"" + path + "\" is no file below src/ or include/cora/ (no .. or \\)");
    }
    // 2. the file, its text and link
    Json file = aux_file(folders, ref[0], path);
    if (file["text"].is_null()) {
        CORA_FAIL(Error::file_not_found, "no file " + path + " in the sources shipped");
    }
    return file.set("ref", ref[0]).set("ref_kind", ref[1]);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tool priv_tool_source(const std::vector<std::string> &folders) {
    // 1. the ref of the links: the tag of a release, else the commit of the build, else main
    const std::array<std::string, 2> ref = priv_source_ref(version(), CORACPP_GIT_COMMIT);
    // 2. the code of a name, or a file of a path
    const auto source = [folders, ref](const Json &arguments) {
        const Json name = priv_argument(arguments, "name");
        const Json path = priv_argument(arguments, "path");
        if (name.kind == Json::Kind::string && path.is_null()) {
            return aux_name(folders, ref, name.text);
        }
        if (path.kind == Json::Kind::string && name.is_null()) {
            return aux_path(folders, ref, path.text);
        }
        CORA_FAIL(Error::wrong_value, "give a name or a path, as a string");
    };
    // 3. result: the tool with its arguments
    return {
        "source",
        "The C++ code of CORA++: with a name of help, its declarations (the header below "
        "include/, the lines of its docstring and declaration) and the whole source files that "
        "implement it (src/...); with a path under src/ or include/cora/, that file whole. Each "
        "file has its GitHub link at the version's tag, else the commit of the build (ref).",
        priv_schema({{"name", "string", "a class or function of help, e.g. \"Zonotope.reduce\""},
                     {"path", "string",
                      "a file, e.g. \"src/sets/zonotope/reduce.cpp\" or "
                      "\"include/cora/sets/zonotope/zonotope.h\""}}),
        source};
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
