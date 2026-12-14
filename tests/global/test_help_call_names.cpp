// test_help_call_names - every call name a message can carry has a page of help
//
// The names come from the library's functions that guard their inputs, raise or warn, put through
// call_name as a message puts its call: a member is Class.function, an operator its word
// ("Zonotope.mtimes"), a free function the class of its folder ("ContSet.plus"); and the names
// given by hand. help (and cora.help, which resolves the same way) must find a page of each.

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's errors name the file of the function, which help knows.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/call_name.h"
#include "global/help_text.h"
#include "testing.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <string>

using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The folder src/ of the sources, beside the folder tests/ of this file; __FILE__ may be relative
/// to the build folder, two levels above the program (tests/global/).
std::filesystem::path aux_sources(const char *program) {
    const std::filesystem::path self(__FILE__);
    const std::filesystem::path build =
        std::filesystem::absolute(program).parent_path().parent_path().parent_path();
    const std::filesystem::path file = self.is_absolute() ? self : build / self;
    return file.parent_path().parent_path().parent_path() / "src";
}

/// Whether a line of a file starts a definition of a function at the left margin.
bool aux_definition(const std::string &line) {
    static const std::regex skipped(R"(^(\s|#|/|\}|namespace|using|template|return|class|)"
                                    R"(struct|enum|extern|static_assert|[A-Z_0-9]+\())");
    return !line.empty() && line.find('(') != std::string::npos && line.back() != ';' &&
           !std::regex_search(line, skipped);
}

/// The call names that the functions of one file give a message: those that guard their inputs
/// (InputChecks) or raise or warn, put through call_name; and the names given by hand (NamedCall).
void aux_names_of(const std::filesystem::path &file, std::set<std::string> &names) {
    static const std::regex function(
        R"(((?:[A-Za-z_]\w*::)*(?:operator\s*[^\s(]+|~?[A-Za-z_]\w*))\s*\()");
    static const std::regex named("NamedCall \\w+\\(\"([^\"]+)\"\\)");
    static const std::regex raising(R"(\bInputChecks\b|\bCORA_FAIL|\bwarn\(Warning::)");
    std::ifstream in(file);
    bool anonymous = false, detail = false; // inside an anonymous or a detail namespace
    std::string current;                    // the call name of the function being read
    for (std::string line; std::getline(in, line);) {
        anonymous = line == "namespace {" || (anonymous && line != "} // namespace");
        detail = line.ends_with("detail {") || (detail && !line.ends_with("detail"));
        const bool hidden = anonymous || detail;
        std::smatch m;
        if (!hidden && aux_definition(line) && std::regex_search(line, m, function)) {
            const cora::detail::CallName n =
                cora::detail::call_name("void cora::" + m[1].str() + "()", file.string());
            current = n.helper || n.name.find('~') != std::string::npos ? "" : n.name;
        }
        if (std::regex_search(line, m, named)) {
            names.insert(m[1].str());
        } else if (!current.empty() && std::regex_search(line, raising)) {
            names.insert(current);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int /*argc*/, char **argv) {
    // 1. the call names of every source of the library but the bindings
    std::set<std::string> names;
    const std::filesystem::path sources = aux_sources(argv[0]);
    for (const auto &entry : std::filesystem::recursive_directory_iterator(sources)) {
        // the path below src/, so that a folder named python above the checkout does not count
        const std::string path = entry.path().lexically_relative(sources).generic_string();
        if (entry.path().extension() == ".cpp" && !path.starts_with("global/python/")) {
            aux_names_of(entry.path(), names);
        }
    }
    check(names.size() > 300, "the sources give the call names");
    // 2. each has a page of help
    std::size_t missing = 0;
    for (const std::string &name : names) {
        if (cora::detail::documented_name(name).empty()) {
            std::cerr << "  no page of help: " << name << "\n";
            ++missing;
        }
    }
    check(missing == 0, "help has a page of every call name");
    // 3. the names of the issue, resolved to their pages
    check(cora::detail::documented_name("ContSet.plus") == "plus", "a free function");
    check(cora::detail::documented_name("Zonotope.mtimes") == "Zonotope.operator*", "an operator");
    return test::finish("help_call_names");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
