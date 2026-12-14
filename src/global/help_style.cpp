// help_style - the looks of help's pages, and the calls of Syntax in the language asked from
//
// A page of help is the same text on every stream; where the stream shows colour, the names and the
// calls are blue (Role::code), the labels of the sections and the names of the arguments bold, the
// notes
// (optional, (default), (required)) muted. Which part of a documentation block is which comes from
// its marks, written by scripts/gen_docs.cpp from the layout of the docstrings. Python's help shows
// the calls of Syntax in Python: a declaration becomes an assignment, a designated initializer
// keywords, a list of pairs a dict, "::" a dot.
//
// Syntax:
//           detail::HelpStyleScope scope(style);
//           std::string text = detail::styled_block(block, marks, language);
//           std::string call = detail::python_syntax(line);
//
// See also: global/help_text.h, src/global/help.cpp, scripts/gen_docs.cpp

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's help prints the comments of the files as they are.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/message.h"
#include "cora/global/terminal.h"
#include "global/help_text.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <regex>
#include <string>
#include <tuple>
#include <vector>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The style of the page being written on this thread.
thread_local terminal::Style tl_style{0, true, false};

/// The lines of a text.
std::vector<std::string> aux_lines(const std::string &text) {
    std::vector<std::string> out;
    std::size_t at = 0;
    while (at <= text.size()) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        out.push_back(text.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

/// The spans of a line of marks: (from, to, look).
std::vector<std::tuple<std::size_t, std::size_t, char>> aux_spans(const std::string &marks) {
    static const std::regex span(R"(([kbd])(\d+)-(\d+))");
    std::vector<std::tuple<std::size_t, std::size_t, char>> out;
    for (auto it = std::sregex_iterator(marks.begin(), marks.end(), span);
         it != std::sregex_iterator(); ++it) {
        out.emplace_back(std::stoul((*it)[2].str()), std::stoul((*it)[3].str()), (*it)[1].str()[0]);
    }
    std::sort(out.begin(), out.end());
    return out;
}

/// A line with its spans painted, overlapping spans skipped.
std::string aux_painted(const std::string &line, const std::string &marks) {
    std::string out;
    std::size_t at = 0;
    for (const auto &[from, to, look] : aux_spans(marks)) {
        if (from < at || to > line.size()) {
            continue;
        }
        const terminal::Role role = look == 'k'   ? terminal::Role::code
                                    : look == 'b' ? terminal::Role::bold
                                                  : terminal::Role::muted;
        out += line.substr(at, from - at) + help_paint(line.substr(from, to - from), role);
        at = to;
    }
    return out + line.substr(at);
}

/// The text with every braced group after a name, `X{...}`, written as a call, `X(...)`, and its
/// designated initializers `.a = v` as keywords `a=v`.
std::string aux_braces_to_calls(std::string s) {
    for (std::size_t open = s.find('{'); open != std::string::npos; open = s.find('{', open + 1)) {
        if (open == 0 ||
            !(std::isalnum(static_cast<unsigned char>(s[open - 1])) || s[open - 1] == '_')) {
            continue;
        }
        int depth = 0;
        for (std::size_t k = open; k < s.size(); ++k) {
            depth += s[k] == '{' ? 1 : s[k] == '}' ? -1 : 0;
            if (depth == 0) {
                s[open] = '(';
                s[k] = ')';
                break;
            }
        }
    }
    return std::regex_replace(s, std::regex(R"(([(,]\s*)\.(\w+) = )"), "$1$2=");
}

/// A call without the ";" at its end, the namespaces of the library and a call's template
/// arguments.
std::string aux_bare_call(const std::string &line) {
    std::string s = line;
    while (!s.empty() && (s.back() == ';' || s.back() == ' ')) {
        s.pop_back();
    }
    s = std::regex_replace(s, std::regex(R"(\b(std|cora)::)"), "");
    return std::regex_replace(s, std::regex(R"(<[^<>()=]*>(?=\())"), "");
}

/// A printed value as print(...), a declaration as an assignment: `T x(a)` is x = T(a), `T x = e`
/// is x = e, `auto [a, b] = e` is a, b = e.
std::string aux_assignment(std::string s) {
    s = std::regex_replace(s, std::regex(R"(^(\s*)cout << (.*)$)"), "$1print($2)");
    s = std::regex_replace(s, std::regex(R"(^(\s*)([A-Z]\w*(?:<[^>]*>)?) (\w+)\((.*)\)$)"),
                           "$1$3 = $2($4)");
    s = std::regex_replace(s, std::regex(R"(^(\s*)auto \[([^\]]*)\] = )"), "$1$2 = ");
    return std::regex_replace(
        s, std::regex(R"(^(\s*)(?:const )?(?:auto|[A-Za-z_][\w:]*(?:<[^=()]*>)?)&? (\w+) = )"),
        "$1$2 = ");
}

/// Dots for "::" and "->", and Python's True, False and None.
std::string aux_python_literals(std::string s) {
    s = std::regex_replace(s, std::regex("::|->"), ".");
    s = std::regex_replace(s, std::regex(R"(\btrue\b)"), "True");
    s = std::regex_replace(s, std::regex(R"(\bfalse\b)"), "False");
    return std::regex_replace(s, std::regex(R"(\bnullptr\b)"), "None");
}

/// A line of a block in its looks; a call of Syntax in Python translated, its span the new line.
std::string aux_styled_line(const std::string &line, const std::string &look, Language language) {
    if (language == Language::python && look.starts_with("k10-")) {
        const std::string call = line.substr(0, 10) + python_syntax(line.substr(10));
        return aux_painted(call, "k10-" + std::to_string(call.size()));
    }
    return aux_painted(line, look);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The style of a page -----------------------------------------------------------------------------

HelpStyleScope::HelpStyleScope(const terminal::Style &style) : previous_(tl_style) {
    // 1. the style of the pages written on this thread, until the scope ends
    tl_style = style;
}

HelpStyleScope::~HelpStyleScope() {
    // 1. the style before
    tl_style = previous_;
}

const terminal::Style &help_style() {
    // 1. result: the style of the page being written
    return tl_style;
}

std::string help_paint(const std::string &text, terminal::Role role) {
    // 1. result: the text in the look, if the page's style has colours
    return terminal::paint(text, role, tl_style);
}


// The blocks --------------------------------------------------------------------------------------

std::string python_syntax(const std::string &line) {
    // 1. no ";" at the end, no namespaces of the library, no template arguments of a call
    std::string s = aux_bare_call(line);
    // 2. a printed value, and a declaration as an assignment
    s = aux_assignment(s);
    // 3. a list of name-value pairs is a dict, a braced initializer a call with keywords
    s = std::regex_replace(s, std::regex(R"re(\{"(\w+)", ([^{}]+)\})re"), "\"$1\": $2");
    s = aux_braces_to_calls(s);
    // 4. result: dots for "::" and "->", Python's literals
    return aux_python_literals(s);
}

std::string styled_block(const std::string &block, const std::string &marks, Language language) {
    // 1. the lines of the block and of its marks
    const std::vector<std::string> lines = aux_lines(block), looks = aux_lines(marks);
    std::string out;
    // 2. each line in its looks, a call of Syntax in the language
    for (std::size_t i = 0; i < lines.size(); ++i) {
        out += aux_styled_line(lines[i], i < looks.size() ? looks[i] : "", language) +
               (i + 1 < lines.size() ? "\n" : "");
    }
    // 3. result
    return out;
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
