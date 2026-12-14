// test_help_style - the looks of help's pages, the help line of errors and Python's Syntax lines

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's help prints the comments of the files as they are.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/message.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "global/help_text.h"
#include "testing.h"

#include <string>
#include <string_view>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The style of a 16-colour terminal with Unicode.
const terminal::Style kColours{16, true, false};

/// The lines of Syntax as Python writes them.
void python_syntax_lines() {
    using cora::detail::python_syntax;
    check(python_syntax("Zred = Z.reduce();") == "Zred = Z.reduce()", "the ; dropped");
    check(python_syntax("Zonotope Z(c, G);") == "Z = Zonotope(c, G)", "a declaration");
    check(python_syntax("ReachSet<> R = sys.reach(problem, alg::Standard{.time_step = 0.01});") ==
              "R = sys.reach(problem, alg.Standard(time_step=0.01))",
          "a typed declaration and a designated initializer");
    check(python_syntax("auto R = sys.reach(problem, \"standard\", {{\"time_step\", 0.01}});") ==
              "R = sys.reach(problem, \"standard\", {\"time_step\": 0.01})",
          "pairs as a dict");
    check(python_syntax("auto [a, b] = cora::split(Z, true);") == "a, b = split(Z, True)",
          "a structured binding and a literal");
    check(python_syntax("std::cout << Z;") == "print(Z)", "a printed value");
    check(python_syntax("p = q->next(nullptr, false);") == "p = q.next(None, False)",
          "an arrow and Python's literals");
}

/// The marks of a block in a style with colours, and plain without.
void the_looks_of_a_block() {
    const std::string block = "reduce - fewer generators\n\nSyntax:\n          Zred = Z.reduce();"
                              "\n\nInputs:\n          order - the order; optional (default)";
    const std::string marks = "k0-6\n\nb0-7\nk10-27\n\nb0-7\nb10-15,d29-47";
    check(cora::detail::styled_block(block, marks, Language::cpp) == block,
          "plain outside of a scope");
    // in a scope of colours: each mark in its look, Python's calls translated
    {
        const cora::detail::HelpStyleScope scope(kColours);
        const std::string cpp = cora::detail::styled_block(block, marks, Language::cpp);
        check(cpp.find(terminal::paint("reduce", terminal::Role::code, kColours)) == 0,
              "the name in the colour of code");
        check(cpp.find(terminal::paint("Syntax:", terminal::Role::bold, kColours)) !=
                  std::string::npos,
              "a section bold");
        check(cpp.find(terminal::paint("order", terminal::Role::bold, kColours)) !=
                  std::string::npos,
              "an argument bold");
        check(cpp.find(terminal::paint("optional (default)", terminal::Role::muted, kColours)) !=
                  std::string::npos,
              "the notes dimmed");
        // Python: the call of Syntax translated, in the colour of code
        const std::string py = cora::detail::styled_block(block, marks, Language::python);
        check(py.find(terminal::paint("Zred = Z.reduce()", terminal::Role::code, kColours)) !=
                  std::string::npos,
              "Python's call in the colour of code");
        check(cora::detail::help_style().colours == 16, "the style of the scope");
    }
    // after the scope: the style before; a span past the end of a line is skipped
    check(cora::detail::help_style().colours == 0, "the style before, after the scope");
    check(cora::detail::styled_block("x", "k0-9,b0-1", Language::cpp) == "x",
          "a span past the line");
}

/// The pages: plain text from help_text, the terminal's looks from help.
void the_pages() {
    const std::string page = help_text("Zonotope.reduce", "", "", Language::python, 100);
    check(page.find("Zred = Z.reduce()\n") != std::string::npos, "Python's Syntax");
    check(page.find('\x1b') == std::string::npos, "no escape sequences in help_text");
    std::string printed;
    terminal::set_writer(
        terminal::Stream::out, [&printed](std::string_view text) { printed += text; },
        [] { return kColours; });
    help("Zonotope.reduce");
    terminal::set_writer(terminal::Stream::out, {}, {});
    check(printed.find("\x1b[") != std::string::npos, "help in the looks of the terminal");
}

/// The help line of an error raised with a topic, in both languages.
void the_help_line() {
    const Message m{MessageKind::error, "wrongValue",
                    "LinearSys.reach",  "",
                    "a text",           {"LinearSys.reach", "alg", "standard"}};
    check(terminal::render(m, {0, true, false}, Language::cpp) ==
              "CORA error (wrongValue):\n│ LinearSys.reach: a text\n"
              "╰ help: cora::help(\"LinearSys.reach\", \"alg\", \"standard\")\n",
          "the help line in C++");
    check(terminal::help_call(m.help, Language::python) ==
              "cora.help(\"LinearSys.reach\", \"alg\", \"standard\")",
          "the help call in Python");
    // a call that help knows gets the line, another one not
    const cora::detail::NamedCall reach("LinearSys.reach");
    try {
        CORA_FAIL_HELP(Error::wrong_value, "bad", (std::vector<std::string>{"alg", "standard"}));
    } catch (const Error &e) {
        check(e.record().help == std::vector<std::string>{"LinearSys.reach", "alg", "standard"},
              "the help of a known call");
    }
}

/// No help line for a call that help has no page of.
void no_help_line_without_a_page() {
    const cora::detail::NamedCall call("Nothing.known");
    try {
        CORA_FAIL_HELP(Error::wrong_value, "bad", (std::vector<std::string>{"alg"}));
    } catch (const Error &e) {
        check(e.record().help.empty(), "no help of an unknown call");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    python_syntax_lines();
    the_looks_of_a_block();
    the_pages();
    the_help_line();
    no_help_line_without_a_page();
    return test::finish("help style");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
