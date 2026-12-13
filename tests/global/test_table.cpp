// test_table - the designs, formats, streaming, data and JSON of CORA's tables

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: global/functions/verbose/ascii/table/CORAtable.m
// PROPERTY: global/functions/verbose/ascii/table/CORAtable.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/table.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "testing.h"
#include <iostream>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The table of two rows in a design, written into a stream.
std::string aux_printed(const std::string &design) {
    std::ostringstream out;
    Table t("losses", {"epoch", "loss", "name"}, {"i", ".2f", "s"},
            {.design = design, .out = &out});
    t.print_header();
    t.print_row({std::int64_t{1}, 0.5, "a"});
    t.print_row({std::int64_t{2}, TableCell{}, "bb"});
    t.print_footer();
    return out.str();
}

/// The CORA design: the title line, the pipe, the rule and the corner.
void the_cora_design() {
    check(aux_printed("cora") == "CORA table (losses):\n"
                                 "\u2502 epoch  loss  name\n"
                                 "\u2502 \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                                 "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n"
                                 "\u2502     1  0.50  a\n"
                                 "\u2502     2     \u2013  bb\n"
                                 "\u2570 \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                                 "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n",
          "the cora design");
    std::ostringstream out;
    Table t("x", {"a"}, {"s"}, {.design = "cora", .out = &out});
    t.print_header();
    t.print_footer("done: 0 rows");
    check(out.str().ends_with("\u2570 done: 0 rows\n"), "a summary closes the table");
}

/// The box designs and the file designs, as CORA's CORAtable draws them.
void the_other_designs() {
    // the box designs in Unicode, then ASCII
    check(aux_printed("single").find("\u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u252c") !=
              std::string::npos,
          "single has box corners");
    check(aux_printed("double").starts_with("CORA table (losses):\n\u2554"), "double");
    check(aux_printed("modern").find("\u256d") != std::string::npos &&
              aux_printed("modern").find("\u256f") != std::string::npos,
          "modern is rounded");
    // ASCII: + - |, and the minimalistic design
    check(aux_printed("ascii") == "CORA table (losses):\n"
                                  "+-------+------+------+\n"
                                  "| epoch | loss | name |\n"
                                  "+-------+------+------+\n"
                                  "|     1 | 0.50 | a    |\n"
                                  "|     2 |    \u2013 | bb   |\n"
                                  "+-------+------+------+\n",
          "ascii");
    check(aux_printed("minimalistic") == "CORA table (losses):\n"
                                         " epoch   loss   name\n"
                                         "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                                         "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                                         "\u2500\u2500\u2500\n"
                                         "     1   0.50   a\n"
                                         "     2      \u2013   bb\n",
          "minimalistic: the headings, one rule, the rows");
    // the file designs: no title line
    check(aux_printed("markdown") == "| epoch | loss | name |\n"
                                     "|-------|------|------|\n"
                                     "|     1 | 0.50 | a    |\n"
                                     "|     2 |    \u2013 | bb   |\n",
          "markdown has no title line");
    const std::string latex = aux_printed("latex");
    check(latex.find("\\begin{tabular}{R R l}") != std::string::npos &&
              latex.find("    \\toprule") != std::string::npos &&
              latex.find("\\text{epoch} & \\text{loss}") != std::string::npos &&
              latex.find("1 &        0.50 & a\\\\") != std::string::npos &&
              latex.ends_with("  \\end{tabular}\n\\end{table}\n"),
          "latex with booktabs");
    // html, and csv and json for programs
    const std::string html = aux_printed("html");
    check(html.starts_with("<table>\n  <thead>\n    <tr><th> epoch </th><th>") &&
              html.find("<tr><td>     1 </td><td> 0.50 </td><td> a") != std::string::npos &&
              html.ends_with("  </tbody>\n</table>\n"),
          "html");
    check(aux_printed("csv") == "epoch;loss;name\n1;0.50;a\n2;\u2013;bb\n", "csv without padding");
    check(aux_printed("json").starts_with(
              R"({"kind":"table","title":"losses","columns":["epoch","loss","name"]})"
              "\n"
              R"({"kind":"table","title":"losses","row":{"epoch":1,"loss":0.5,"name":"a"}})"),
          "json, one object per line");
}

/// The formats of CORA: rownr, time, time-detailed, sum, and printf's.
void the_formats() {
    std::ostringstream out;
    Table t("f", {"#", "t", "td", "mean"}, {"rownr", "time", "time-detailed", "sum{%.1f & %.1f}"},
            {.design = "csv", .out = &out});
    t.print_header();
    t.print_row({TableCell{}, TableCell{}, TableCell{}, std::vector<double>{1.0, 3.0}});
    t.print_row({TableCell{}, TableCell{}, TableCell{}, 2.0});
    check(out.str() == "#;t;td;mean\n1;00:00:00;00:00:00.000;2.0 \u00b1 1.4\n"
                       "2;00:00:00;00:00:00.000;2.0 \u00b1 0.0\n",
          "the row number, the clock and mean \u00b1 std");
    check(std::get<std::int64_t>(t.rows()[1][0]) == 2, "the row number is kept as data");
    std::ostringstream ints;
    Table i("i", {"n", "x"}, {"d", "s"}, {.design = "csv", .out = &ints});
    i.print_row({2.5, 3.0});
    i.print_row({std::int64_t{4}, std::int64_t{7}});
    check(ints.str() == "2.500000e+00;3\n4;7\n",
          "a fraction in an integer format, a number as text");
    // the latex sum spans two columns
    std::ostringstream latex;
    Table s("s", {"m"}, {"sum{%.1f & %.1f}"}, {.design = "latex", .out = &latex});
    s.print_header();
    s.print_row({std::vector<double>{1.0}});
    check(latex.str().find("R@{$\\pm$}L") != std::string::npos &&
              latex.str().find("\\multicolumn{2}{c}{\\text{m}}") != std::string::npos &&
              latex.str().find("1.0 & 0.0") != std::string::npos,
          "latex: a sum is two columns");
}

/// The column widths, the wrapping of text columns, and the refusals.
void widths_and_refusals() {
    std::ostringstream out;
    Table t("w", {"a", "b"}, {"s", "s"}, {.design = "csv", .column_widths = {6}, .out = &out});
    // the accessors, and a text column wrapped to a width
    check(t.headings().size() == 2 && t.title() == "w" && t.design() == "csv", "the accessors");
    std::ostringstream wrapped;
    Table w("w", {"name", "text"}, {"s", "s"}, {.design = "ascii", .out = &wrapped, .width = 30});
    w.print_row({"a", "a long text that does not fit into the width"});
    check(wrapped.str().find("| a    | a long text") != std::string::npos &&
              wrapped.str().find("|      | ") != std::string::npos,
          "a text wrapped to the width");
    // the refusals: the counts, the formats, the designs, the widths
    check(test::raises([] { Table("x", {"a"}, {"s", "s"}); }, Error::dimension_mismatch),
          "headings and formats differ in number");
    check(test::raises([] { Table("x", {"a"}, {"%s"}); }, Error::wrong_value), "a format with %");
    check(test::raises([] { Table("x", {"a"}, {"s"}, {.design = "fancy"}); }, Error::wrong_value),
          "an unknown design");
    check(test::raises([] { Table("x", {"a", "b"}, {"s", "s"}, {.column_widths = {1, 2, 3}}); },
                       Error::dimension_mismatch),
          "too many widths");
    // the cells that do not fit their column
    check(test::raises(
              [] {
                  std::ostringstream o;
                  Table("x", {"a"}, {"s"}, {.out = &o}).print_row({"a", "b"});
              },
              Error::dimension_mismatch),
          "a row of the wrong length");
    check(test::raises(
              [] {
                  std::ostringstream o;
                  Table("x", {"a"}, {".2f"}, {.out = &o}).print_row({"text"});
              },
              Error::wrong_value) == false,
          "a text in a number column is shown as it is");
    check(test::raises(
              [] {
                  std::ostringstream o;
                  // a vector is a sum column's only
                  Table("x", {"a"}, {".2f"}, {.out = &o}).print_row({std::vector<double>{1}});
              },
              Error::wrong_value),
          "a vector outside a sum column");
    check(test::raises([] { Table("x", {"a"}, {"s"}, {.file_name = "/no/such/dir/t.txt"}); },
                       Error::file_not_found),
          "a file that cannot be written");
}

/// A file, the terminal with its switch and its style, JSON and the data of the table.
void destinations_and_data() {
    // a file
    const std::string name = "test_table_output.md";
    {
        Table t("file", {"a"}, {"i"}, {.design = "markdown", .file_name = name});
        t.print_header();
        t.print_row({std::int64_t{3}});
        t.print_footer();
    }
    std::ifstream in(name);
    std::stringstream content;
    content << in.rdbuf();
    std::remove(name.c_str());
    check(content.str() == "| a |\n|---|\n| 3 |\n", "written into a file");
    std::string shown;
    // the terminal: its style and its switch
    terminal::set_writer(
        terminal::Stream::out, [&shown](std::string_view t) { shown += t; },
        [] { return terminal::Style{16, false, false}; });
    Table t("terminal", {"a"}, {"i"});
    t.print_header();
    t.print_row({std::int64_t{1}});
    t.print_footer("end");
    // the title blue, the headings bold, the borders grey; then as text and as data
    check(shown == "\x1b[94mCORA table (terminal):\x1b[0m\n"
                   "\x1b[90m|\x1b[0m \x1b[1ma\x1b[0m\n"
                   "\x1b[90m|\x1b[0m \x1b[90m-\x1b[0m\n"
                   "\x1b[90m|\x1b[0m 1\n"
                   "\x1b[90m`\x1b[0m end\n",
          "on the terminal: the title blue, the heading bold, the borders grey, ASCII");
    check(t.text(terminal::Style{0, false, false}) ==
              "CORA table (terminal):\n| a\n| -\n| 1\n` end\n",
          "the whole table again, plain");
    check(t.json() ==
              R"({"kind":"table","title":"terminal","columns":["a"],"rows":[[1]],"summary":"end"})",
          "the table as data");
    // switched off, and printed as JSON
    shown.clear();
    {
        const VerboseScope quiet(Output::table, false);
        Table q("quiet", {"a"}, {"i"});
        q.print_header();
    }
    check(shown.empty(), "a table switched off");
    set_output(OutputFormat::json);
    Table j("json", {"a"}, {"i"});
    j.print_header();
    set_output(OutputFormat::text);
    check(shown == R"({"kind":"table","title":"json","columns":["a"]})"
                   "\n",
          "the JSON output of the library");
    // a whole table at once, and a list of parameters
    shown.clear();
    print_table("all", {"n", "x", "s", "v"},
                {{std::int64_t{10}, 0.25, "text", std::vector<double>{1.0, 1.0}}},
                {.design = "csv"});
    check(shown == "n;x;s;v\n10;0.25;text;1.000e+00 +- 0.000e+00\n", "a whole table at once");
    shown.clear();
    ParameterTable p("Parameters", {.design = "ascii"});
    p.print_header();
    p.print_row("tol", "1e-6");
    p.print_row("inner", "", 2);
    const std::string listed = p.text(terminal::Style{0, false, false});
    check(listed.find("| - tol: 1e-6" + std::string(30, ' ') + "|") != std::string::npos &&
              listed.find("|   - inner:" + std::string(31, ' ') + "|") != std::string::npos,
          "a list of parameters");
    terminal::set_writer(terminal::Stream::out, {}, {});
    set_table_design("single");
    check(table_design() == "single" && table_designs().size() == 11, "the default design");
    set_table_design("cora");
    check(test::raises([] { set_table_design("x"); }, Error::wrong_value), "an unknown default");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_cora_design();
    the_other_designs();
    the_formats();
    widths_and_refusals();
    destinations_and_data();
    return test::finish("table");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
