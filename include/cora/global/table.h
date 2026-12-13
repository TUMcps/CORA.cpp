// table - a table printed row by row in one of eleven designs, with its header and rows as data
//
// A Table is printed while it is filled, as training prints its losses: print_header, then
// print_row per row, then print_footer. The designs: "cora" (the default: the rows under a
// "CORA table (<title>):" header, after a grey pipe, closed by a corner line), "single",
// "double", "modern", "minimalistic", "ascii", and for files and papers
// "markdown", "latex" (booktabs), "html", "csv", plus "json" (one object per line). A format per
// column is printf's without "%" ("s", "i", ".3f", ".4e"), or "rownr", "time" (HH:mm:ss since the
// header), "time-detailed" (HH:mm:ss.SSS) and "sum{%.3e & %.3e}" (mean ± std of a vector). On the
// terminal a table is verbose output of the kind Output::table; with set_output(OutputFormat::json)
// it prints as JSON. Its title, headings and rows stay readable as data, and json() gives them.
//
// Syntax:
//           Table t(title, headings, formats);
//           Table t(title, headings, formats, options);
//           t.print_header();
//           t.print_row(cells);
//           t.print_footer();
//           t.print_footer(summary);
//           std::string text = t.text(style);
//           std::string json = t.json();
//           ParameterTable p(heading);
//           p.print_row(name, value, level);
//           print_table(title, headings, rows);
//           print_table(title, headings, rows, options);
//           set_table_design(design);
//           std::string design = table_design();
//
// Inputs:
//           title - what the table shows, "training"
//           headings - the column names
//           formats - one format per column (see above)
//           options - the design, the column widths, a file or stream, a width to wrap to
//           cells - one value per column: a number, a text, a vector (sum), or none (shown "–")
//           summary - the closing line; optional, default: a rule
//           style - what the text may use: colours, Unicode (terminal.h)
//           heading - the heading of a list of parameters
//           name - a parameter
//           value - its value; optional, default: none
//           level - its depth in the list, from 1; optional, default: 1
//           rows - the rows of a whole table, whose formats are taken from the values
//           design - one of the designs above
//
// Outputs:
//           text - the whole table as printed in the style
//           json - {"kind":"table","title":...,"columns":[...],"rows":[[...],...],"summary":...}
//           design - the library's default design ("cora" unless set)
//
// See also: cora/global/terminal.h, cora/global/verbose.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: global/functions/verbose/ascii/table/CORAtable.m
// CORA: global/functions/verbose/ascii/table/ASCIItable.m
// CORA: global/functions/verbose/ascii/table/CORAtableParameters.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/terminal.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <variant>
#include <vector>

namespace cora {

/// A value of a cell: none (shown "–"), an integer, a number, a text, or the values of a sum
/// column.
using TableCell =
    std::variant<std::monostate, std::int64_t, double, std::string, std::vector<double>>;

/// How a table is printed.
struct TableOptions {
    /// The design; "" for the library's default (set_table_design).
    std::string design = "";
    /// The least width of each column, one for all or one per column.
    std::vector<std::size_t> column_widths = {};
    /// A file to write the table into, instead of the terminal.
    std::string file_name = "";
    /// A stream to write the table into, instead of the terminal.
    std::ostream *out = nullptr;
    /// The width to wrap the text columns to; 0 for none.
    std::size_t width = 0;
    /// The call's own switch of the table on the terminal; none: the switches of verbose.h.
    std::optional<bool> verbose = std::nullopt;
};

/// A table printed row by row (see the description of the file).
class Table {
  public:
    /// A table of a title, the headings and the format of each column.
    Table(std::string title, std::vector<std::string> headings, std::vector<std::string> formats,
          TableOptions options = {});

    /// Prints the title line, the headings and the rule under them.
    void print_header();

    /// Prints one row, one value per column.
    void print_row(const std::vector<TableCell> &cells);

    /// Prints the closing line: the summary, or a rule.
    void print_footer(const std::string &summary = "");

    /// The whole table as print_header, print_row and print_footer print it, in a style.
    std::string text(const terminal::Style &style) const;

    /// The table as one JSON object: title, columns, rows and summary.
    std::string json() const;

    /// The title.
    const std::string &title() const { return title_; }

    /// The headings.
    const std::vector<std::string> &headings() const { return headings_; }

    /// The rows printed so far, with the row numbers and times that were shown.
    const std::vector<std::vector<TableCell>> &rows() const { return rows_; }

    /// The design it is printed in.
    const std::string &design() const { return design_; }

  private:
    /// The text of a part ("header", "row", "footer") in the style.
    std::string part(const std::string &which, const terminal::Style &style,
                     const std::vector<TableCell> &cells, const std::string &summary) const;

    /// Writes text where the table goes.
    void emit(const std::string &text);

    std::string title_;
    std::vector<std::string> headings_, formats_;
    TableOptions options_;
    std::string design_;
    std::vector<std::size_t> widths_;
    std::vector<std::vector<TableCell>> rows_;
    std::string summary_;
    std::chrono::steady_clock::time_point started_;
    std::shared_ptr<std::ofstream> file_;
    bool shown_ = true;
    terminal::Style style_;
};

/// A table of one column that lists parameters, "- name: value", indented by level; design
/// "modern" and 40 characters wide unless given.
class ParameterTable : public Table {
  public:
    /// A list under the heading.
    explicit ParameterTable(const std::string &heading, TableOptions options = {});

    /// Prints "- name: value", two spaces deeper per level below 1.
    void print_row(const std::string &name, const std::string &value = "", int level = 1);
};

/// Prints a whole table, with the formats taken from the values of the first row.
void print_table(const std::string &title, const std::vector<std::string> &headings,
                 const std::vector<std::vector<TableCell>> &rows, TableOptions options = {});

/// Sets the design of the tables that name none.
void set_table_design(const std::string &design);

/// The design of the tables that name none: "cora" unless set.
std::string table_design();

/// The designs: cora, single, double, modern, minimalistic, ascii, markdown, latex, html, csv,
/// json.
const std::vector<std::string> &table_designs();

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
