// table - the designs of the tables, the formats of their cells, and their streaming
//
// A design is its boundary lines (top, under the headings, bottom: left, fill, separator, right)
// and its rows (left, separator, right), with the texts before and after them of the file designs;
// the box designs use the box characters where the stream encodes Unicode and +, - and |
// elsewhere. Every line is built as MATLAB builds it and then has its
// trailing spaces removed; "csv" has no padding. On a terminal only the title line has colour, the
// headings are bold and every border grey.
//
// Syntax:
//           Table t("training", {"epoch", "loss"}, {"i", ".4e"});
//           t.print_header();
//
// See also: cora/global/table.h, cora/global/terminal.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: global/functions/verbose/ascii/table/CORAtable.m
// CORA: global/functions/verbose/ascii/table/ASCIItable.m
// CORA: global/functions/verbose/ascii/table/CORAtableParameters.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/table.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "global/call_name.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <regex>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The designs -------------------------------------------------------------------------------------

/// A boundary line: its left end, the fill, the separator of the columns, the right end.
struct Boundary {
    std::string left, fill, sep, right;
    std::string pre = ""; ///< a line in place of the boundary (latex, html)
};

/// A design: its boundaries, its rows, and the texts before and after (file designs).
struct Look {
    Boundary top, mid, bottom;
    std::string left, sep, right;
    std::string head_pre = "", head_post = "", row_pre = "", row_post = "";
    std::string table_pre = "", table_post = "";
};

/// A boundary of a file design: no line of its own, the text `pre` in its place.
Boundary aux_rule(const std::string &pre) { return {"", " ", " ", "", pre}; }

/// The box designs: single, double, modern, ascii, minimalistic, in Unicode or ASCII.
Look aux_box(const std::string &design, bool unicode) {
    const bool ascii = !unicode || design == "ascii";
    if (design == "minimalistic") {
        const std::string rule = ascii ? "-" : "\u2500";
        return {{}, {"", rule, rule, ""}, {}, "", " ", ""};
    }
    if (ascii) {
        const Boundary b{"+", "-", "+", "+"};
        return {b, b, b, "|", "|", "|"};
    }
    if (design == "double") {
        return {{"\u2554", "\u2550", "\u2566", "\u2557"},
                {"\u2560", "\u2550", "\u256c", "\u2563"},
                {"\u255a", "\u2550", "\u2569", "\u255d"},
                "\u2551",
                "\u2551",
                "\u2551"};
    }
    // single, and modern with round corners
    const bool round = design == "modern";
    return {{round ? "\u256d" : "\u250c", "\u2500", "\u252c", round ? "\u256e" : "\u2510"},
            {"\u251c", "\u2500", "\u253c", "\u2524"},
            {round ? "\u2570" : "\u2514", "\u2500", "\u2534", round ? "\u256f" : "\u2518"},
            "\u2502",
            "\u2502",
            "\u2502"};
}

/// The latex design: booktabs rules, & between the columns, \\ at the end of a row.
Look aux_latex(const std::vector<std::string> &formats) {
    std::string columns;
    for (const std::string &f : formats) {
        columns += (columns.empty() ? "" : " ") +
                   std::string(f.starts_with("sum")                               ? "R@{$\\pm$}L"
                               : f.find('s') != std::string::npos && f != "rownr" ? "l"
                                                                                  : "R");
    }
    Look look{aux_rule("    \\toprule"),
              aux_rule("    \\midrule"),
              aux_rule("    \\bottomrule"),
              "",
              "&",
              ""};
    look.head_pre = look.row_pre = "   ";
    look.head_post = look.row_post = "\\\\";
    // the preamble as a comment, then the table
    look.table_pre = "% Move to preamble.\n"
                     "% \\usepackage{booktabs} % requires 'booktabs' package\n"
                     "% \\usepackage{amstext} % for \\text macro in headers\n"
                     "% \\usepackage{array} % for \\newcolumntype macro\n"
                     "% \\newcolumntype{L}{>{$}l<{$}} % math-mode version of \"l\" column type\n"
                     "% \\newcolumntype{R}{>{$}r<{$}} % math-mode version of \"r\" column type\n\n"
                     "\\begin{table}\n  \\centering\n  \\caption{My caption}\n"
                     "  \\label{tab:my-label}\n  \\begin{tabular}{" +
                     columns + "}\n";
    look.table_post = "  \\end{tabular}\n\\end{table}\n";
    return look;
}

/// The look of a design (not cora, csv or json, which have their own lines).
Look aux_look(const std::string &design, const std::vector<std::string> &formats, bool unicode) {
    if (design == "latex") {
        return aux_latex(formats);
    }
    if (design == "html") {
        Look look{aux_rule("  <thead>"),
                  aux_rule("  </thead><tbody>"),
                  aux_rule("  </tbody>"),
                  "",
                  "</th><th>",
                  ""};
        look.head_pre = "    <tr><th>";
        look.head_post = "</th></tr>";
        look.table_pre = "<table>\n";
        look.table_post = "</table>\n";
        return look;
    }
    if (design == "markdown") {
        return {{}, {"|", "-", "|", "|"}, {}, "|", "|", "|"};
    }
    return aux_box(design, unicode);
}


// The cells ---------------------------------------------------------------------------------------

/// The columns a text takes: its code points (the box characters and ± are one each).
std::size_t aux_width(const std::string &s) {
    return static_cast<std::size_t>(std::count_if(
        s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

/// The text padded to `width`: on the right (left-aligned), the left (right-aligned) or both.
std::string aux_pad(const std::string &s, std::size_t width, char align) {
    const std::size_t w = aux_width(s), gap = width > w ? width - w : 0;
    if (align == 'l') {
        return s + std::string(gap, ' ');
    }
    if (align == 'r') {
        return std::string(gap, ' ') + s;
    }
    return std::string(gap / 2, ' ') + s + std::string(gap - gap / 2, ' ');
}

/// The text without spaces at its end.
std::string aux_rtrim(std::string s) {
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}

/// A printf conversion without "%": flags, width, precision and one of d i u f e g s x.
const std::regex &aux_spec() {
    static const std::regex spec(R"([-+ 0#]*[0-9]*(\.[0-9]+)?[diufFeEgGsxX])");
    return spec;
}

/// The two conversions of "sum{%.3e & %.3e}", or none if it is not one.
std::optional<std::pair<std::string, std::string>> aux_sum(const std::string &format) {
    static const std::regex sum(R"(sum\{%([^ &]+) *& *%([^ &}]+)\})");
    std::smatch m;
    if (!std::regex_match(format, m, sum) || !std::regex_match(m[1].str(), aux_spec()) ||
        !std::regex_match(m[2].str(), aux_spec())) {
        return std::nullopt;
    }
    return std::make_pair(m[1].str(), m[2].str());
}

/// Whether a format is one of the table's.
bool aux_valid(const std::string &format) {
    return format == "rownr" || format == "time" || format == "time-detailed" ||
           aux_sum(format).has_value() || std::regex_match(format, aux_spec());
}

/// A number by a printf conversion (an integer conversion of a fraction prints it as %e).
std::string aux_number(const std::string &spec, double v) {
    char out[128];
    const char conv = spec.back();
    // an integer conversion: the integer, or %e for a fraction
    if (conv == 'd' || conv == 'i' || conv == 'u' || conv == 'x' || conv == 'X') {
        if (std::isfinite(v) && v == std::floor(v)) {
            std::snprintf(out, sizeof out,
                          ("%" + spec.substr(0, spec.size() - 1) + "ll" + conv).c_str(),
                          static_cast<long long>(v));
            return out;
        }
        std::snprintf(out, sizeof out, "%e", v);
        return out;
    }
    // a number in a text column, then any other conversion
    if (conv == 's') {
        std::snprintf(out, sizeof out, "%g", v);
        return out;
    }
    std::snprintf(out, sizeof out, ("%" + spec).c_str(), v);
    return out;
}

/// The time since the header as HH:mm:ss, or HH:mm:ss.SSS.
std::string aux_clock(double seconds, bool detailed) {
    const long long ms = std::llround(seconds * 1000);
    char out[32];
    std::snprintf(out, sizeof out, "%02lld:%02lld:%02lld", ms / 3600000, (ms / 60000) % 60,
                  (ms / 1000) % 60);
    std::string s = out;
    // the milliseconds, if detailed
    if (detailed) {
        std::snprintf(out, sizeof out, ".%03lld", ms % 1000);
        s += out;
    }
    return s;
}

/// The value of a cell as a number, for a number format.
double aux_value(const TableCell &cell) {
    if (const auto *i = std::get_if<std::int64_t>(&cell)) {
        return static_cast<double>(*i);
    }
    if (const auto *d = std::get_if<double>(&cell)) {
        return *d;
    }
    CORA_FAIL(Error::wrong_value, "a number column got a text or a vector");
}

/// The text of a cell in its format; "–" for none, ± between the mean and the deviation.
std::string aux_cell(const std::string &format, const TableCell &cell, const std::string &design,
                     bool unicode) {
    // none, and a text as it is
    if (std::holds_alternative<std::monostate>(cell)) {
        return unicode ? "\u2013" : "-";
    }
    if (const auto *s = std::get_if<std::string>(&cell)) {
        return *s;
    }
    if (const auto sum = aux_sum(format)) {
        const auto *values = std::get_if<std::vector<double>>(&cell);
        const std::vector<double> v =
            values != nullptr ? *values : std::vector<double>{aux_value(cell)};
        const double n = static_cast<double>(v.size()),
                     mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
        double sq = 0;
        for (const double x : v) {
            sq += (x - mean) * (x - mean);
        }
        const double deviation = v.size() > 1 ? std::sqrt(sq / (n - 1)) : 0.0;
        const std::string pm = design == "latex" ? " & " : unicode ? " \u00b1 " : " +- ";
        return aux_number(sum->first, mean) + pm + aux_number(sum->second, deviation);
    }
    if (std::holds_alternative<std::vector<double>>(cell)) {
        CORA_FAIL(Error::wrong_value, "a vector of values needs a sum{...} column");
    }
    return aux_number(format == "rownr" ? "i" : format, aux_value(cell));
}

/// The width of a format: of a zero in it, 8 for time, 12 for time-detailed.
std::size_t aux_format_width(const std::string &format) {
    if (format == "time" || format == "time-detailed") {
        return format == "time" ? 8 : 12;
    }
    if (format == "s" || format == "rownr") {
        return 0;
    }
    return aux_width(aux_cell(
        format, aux_sum(format) ? TableCell(std::vector<double>{0.0}) : TableCell(0.0), "", true));
}

/// A number or a text as JSON.
std::string aux_json(const TableCell &cell) {
    if (const auto *i = std::get_if<std::int64_t>(&cell)) {
        return std::to_string(*i);
    }
    if (const auto *d = std::get_if<double>(&cell)) {
        char out[32];
        std::snprintf(out, sizeof out, "%.17g", *d);
        return std::isfinite(*d) ? out : "null";
    }
    if (const auto *s = std::get_if<std::string>(&cell)) {
        return json_string(*s);
    }
    if (const auto *v = std::get_if<std::vector<double>>(&cell)) {
        std::string out = "[";
        for (std::size_t k = 0; k < v->size(); ++k) {
            out += (k > 0 ? "," : "") + aux_json((*v)[k]);
        }
        return out + "]";
    }
    return "null";
}

/// The cells of a row wrapped to the widths of the text columns: one list of lines per cell.
std::vector<std::vector<std::string>> aux_wrapped(const std::vector<std::string> &cells,
                                                  const std::vector<std::size_t> &widths) {
    std::vector<std::vector<std::string>> out;
    for (std::size_t j = 0; j < cells.size(); ++j) {
        // a cell that fits stays as it is, its spaces kept
        if (aux_width(cells[j]) <= widths[j]) {
            out.push_back({cells[j]});
            continue;
        }
        std::vector<std::string> lines{""};
        std::size_t at = 0;
        while (at <= cells[j].size()) {
            const std::size_t end = std::min(cells[j].find(' ', at), cells[j].size());
            const std::string word = cells[j].substr(at, end - at);
            if (!lines.back().empty() &&
                aux_width(lines.back()) + 1 + aux_width(word) > widths[j]) {
                lines.emplace_back();
            }
            lines.back() += (lines.back().empty() ? "" : " ") + word;
            // a word longer than the column is cut (ASCII words only: a cut never splits UTF-8)
            while (aux_width(lines.back()) > widths[j] && widths[j] > 0 &&
                   aux_width(lines.back()) == lines.back().size()) {
                std::string rest = lines.back().substr(widths[j]);
                lines.back().resize(widths[j]);
                lines.push_back(std::move(rest));
            }
            at = end + 1;
        }
        out.push_back(lines);
    }
    return out;
}


// The library's default ---------------------------------------------------------------------------

std::mutex &aux_design_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::string &aux_default_design() {
    static std::string design = "cora";
    return design;
}

/// Raises unless the design is one of the tables'.
void aux_check_design(const std::string &design) {
    const auto &all = table_designs();
    if (std::find(all.begin(), all.end(), design) == all.end()) {
        std::string list;
        for (const std::string &d : all) {
            list += (list.empty() ? "" : ", ") + d;
        }
        CORA_FAIL(Error::wrong_value, "unknown table design '" + design + "'; use one of " + list);
    }
}

/// The formats of a whole table from the values of its first row.
std::vector<std::string> aux_formats(const std::vector<std::vector<TableCell>> &rows,
                                     std::size_t columns) {
    std::vector<std::string> formats(columns, "s");
    for (std::size_t j = 0; !rows.empty() && j < columns && j < rows.front().size(); ++j) {
        const TableCell &c = rows.front()[j];
        formats[j] = std::holds_alternative<std::int64_t>(c)          ? "i"
                     : std::holds_alternative<double>(c)              ? "g"
                     : std::holds_alternative<std::vector<double>>(c) ? "sum{%.3e & %.3e}"
                                                                      : "s";
    }
    return formats;
}


// The parts of a table ----------------------------------------------------------------------------

/// What every part of a table is built from: its texts, columns, widths and design.
struct Frame {
    const std::string &title, &design;
    const std::vector<std::string> &headings, &formats;
    const std::vector<std::size_t> &widths;
    const terminal::Style &style;
};

/// The refusals of a table's columns: as many formats as headings, known formats, the widths.
void aux_check_columns(const std::vector<std::string> &headings,
                       const std::vector<std::string> &formats,
                       const std::vector<std::size_t> &widths) {
    if (formats.size() != headings.size()) {
        CORA_FAIL(Error::dimension_mismatch, "there are " + std::to_string(headings.size()) +
                                                 " headings and " + std::to_string(formats.size()) +
                                                 " formats");
    }
    for (const std::string &f : formats) {
        if (!aux_valid(f)) {
            CORA_FAIL(Error::wrong_value, "unknown column format '" + f +
                                              "'; use printf's without '%' (\"s\", \".3f\"), "
                                              "\"rownr\", \"time\", \"time-detailed\" or "
                                              "\"sum{%.3e & %.3e}\"");
        }
    }
    if (widths.size() > 1 && widths.size() != headings.size()) {
        CORA_FAIL(Error::dimension_mismatch, "column_widths has " + std::to_string(widths.size()) +
                                                 " entries for " + std::to_string(headings.size()) +
                                                 " columns");
    }
}

/// The refusal of a row whose length is not the number of columns.
void aux_check_row(const std::vector<TableCell> &cells, std::size_t columns) {
    if (cells.size() != columns) {
        CORA_FAIL(Error::dimension_mismatch, "the row has " + std::to_string(cells.size()) +
                                                 " values for " + std::to_string(columns) +
                                                 " columns");
    }
}

/// The file a table writes into, none without a name; refused if it cannot be written.
std::shared_ptr<std::ofstream> aux_open(const std::string &name) {
    if (name.empty()) {
        return nullptr;
    }
    auto file = std::make_shared<std::ofstream>(name);
    if (!*file) {
        CORA_FAIL(Error::file_not_found, "cannot write the file '" + name + "'");
    }
    return file;
}

/// The design of a table: the given one, else the default; JSON on a terminal that asks for it.
std::string aux_design_of(const std::string &given, bool terminal) {
    const std::string design = given.empty() ? table_design() : given;
    aux_check_design(design);
    return terminal && output_format() == OutputFormat::json ? "json" : design;
}

/// A heading as the design writes it: latex in \text{}, a sum over two columns.
std::string aux_heading(const std::string &heading, const std::string &format,
                        const std::string &design) {
    if (design != "latex") {
        return heading;
    }
    const bool sum = format.starts_with("sum");
    return (sum ? "\\multicolumn{2}{c}{\\text{" : "\\text{") + heading + (sum ? "}}" : "}");
}

/// The widths of the columns: at least the given ones, the headings' and the formats'; the last
/// text column takes what is left of `width` unless widths are given, and the text columns are
/// narrowed to fit it, the widest first.
std::vector<std::size_t> aux_column_widths(const std::vector<std::string> &headings,
                                           const std::vector<std::string> &formats,
                                           const TableOptions &options, const std::string &design) {
    const std::size_t given = options.column_widths.size();
    std::vector<std::size_t> widths;
    for (std::size_t j = 0; j < headings.size(); ++j) {
        const std::size_t least = given == 0 ? 0 : options.column_widths[given == 1 ? 0 : j];
        widths.push_back(std::max({least, aux_width(aux_heading(headings[j], formats[j], design)),
                                   aux_format_width(formats[j])}));
    }
    std::size_t total =
        std::accumulate(widths.begin(), widths.end(), std::size_t{0}) + 3 * headings.size() + 1;
    const auto text = std::find(formats.rbegin(), formats.rend(), "s");
    if (options.width > total && given == 0 && text != formats.rend()) {
        widths[static_cast<std::size_t>(formats.rend() - text) - 1] += options.width - total;
        total = options.width;
    }
    // narrowed, the widest text column first, none below 12
    while (options.width > 0 && total > options.width) {
        std::size_t widest = widths.size();
        for (std::size_t j = 0; j < widths.size(); ++j) {
            if (formats[j] == "s" && widths[j] > 12 &&
                (widest == widths.size() || widths[j] > widths[widest])) {
                widest = j;
            }
        }
        if (widest == widths.size()) {
            break;
        }
        --widths[widest];
        --total;
    }
    return widths;
}

/// A row as shown: its number and the time since the header in their columns.
std::vector<TableCell> aux_shown(std::vector<TableCell> cells,
                                 const std::vector<std::string> &formats, std::size_t number,
                                 double seconds) {
    for (std::size_t j = 0; j < formats.size(); ++j) {
        if (formats[j] == "rownr") {
            cells[j] = static_cast<std::int64_t>(number);
        } else if (formats[j].starts_with("time")) {
            cells[j] = aux_clock(seconds, formats[j] == "time-detailed");
        }
    }
    return cells;
}

/// Texts as a JSON list, without the brackets.
std::string aux_json_list(const std::vector<std::string> &texts) {
    std::string out;
    for (const std::string &t : texts) {
        out += (out.empty() ? "" : ",") + json_string(t);
    }
    return out;
}

/// Rows as JSON lists of their cells, without the outer brackets.
std::string aux_json_rows(const std::vector<std::vector<TableCell>> &rows) {
    std::string out;
    for (const auto &row : rows) {
        std::string cells;
        for (const TableCell &c : row) {
            cells += (cells.empty() ? "" : ",") + aux_json(c);
        }
        out += std::string(out.empty() ? "" : ",") + "[" + cells + "]";
    }
    return out;
}

/// The texts of a part: the headings, the cells of a row, or none for the footer.
std::vector<std::string> aux_texts(const Frame &f, const std::string &which,
                                   const std::vector<TableCell> &cells) {
    std::vector<std::string> texts(f.headings.size());
    for (std::size_t j = 0; j < texts.size(); ++j) {
        texts[j] = which == "header" ? aux_heading(f.headings[j], f.formats[j], f.design)
                   : which == "row"  ? aux_cell(f.formats[j], cells[j], f.design, f.style.unicode)
                                     : "";
    }
    return texts;
}

/// A part in JSON: one object per header, row and footer.
std::string aux_json_part(const Frame &f, const std::string &which,
                          const std::vector<TableCell> &cells, const std::string &summary) {
    std::string fields;
    for (std::size_t j = 0; j < f.headings.size() && which == "row"; ++j) {
        fields += (j > 0 ? "," : "") + json_string(f.headings[j]) + ":" + aux_json(cells[j]);
    }
    const std::string head = R"({"kind":"table","title":)" + json_string(f.title);
    return which == "header" ? head + R"(,"columns":[)" + aux_json_list(f.headings) + "]}\n"
           : which == "row"  ? head + R"(,"row":{)" + fields + "}}\n"
                             : head + R"(,"summary":)" + json_string(summary) + "}\n";
}

/// A part in csv: the values between semicolons, no padding; the summary closes it.
std::string aux_csv_part(const std::vector<std::string> &texts, const std::string &which,
                         const std::string &summary) {
    std::string line;
    for (std::size_t j = 0; j < texts.size(); ++j) {
        line += (j > 0 ? ";" : "") + texts[j];
    }
    return which == "footer" ? (summary.empty() ? "" : summary + "\n") : line + "\n";
}

/// Line `line` of the cell in column j, padded to its width; a heading centred and bold.
std::string aux_padded(const Frame &f, const std::string &which,
                       const std::vector<std::vector<std::string>> &wrapped, std::size_t line,
                       std::size_t j) {
    const std::string t = line < wrapped[j].size() ? wrapped[j][line] : "";
    const char align = which == "header" ? 'c' : f.formats[j] == "s" ? 'l' : 'r';
    const std::string p = aux_pad(t, f.widths[j], align);
    return which == "header" ? terminal::paint(p, terminal::Role::bold, f.style) : p;
}

/// The lines a wrapped row takes.
std::size_t aux_height(const std::vector<std::vector<std::string>> &wrapped) {
    std::size_t height = 1;
    for (const auto &w : wrapped) {
        height = std::max(height, w.size());
    }
    return height;
}

/// The title line of a table on a terminal.
std::string aux_title(const Frame &f) {
    return terminal::paint("CORA table (" + f.title + "):", terminal::Role::info, f.style) + "\n";
}

/// A part in the cora design: the rows after the grey pipe, a rule under the headings, the corner
/// line at the end.
std::string aux_cora_part(const Frame &f, const std::string &which,
                          const std::vector<std::vector<std::string>> &wrapped,
                          const std::string &summary) {
    using terminal::paint;
    using terminal::Role;
    const std::string pipe = paint(f.style.unicode ? "│" : "|", Role::border, f.style) + " ";
    const std::size_t width = std::accumulate(f.widths.begin(), f.widths.end(), std::size_t{0}) +
                              2 * (f.widths.size() - 1);
    std::string rule;
    for (std::size_t i = 0; i < width; ++i) {
        rule += f.style.unicode ? "─" : "-";
    }
    if (which == "footer") {
        const std::string corner = paint(f.style.unicode ? "╰" : "`", Role::border, f.style);
        return corner + " " + (summary.empty() ? paint(rule, Role::border, f.style) : summary) +
               "\n";
    }
    std::string out = which == "header" ? aux_title(f) : "";
    for (std::size_t line = 0; line < aux_height(wrapped); ++line) {
        std::string row;
        for (std::size_t j = 0; j < f.widths.size(); ++j) {
            row += (j > 0 ? "  " : "") + aux_padded(f, which, wrapped, line, j);
        }
        out += aux_rtrim(pipe + row) + "\n";
    }
    return which == "header" ? out + pipe + paint(rule, Role::border, f.style) + "\n" : out;
}

/// A boundary line of a box design across the columns, grey; "" for none.
std::string aux_boundary(const Frame &f, const Boundary &b) {
    std::string line = b.left + b.fill;
    for (std::size_t j = 0; j < f.widths.size(); ++j) {
        for (std::size_t k = 0; k < f.widths[j]; ++k) {
            line += b.fill;
        }
        line += j + 1 < f.widths.size() ? b.fill + b.sep + b.fill : "";
    }
    line = aux_rtrim(b.pre + terminal::paint(aux_rtrim(line + b.fill + b.right),
                                             terminal::Role::border, f.style));
    return line.empty() ? std::string() : line + "\n";
}

/// The lines of a row of a box or file design, between `pre` and `post`, the columns parted by
/// `separator`.
std::string aux_box_row(const Frame &f, const Look &look, const std::string &which,
                        const std::vector<std::vector<std::string>> &wrapped,
                        const std::array<std::string, 3> &ends) {
    using terminal::paint;
    using terminal::Role;
    std::string out;
    const std::string sep = " " + paint(ends[1], Role::border, f.style) + " ";
    for (std::size_t line = 0; line < aux_height(wrapped); ++line) {
        std::string r = ends[0] + paint(look.left, Role::border, f.style) + " ";
        for (std::size_t j = 0; j < f.widths.size(); ++j) {
            r += (j > 0 ? sep : "") + aux_padded(f, which, wrapped, line, j);
        }
        out += aux_rtrim(r + " " + paint(look.right, Role::border, f.style)) + ends[2] + "\n";
    }
    return out;
}

/// A part in a box or file design: the title line on a terminal design and the boundaries around
/// the headings; a row (html: of data cells); the bottom boundary and the summary.
std::string aux_box_part(const Frame &f, const std::string &which,
                         const std::vector<std::vector<std::string>> &wrapped,
                         const std::string &summary) {
    const Look look = aux_look(f.design, f.formats, f.style.unicode);
    const bool file = f.design == "latex" || f.design == "html" || f.design == "markdown";
    if (which == "header") {
        return (file ? "" : aux_title(f)) + look.table_pre + aux_boundary(f, look.top) +
               aux_box_row(f, look, which, wrapped, {look.head_pre, look.sep, look.head_post}) +
               aux_boundary(f, look.mid);
    }
    if (which == "row") {
        return f.design == "html"
                   ? aux_box_row(f, look, which, wrapped,
                                 {"    <tr><td>", "</td><td>", "</td></tr>"})
                   : aux_box_row(f, look, which, wrapped, {look.row_pre, look.sep, look.row_post});
    }
    return aux_boundary(f, look.bottom) + look.table_post + (summary.empty() ? "" : summary + "\n");
}

/// The options of a list of parameters: design "modern" and 40 characters unless given.
TableOptions aux_parameter_options(TableOptions options) {
    options.design = options.design.empty() ? "modern" : options.design;
    options.column_widths =
        options.column_widths.empty() ? std::vector<std::size_t>{40} : options.column_widths;
    return options;
}

/// The widths of the columns of a whole table: of the widest value of each.
std::vector<std::size_t> aux_value_widths(const std::vector<std::vector<TableCell>> &rows,
                                          const std::vector<std::string> &formats) {
    std::vector<std::size_t> widths(formats.size(), 0);
    for (const auto &r : rows) {
        for (std::size_t j = 0; j < widths.size() && j < r.size(); ++j) {
            widths[j] = std::max(widths[j], aux_width(aux_cell(formats[j], r[j], "", true)));
        }
    }
    return widths;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction ------------------------------------------------------------------------------------

Table::Table(std::string title, std::vector<std::string> headings, std::vector<std::string> formats,
             TableOptions options)
    : title_(std::move(title)), headings_(std::move(headings)), formats_(std::move(formats)),
      options_(std::move(options)), started_(std::chrono::steady_clock::now()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_columns(headings_, formats_, options_.column_widths);
    }
    // 1. the destination: a file, a stream, or the terminal (whose output can be switched off)
    const bool terminal = options_.file_name.empty() && options_.out == nullptr;
    file_ = aux_open(options_.file_name);
    // 2. the style of the destination, and whether the table is shown
    style_ = terminal ? terminal::style(terminal::Stream::out) : terminal::Style{0, true, false};
    shown_ =
        !terminal || verbose(Output::table, detail::active_call_names().call, options_.verbose);
    // 3. the design and the widths of the columns
    design_ = aux_design_of(options_.design, terminal);
    widths_ = aux_column_widths(headings_, formats_, options_, design_);
}


// Printing ----------------------------------------------------------------------------------------

void Table::print_header() {
    // 1. the clock and the rows start over
    started_ = std::chrono::steady_clock::now();
    rows_.clear();
    summary_.clear();
    // 2. the title, the headings and the rule
    emit(part("header", style_, {}, ""));
}

void Table::print_row(const std::vector<TableCell> &cells) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_row(cells, headings_.size());
    }
    // 1. the row as shown: its number and the time in their columns
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    rows_.push_back(aux_shown(cells, formats_, rows_.size() + 1, seconds));
    // 2. printed
    emit(part("row", style_, rows_.back(), ""));
}

void Table::print_footer(const std::string &summary) {
    // 1. the closing line
    summary_ = summary;
    emit(part("footer", style_, {}, summary));
    // 2. a file is complete
    if (file_) {
        file_->close();
    }
}

std::string Table::text(const terminal::Style &style) const {
    // 1. the header
    std::string out = part("header", style, {}, "");
    // 2. the rows
    for (const auto &row : rows_) {
        out += part("row", style, row, "");
    }
    // 3. result: closed by the footer
    return out + part("footer", style, {}, summary_);
}

std::string Table::json() const {
    // 1. result: the title, the columns, the rows and the summary
    return R"({"kind":"table","title":)" + json_string(title_) + R"(,"columns":[)" +
           aux_json_list(headings_) + R"(],"rows":[)" + aux_json_rows(rows_) + R"(],"summary":)" +
           json_string(summary_) + "}";
}

void Table::emit(const std::string &text) {
    // 1. a file, a stream, or the terminal if the table is shown
    if (file_) {
        *file_ << text;
    } else if (options_.out != nullptr) {
        *options_.out << text;
    } else if (shown_) {
        terminal::write(terminal::Stream::out, text);
    }
}

std::string Table::part(const std::string &which, const terminal::Style &style,
                        const std::vector<TableCell> &cells, const std::string &summary) const {
    // 1. the texts of the cells (or of the headings)
    const Frame f{title_, design_, headings_, formats_, widths_, style};
    const std::vector<std::string> texts = aux_texts(f, which, cells);
    // 2. JSON: one object per part
    if (design_ == "json") {
        return aux_json_part(f, which, cells, summary);
    }
    // 3. csv: the values between semicolons
    if (design_ == "csv") {
        return aux_csv_part(texts, which, summary);
    }
    // 4. result: the text columns wrapped, in the cora design or a box or file design
    const std::vector<std::vector<std::string>> wrapped = aux_wrapped(texts, widths_);
    return design_ == "cora" ? aux_cora_part(f, which, wrapped, summary)
                             : aux_box_part(f, which, wrapped, summary);
}


// The list of parameters --------------------------------------------------------------------------

ParameterTable::ParameterTable(const std::string &heading, TableOptions options)
    : Table(heading, {heading}, {"s"}, aux_parameter_options(std::move(options))) {
    // a table of one text column, 40 characters wide, in the design "modern" by default
}

void ParameterTable::print_row(const std::string &name, const std::string &value, int level) {
    // 1. the line, indented by its level, as one cell
    const std::string indent(2 * static_cast<std::size_t>(std::max(level - 1, 0)), ' ');
    Table::print_row({aux_rtrim(indent + "- " + name + ": " + value)});
}


// The whole table and the default -----------------------------------------------------------------

void print_table(const std::string &title, const std::vector<std::string> &headings,
                 const std::vector<std::vector<TableCell>> &rows, TableOptions options) {
    // 1. the formats from the values, the widths from every row unless given
    const std::vector<std::string> formats = aux_formats(rows, headings.size());
    options.column_widths =
        options.column_widths.empty() ? aux_value_widths(rows, formats) : options.column_widths;
    // 2. the table, its header
    Table table(title, headings, formats, std::move(options));
    table.print_header();
    // 3. its rows
    for (const auto &r : rows) {
        table.print_row(r);
    }
    // 4. its footer
    table.print_footer();
}

void set_table_design(const std::string &design) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_design(design);
    }
    // 1. the design, for every table that names none
    const std::lock_guard<std::mutex> lock(aux_design_mutex());
    aux_default_design() = design;
}

std::string table_design() {
    // 1. result: the default design
    const std::lock_guard<std::mutex> lock(aux_design_mutex());
    return aux_default_design();
}

const std::vector<std::string> &table_designs() {
    // 1. result: the designs of CORA's CORAtable, cora first, and json
    static const std::vector<std::string> designs = {"cora",         "single", "double",   "modern",
                                                     "minimalistic", "ascii",  "markdown", "latex",
                                                     "html",         "csv",    "json"};
    return designs;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
