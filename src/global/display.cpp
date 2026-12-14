// display - the block, the HTML and the JSON of an object, from the list of its fields
//
// The block has the header "Zonotope (dimension 2, 3 generators):" (the class bold in the blue of
// infos, the rest bold), one line per shown field after the grey pipe, the last after the corner,
// and no newline at the end (print and std::endl add it); the names are dimmed in one column. A
// number shows its shortest text up to 8 characters, else 5 significant digits, ".0" if whole. A
// tensor shows its rows in brackets, the numbers on their decimal points; tensors of one object
// with the same number of columns share that format (inf and sup, A and C line up). A matrix of
// zeros or the identity shows only that and its shape (displayMatrixVector); one of more than 10
// rows or columns the first and last 3 with "⋮" and "…" and its shape (dispUpToLength); a tensor
// of more than two dimensions only its shape. An object inside shows its header and its fields
// indented, a list one header per object. JSON writes a tensor as nested lists and a number that
// is not finite as "inf", "-inf" or "nan".
//
// Syntax:
//           std::string text = display(record, style);
//           std::string html = display_html(record);
//           std::string json = to_json(record);
//           std::string head = header(record);
//           std::string number = shortest(x);
//           write_display(out, record);
//
// See also: cora/global/display.h, src/global/print.cpp

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/functions/verbose/display/displayMatrixVector.m
// CORA: global/functions/verbose/display/displayGenerators.m
// CORA: global/functions/verbose/display/dispUpToLength.m
// CORA: global/functions/verbose/display/dispEmptySet.m
// CORA: global/functions/verbose/display/dispRn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/message.h"
#include "cora/global/table.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most rows or columns a value shows in full (MATLAB's DISPLAYDIM_MAX).
constexpr int64_t kShownMax = 10;

/// The rows or columns shown at each end of a value that is cut.
constexpr int64_t kShownEnd = 3;


// Text and numbers --------------------------------------------------------------------------------

/// The width of a text on the terminal: its code points (no escape sequences in it).
std::size_t aux_width(const std::string &text) {
    return std::size_t(std::count_if(text.begin(), text.end(), [](char ch) {
        return (static_cast<unsigned char>(ch) & 0xC0U) != 0x80U;
    }));
}

/// The text padded on the left to a width.
std::string aux_right(const std::string &text, std::size_t width) {
    const std::size_t w = aux_width(text);
    return w >= width ? text : std::string(width - w, ' ') + text;
}

/// The text padded on the right to a width.
std::string aux_left(const std::string &text, std::size_t width) {
    const std::size_t w = aux_width(text);
    return w >= width ? text : text + std::string(width - w, ' ');
}

/// A number as the block shows it: the shortest text up to 8 characters, else 5 significant
/// digits; ".0" after a whole number.
std::string aux_number(double x) {
    std::string text = shortest(x);
    if (text.size() > 8) {
        char buffer[32];
        std::snprintf(buffer, sizeof buffer, "%.5g", x);
        text = buffer;
    }
    const bool whole = text.find_first_not_of("-0123456789") == std::string::npos;
    return whole ? text + ".0" : text;
}

/// A shape as the block shows it: "(200 × 50)".
std::string aux_shape(const std::vector<int64_t> &shape, const terminal::Style &style) {
    std::string text = "(";
    for (std::size_t k = 0; k < shape.size(); ++k) {
        text += (k > 0 ? (style.unicode ? " × " : " x ") : "") + std::to_string(shape[k]);
    }
    return text + ")";
}


// Tensors -----------------------------------------------------------------------------------------

/// The indices shown of a count: all up to kShownMax, else the first and last kShownEnd with -1
/// where the cut is.
std::vector<int64_t> aux_shown(int64_t count) {
    std::vector<int64_t> shown;
    for (int64_t k = 0; k < count; ++k) {
        if (count <= kShownMax || k < kShownEnd || k >= count - kShownEnd) {
            shown.push_back(k);
        } else if (k == kShownEnd) {
            shown.push_back(-1);
        }
    }
    return shown;
}

/// Whether a matrix (rows, cols) of row-major values is the identity.
bool aux_identity(const std::vector<double> &v, int64_t rows, int64_t cols) {
    bool identity = rows == cols;
    for (int64_t k = 0; identity && k < rows * cols; ++k) {
        identity = v[std::size_t(k)] == (k / cols == k % cols ? 1.0 : 0.0);
    }
    return identity;
}

/// The name of a matrix that the block abbreviates ("zeros", "identity"), "" for another; only a
/// matrix of at least two entries is abbreviated.
std::string aux_abbreviation(const std::vector<double> &v, int64_t rows, int64_t cols) {
    if (rows * cols < 2) {
        return "";
    }
    if (std::all_of(v.begin(), v.end(), [](double x) { return x == 0.0; })) {
        return "zeros";
    }
    return aux_identity(v, rows, cols) ? "identity" : "";
}

/// The format of the columns of a matrix: the widths before and after the decimal point, and the
/// widest cell without a point ("inf", "1e-05", an integer). Fields of one object whose matrices
/// have the same number of columns share it, so their rows line up.
struct Columns {
    std::size_t lead = 0;
    std::size_t tail = 0;
    std::size_t whole = 0;
};

/// The width of a cell in the format: the lead and the tail, or the widest cell without a point.
std::size_t aux_cell_width(const Columns &columns) {
    return std::max(columns.lead + columns.tail, columns.whole);
}

/// The cells of a vector or a matrix (rows, cols) of row-major values, cut to the first and last
/// rows and columns: "⋮" in the cut row and "…" in the cut column.
std::vector<std::vector<std::string>> aux_cells(const std::vector<double> &v, int64_t rows,
                                                int64_t cols, bool integer,
                                                const terminal::Style &style) {
    std::vector<std::vector<std::string>> cells;
    for (const int64_t i : aux_shown(rows)) {
        std::vector<std::string> &row = cells.emplace_back();
        for (const int64_t j : aux_shown(cols)) {
            const double x = i < 0 || j < 0 ? 0.0 : v[std::size_t(i * cols + j)];
            row.push_back(i < 0     ? (style.unicode ? "⋮" : ":")
                          : j < 0   ? (style.unicode ? "…" : "...")
                          : integer ? shortest(x)
                                    : aux_number(x));
        }
    }
    return cells;
}

/// The widest lead and tail of the cells with a decimal point, and the widest cell without one,
/// merged into `columns`.
void aux_widen(Columns &columns, const std::vector<std::vector<std::string>> &cells) {
    for (const std::vector<std::string> &row : cells) {
        for (const std::string &cell : row) {
            const std::size_t point = cell.find('.');
            if (point == std::string::npos) {
                columns.whole = std::max(columns.whole, aux_width(cell));
                continue;
            }
            columns.lead = std::max(columns.lead, point);
            columns.tail = std::max(columns.tail, cell.size() - point);
        }
    }
}

/// A cell in the format of its column: a number with a point on the points of the others, padded
/// to the width; a cell without one ("inf", "⋮", "…") to the right.
std::string aux_aligned(const std::string &cell, const Columns &columns) {
    const std::size_t width = aux_cell_width(columns), point = cell.find('.');
    if (point == std::string::npos) {
        return aux_right(cell, width);
    }
    const std::string aligned =
        aux_right(cell.substr(0, point), columns.lead) + aux_left(cell.substr(point), columns.tail);
    return aux_right(aligned, width);
}

/// The lines of a vector or a matrix (rows, cols) of row-major values: its rows in brackets in the
/// format `shared` (else its own), the shape after the first line if cut or `with_shape`.
std::vector<std::string> aux_matrix_lines(const std::vector<double> &v, int64_t rows, int64_t cols,
                                          const std::vector<int64_t> &shape, bool integer,
                                          bool with_shape, const Columns *shared,
                                          const terminal::Style &style) {
    // the cells and the format of their columns
    const std::vector<std::vector<std::string>> cells = aux_cells(v, rows, cols, integer, style);
    Columns columns;
    if (shared != nullptr) {
        columns = *shared;
    }
    aux_widen(columns, cells);
    // each row in brackets, the numbers on their decimal points; no spaces before the bracket
    std::vector<std::string> lines;
    for (const std::vector<std::string> &row : cells) {
        std::string line = "[";
        for (const std::string &cell : row) {
            line += (line.size() > 1 ? "   " : " ") + aux_aligned(cell, columns);
        }
        lines.push_back(line + " ]");
    }
    // the shape after the first line of a cut value
    if (with_shape || int64_t(cells.size()) < rows || int64_t(cells.front().size()) < cols) {
        lines.front() += "  " + aux_shape(shape, style);
    }
    return lines;
}

/// The rows and the columns of a tensor that shows as a matrix or a vector (a vector is one row),
/// none for a number, an empty tensor, an abbreviated matrix or more than two dimensions.
std::optional<std::pair<int64_t, int64_t>> aux_matrix(const Tensor &t) {
    const std::vector<int64_t> shape = t.shape();
    if (shape.empty() || t.numel() == 0) {
        return std::nullopt;
    }
    const int64_t rows = shape.size() >= 2 ? shape[shape.size() - 2] : 1, cols = shape.back();
    if (shape.size() > 2 && t.numel() != rows * cols) {
        return std::nullopt;
    }
    if (shape.size() >= 2 && !aux_abbreviation(t.data(), rows, cols).empty()) {
        return std::nullopt;
    }
    return std::pair{rows, cols};
}

/// The lines of a tensor: a number, "[] (0 × 2)", the shape of more than two dimensions (a matrix
/// with its shape if the dimensions before the last two are 1), an abbreviated matrix, or its rows
/// in the format `shared` of its column group (else its own).
std::vector<std::string> aux_tensor_lines(const Tensor &t, bool integer, const Columns *shared,
                                          const terminal::Style &style) {
    const std::vector<int64_t> shape = t.shape();
    const std::vector<double> v = t.data();
    if (shape.empty()) {
        return {integer ? shortest(v.front()) : aux_number(v.front())};
    }
    if (v.empty()) {
        return {"[]  " + aux_shape(shape, style)};
    }
    const int64_t rows = shape.size() >= 2 ? shape[shape.size() - 2] : 1, cols = shape.back();
    const bool stacked = shape.size() > 2 && int64_t(v.size()) == rows * cols;
    if (shape.size() > 2 && !stacked) {
        return {(style.unicode ? "[…]  " : "[...]  ") + aux_shape(shape, style)};
    }
    const std::string abbreviation = shape.size() >= 2 ? aux_abbreviation(v, rows, cols) : "";
    if (!abbreviation.empty()) {
        return {abbreviation + "  " + aux_shape(shape, style)};
    }
    return aux_matrix_lines(v, rows, cols, shape, integer, stacked, shared, style);
}


// Headers and tables ------------------------------------------------------------------------------

/// The header of an object in a style, then `end` (":" on the first line of a block): the class
/// bold in the blue of infos, the rest bold.
std::string aux_header(const Record &record, const terminal::Style &style,
                       const std::string &end = "") {
    const std::string type = terminal::paint(
        terminal::paint(record.type, terminal::Role::info, style), terminal::Role::bold, style);
    return type + terminal::paint(header(record).substr(record.type.size()) + end,
                                  terminal::Role::bold, style);
}

/// Whether the block shows a field: not hidden, and with a value.
bool aux_shown(const RecordField &field) {
    return (field.flags & RecordField::hidden) == 0U &&
           !std::holds_alternative<std::monostate>(field.value);
}

/// The text of a value that fits a cell of a table (a number, a text of one line), else none.
std::optional<std::string> aux_cell(const RecordField &field) {
    const RecordValue &value = field.value;
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        return std::to_string(*i);
    }
    if (const auto *x = std::get_if<double>(&value)) {
        return (field.flags & RecordField::duration) != 0U ? format_duration(*x) : aux_number(*x);
    }
    const auto *s = std::get_if<std::string>(&value);
    return s != nullptr && s->find('\n') == std::string::npos ? std::optional(*s) : std::nullopt;
}

/// The lines of a list of objects as a table (Table, design "minimalistic"): one row per object
/// and one column per field shown, first and last rows of a long list; none unless every object
/// has the same fields, each a number or a text.
std::vector<std::string> aux_table_lines(const std::vector<Record> &list,
                                         const terminal::Style &style) {
    std::vector<std::string> headings;
    for (const RecordField &f : list.empty() ? std::vector<RecordField>{} : list.front().fields) {
        if (aux_shown(f)) {
            headings.push_back(f.name);
        }
    }
    // the cells, row by row; a row of dots where the list is cut
    std::vector<std::vector<TableCell>> rows;
    std::vector<std::size_t> widths(headings.size());
    for (const int64_t k : aux_shown(int64_t(list.size()))) {
        std::vector<TableCell> row;
        for (const RecordField &f : k < 0 ? list.front().fields : list[std::size_t(k)].fields) {
            const std::optional<std::string> cell = aux_cell(f);
            if (!aux_shown(f) || (k >= 0 && !cell)) {
                continue;
            }
            const std::size_t c = row.size();
            if (c >= headings.size() || f.name != headings[c]) {
                return {};
            }
            row.emplace_back(k < 0 ? std::string(style.unicode ? "\u22ee" : ":") : *cell);
            widths[c] = std::max(
                {widths[c], aux_width(headings[c]), aux_width(std::get<std::string>(row.back()))});
        }
        if (row.size() != headings.size()) {
            return {};
        }
        rows.push_back(std::move(row));
    }
    if (headings.empty()) {
        return {};
    }
    // the table without its title line
    std::ostringstream sink;
    Table table("", headings, std::vector<std::string>(headings.size(), "s"),
                {.design = "minimalistic", .column_widths = widths, .out = &sink});
    table.print_header();
    for (const std::vector<TableCell> &row : rows) {
        table.print_row(row);
    }
    std::vector<std::string> lines;
    std::istringstream in(table.text(style));
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    lines.erase(lines.begin());
    return lines;
}

/// The lines of the fields of an object inside a value (aux_field_lines, passed in as it calls
/// aux_value_lines).
using FieldLines = std::vector<std::string> (*)(const std::vector<RecordField> &,
                                                const terminal::Style &);

/// The lines of the value of a field; a matrix in the format `shared` of its column group,
/// `field_lines` writes the fields of an object inside it.
std::vector<std::string> aux_value_lines(const RecordField &field, const Columns *shared,
                                         const terminal::Style &style, FieldLines field_lines) {
    const RecordValue &value = field.value;
    if (const auto *b = std::get_if<bool>(&value)) {
        return {*b ? "true" : "false"};
    }
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        return {std::to_string(*i)};
    }
    if (const auto *x = std::get_if<double>(&value)) {
        return {(field.flags & RecordField::duration) != 0U ? format_duration(*x) : aux_number(*x)};
    }
    if (const auto *s = std::get_if<std::string>(&value)) {
        // a text of several lines, one line each
        std::vector<std::string> lines;
        std::istringstream in(*s);
        for (std::string line; std::getline(in, line);) {
            lines.push_back(line);
        }
        return lines.empty() ? std::vector<std::string>{""} : lines;
    }
    if (const auto *t = std::get_if<Tensor>(&value)) {
        return aux_tensor_lines(*t, (field.flags & RecordField::integer) != 0U, shared, style);
    }
    if (const auto *r = std::get_if<std::shared_ptr<const Record>>(&value)) {
        std::vector<std::string> lines = {aux_header(**r, style)};
        for (const std::string &line : field_lines((*r)->fields, style)) {
            lines.push_back("  " + line);
        }
        return lines;
    }
    // a list of objects: a table if they are rows of numbers and texts, else one header each
    const auto &list = std::get<std::vector<Record>>(value);
    std::vector<std::string> lines = aux_table_lines(list, style);
    if (!lines.empty()) {
        return lines;
    }
    for (const int64_t k : aux_shown(int64_t(list.size()))) {
        lines.push_back(k < 0 ? (style.unicode ? "⋮" : ":")
                              : aux_header(list[std::size_t(k)], style));
    }
    return lines.empty() ? std::vector<std::string>{"[]"} : lines;
}

/// The lines of the shown fields: the names dimmed in one column, the values after them.
std::vector<std::string> aux_field_lines(const std::vector<RecordField> &fields,
                                         const terminal::Style &style) {
    std::size_t width = 0;
    for (const RecordField &f : fields) {
        width = aux_shown(f) ? std::max(width, aux_width(f.name)) : width;
    }
    // one format per group of matrices with the same columns (and integers apart from numbers)
    std::map<std::pair<int64_t, bool>, Columns> groups;
    for (const RecordField &f : fields) {
        const auto *t = std::get_if<Tensor>(&f.value);
        const auto matrix = aux_shown(f) && t != nullptr ? aux_matrix(*t) : std::nullopt;
        if (matrix) {
            const bool integer = (f.flags & RecordField::integer) != 0U;
            aux_widen(groups[{matrix->second, integer}],
                      aux_cells(t->data(), matrix->first, matrix->second, integer, style));
        }
    }
    std::vector<std::string> lines;
    for (const RecordField &f : fields) {
        if (!aux_shown(f)) {
            continue;
        }
        // the format of its group, then the first line after the name, the others under it
        const auto *t = std::get_if<Tensor>(&f.value);
        const auto matrix = t != nullptr ? aux_matrix(*t) : std::nullopt;
        const Columns *shared =
            matrix ? &groups[{matrix->second, (f.flags & RecordField::integer) != 0U}] : nullptr;
        const std::vector<std::string> value = aux_value_lines(f, shared, style, aux_field_lines);
        for (std::size_t k = 0; k < value.size(); ++k) {
            const std::string name = k == 0 ? aux_left(f.name, width) : std::string(width, ' ');
            lines.push_back(terminal::paint(name, terminal::Role::dim, style) + "  " + value[k]);
        }
    }
    return lines;
}


// JSON and HTML -----------------------------------------------------------------------------------

/// A number in JSON: the shortest text, a string where JSON has no number.
std::string aux_json_number(double x) {
    return std::isfinite(x) ? shortest(x) : "\"" + shortest(x) + "\"";
}

/// The values of a tensor from the offset `at` on, as nested JSON lists of the shape from `axis`.
std::string aux_json_values(const std::vector<double> &v, const std::vector<int64_t> &shape,
                            std::size_t axis, std::size_t &at) {
    if (axis == shape.size()) {
        return aux_json_number(v[at++]);
    }
    std::string out = "[";
    for (int64_t k = 0; k < shape[axis]; ++k) {
        out += (k > 0 ? "," : "") + aux_json_values(v, shape, axis + 1, at);
    }
    return out + "]";
}

/// The value of a field in JSON.
std::string aux_json_value(const RecordValue &value) {
    if (const auto *b = std::get_if<bool>(&value)) {
        return *b ? "true" : "false";
    }
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        return std::to_string(*i);
    }
    if (const auto *x = std::get_if<double>(&value)) {
        return aux_json_number(*x);
    }
    if (const auto *s = std::get_if<std::string>(&value)) {
        return json_string(*s);
    }
    if (const auto *t = std::get_if<Tensor>(&value)) {
        std::size_t at = 0;
        return aux_json_values(t->data(), t->shape(), 0, at);
    }
    if (const auto *r = std::get_if<std::shared_ptr<const Record>>(&value)) {
        return to_json(**r);
    }
    if (const auto *list = std::get_if<std::vector<Record>>(&value)) {
        std::string out = "[";
        for (std::size_t k = 0; k < list->size(); ++k) {
            out += (k > 0 ? "," : "") + to_json((*list)[k]);
        }
        return out + "]";
    }
    return "null";
}

/// A text with the characters of HTML escaped.
std::string aux_html_escaped(const std::string &text) {
    std::string out;
    for (const char ch : text) {
        out += ch == '<' ? "&lt;" : ch == '>' ? "&gt;" : ch == '&' ? "&amp;" : std::string(1, ch);
    }
    return out;
}

/// A text in a role's colour, the darker one that reads on white (bold for the class), as an HTML
/// span.
std::string aux_html_span(const std::string &text, terminal::Role role) {
    const std::string colour = terminal::colour_hex(role, true);
    const std::string css = role == terminal::Role::info   ? "color:" + colour + ";font-weight:bold"
                            : role == terminal::Role::bold ? "font-weight:bold"
                                                           : "color:" + colour;
    return "<span style=\"" + css + "\">" + aux_html_escaped(text) + "</span>";
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The block and its forms -------------------------------------------------------------------------

std::string header(const Record &record) {
    // 1. result: the class, then the summary in parentheses
    return record.summary.empty() ? record.type : record.type + " (" + record.summary + ")";
}

std::string display(const Record &record, const terminal::Style &style) {
    // 1. the lines of the shown fields
    const std::vector<std::string> lines = aux_field_lines(record.fields, style);
    // 2. the header alone, or with its colon and the lines under it
    const std::string text = lines.empty()
                                 ? aux_header(record, style)
                                 : terminal::block(aux_header(record, style, ":"), lines, style);
    // 3. result: without the newline at the end, which the caller adds (print, std::endl)
    return text.ends_with('\n') ? text.substr(0, text.size() - 1) : text;
}

std::string display_html(const Record &record) {
    // 1. the block without colours, one line each
    const std::string plain = display(record, terminal::Style{0, true, false}) + "\n";
    const std::size_t first = plain.find('\n');
    // 2. the header in its colours, the borders grey
    std::string html = "<pre>" + aux_html_span(record.type, terminal::Role::info) +
                       aux_html_span(plain.substr(record.type.size(), first - record.type.size()),
                                     terminal::Role::bold) +
                       "\n";
    // 3. each line under it: its border grey, the rest as it is
    for (std::size_t at = first + 1; at < plain.size();) {
        const std::size_t end = plain.find('\n', at);
        const std::size_t border =
            plain.compare(at, 3, "│") == 0 || plain.compare(at, 3, "╰") == 0 ? 3 : 0;
        html += aux_html_span(plain.substr(at, border), terminal::Role::border) +
                aux_html_escaped(plain.substr(at + border, end - at - border)) + "\n";
        at = end + 1;
    }
    // 4. result
    return html + "</pre>";
}

std::string to_json(const Record &record) {
    // 1. the kind, the class and the summary
    std::string out = "{\"kind\":\"object\",\"type\":" + json_string(record.type) +
                      ",\"summary\":" + json_string(record.summary) + ",\"fields\":{";
    // 2. every field by its name
    for (std::size_t k = 0; k < record.fields.size(); ++k) {
        out += (k > 0 ? "," : "") + json_string(record.fields[k].name) + ":" +
               aux_json_value(record.fields[k].value);
    }
    // 3. result
    return out + "}}";
}


// The helpers of the summaries and the stream -----------------------------------------------------

std::string counted(int64_t n, const std::string &noun, const std::string &plural) {
    // 1. result: the noun in the plural unless the count is 1
    return std::to_string(n) + " " + (n == 1 ? noun : plural.empty() ? noun + "s" : plural);
}

std::string dims_text(const std::vector<int64_t> &shape) {
    // 1. result: the shape without its parentheses, in the style of standard output
    const std::string text = aux_shape(shape, terminal::style(terminal::Stream::out));
    return text.substr(1, text.size() - 2);
}

std::string batch_text(const std::vector<int64_t> &shape, int64_t elem_rank) {
    // 1. the dimensions in front of the element's
    const std::vector<int64_t> batch(
        shape.begin(), shape.end() - std::min<int64_t>(elem_rank, int64_t(shape.size())));
    // 2. result: none, or the batch shape
    return batch.empty() ? "" : ", batch " + dims_text(batch);
}

CORA_FROM_NUMBERS Tensor integer_rows(const std::vector<std::vector<int>> &rows, int64_t cols) {
    // 1. the entries, none yet
    std::vector<double> data;
    // 2. each row after the one before
    for (const std::vector<int> &row : rows) {
        data.insert(data.end(), row.begin(), row.end());
    }
    // 3. result: the rows as a matrix
    return Tensor::from_data(data, {int64_t(rows.size()), cols});
}

CORA_FROM_NUMBERS Tensor integer_list(const std::vector<int64_t> &values) {
    // 1. the integers as numbers (exact up to 2^53)
    std::vector<double> data(values.size());
    std::transform(values.begin(), values.end(), data.begin(),
                   [](int64_t v) { return static_cast<double>(v); });
    // 2. result
    return Tensor::from_data(data, {int64_t(values.size())});
}

std::string shortest(double x) {
    // 1. the shortest digits that read back as x
    char buffer[32];
    const std::to_chars_result end = std::to_chars(buffer, buffer + sizeof buffer, x);
    // 2. result
    return std::string(buffer, end.ptr);
}

void write_display(std::ostream &out, const Record &record) {
    // 1. the style: the terminal's for the standard streams, plain for any other
    const terminal::Style style = &out == &std::cout   ? terminal::style(terminal::Stream::out)
                                  : &out == &std::cerr ? terminal::style(terminal::Stream::err)
                                                       : terminal::Style{0, true, false};
    // 2. the JSON object, or the block
    out << (output_format() == OutputFormat::json ? to_json(record) : display(record, style));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
