// display - the block, the HTML and the JSON of an object, from the list of its fields
//
// The block has the header "Zonotope (dimension 2, 3 generators):" (the class bold in the blue of
// infos, the rest bold), one line per shown field after the grey pipe, the last after the corner,
// and no newline at the end (print and std::endl add it); the names are muted in one column. A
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
#include <mutex>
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

/// The most characters a right-hand side shows before it is cut.
constexpr std::size_t kEquationWidth = 72;


// Text and numbers --------------------------------------------------------------------------------

/// The width of a text on the terminal: its code points (no escape sequences in it).
std::size_t aux_width(const std::string &text) {
    return std::size_t(std::count_if(text.begin(), text.end(), [](char ch) {
        return (static_cast<unsigned char>(ch) & 0xC0U) != 0x80U;
    }));
}

/// The width of a text on the terminal without its escape sequences ("\x1b[...m").
std::size_t aux_visible_width(const std::string &text) {
    std::string plain;
    for (std::size_t k = 0; k < text.size(); ++k) {
        if (text[k] == '\x1b') {
            k = std::min(text.find('m', k), text.size() - 1);
            continue;
        }
        plain += text[k];
    }
    return aux_width(plain);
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

/// The sizes of a shape joined by " × ": "200 × 50" (" x " without Unicode).
std::string aux_dims(const std::vector<int64_t> &shape, const terminal::Style &style) {
    std::string text;
    for (std::size_t k = 0; k < shape.size(); ++k) {
        text += (k > 0 ? (style.unicode ? " × " : " x ") : "") + std::to_string(shape[k]);
    }
    return text;
}

/// A text with "→" and "×" written as "->" and "x" without Unicode.
std::string aux_ascii(std::string text, const terminal::Style &style) {
    if (style.unicode) {
        return text;
    }
    for (const auto &[from, to] : {std::pair<std::string, std::string>{"→", "->"}, {"×", "x"}}) {
        for (std::size_t at = text.find(from); at != std::string::npos;
             at = text.find(from, at + to.size())) {
            text.replace(at, from.size(), to);
        }
    }
    return text;
}

/// A text cut to a width: its first code points and "…" ("..." without Unicode) if longer.
std::string aux_cut(const std::string &text, std::size_t width, const terminal::Style &style) {
    if (aux_width(text) <= width) {
        return text;
    }
    std::size_t end = 0;
    for (std::size_t points = 0; end < text.size() && points + 1 < width; ++points) {
        ++end;
        while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0U) == 0x80U) {
            ++end;
        }
    }
    return text.substr(0, end) + (style.unicode ? "…" : "...");
}

/// The shape of a value as the block shows it: "(200 × 50)", muted.
std::string aux_shape(const std::vector<int64_t> &shape, const terminal::Style &style) {
    return shown_shape(aux_dims(shape, style), style);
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

/// The rows of the cells in brackets in the format `shared` (else their own), the numbers on their
/// decimal points; no spaces before the bracket.
std::vector<std::string> aux_bracket_rows(const std::vector<std::vector<std::string>> &cells,
                                          const Columns *shared) {
    Columns columns;
    if (shared != nullptr) {
        columns = *shared;
    }
    aux_widen(columns, cells);
    std::vector<std::string> lines;
    for (const std::vector<std::string> &row : cells) {
        std::string line = "[";
        for (const std::string &cell : row) {
            line += (line.size() > 1 ? "   " : " ") + aux_aligned(cell, columns);
        }
        lines.push_back(line + " ]");
    }
    return lines;
}

/// The lines of a vector or a matrix (rows, cols) of row-major values: its rows in brackets in the
/// format `shared` (else its own), the shape after the first line if cut or `with_shape`.
std::vector<std::string> aux_matrix_lines(const std::vector<double> &v, int64_t rows, int64_t cols,
                                          const std::vector<int64_t> &shape, bool integer,
                                          bool with_shape, const Columns *shared,
                                          const terminal::Style &style) {
    // the rows of the cells, cut to the first and last rows and columns
    const std::vector<std::vector<std::string>> cells = aux_cells(v, rows, cols, integer, style);
    std::vector<std::string> lines = aux_bracket_rows(cells, shared);
    // the shape after the first line of a cut value
    if (with_shape || int64_t(cells.size()) < rows || int64_t(cells.front().size()) < cols) {
        lines.front() += "  " + aux_shape(shape, style);
    }
    return lines;
}

/// The shape of a tensor with the names of its axes, those of 1 left out: "(5 runs × 1001 time
/// points × 2 states)".
std::string aux_named_shape(const std::vector<int64_t> &shape, const std::vector<std::string> &axes,
                            const terminal::Style &style) {
    std::string text;
    for (std::size_t k = 0; k < shape.size(); ++k) {
        if (shape[k] != 1 || k + 2 >= shape.size()) {
            text += (text.empty()    ? ""
                     : style.unicode ? " × "
                                     : " x ") +
                    counted(shape[k], axes[k]);
        }
    }
    return shown_shape(text, style);
}

/// The lines of a tensor whose axes are named (runs, ..., time points, states): the first and the
/// last run, each a matrix of its time points cut as a large matrix, after its number; the shape
/// with the names after the first line.
std::vector<std::string> aux_run_lines(const Tensor &t, const std::vector<std::string> &axes,
                                       const terminal::Style &style) {
    const std::vector<int64_t> shape = t.shape();
    const std::vector<double> v = t.data();
    const int64_t rows = shape[shape.size() - 2], cols = shape.back();
    const int64_t runs = int64_t(v.size()) / std::max<int64_t>(rows * cols, 1);
    // the matrices of the first and the last run share one format
    std::vector<std::vector<std::vector<std::string>>> cells;
    Columns columns;
    const std::vector<int64_t> shown =
        runs <= 2 ? std::vector<int64_t>{0, runs - 1} : std::vector<int64_t>{0, -1, runs - 1};
    for (const int64_t r : runs == 1 ? std::vector<int64_t>{0} : shown) {
        const std::vector<double> run =
            r < 0 ? std::vector<double>{}
                  : std::vector<double>(v.begin() + r * rows * cols,
                                        v.begin() + (r + 1) * rows * cols);
        cells.push_back(r < 0 ? std::vector<std::vector<std::string>>{}
                              : aux_cells(run, rows, cols, false, style));
        aux_widen(columns, cells.back());
    }
    // each run after its number, the cut between them
    std::vector<std::string> lines;
    const std::string first = "run 1", last = "run " + std::to_string(runs);
    for (std::size_t k = 0; k < cells.size(); ++k) {
        if (cells[k].empty()) {
            lines.emplace_back(style.unicode ? "⋮" : ":");
            continue;
        }
        // one run alone without its number
        const std::vector<std::string> matrix = aux_bracket_rows(cells[k], &columns);
        const std::string label = k == 0 ? first : last;
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            lines.push_back(runs == 1
                                ? matrix[i]
                                : aux_left(i == 0 ? label : "", last.size()) + "  " + matrix[i]);
        }
    }
    lines.front() += "  " + aux_named_shape(shape, axes, style);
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

/// The indices of the rows a table shows of `count`: all up to max_rows, else the first and the
/// last half of them with -1 where the others are left out.
std::vector<int64_t> aux_shown_rows(int64_t count, const DisplayOptions &options) {
    const int64_t most = options.max_rows ? std::max<int64_t>(*options.max_rows, 1) : count;
    std::vector<int64_t> shown;
    for (int64_t k = 0; k < count; ++k) {
        if (count <= most || k < (most + 1) / 2 || k >= count - most / 2) {
            shown.push_back(k);
        } else if (k == (most + 1) / 2) {
            shown.push_back(-1);
        }
    }
    return shown;
}

/// The line of the rows a table leaves out: their count and the option that shows them, muted.
std::string aux_elision(int64_t left_out, const std::string &noun, const terminal::Style &style) {
    return terminal::paint((style.unicode ? "⋮ " : ": ") + std::to_string(left_out) + " more " +
                               noun + " (max_rows)",
                           terminal::Role::muted, style);
}

/// The lines of a list of objects as a table (Table, design "minimalistic"): one row per object
/// and one column per field shown, at most max_rows rows; none unless every object has the same
/// fields, each a number or a text.
std::vector<std::string> aux_table_lines(const std::vector<Record> &list, const std::string &noun,
                                         const terminal::Style &style,
                                         const DisplayOptions &options) {
    std::vector<std::string> headings;
    for (const RecordField &f : list.empty() ? std::vector<RecordField>{} : list.front().fields) {
        if (aux_shown(f)) {
            headings.push_back(f.name);
        }
    }
    // the cells, row by row; where rows are left out, the line that says how many
    std::vector<std::vector<TableCell>> rows;
    std::vector<std::size_t> widths(headings.size());
    const std::vector<int64_t> shown = aux_shown_rows(int64_t(list.size()), options);
    for (const int64_t k : shown) {
        // a left-out stretch has no cells; the line that names it follows the table
        if (k < 0) {
            continue;
        }
        std::vector<TableCell> row;
        for (const RecordField &f : list[std::size_t(k)].fields) {
            const std::optional<std::string> cell = aux_cell(f);
            if (!aux_shown(f) || !cell) {
                continue;
            }
            const std::size_t c = row.size();
            if (c >= headings.size() || f.name != headings[c]) {
                return {};
            }
            row.emplace_back(*cell);
            widths[c] = std::max({widths[c], aux_width(headings[c]), aux_width(*cell)});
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
    // the line of the rows left out, before the last ones
    const auto cut = std::find(shown.begin(), shown.end(), int64_t(-1));
    if (cut != shown.end()) {
        const auto after = std::ptrdiff_t(shown.end() - cut - 1);
        lines.insert(lines.end() - after,
                     " " + aux_elision(int64_t(list.size()) - int64_t(rows.size()), noun, style));
    }
    return lines;
}


// The nodes of a graph ----------------------------------------------------------------------------

/// The text of a field of a record by name, "" if it has none.
std::string aux_text_of(const Record &record, const std::string &name) {
    for (const RecordField &f : record.fields) {
        if (const auto *s = std::get_if<std::string>(&f.value); s != nullptr && f.name == name) {
            return *s;
        }
    }
    return "";
}

/// The integer of a field of a record by name, 0 if it has none.
int64_t aux_integer_of(const Record &record, const std::string &name) {
    for (const RecordField &f : record.fields) {
        if (const auto *i = std::get_if<std::int64_t>(&f.value); i != nullptr && f.name == name) {
            return *i;
        }
    }
    return 0;
}

/// One row of the table of layers: its cells (index, class, name, shape) and whether it is a
/// layer (not the header of a path).
struct NodeRow {
    std::vector<std::string> cells;
    bool layer = true;
};

/// The rows of the paths of composite `parent` from path `from` to `to` that have no layer: the
/// header of the path, "identity" and the composite's input shape.
void aux_empty_paths(std::vector<NodeRow> &rows, const Record &composite, int64_t from, int64_t to,
                     std::size_t depth) {
    for (int64_t p = from; p <= to; ++p) {
        rows.push_back({{"", std::string(2 * depth, ' ') + "path " + std::to_string(p), "identity",
                         aux_text_of(composite, "inputs")},
                        false});
    }
}

/// The rows of the layers: a row per layer, the class indented by its depth; before the first
/// layer of a path its header, a path without a layer as "identity".
std::vector<NodeRow> aux_node_rows(const std::vector<Record> &layers) {
    std::map<std::string, std::size_t> depth;
    std::map<std::string, const Record *> composites;
    std::map<std::string, int64_t> last_path;
    std::vector<NodeRow> rows;
    for (const Record &node : layers) {
        const std::string name = aux_text_of(node, "name"), parent = aux_text_of(node, "parent");
        const int64_t path = aux_integer_of(node, "path");
        const std::size_t d = parent.empty() ? 0 : depth[parent] + 1;
        depth[name] = d;
        if (aux_integer_of(node, "paths") > 0) {
            composites[name] = &node;
        }
        // the paths before this layer that have none, and the header of its own
        if (!parent.empty() && composites.contains(parent)) {
            const Record &composite = *composites[parent];
            const int64_t to = path > 0 ? path - 1 : aux_integer_of(composite, "paths");
            aux_empty_paths(rows, composite, last_path[parent] + 1, to, d);
            last_path[parent] = std::max(last_path[parent], to);
            if (path > last_path[parent]) {
                rows.push_back(
                    {{"", std::string(2 * d, ' ') + "path " + std::to_string(path)}, false});
                last_path[parent] = path;
            }
        }
        rows.push_back(
            {{aux_text_of(node, "index"), std::string(2 * d, ' ') + aux_text_of(node, "class"),
              name, aux_text_of(node, "shape")}});
    }
    return rows;
}

/// The lines of the table of layers: the headings muted, the shapes muted, at most max_rows rows.
std::vector<std::string> aux_node_table(const std::vector<Record> &layers,
                                        const terminal::Style &style,
                                        const DisplayOptions &options) {
    std::vector<NodeRow> rows = aux_node_rows(layers);
    for (NodeRow &row : rows) {
        row.cells.resize(4);
    }
    const std::vector<int64_t> shown = aux_shown_rows(int64_t(rows.size()), options);
    // the widths of the columns over the rows shown
    const std::vector<std::string> headings = {"#", "class", "name", "shape"};
    std::vector<std::size_t> widths(4);
    for (std::size_t c = 0; c < 3; ++c) {
        widths[c] = aux_width(headings[c]);
        for (const int64_t k : shown) {
            widths[c] =
                k < 0 ? widths[c] : std::max(widths[c], aux_width(rows[std::size_t(k)].cells[c]));
        }
    }
    // the headings, then each row; the line of the left out layers where they are
    std::vector<std::string> lines = {terminal::paint(aux_left("#", widths[0]) + "  " +
                                                          aux_left("class", widths[1]) + "  " +
                                                          aux_left("name", widths[2]) + "  shape",
                                                      terminal::Role::muted, style)};
    const auto count =
        std::count_if(rows.begin(), rows.end(), [](const NodeRow &r) { return r.layer; });
    int64_t layers_shown = 0;
    for (const int64_t k : shown) {
        if (k >= 0) {
            layers_shown += rows[std::size_t(k)].layer ? 1 : 0;
        }
    }
    for (const int64_t k : shown) {
        if (k < 0) {
            lines.push_back(aux_elision(int64_t(count) - layers_shown, "layers", style));
            continue;
        }
        const std::vector<std::string> &cells = rows[std::size_t(k)].cells;
        std::string line = aux_left(cells[0], widths[0]) + "  " + aux_left(cells[1], widths[1]) +
                           "  " + aux_left(cells[2], widths[2]);
        line += cells[3].empty() ? "" : "  " + shown_shape(cells[3], style);
        lines.push_back(line.substr(0, line.find_last_not_of(' ') + 1));
    }
    return lines;
}

/// The lines of a list of nodes (RecordField::nodes): the layers as their table, an input or an
/// output as its name and shape, "x (4)".
std::vector<std::string> aux_node_lines(const std::vector<Record> &nodes,
                                        const terminal::Style &style,
                                        const DisplayOptions &options) {
    if (!nodes.empty() && !aux_text_of(nodes.front(), "class").empty()) {
        return aux_node_table(nodes, style, options);
    }
    std::vector<std::string> lines;
    lines.reserve(nodes.size());
    for (const Record &node : nodes) {
        lines.push_back(aux_text_of(node, "name") + " " +
                        shown_shape(aux_text_of(node, "shape"), style));
    }
    return lines.empty() ? std::vector<std::string>{"[]"} : lines;
}


// The values of fields ----------------------------------------------------------------------------

/// The lines of the fields of an object inside a value (aux_field_lines, passed in as it calls
/// aux_value_lines).
using FieldLines = std::vector<std::string> (*)(const std::vector<RecordField> &,
                                                const terminal::Style &, const DisplayOptions &);

/// The lines of the value of a field; a matrix in the format `shared` of its column group,
/// `field_lines` writes the fields of an object inside it.
std::vector<std::string> aux_value_lines(const RecordField &field, const Columns *shared,
                                         const terminal::Style &style,
                                         const DisplayOptions &options, FieldLines field_lines) {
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
        // a shape in parentheses; a long right-hand side cut; a text of several lines, one each
        if ((field.flags & RecordField::shape) != 0U) {
            return {shown_shape(*s, style)};
        }
        if ((field.flags & RecordField::equation) != 0U) {
            return {aux_cut(*s, kEquationWidth, style)};
        }
        std::vector<std::string> lines;
        std::istringstream in(*s);
        for (std::string line; std::getline(in, line);) {
            lines.push_back(line);
        }
        return lines.empty() ? std::vector<std::string>{""} : lines;
    }
    if (const auto *t = std::get_if<Tensor>(&value)) {
        const std::size_t rank = t->shape().size();
        if (rank >= 3 && field.axes.size() == rank && t->numel() > 0) {
            return aux_run_lines(*t, field.axes, style);
        }
        return aux_tensor_lines(*t, (field.flags & RecordField::integer) != 0U, shared, style);
    }
    if (const auto *r = std::get_if<std::shared_ptr<const Record>>(&value)) {
        std::vector<std::string> lines = {aux_header(**r, style)};
        for (const std::string &line : field_lines((*r)->fields, style, options)) {
            lines.push_back("  " + line);
        }
        return lines;
    }
    // the nodes of a graph; a list of objects: a table of rows, else one header each
    const auto &list = std::get<std::vector<Record>>(value);
    if ((field.flags & RecordField::nodes) != 0U) {
        return aux_node_lines(list, style, options);
    }
    std::vector<std::string> lines = aux_table_lines(list, field.name, style, options);
    if (!lines.empty()) {
        return lines;
    }
    for (const int64_t k : aux_shown(int64_t(list.size()))) {
        lines.push_back(k < 0 ? (style.unicode ? "⋮" : ":")
                              : aux_header(list[std::size_t(k)], style));
    }
    return lines.empty() ? std::vector<std::string>{"[]"} : lines;
}

/// Whether the field is shown beside the one before it (RecordField::beside).
bool aux_beside(const RecordField &field) { return (field.flags & RecordField::beside) != 0U; }

/// The value of a field shown beside another: a vector as a column.
RecordField aux_as_column(const RecordField &field) {
    RecordField column = field;
    const auto *t = std::get_if<Tensor>(&field.value);
    if (t != nullptr && t->shape().size() == 1 && t->numel() > 0) {
        column.value = t->reshape({t->numel(), 1});
    }
    return column;
}

/// The lines of a value with the field beside it: the value's lines padded to one width, then the
/// name of the other field muted and its lines, row by row.
std::vector<std::string> aux_side_by_side(std::vector<std::string> left,
                                          const std::vector<std::string> &right,
                                          const std::string &name, const terminal::Style &style) {
    std::size_t width = 0;
    for (const std::string &line : left) {
        width = std::max(width, aux_visible_width(line));
    }
    left.resize(std::max(left.size(), right.size()));
    for (std::size_t k = 0; k < left.size(); ++k) {
        const std::string pad(width - aux_visible_width(left[k]), ' ');
        const std::string label = k == 0 ? name : std::string(aux_width(name), ' ');
        left[k] += k < right.size()
                       ? pad + "   " + terminal::paint(label, terminal::Role::muted, style) + "  " +
                             right[k]
                       : "";
    }
    return left;
}

/// The indices of the shown fields; of more than kShownMax right-hand sides in a row, the first
/// and last kShownEnd with -1 where the others are left out.
std::vector<int64_t> aux_shown_fields(const std::vector<RecordField> &fields) {
    std::vector<int64_t> shown;
    for (std::size_t k = 0; k < fields.size();) {
        // a run of right-hand sides, cut as the rows of a large value
        std::size_t end = k;
        while (end < fields.size() && (fields[end].flags & RecordField::equation) != 0U) {
            ++end;
        }
        if (end > k) {
            for (const int64_t j : aux_shown(int64_t(end - k))) {
                shown.push_back(j < 0 ? -1 : int64_t(k) + j);
            }
            k = end;
            continue;
        }
        if (aux_shown(fields[k])) {
            shown.push_back(int64_t(k));
        }
        ++k;
    }
    return shown;
}

/// The lines of the shown fields: the names muted in one column, the values after them.
std::vector<std::string> aux_field_lines(const std::vector<RecordField> &fields,
                                         const terminal::Style &style,
                                         const DisplayOptions &options) {
    std::size_t width = 0;
    for (const RecordField &f : fields) {
        width = aux_shown(f) && !aux_beside(f) ? std::max(width, aux_width(f.name)) : width;
    }
    // one format per group of matrices with the same columns (and integers apart from numbers)
    std::map<std::pair<int64_t, bool>, Columns> groups;
    for (const RecordField &f : fields) {
        const auto *t = std::get_if<Tensor>(&f.value);
        const auto matrix =
            aux_shown(f) && !aux_beside(f) && t != nullptr ? aux_matrix(*t) : std::nullopt;
        if (matrix) {
            const bool integer = (f.flags & RecordField::integer) != 0U;
            aux_widen(groups[{matrix->second, integer}],
                      aux_cells(t->data(), matrix->first, matrix->second, integer, style));
        }
    }
    std::vector<std::string> lines;
    for (const int64_t k : aux_shown_fields(fields)) {
        if (k < 0) {
            lines.push_back(std::string(width + 2, ' ') + (style.unicode ? "⋮" : ":"));
            continue;
        }
        const RecordField &f = fields[std::size_t(k)];
        if (aux_beside(f)) {
            continue;
        }
        // the format of its group, then the first line after the name, the others under it
        const auto *t = std::get_if<Tensor>(&f.value);
        const auto matrix = t != nullptr ? aux_matrix(*t) : std::nullopt;
        const Columns *shared =
            matrix ? &groups[{matrix->second, (f.flags & RecordField::integer) != 0U}] : nullptr;
        std::vector<std::string> value =
            aux_value_lines(f, shared, style, options, aux_field_lines);
        // the field beside it, its rows beside these
        const std::size_t next = std::size_t(k) + 1;
        if (next < fields.size() && aux_beside(fields[next]) && aux_shown(fields[next])) {
            value = aux_side_by_side(value,
                                     aux_value_lines(aux_as_column(fields[next]), nullptr, style,
                                                     options, aux_field_lines),
                                     fields[next].name, style);
        }
        for (std::size_t j = 0; j < value.size(); ++j) {
            const std::string name = j == 0 ? aux_left(f.name, width) : std::string(width, ' ');
            lines.push_back(terminal::paint(name, terminal::Role::muted, style) + "  " + value[j]);
        }
    }
    return lines;
}


// JSON and HTML -----------------------------------------------------------------------------------

/// The options of the blocks, set by set_display_options.
DisplayOptions &aux_options() {
    static DisplayOptions options;
    return options;
}

/// The lock of the options of the blocks.
std::mutex &aux_options_mutex() {
    static std::mutex mutex;
    return mutex;
}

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

std::string display(const Record &record, const terminal::Style &style,
                    const DisplayOptions &options) {
    // 1. the lines of the shown fields
    const std::vector<std::string> lines = aux_field_lines(record.fields, style, options);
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
        html += aux_html_span(plain.substr(at, border), terminal::Role::muted) +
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


// The options -------------------------------------------------------------------------------------

void set_display_options(const DisplayOptions &options) {
    // 1. the options of every block from now on
    const std::scoped_lock lock(aux_options_mutex());
    aux_options() = options;
}

DisplayOptions display_options() {
    // 1. result: those set, else the defaults
    const std::scoped_lock lock(aux_options_mutex());
    return aux_options();
}


// The helpers of the summaries and the stream -----------------------------------------------------

std::string shown_shape(const std::string &shape, const terminal::Style &style) {
    // 1. result: the shape in parentheses in the muted grey of the borders (the only painter)
    return terminal::paint("(" + aux_ascii(shape, style) + ")", terminal::Role::muted, style);
}

std::string counted(int64_t n, const std::string &noun, const std::string &plural) {
    // 1. result: the noun in the plural unless the count is 1
    return std::to_string(n) + " " + (n == 1 ? noun : plural.empty() ? noun + "s" : plural);
}

std::string dims_text(const std::vector<int64_t> &shape) {
    // 1. result: the shape without its parentheses, in the style of standard output
    return aux_dims(shape, terminal::style(terminal::Stream::out));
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
