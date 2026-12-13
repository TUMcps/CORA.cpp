// bind_table - the Python binding of the tables: cora.Table, cora.print_table, the default design
//
// The table prints through the library's stdout, which is Python's sys.stdout (bind_errors.cpp).
// A cell is None (shown "–"), an int, a float, a str, or a sequence of numbers for a sum column.
//
// Syntax:
//           t = cora.Table("training", ["epoch", "loss"], ["i", ".4e"], design="single")
//           t.print_header()
//           t.print_row([1, 0.5])
//           t.print_footer("done")
//
// See also: bindings/bindings.h, cora/global/table.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: global/functions/verbose/ascii/table/CORAtable.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/table.h"
#include "cora/global/terminal.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A Python value as a cell: None, an int, a float, a str or a sequence of numbers.
TableCell aux_cell(const py::handle &value) {
    if (value.is_none()) {
        return std::monostate{};
    }
    if (py::isinstance<py::bool_>(value) || py::isinstance<py::int_>(value)) {
        return value.cast<std::int64_t>();
    }
    if (py::isinstance<py::float_>(value)) {
        return value.cast<double>();
    }
    if (py::isinstance<py::str>(value)) {
        return value.cast<std::string>();
    }
    if (py::hasattr(value, "__float__") && !py::hasattr(value, "__len__")) {
        return py::float_(py::reinterpret_borrow<py::object>(value)).cast<double>();
    }
    std::vector<double> values;
    for (const py::handle item : py::iter(value)) {
        values.push_back(py::float_(py::reinterpret_borrow<py::object>(item)).cast<double>());
    }
    return values;
}

/// The cells of a Python row.
std::vector<TableCell> aux_row(const std::vector<py::object> &row) {
    std::vector<TableCell> cells;
    cells.reserve(row.size());
    for (const py::object &value : row) {
        cells.push_back(aux_cell(value));
    }
    return cells;
}

/// A cell as a Python value.
py::object aux_value(const TableCell &cell) {
    return std::visit(
        [](const auto &v) -> py::object {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                return py::none();
            } else {
                return py::cast(v);
            }
        },
        cell);
}

/// The options of the keywords.
TableOptions aux_options(const std::string &design, const std::vector<std::size_t> &column_widths,
                         const std::string &file_name, std::size_t width,
                         std::optional<bool> verbose) {
    return {design, column_widths, file_name, nullptr, width, verbose};
}

/// The Python constructor of cora.Table.
Table aux_table(const std::string &title, const std::vector<std::string> &headings,
                const std::vector<std::string> &formats, const std::string &design,
                const std::vector<std::size_t> &column_widths, const std::string &file_name,
                std::size_t width, std::optional<bool> verbose) {
    return {title, headings, formats,
            aux_options(design, column_widths, file_name, width, verbose)};
}

/// The Python constructor of cora.ParameterTable.
ParameterTable aux_parameter_table(const std::string &heading, const std::string &design,
                                   std::optional<bool> verbose) {
    return ParameterTable(heading, aux_options(design, {}, "", 0, verbose));
}

/// Table.print_row of Python values.
void aux_print_row(Table &t, const std::vector<py::object> &row) { t.print_row(aux_row(row)); }

/// Table.text, plain: Python prints it where it wants.
template <class T>
std::string aux_text(const T &t) {
    return t.text(terminal::Style{0, true, false});
}

/// Table.rows as lists of Python values.
py::list aux_rows(const Table &t) {
    py::list rows;
    for (const auto &row : t.rows()) {
        py::list cells;
        for (const TableCell &c : row) {
            cells.append(aux_value(c));
        }
        rows.append(cells);
    }
    return rows;
}

/// Table.print_table of rows of Python values.
void aux_print_table(const std::string &title, const std::vector<std::string> &headings,
                     const std::vector<std::vector<py::object>> &rows, const std::string &design,
                     const std::string &file_name) {
    std::vector<std::vector<TableCell>> cells;
    cells.reserve(rows.size());
    for (const std::vector<py::object> &row : rows) {
        cells.push_back(aux_row(row));
    }
    print_table(title, headings, cells, aux_options(design, {}, file_name, 0, {}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// cora.Table, cora.ParameterTable, cora.print_table and the default design.
void bind_table(py::module_ &m) {
    // The table -----------------------------------------------------------------------------------

    py::class_<Table>(m, "Table", docs::Table)
        .def(py::init(&aux_table), py::arg("title"), py::arg("headings"), py::arg("formats"),
             py::arg("design") = "", py::arg("column_widths") = std::vector<std::size_t>{},
             py::arg("file_name") = "", py::arg("width") = 0, py::arg("verbose") = py::none())
        .def("print_header", &Table::print_header, docs::Table_print_header)
        .def("print_row", &aux_print_row, py::arg("cells"), docs::Table_print_row)
        .def("print_footer", &Table::print_footer, py::arg("summary") = "",
             docs::Table_print_footer)
        .def("text", &aux_text<Table>, docs::Table_text)
        .def("json", &Table::json, docs::Table_json)
        .def_property_readonly("title", &Table::title, docs::Table_title)
        .def_property_readonly("headings", &Table::headings, docs::Table_headings)
        .def_property_readonly("design", &Table::design, docs::Table_design)
        .def_property_readonly("rows", &aux_rows, docs::Table_rows)
        .def_static("print_table", &aux_print_table, py::arg("title"), py::arg("headings"),
                    py::arg("rows"), py::arg("design") = "", py::arg("file_name") = "",
                    "Prints a whole table, the formats from the first row");
    py::class_<ParameterTable>(m, "ParameterTable", docs::ParameterTable)
        .def(py::init(&aux_parameter_table), py::arg("heading"), py::arg("design") = "",
             py::arg("verbose") = py::none())
        .def("print_header", &ParameterTable::print_header, docs::Table_print_header)
        .def("print_row", &ParameterTable::print_row, py::arg("name"), py::arg("value") = "",
             py::arg("level") = 1, docs::ParameterTable_print_row)
        .def("print_footer", &ParameterTable::print_footer, py::arg("summary") = "",
             docs::Table_print_footer)
        .def("text", &aux_text<ParameterTable>, docs::Table_text);


    // The default design --------------------------------------------------------------------------

    m.def("set_table_design", &set_table_design, py::arg("design"), docs::set_table_design);
    m.def("table_design", &table_design, docs::table_design);
    m.def("table_designs", &table_designs, docs::table_designs);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
