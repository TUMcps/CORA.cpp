// bind_display - the Python binding of the display: print_code, to_json and the display options
//
// Every class with record() has str (its block), repr (its header), _repr_html_ (Jupyter), to_json
// and print_code (def_display of bindings.h); the two functions call the methods of an object.
// cora.set_display_options sets the rows of the tables and the width of the drawings of every block
// from now on, as C++'s set_display_options.
//
// Syntax:
//           code = cora.print_code(Z)
//           code = cora.print_code(Z, "matlab")
//           source = cora.print_code(net, "mermaid")
//           json = cora.to_json(Z)
//           cora.set_display_options(max_rows=None)
//           options = cora.display_options()
//
// See also: bindings/bindings.h, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/printSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// cora.print_code: the code of an object in a language.
std::string aux_print_code(const py::object &obj, const std::string &format) {
    return py::cast<std::string>(obj.attr("print_code")(format));
}

/// cora.to_json: the JSON object of an object.
std::string aux_to_json(const py::object &obj) {
    return py::cast<std::string>(obj.attr("to_json")());
}

/// cora.display_options: the options of the blocks as a dict.
py::dict aux_display_options() {
    const DisplayOptions options = display_options();
    py::dict out;
    out["max_rows"] = options.max_rows ? py::cast(*options.max_rows) : py::none();
    out["width"] = options.width;
    return out;
}

/// cora.set_display_options: the options of every block from now on.
void aux_set_display_options(std::optional<int64_t> max_rows, int64_t width) {
    set_display_options({max_rows, width});
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// cora.print_code and cora.to_json.
void bind_display(py::module_ &m) {
    // The display of objects ----------------------------------------------------------------------

    m.def("print_code", &aux_print_code, py::arg("obj"), py::arg("format") = "python",
          docs::print_Record_Format);
    m.def("to_json", &aux_to_json, py::arg("obj"), docs::to_json_Record);
    m.def("set_display_options", &aux_set_display_options, py::arg("max_rows") = 20,
          py::arg("width") = 0, docs::set_display_options);
    m.def("display_options", &aux_display_options, docs::display_options);
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
