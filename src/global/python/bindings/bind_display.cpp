// bind_display - the Python binding of the display of objects: cora.print_code and cora.to_json
//
// Every class with record() has str (its block), repr (its header), _repr_html_ (Jupyter), to_json
// and print_code (def_display of bindings.h); the two functions call the methods of an object.
//
// Syntax:
//           code = cora.print_code(Z)
//           code = cora.print_code(Z, "matlab")
//           json = cora.to_json(Z)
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

} // namespace


// ===========================================  MAIN  =========================================== //

/// cora.print_code and cora.to_json.
void bind_display(py::module_ &m) {
    // The display of objects ----------------------------------------------------------------------

    m.def("print_code", &aux_print_code, py::arg("obj"), py::arg("format") = "python", docs::print);
    m.def("to_json", &aux_to_json, py::arg("obj"), docs::to_json);
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
