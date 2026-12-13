// bind_errors - the Python binding of errors
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "global/python/bindings/bindings.h"

#include <exception>
#include <pyerrors.h>
#include <pylifecycle.h>
#include <string>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises the cora::Error in flight as the Python class of its identifier.
// NOLINTNEXTLINE(performance-unnecessary-value-param): pybind11 takes a function pointer
void aux_translate_error(std::exception_ptr p) {
    try {
        if (p) {
            std::rethrow_exception(p);
        }
    } catch (const Error &e) {
        const py::object cls =
            py::module_::import("cora.errors").attr("BY_NAME")[Error::name(e.id())];
        PyErr_SetString(cls.ptr(), e.message());
    }
}

/// Hands a warning of CORA to Python's warnings module, with the category cora.CORAWarning; the
/// identifier is not shown, the category and the function in front of the message say more.
void aux_warn(const std::string & /*identifier*/, const std::string &message) {
    if (!Py_IsInitialized()) {
        return;
    }
    py::gil_scoped_acquire gil;
    const py::object category = py::module_::import("cora.errors").attr("CORAWarning");
    py::module_::import("warnings").attr("warn")(message, category, 2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// cora::Error becomes the class of its identifier in cora.errors (a ValueError, ...).
void bind_errors(py::module_ &) {
    // Exceptions ----------------------------------------------------------------------------------

    py::register_exception_translator(&aux_translate_error);


    // Warnings ------------------------------------------------------------------------------------

    set_warning_handler(&aux_warn);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
