// bind_atomic_proposition - the Python binding of atomic propositions
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/atomic_proposition.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::specification;

// NOLINTBEGIN(backend): numpy and torch arrays are converted to Tensor

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The proposition of a set given as a Python object.
AtomicProposition aux_init(const py::object &S, std::optional<std::vector<int64_t>> dims,
                           std::vector<int64_t> locs) {
    return AtomicProposition(set_of(S), std::move(dims), std::move(locs));
}

/// The set of the proposition as a Python object.
py::object aux_set(const AtomicProposition &ap) { return object_of(ap.set()); }

/// Whether the proposition can be true on the set S (a Python object) in the location loc.
bool aux_can_be_true(const AtomicProposition &ap, const py::object &S, int64_t loc) {
    return ap.can_be_true(set_of(S), loc);
}

/// Whether the proposition can be false on the set S (a Python object) in the location loc.
bool aux_can_be_false(const AtomicProposition &ap, const py::object &S, int64_t loc) {
    return ap.can_be_false(set_of(S), loc);
}

/// The truth of the proposition at the point x (an array) in the location loc.
bool aux_evaluate_point(const AtomicProposition &ap, const py::object &x, int64_t loc) {
    return ap.evaluate_point(tensor_of(x, "the state x"), loc);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The atomic propositions of the specifications.
void bind_atomic_proposition(py::module_ &m) {
    // AtomicProposition ---------------------------------------------------------------------------

    py::class_<AtomicProposition>(m, "AtomicProposition", docs::AtomicProposition)
        .def(py::init(&aux_init), py::arg("S"), py::arg("dims") = py::none(),
             py::arg("locs") = std::vector<int64_t>())
        .def_property_readonly("set", &aux_set, docs::AtomicProposition_set)
        .def_property_readonly("dims", &AtomicProposition::dims, docs::AtomicProposition_dims)
        .def_property_readonly("locs", &AtomicProposition::locs, docs::AtomicProposition_locs)
        .def("can_be_true", &aux_can_be_true, py::arg("S"), py::arg("loc") = 0,
             docs::AtomicProposition_can_be_true)
        .def("can_be_false", &aux_can_be_false, py::arg("S"), py::arg("loc") = 0,
             docs::AtomicProposition_can_be_false)
        .def("contains_loc", &AtomicProposition::contains_loc, py::arg("loc"),
             docs::AtomicProposition_contains_loc)
        .def("evaluate_point", &aux_evaluate_point, py::arg("x"), py::arg("loc") = 0,
             docs::AtomicProposition_evaluate_point);
}

// NOLINTEND(backend)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
