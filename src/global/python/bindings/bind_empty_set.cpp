// bind_empty_set - the Python binding of empty set
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/interval/interval.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A EmptySet from Python arguments.
auto aux_from_dimension(const std::optional<int64_t> &n) {
    if (!n) {
        CORA_FAIL(Error::no_input_in_set_constructor, "give the dimension, e.g. EmptySet(2)");
    }
    return EmptySet(*n);
}

/// A EmptySet from Python arguments.
py::object aux_lambda(const EmptySet &E, const py::object &S, const std::string &method, Tol tol) {
    if (py::isinstance<ContSet>(S)) {
        return py::bool_(E.contains(py::cast<const ContSet &>(S), method, tol));
    }
    return values(E.contains(point_of(S, "the points"), method, tol));
}

/// EmptySet `convex_hull` for Python.
auto aux_convex_hull(const EmptySet &E, const py::object &S) {
    return object_of(E.convex_hull(set_of(S)));
}

/// EmptySet `is_intersecting` for Python.
auto aux_is_intersecting(const EmptySet &E, const py::object &S, const std::string &method,
                         Tol tol) {
    return E.is_intersecting(set_of(S).get(), method, tol);
}

/// EmptySet `linear_map` for Python.
auto aux_linear_map(const EmptySet &E, const py::object &M) {
    if (is_number(M)) {
        return E.linear_map(py::cast<double>(M));
    }
    if (py::isinstance<Interval>(M)) {
        return E.linear_map(py::cast<Interval>(M));
    }
    return E.linear_map(tensor_of(M, "the matrix"));
}

/// EmptySet `plus` for Python.
auto aux_plus(const EmptySet &E, const py::object &S) {
    if (py::isinstance<ContSet>(S)) {
        return E.plus(py::cast<const ContSet &>(S));
    }
    // the sum with a set or with a vector is empty
    return E.plus(point_of(S, "the vector"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The set without points: what Python adds to the inherited ContSet methods.
void bind_empty_set(py::module_ &m) {
    py::class_<EmptySet, ContSet> cls(m, "EmptySet", docs::EmptySet);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_dimension), py::arg("n") = py::none(), docs::EmptySet_EmptySet);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("polytope", &EmptySet::polytope, docs::EmptySet_polytope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("ball_radius", &EmptySet::ball_radius, docs::EmptySet_ball_radius)
        .def("complement", &EmptySet::complement, docs::EmptySet_complement)
        .def("contains", &aux_lambda, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::EmptySet_contains_ContSet_string_Tol)
        .def("convex_hull", &aux_convex_hull, py::arg("S"), docs::EmptySet_convex_hull)
        .def_static("empty", &EmptySet::empty, py::arg("n"), docs::EmptySet_empty)
        .def_static("generate_random", &EmptySet::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), docs::EmptySet_generate_random)
        .def("intersect", &EmptySet::intersect, py::arg("S"), docs::EmptySet_intersect)
        .def("is_bounded", &EmptySet::is_bounded, docs::EmptySet_is_bounded)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::EmptySet_is_intersecting_ContSet_string_Tol)
        .def("isequal", &EmptySet::isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::EmptySet_isequal)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::EmptySet_linear_map_Tensor)
        .def("plus", &aux_plus, py::arg("S"), docs::EmptySet_plus_ContSet)
        .def("project_high_dim", &EmptySet::project_high_dim, py::arg("N"), py::arg("proj"),
             docs::EmptySet_project_high_dim)
        .def("representsa", &EmptySet::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::EmptySet_representsa)
        .def(
            "volume", [](const EmptySet &S, const std::string &, int) { return S.volume(); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::EmptySet_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
