// bind_empty_set - the Python binding of empty set
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

/// The set without points: what Python adds to the inherited ContSet methods.
void bind_empty_set(py::module_ &m) {
    py::class_<EmptySet, ContSet>(m, "EmptySet", "The empty set of n dimensions.")
        .def(py::init([](const std::optional<int64_t> &n) {
                 if (!n)
                     CORA_FAIL(Error::no_input_in_set_constructor,
                               "EmptySet: give the dimension, e.g. EmptySet(2)");
                 return EmptySet(*n);
             }),
             py::arg("n") = py::none(), "The empty set of n >= 0 dimensions")
        .def_static("empty", &EmptySet::empty, py::arg("n"), "The empty set of n dimensions")
        .def("is_bounded", &EmptySet::is_bounded, "Whether the set is bounded: always")
        .def("intersect", &EmptySet::intersect, py::arg("S"), "The intersection with S: empty")
        .def(
            "plus",
            [](const EmptySet &E, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return E.plus(py::cast<const ContSet &>(S));
                // the sum with a set or with a vector is empty
                return E.plus(point_of(S, "the vector"));
            },
            py::arg("S"), "The sum with a set or a vector: empty")
        .def(
            "convex_hull",
            [](const EmptySet &E, const py::object &S) {
                return object_of(E.convex_hull(set_of(S)));
            },
            py::arg("S"), "The convex hull with S: S itself")
        .def(
            // the next step of the same case
            "contains",
            [](const EmptySet &E, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<ContSet>(S))
                    return E.contains(py::cast<const ContSet &>(S), method, tol);
                return E.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether S (a set, or points (N, n)) is contained: only if it is empty")
        .def(
            "is_intersecting",
            [](const EmptySet &E, const py::object &S, const std::string &method, Tol tol) {
                return E.is_intersecting(set_of(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether S meets the set: never")
        // the set is empty and the sum equals the other
        .def("isequal", &EmptySet::isequal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether S is the empty set of the same dimension")
        .def(
            "linear_map",
            [](const EmptySet &E, const py::object &M) {
                if (is_number(M)) return E.linear_map(py::cast<double>(M));
                if (py::isinstance<Interval>(M)) return E.linear_map(py::cast<Interval>(M));
                return E.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "The image under a matrix, an interval matrix or a number: empty")
        .def("project_high_dim", &EmptySet::project_high_dim, py::arg("N"), py::arg("proj"),
             "The empty set in N dimensions, with the checks of lift")
        .def_static("generate_random", &EmptySet::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(),
                    "The empty set of the dimension, or of a random one in 1..10")
        .def("ball_radius", &EmptySet::ball_radius, "The radius of the smallest ball around it: 0")
        .def("volume", &EmptySet::volume, "The volume: 0")
        .def("complement", &EmptySet::complement, "The complement: the whole space")
        // set predicates of the empty set
        .def(
            "representsa", &EmptySet::representsa, py::arg("type"), py::arg("tol") = py::none(),
            "Whether the set is also a set of CORA's type: true for all that have an empty member");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
