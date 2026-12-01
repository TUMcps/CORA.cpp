// bind_fullspace - the Python binding of fullspace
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

void bind_fullspace(py::module_ &m) {
    py::class_<Fullspace, ContSet>(m, "Fullspace", "The whole space R^n.")
        .def(py::init<int64_t>(), py::arg("n"), "R^n, n >= 0")
        .def_static("inf", &Fullspace::inf, py::arg("n"), "R^n (CORA's fullspace.Inf)")
        .def("box", &Fullspace::box, "The smallest box around the set: the set itself")
        .def(
            "intersect",
            [](const Fullspace &F, const py::object &S) {
                return object_of(F.intersect(set_of(S)));
            },
            py::arg("S"), "The intersection with a set: that set")
        .def(
            "plus",
            [](const Fullspace &F, const py::object &S) {
                // the sum with the whole space
                return object_of(F.plus(operand_set(S).get()));
            },
            py::arg("S"),
            "The Minkowski sum with a set or a point: the whole space, the empty set for an empty "
            "S")
        .def(
            "convex_hull",
            [](const Fullspace &F, const py::object &S) { return F.convex_hull(set_of(S).get()); },
            py::arg("S"), "The convex hull with a set: the whole space")
        // the queries take points or boxes
        .def(
            "contains",
            [](const Fullspace &F, const py::object &S, const std::string &method, Tol tol) {
                return F.contains(operand_set(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the set contains S: always")
        // the box of any set decides the intersection
        .def(
            "is_intersecting",
            [](const Fullspace &F, const py::object &S, const std::string &method, Tol tol) {
                // the whole space meets every set unless it is empty
                return F.is_intersecting(operand_set(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the set meets S: unless S is empty")
        .def(
            "isequal",
            [](const Fullspace &F, const py::object &S, Tol tol) {
                return F.isequal(operand_set(S).get(), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether S is the whole space of the same dimension")
        .def("is_bounded", &Fullspace::is_bounded, "Whether the set is bounded: only in R^0")
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Fullspace::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), "The whole space of the dimension of the points (N, n)")
        .def("project_high_dim", &Fullspace::project_high_dim, py::arg("N"), py::arg("proj"),
             "The whole space again, for N = dim; any other N is refused (CORA: not_defined)")
        // a random set of the whole space
        .def_static("generate_random", &Fullspace::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(),
                    "The whole space of the dimension, or of a random one in 1..10")
        .def("ball_radius", &Fullspace::ball_radius,
             "The radius of the smallest ball around it: Inf")
        .def("volume", &Fullspace::volume, "The volume: Inf")
        .def("complement", &Fullspace::complement, "The complement: the empty set")
        .def("representsa", &Fullspace::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the set is also a set of CORA's type: 'interval', 'convexSet', 'fullspace'")
        .def(
            "linear_map",
            [](const Fullspace &F, const py::object &M) {
                if (py::isinstance<Interval>(M))
                    return object_of(F.linear_map(py::cast<Interval>(M)));
                return object_of(F.linear_map(tensor_of(M, "the matrix")));
            },
            py::arg("M"), "The image under a matrix, an enclosure when M lacks full row rank");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
