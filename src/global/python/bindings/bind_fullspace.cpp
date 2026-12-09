// bind_fullspace - the Python binding of fullspace
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tolerance.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_fullspace(py::module_ &m) {
    py::class_<Fullspace, ContSet>(m, "Fullspace", docs::Fullspace)
        .def(py::init<int64_t>(), py::arg("n"), docs::Fullspace_Fullspace)
        .def_static("inf", &Fullspace::inf, py::arg("n"), docs::Fullspace_inf)
        .def("box", &Fullspace::box, docs::Fullspace_box)
        .def(
            "intersect",
            [](const Fullspace &F, const py::object &S) {
                return object_of(F.intersect(set_of(S)));
            },
            py::arg("S"), docs::Fullspace_intersect)
        .def(
            "plus",
            [](const Fullspace &F, const py::object &S) {
                // the sum with the whole space
                return object_of(F.plus(operand_set(S).get()));
            },
            py::arg("S"), docs::Fullspace_plus)
        .def(
            "convex_hull",
            [](const Fullspace &F, const py::object &S) { return F.convex_hull(set_of(S).get()); },
            py::arg("S"), docs::Fullspace_convex_hull)
        // the queries take points or intervals
        .def(
            "contains",
            [](const Fullspace &F, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<ContSet>(S)) {
                    return py::bool_(F.contains(operand_set(S).get(), method, tol));
                }
                return values(F.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Fullspace_contains_2)
        // the interval enclosure of any set decides the intersection
        .def(
            "is_intersecting",
            [](const Fullspace &F, const py::object &S, const std::string &method, Tol tol) {
                // the whole space meets every set unless it is empty
                return F.is_intersecting(operand_set(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Fullspace_is_intersecting_2)
        .def(
            "isequal",
            [](const Fullspace &F, const py::object &S, Tol tol) {
                return F.isequal(operand_set(S).get(), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(), docs::Fullspace_isequal)
        .def("is_bounded", &Fullspace::is_bounded, docs::Fullspace_is_bounded)
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Fullspace::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), docs::Fullspace_enclose_points)
        .def("polytope", &Fullspace::polytope, docs::Fullspace_polytope)
        .def("project_high_dim", &Fullspace::project_high_dim, py::arg("N"), py::arg("proj"),
             docs::Fullspace_project_high_dim)
        // a random set of the whole space
        .def_static("generate_random", &Fullspace::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), docs::Fullspace_generate_random)
        .def("ball_radius", &Fullspace::ball_radius, docs::Fullspace_ball_radius)
        .def("volume", &Fullspace::volume, docs::Fullspace_volume)
        .def("complement", &Fullspace::complement, docs::Fullspace_complement)
        .def("representsa", &Fullspace::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Fullspace_representsa)
        .def(
            "linear_map",
            [](const Fullspace &F, const py::object &M) {
                if (py::isinstance<Interval>(M)) {
                    return object_of(F.linear_map(py::cast<Interval>(M)));
                }
                return object_of(F.linear_map(tensor_of(M, "the matrix")));
            },
            py::arg("M"), docs::Fullspace_linear_map);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
