// bind_fullspace - the Python binding of fullspace
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Fullspace `contains` for Python.
py::object aux_contains(const Fullspace &F, const py::object &S, const std::string &method,
                        Tol tol) {
    if (py::isinstance<ContSet>(S)) {
        return py::bool_(F.contains(operand_set(S).get(), method, tol));
    }
    return values(F.contains(point_of(S, "the points"), method, tol));
}

/// Fullspace `enclose_points` for Python.
auto aux_enclose_points(const py::object &points) {
    return Fullspace::enclose_points(point_of(points, "the points"));
}

/// Fullspace `intersect` for Python.
auto aux_intersect(const Fullspace &F, const py::object &S) {
    return object_of(F.intersect(set_of(S)));
}

/// Fullspace `is_intersecting` for Python.
auto aux_is_intersecting(const Fullspace &F, const py::object &S, const std::string &method,
                         Tol tol) {
    // the whole space meets every set unless it is empty
    return F.is_intersecting(operand_set(S).get(), method, tol);
}

/// Fullspace `isequal` for Python.
auto aux_isequal(const Fullspace &F, const py::object &S, Tol tol) {
    return F.isequal(operand_set(S).get(), tol);
}

/// Fullspace `linear_map` for Python.
auto aux_linear_map(const Fullspace &F, const py::object &M) {
    if (py::isinstance<Interval>(M)) {
        return object_of(F.linear_map(py::cast<Interval>(M)));
    }
    return object_of(F.linear_map(tensor_of(M, "the matrix")));
}

/// Fullspace `plus` for Python.
auto aux_plus(const Fullspace &F, const py::object &S) {
    // the sum with the whole space
    return object_of(F.plus(operand_set(S).get()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_fullspace(py::module_ &m) {
    py::class_<Fullspace, ContSet> cls(m, "Fullspace", docs::Fullspace);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<int64_t>(), py::arg("n"), docs::Fullspace_Fullspace);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("polytope", &Fullspace::polytope, docs::Fullspace_polytope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("ball_radius", &Fullspace::ball_radius, docs::Fullspace_ball_radius)
        .def("box", &Fullspace::box, docs::Fullspace_box)
        .def("complement", &Fullspace::complement, docs::Fullspace_complement)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Fullspace_contains_ContSet_string_Tol)
        .def(
            "convex_hull",
            [](const Fullspace &F, const py::object &S) { return F.convex_hull(set_of(S).get()); },
            py::arg("S"), docs::Fullspace_convex_hull)
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    docs::Fullspace_enclose_points)
        .def_static("generate_random", &Fullspace::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), docs::Fullspace_generate_random)
        .def_static("inf", &Fullspace::inf, py::arg("n"), docs::Fullspace_inf)
        .def("intersect", &aux_intersect, py::arg("S"), docs::Fullspace_intersect)
        .def("is_bounded", &Fullspace::is_bounded, docs::Fullspace_is_bounded)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Fullspace_is_intersecting_ContSet_string_Tol)
        .def("isequal", &aux_isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Fullspace_isequal)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::Fullspace_linear_map_Tensor)
        .def("plus", &aux_plus, py::arg("S"), docs::Fullspace_plus)
        .def("project_high_dim", &Fullspace::project_high_dim, py::arg("N"), py::arg("proj"),
             docs::Fullspace_project_high_dim)
        .def("representsa", &Fullspace::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Fullspace_representsa)
        .def(
            "volume", [](const Fullspace &S, const std::string &, int) { return S.volume(); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::Fullspace_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
