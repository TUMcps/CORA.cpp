// bind_capsule - the Python binding of capsule
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// A Capsule from Python arguments.
auto aux_from_arrays(const py::object &c, const py::object &g, const py::object &r) {
    const Tensor center = point_of(c, "the center");
    const Tensor generator = g.is_none() ? center.zeros_like() : point_of(g, "the generator");
    if (r.is_none()) {
        return Capsule(center, generator);
    }
    if (is_number(r)) {
        return Capsule(center, generator, py::cast<double>(r));
    }
    // the radius is absent, a number or an array of the batch shape
    return Capsule(center, generator, tensor_of(r, "the radius"));
}

/// Capsule `contains` for Python.
py::object aux_contains(const Capsule &C, const py::object &S, const std::string &method, Tol tol) {
    if (py::isinstance<Capsule>(S)) {
        return py::bool_(C.contains(py::cast<Capsule>(S), method, tol));
    }
    if (py::isinstance<Zonotope>(S)) {
        return py::bool_(C.contains(py::cast<Zonotope>(S), method, tol));
    }
    if (py::isinstance<Interval>(S)) {
        return py::bool_(C.contains(py::cast<Interval>(S), method, tol));
    }
    // containment of points or sets
    return values(C.contains(point_of(S, "the points"), method, tol));
}

/// Capsule `enclose_points` for Python.
auto aux_enclose_points(const py::object &points) {
    return Capsule::enclose_points(point_of(points, "the points"));
}

/// Capsule `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, const std::optional<int64_t> &dimension,
                         const py::object &center, const std::optional<double> &radius) {
    return Capsule::generate_random(rng, dimension, optional_point(center, "center"), radius);
}

/// Capsule `is_intersecting` for Python.
py::object aux_is_intersecting(const Capsule &C, const py::object &S, const std::string &method,
                               Tol tol) {
    if (py::isinstance<Capsule>(S)) {
        return py::bool_(C.is_intersecting(py::cast<Capsule>(S), method, tol));
    }
    return values(C.is_intersecting(point_of(S, "the points"), method, tol));
}

/// Capsule `plus` for Python.
auto aux_plus(const Capsule &C, const py::object &S) {
    if (py::isinstance<Capsule>(S)) {
        return C.plus(py::cast<Capsule>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return C.plus(py::cast<Interval>(S));
    }
    if (py::isinstance<Zonotope>(S)) {
        return C.plus(py::cast<Zonotope>(S));
    }
    return C.plus(point_of(S, "the vector"));
}

/// Capsule `rand_point` for Python.
auto aux_rand_point(const Capsule &C, int64_t num_samples, const std::string &type,
                    std::optional<std::reference_wrapper<cora::Rng>> rng) {
    return matrix(rng ? C.rand_point(num_samples, type, rng->get())
                      : C.rand_point(num_samples, type));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_capsule(py::module_ &m) {
    py::class_<Capsule, ContSet> cls(m, "Capsule", docs::Capsule);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const Interval &>(), py::arg("I"), docs::Capsule_Capsule_Interval)
        .def(py::init<const Zonotope &>(), py::arg("Z"), docs::Capsule_Capsule_Zonotope)
        .def(py::init(&aux_from_arrays), py::arg("c"), py::arg("g") = py::none(),
             py::arg("r") = py::none(), docs::Capsule_Capsule_Tensor_Tensor_Tensor);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "c", [](const Capsule &C) { return matrix(C.c()); }, docs::Capsule_c)
        .def_property_readonly(
            "generator", [](const Capsule &C) { return matrix(C.generator()); },
            docs::Capsule_generator)
        .def_property_readonly(
            "r", [](const Capsule &C) { return values(C.r()); }, docs::Capsule_r)
        .def_property_readonly(
            "empty_mask",
            [](const Capsule &C) { return empty_mask_array(C.empty_mask(), C.r().shape()); },
            "Which members of the batch are empty, a bool array of the batch shape");


    // Conversions ---------------------------------------------------------------------------------

    cls.def("ellipsoid", &Capsule::ellipsoid, py::arg("method") = "exact", docs::Capsule_ellipsoid)
        .def("polytope", &Capsule::polytope, py::arg("method") = "exact", docs::Capsule_polytope)
        .def("zonotope", &Capsule::zonotope, docs::Capsule_zonotope)
        .def("con_poly_zono", &Capsule::con_poly_zono, docs::Capsule_con_poly_zono);


    // Operations ----------------------------------------------------------------------------------

    cls.def(
           "ball_radius", [](const Capsule &C) { return values(C.ball_radius()); },
           docs::Capsule_ball_radius)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Capsule_contains_Tensor_string_Tol)
        .def("convex_hull", &Capsule::convex_hull, py::arg("S"), docs::Capsule_convex_hull)
        .def_static("empty", &Capsule::empty, py::arg("n"), docs::Capsule_empty)
        .def("is_empty", &Capsule::is_empty, docs::Capsule_is_empty)
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    docs::Capsule_enclose_points)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("radius") = py::none(), docs::Capsule_generate_random)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Capsule_is_intersecting_Tensor_string_Tol)
        .def(
            "isequal",
            [](const Capsule &C, const Capsule &S, Tol tol) { return C.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(), docs::Capsule_isequal)
        .def("isnan", &Capsule::isnan, docs::Capsule_isnan)
        .def_static("origin", &Capsule::origin, py::arg("n"), docs::Capsule_origin)
        .def("plus", &aux_plus, py::arg("S"), docs::Capsule_plus_Capsule)
        .def("rand_point", &aux_rand_point, py::arg("num_samples") = 1,
             py::arg("type") = "standard", py::arg("rng") = py::none(),
             docs::Capsule_rand_point_int64t_string_Rng)
        .def("representsa", &Capsule::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Capsule_representsa)
        .def(
            "volume", [](const Capsule &C, const std::string &, int) { return values(C.volume()); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::Capsule_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
