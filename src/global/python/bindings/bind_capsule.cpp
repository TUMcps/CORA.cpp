// bind_capsule - the Python binding of capsule
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_capsule(py::module_ &m) {
    py::class_<Capsule, ContSet>(m, "Capsule", docs::Capsule)
        .def(py::init<const Interval &>(), py::arg("I"), docs::Capsule_Capsule_5)
        .def(py::init<const Zonotope &>(), py::arg("Z"), docs::Capsule_Capsule_6)
        .def(py::init([](const py::object &c, const py::object &g, const py::object &r) {
                 const Tensor center = point_of(c, "the center");
                 const Tensor generator =
                     g.is_none() ? center.zeros_like() : point_of(g, "the generator");
                 if (r.is_none()) {
                     return Capsule(center, generator);
                 }
                 if (is_number(r)) {
                     return Capsule(center, generator, py::cast<double>(r));
                 }
                 // the radius is absent, a number or an array of the batch shape
                 return Capsule(center, generator, tensor_of(r, "the radius"));
             }),
             py::arg("c"), py::arg("g") = py::none(), py::arg("r") = py::none(),
             docs::Capsule_Capsule_3)
        .def_static("empty", &Capsule::empty, py::arg("n"), docs::Capsule_empty)
        .def_static("origin", &Capsule::origin, py::arg("n"), docs::Capsule_origin)
        // a random capsule
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const std::optional<double> &radius) {
                return Capsule::generate_random(rng, dimension, optional_point(center, "center"),
                                                radius);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("radius") = py::none(), docs::Capsule_generate_random)
        .def(
            "rand_point",
            [](const Capsule &C, int64_t num_samples, const std::string &type,
               std::optional<std::reference_wrapper<cora::Rng>> rng) {
                return matrix(rng ? C.rand_point(num_samples, type, rng->get())
                                  : C.rand_point(num_samples, type));
            },
            py::arg("num_samples") = 1, py::arg("type") = "standard", py::arg("rng") = py::none(),
            docs::Capsule_rand_point)
        // small queries: NaN, radius, volume and the type
        .def("isnan", &Capsule::isnan, docs::Capsule_isnan)
        .def(
            "ball_radius", [](const Capsule &C) { return values(C.ball_radius()); },
            docs::Capsule_ball_radius)
        // the volume and the type
        .def(
            "volume", [](const Capsule &C) { return values(C.volume()); }, docs::Capsule_volume)
        .def("representsa", &Capsule::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Capsule_representsa)
        .def(
            "plus",
            [](const Capsule &C, const py::object &S) {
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
            },
            py::arg("S"), docs::Capsule_plus)
        // conversions
        .def("zonotope", &Capsule::zonotope, docs::Capsule_zonotope)
        .def("ellipsoid", &Capsule::ellipsoid, py::arg("method") = "exact", docs::Capsule_ellipsoid)
        .def("polytope", &Capsule::polytope, py::arg("method") = "exact", docs::Capsule_polytope)
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Capsule::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), docs::Capsule_enclose_points)
        .def_property_readonly(
            "c", [](const Capsule &C) { return matrix(C.c()); }, docs::Capsule_c)
        // the stored center, generator and radius of the capsule
        .def_property_readonly(
            "generator", [](const Capsule &C) { return matrix(C.generator()); },
            docs::Capsule_generator)
        .def_property_readonly(
            "r", [](const Capsule &C) { return values(C.r()); }, docs::Capsule_r)
        // the empty members
        .def("is_empty", &Capsule::is_empty, docs::Capsule_is_empty)
        .def_property_readonly(
            "empty_mask",
            [](const Capsule &C) { return empty_mask_array(C.empty_mask(), C.r().shape()); },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def(
            "isequal",
            [](const Capsule &C, const Capsule &S, Tol tol) { return C.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(),
            // the next step of the same case
            docs::Capsule_isequal)
        .def(
            "contains",
            [](const Capsule &C, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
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
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Capsule_contains_2)
        .def(
            "is_intersecting",
            [](const Capsule &C, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Capsule>(S)) {
                    return py::bool_(C.is_intersecting(py::cast<Capsule>(S), method, tol));
                }
                return values(C.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Capsule_is_intersecting_2)
        .def("convex_hull", &Capsule::convex_hull, py::arg("S"), docs::Capsule_convex_hull);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
