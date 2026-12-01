// bind_capsule - the Python binding of capsule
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

void bind_capsule(py::module_ &m) {
    py::class_<Capsule, ContSet>(m, "Capsule",
                                 "The capsule: the points within r of the segment c - g .. c + g.")
        .def(py::init<const Interval &>(), py::arg("I"), "A capsule that holds a box")
        .def(py::init<const Zonotope &>(), py::arg("Z"), "A capsule that holds a zonotope")
        .def(py::init([](const py::object &c, const py::object &g, const py::object &r) {
                 const Tensor center = point_of(c, "the center");
                 const Tensor generator =
                     g.is_none() ? center.zeros_like() : point_of(g, "the generator");
                 if (r.is_none()) return Capsule(center, generator);
                 if (is_number(r)) return Capsule(center, generator, py::cast<double>(r));
                 // the radius is absent, a number or an array of the batch shape
                 return Capsule(center, generator, tensor_of(r, "the radius"));
             }),
             py::arg("c"), py::arg("g") = py::none(), py::arg("r") = py::none(),
             "center c (..., n), generator g (..., n; default 0) and radius r (default 0)")
        .def_static("empty", &Capsule::empty, py::arg("n"),
                    "The empty capsule of n dimensions, flagged in empty_mask")
        .def_static("origin", &Capsule::origin, py::arg("n"),
                    "The capsule that is the origin of R^n")
        // a random capsule
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const std::optional<double> &radius) {
                return Capsule::generate_random(rng, dimension, optional_point(center, "center"),
                                                radius);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("radius") = py::none(),
            "A random capsule: the dimension (default that of center, else random in 1..10), the "
            "center and the radius (default random in [0, 5])")
        .def(
            "rand_point",
            [](const Capsule &C, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(C.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (..., N, n); type 'standard' or 'extreme'")
        // small queries: NaN, radius, volume and the type
        .def("isnan", &Capsule::isnan, "Whether the capsule holds NaN: always False")
        .def(
            "ball_radius", [](const Capsule &C) { return values(C.ball_radius()); },
            "The radius of a ball around the center that holds the capsule: |g| + r")
        // the volume and the type
        .def(
            "volume", [](const Capsule &C) { return values(C.volume()); }, "The volume")
        .def("representsa", &Capsule::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the capsule is also a set of the CORA type ('point', 'zonotope', ...)")
        .def(
            "plus",
            [](const Capsule &C, const py::object &S) {
                if (py::isinstance<Capsule>(S)) return C.plus(py::cast<Capsule>(S));
                if (py::isinstance<Interval>(S)) return C.plus(py::cast<Interval>(S));
                if (py::isinstance<Zonotope>(S)) return C.plus(py::cast<Zonotope>(S));
                return C.plus(point_of(S, "the vector"));
            },
            py::arg("S"), "The Minkowski sum with a capsule, a box, a zonotope or a vector")
        // conversions
        .def("zonotope", &Capsule::zonotope, "A zonotope that holds the capsule")
        .def("ellipsoid", &Capsule::ellipsoid, py::arg("method") = "exact",
             "The ellipsoid of a capsule without generator")
        .def("polytope", &Capsule::polytope, py::arg("method") = "exact",
             "The polytope of the capsule: exact for a segment, 'outer' for the rest")
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Capsule::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"),
            "A capsule that contains the points (..., N, n): mean, farthest point, largest "
            "distance from the axis")
        .def_property_readonly(
            "c", [](const Capsule &C) { return matrix(C.c()); }, "The stored center c (..., n)")
        // the stored center, generator and radius of the capsule
        .def_property_readonly(
            "generator", [](const Capsule &C) { return matrix(C.generator()); },
            "The generator g (..., n)")
        .def_property_readonly(
            "r", [](const Capsule &C) { return values(C.r()); },
            "The radius r (...); is_empty() tells the empty capsule")
        // the empty members
        .def("is_empty", &Capsule::is_empty,
             "Whether the capsule is empty (of a batch: every member)")
        .def_property_readonly(
            "empty_mask",
            [](const Capsule &C) { return empty_mask_array(C.empty_mask(), C.r().shape()); },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def(
            "isequal",
            [](const Capsule &C, const Capsule &S, Tol tol) { return C.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(),
            // the next step of the same case
            "Whether the capsules are equal up to tol, or both empty")
        .def(
            "contains",
            [](const Capsule &C, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Capsule>(S))
                    return py::bool_(C.contains(py::cast<Capsule>(S), method, tol));
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(C.contains(py::cast<Zonotope>(S), method, tol));
                if (py::isinstance<Interval>(S))
                    return py::bool_(C.contains(py::cast<Interval>(S), method, tol));
                // containment of points or sets
                return values(C.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the capsule contains the points (N, n), a capsule, a zonotope or a box")
        .def(
            "is_intersecting",
            [](const Capsule &C, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Capsule>(S))
                    return py::bool_(C.is_intersecting(py::cast<Capsule>(S), method, tol));
                return values(C.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the capsule meets a capsule or contains the points (N, n), up to tol")
        .def("convex_hull", &Capsule::convex_hull, py::arg("S"),
             "A capsule that encloses the capsule and S");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
