// bind_ellipsoid - the Python binding of ellipsoid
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The measurement model of the method of Liu from a Python dict with the keys V and bar_V.
Ellipsoid::StripMeasurement strip_measurement_of(const py::handle &o) {
    if (!py::isinstance<py::dict>(o))
        CORA_FAIL(Error::wrong_value, "intersect_strip: the method 'Liu2016' takes a dict with "
                                      "the matrices V and bar_V as the width");
    const py::dict d = py::cast<py::dict>(o);
    for (const char *key : {"V", "bar_V"})
        if (!d.contains(key))
            CORA_FAIL(Error::wrong_field_value,
                      std::string("intersect_strip: the model needs the key '") + key + "'");
    return {tensor_of(d["V"], "V"), tensor_of(d["bar_V"], "bar_V")};
}

/// An ellipsoid from a Python value: the ellipsoid itself.
Ellipsoid ellipsoid_of(const py::handle &o) { return py::cast<Ellipsoid>(o); }

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_ellipsoid(py::module_ &m) {
    py::class_<Ellipsoid, ContSet>(m, "Ellipsoid",
                                   "The ellipsoid {x : (x - q)' Q^+ (x - q) <= 1} of the shape "
                                   "matrix Q and the center q.")
        .def(py::init<const Interval &, const std::string &>(), py::arg("I"),
             py::arg("method") = "outer", "An ellipsoid that holds a box; method 'outer'")
        .def(py::init<const Zonotope &, const std::string &>(), py::arg("Z"),
             py::arg("method") = "outer:norm_bnd",
             "An ellipsoid that holds a zonotope of n independent generators")
        // a shape matrix alone is centered at 0 (an array as tol fails here: the next form)
        .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
             py::arg("method") = "outer", "An ellipsoid that holds (or lies in) a polytope")
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", "An ellipsoid that holds a capsule")
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), "Not supported, see the message")
        .def(py::init(
                 [](const py::object &Q, Tol tol) { return Ellipsoid(tensor_of(Q, "Q"), tol); }),
             py::arg("Q"), py::arg("tol") = py::none(), "shape matrix Q (..., n, n) around 0")
        // the center first, as every set
        .def(py::init([](const py::object &q, const py::object &Q, Tol tol) {
                 return Ellipsoid(point_of(q, "the center"), tensor_of(Q, "Q"), tol);
             }),
             py::arg("q"), py::arg("Q"), py::arg("tol") = py::none(),
             "center q (..., n) and shape matrix Q (..., n, n); tol bounds the asymmetry and the "
             "negative eigenvalues of Q")
        .def_static("empty", &Ellipsoid::empty, py::arg("n"), "The empty ellipsoid of n dimensions")
        .def_static("origin", &Ellipsoid::origin, py::arg("n"),
                    "The ellipsoid that is the origin of R^n")
        // a random ellipsoid
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               bool is_degenerate) {
                return Ellipsoid::generate_random(
                    rng, dimension,
                    center.is_none() ? std::nullopt
                                     : std::optional<Tensor>(point_of(center, "center")),
                    is_degenerate);
            },
            // the next step of the same case
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("is_degenerate") = false,
            "A random ellipsoid: the dimension (default that of center, else random in 1..30), "
            "whether Q is singular, and the center")
        .def(
            "rand_point",
            [](const Ellipsoid &E, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(E.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard', 'uniform' or 'extreme'")
        // small queries: NaN, semi-axes, volume and equality
        .def("isnan", &Ellipsoid::isnan, "Whether the ellipsoid holds NaN: always False")
        .def(
            "semi_axes", [](const Ellipsoid &E, int64_t i) { return values(E.semi_axes(i)); },
            py::arg("i") = 1, "The semi-axes (..., i): the roots of the i largest eigenvalues of Q")
        .def(
            "ball_radius", [](const Ellipsoid &E) { return values(E.ball_radius()); },
            "The radius of the ball around the center that holds the ellipsoid (...)")
        // the empty members
        .def("is_empty", &Ellipsoid::is_empty, "Whether the ellipsoid is empty")
        .def_property_readonly(
            "empty_mask",
            [](const Ellipsoid &E) {
                const Shape q = E.q().shape();
                return empty_mask_array(E.empty_mask(),
                                        Shape(std::vector<int64_t>(q.begin(), q.end() - 1)));
            },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def(
            "volume", [](const Ellipsoid &E) { return values(E.volume()); }, "The volume (...)")
        .def(
            "isequal",
            [](const Ellipsoid &E, const Ellipsoid &S, Tol tol) { return E.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether the ellipsoids are equal up to tol, or both empty")
        // the distance of points, the intersection tests and the sums
        .def(
            "distance",
            [](const Ellipsoid &E, const py::object &p) {
                return values(E.distance(point_of(p, "the points")));
            },
            py::arg("p"), "(x - q)' Q^-1 (x - q) - 1 for the points p (..., n): negative inside")
        // meeting points or an ellipsoid
        .def(
            "is_intersecting",
            [](const Ellipsoid &E, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Ellipsoid>(S))
                    return py::bool_(E.is_intersecting(ellipsoid_of(S), method, tol));
                return values(E.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the ellipsoid meets an ellipsoid (one a point) or contains the points (..., "
            "n)")
        // the Minkowski sum
        .def(
            "plus",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.plus(ellipsoid_of(S), method);
                return E.plus(point_of(S, "the vector"));
            },
            py::arg("S"), py::arg("method") = "outer:halder",
            "The Minkowski sum with a vector or an ellipsoid (the enclosure of Halder)")
        // differences and unions
        .def(
            "mink_diff",
            [](const Ellipsoid &E, const py::object &S2, const std::optional<std::string> &) {
                // one algorithm: the method of the base class is accepted and not needed
                if (py::isinstance<Ellipsoid>(S2)) return E.mink_diff(ellipsoid_of(S2));
                return E.mink_diff(point_of(S2, "the vector"));
            },
            py::arg("S2"), py::arg("method") = py::none(),
            "The Minkowski difference with a vector or an ellipsoid")
        .def(
            "unite",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.unite(ellipsoid_of(S), method);
                return E.unite(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "outer",
            "An ellipsoid that holds the union with an ellipsoid or a point")
        .def("convex_hull", &Ellipsoid::convex_hull, py::arg("S"),
             "An ellipsoid that holds the convex hull with S")
        // the parallelotope around or inside the ellipsoid
        .def("zonotope", &Ellipsoid::zonotope, py::arg("method") = "outer:box",
             py::arg("number_of_generators") = py::none(),
             "A zonotope that holds ('outer:box') or lies in ('inner:box') the ellipsoid")
        .def_property_readonly(
            "Q", [](const Ellipsoid &E) { return matrix(E.Q()); }, "The shape matrix Q (..., n, n)")
        .def_property_readonly(
            "q", [](const Ellipsoid &E) { return values(E.q()); }, "The center q (..., n)")
        .def_property_readonly("tol", &Ellipsoid::tol, "The tolerance of the object")
        .def("is_bounded", &Ellipsoid::is_bounded, "Always true")
        .def("is_full_dim", &Ellipsoid::is_full_dim, py::arg("tol") = py::none(),
             "Whether the shape matrix has full rank; tol replaces the tolerance of the object")
        .def(
            "generators", [](const Ellipsoid &E) { return matrix(E.generators()); },
            "The generators (..., n, n), one per row, with G' G = Q")
        // the generators and the norm of the ellipsoid
        .def(
            "ellipsoid_norm",
            [](const Ellipsoid &E, const py::object &p) {
                return values(E.ellipsoid_norm(point_of(p, "p")));
            },
            py::arg("p"), "The norm of p whose unit ball is the ellipsoid shifted to the origin")
        .def("is_bigger", &Ellipsoid::is_bigger, py::arg("E2"), "Whether E2 - q2 lies in E - q")
        .def(
            "is_bad_dir",
            [](const Ellipsoid &E, const Ellipsoid &E2, const py::object &L) {
                return E.is_bad_dir(E2, tensor_of(L, "L"));
            },
            py::arg("E2"), py::arg("L"),
            "For every row of L (k, n) whether it is a bad direction of the Minkowski difference")
        .def_static(
            "enclose_points",
            [](const py::object &points, const std::string &method) {
                // an ellipsoid around points
                return Ellipsoid::enclose_points(point_of(points, "the points"), method);
            },
            py::arg("points"), py::arg("method") = "cov",
            "An ellipsoid that contains the points (p, n), one per row; method 'cov'")
        .def(
            "intersect_strip",
            [](const Ellipsoid &E, const py::object &C, const py::object &phi, const py::object &y,
               double sigma_sq_prev, const std::optional<std::string> &method) {
                const bool liu = py::isinstance<py::dict>(phi);
                if (method && *method != (liu ? "Liu2016" : "Gollamudi1996"))
                    CORA_FAIL(Error::wrong_value,
                              "intersect_strip: the method '" + *method +
                                  "' does not go with this width (a number: 'Gollamudi1996', "
                                  "a dict of V and bar_V: 'Liu2016')");
                const Tensor Ct = tensor_of(C, "C"), yt = point_of(y, "y");
                const auto result =
                    liu ? E.intersect_strip(Ct, strip_measurement_of(phi), yt, sigma_sq_prev)
                        : E.intersect_strip(Ct, py::cast<double>(phi), yt, sigma_sq_prev);
                // the strip intersection returns the ellipsoid and its sigma
                return py::make_tuple(result.first, result.second);
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("sigma_sq_prev") = 0.0,
            py::arg("method") = py::none(),
            "(E2, sigma_sq): an ellipsoid with the intersection with the strip |C x - y| <= phi "
            "(method 'Gollamudi1996', a number phi) or the measurement model {V, bar_V} "
            "(method 'Liu2016')")
        .def(
            "intersect",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.intersect(ellipsoid_of(S), method);
                return E.intersect(point_of(S, "the point"));
            },
            py::arg("S"), py::arg("method") = "outer",
            "The intersection with an ellipsoid or a point (an ellipsoid with Q = 0 or empty)")
        .def(
            "cart_prod",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.cart_prod(ellipsoid_of(S), method);
                // Cartesian product with an ellipsoid or a point
                return E.cart_prod(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "outer",
            "The Cartesian product with an ellipsoid (of the bounding boxes) or a point (exact)")
        .def(
            "contains",
            [](const Ellipsoid &E, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(E.contains(py::cast<Zonotope>(S), method, tol));
                // the next step of the same case
                if (py::isinstance<Interval>(S))
                    return py::bool_(E.contains(py::cast<Interval>(S), method, tol));
                if (py::isinstance<Ellipsoid>(S))
                    return py::bool_(E.contains(ellipsoid_of(S), method, tol));
                return values(E.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the ellipsoid contains the points (..., n), a zonotope, a box or an ellipsoid")
        // the ellipsoid enclosing an ellipsoid or a set
        .def(
            "enclose",
            [](const Ellipsoid &E, const ContSet &S2) {
                // enclose with an ellipsoid or a set
                if (S2.class_id() == ClassId::ellipsoid)
                    return object_of(Set(E.enclose(static_cast<const Ellipsoid &>(S2))));
                return object_of(static_cast<const ContSet &>(E).enclose(S2));
            },
            py::arg("S2"), "The outer union of E and S2; needs an SDP solver")
        .def(
            "enclose",
            [](const Ellipsoid &E, const py::object &M, const Ellipsoid &Eplus) {
                return E.enclose(tensor_of(M, "the matrix"), Eplus);
            },
            py::arg("M"), py::arg("Eplus"),
            "The outer union of E and M Eplus (CORA's code); needs an SDP solver");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
