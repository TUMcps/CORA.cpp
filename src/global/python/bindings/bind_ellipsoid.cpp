// bind_ellipsoid - the Python binding of ellipsoid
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
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The measurement model of the method of Liu from a Python dict with the keys V and bar_V.
Ellipsoid::StripMeasurement strip_measurement_of(const py::handle &o) {
    if (!py::isinstance<py::dict>(o)) {
        CORA_FAIL(Error::wrong_value, "intersect_strip: the method 'Liu2016' takes a dict with "
                                      "the matrices V and bar_V as the width");
    }
    const py::dict d = py::cast<py::dict>(o);
    for (const char *key : {"V", "bar_V"}) {
        if (!d.contains(key)) {
            CORA_FAIL(Error::wrong_field_value,
                      std::string("intersect_strip: the model needs the key '") + key + "'");
        }
    }
    return {tensor_of(d["V"], "V"), tensor_of(d["bar_V"], "bar_V")};
}

/// An ellipsoid from a Python value: the ellipsoid itself.
Ellipsoid ellipsoid_of(const py::handle &o) { return py::cast<Ellipsoid>(o); }

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_ellipsoid(py::module_ &m) {
    py::class_<Ellipsoid, ContSet>(m, "Ellipsoid", docs::Ellipsoid)
        .def(py::init<const Interval &, const std::string &>(), py::arg("I"),
             py::arg("method") = "outer", docs::Ellipsoid_Ellipsoid_2)
        .def(py::init<const Zonotope &, const std::string &>(), py::arg("Z"),
             py::arg("method") = "outer:norm_bnd", docs::Ellipsoid_Ellipsoid_2)
        // a shape matrix alone is centered at 0 (an array as tol fails here: the next form)
        .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
             py::arg("method") = "outer", docs::Ellipsoid_Ellipsoid_2)
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", docs::Ellipsoid_Ellipsoid_2)
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), docs::Ellipsoid_Ellipsoid)
        .def(py::init(
                 [](const py::object &Q, Tol tol) { return Ellipsoid(tensor_of(Q, "Q"), tol); }),
             py::arg("Q"), py::arg("tol") = py::none(), docs::Ellipsoid_Ellipsoid_2)
        // the center first, as every set
        .def(py::init([](const py::object &q, const py::object &Q, Tol tol) {
                 return Ellipsoid(point_of(q, "the center"), tensor_of(Q, "Q"), tol);
             }),
             py::arg("q"), py::arg("Q"), py::arg("tol") = py::none(), docs::Ellipsoid_Ellipsoid_3)
        .def_static("empty", &Ellipsoid::empty, py::arg("n"), docs::Ellipsoid_empty)
        .def_static("origin", &Ellipsoid::origin, py::arg("n"), docs::Ellipsoid_origin)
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
            py::arg("is_degenerate") = false, docs::Ellipsoid_generate_random)
        .def(
            "rand_point",
            [](const Ellipsoid &E, int64_t num_samples, const std::string &type,
               std::optional<std::reference_wrapper<cora::Rng>> rng) {
                return matrix(rng ? E.rand_point(num_samples, type, rng->get())
                                  : E.rand_point(num_samples, type));
            },
            py::arg("num_samples") = 1, py::arg("type") = "standard", py::arg("rng") = py::none(),
            docs::Ellipsoid_rand_point)
        // small queries: NaN, semi-axes, volume and equality
        .def("isnan", &Ellipsoid::isnan, docs::Ellipsoid_isnan)
        .def(
            "semi_axes", [](const Ellipsoid &E, int64_t i) { return values(E.semi_axes(i)); },
            py::arg("i") = 1, docs::Ellipsoid_semi_axes)
        .def(
            "ball_radius", [](const Ellipsoid &E) { return values(E.ball_radius()); },
            docs::Ellipsoid_ball_radius)
        // the empty members
        .def("is_empty", &Ellipsoid::is_empty, docs::Ellipsoid_is_empty)
        .def_property_readonly(
            "empty_mask",
            [](const Ellipsoid &E) {
                const Shape q = E.q().shape();
                return empty_mask_array(E.empty_mask(),
                                        Shape(std::vector<int64_t>(q.begin(), q.end() - 1)));
            },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def(
            "volume", [](const Ellipsoid &E) { return values(E.volume()); }, docs::Ellipsoid_volume)
        .def(
            "isequal",
            [](const Ellipsoid &E, const Ellipsoid &S, Tol tol) { return E.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(), docs::Ellipsoid_isequal)
        // the distance of points, the intersection tests and the sums
        .def(
            "distance",
            [](const Ellipsoid &E, const py::object &p) {
                return values(E.distance(point_of(p, "the points")));
            },
            py::arg("p"), docs::Ellipsoid_distance)
        // meeting points or an ellipsoid
        .def(
            "is_intersecting",
            [](const Ellipsoid &E, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Ellipsoid>(S)) {
                    return py::bool_(E.is_intersecting(ellipsoid_of(S), method, tol));
                }
                return values(E.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Ellipsoid_is_intersecting_2)
        // the Minkowski sum
        .def(
            "plus",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) {
                    return E.plus(ellipsoid_of(S), method);
                }
                return E.plus(point_of(S, "the vector"));
            },
            py::arg("S"), py::arg("method") = "outer:halder", docs::Ellipsoid_plus_2)
        // differences and unions
        .def(
            "mink_diff",
            [](const Ellipsoid &E, const py::object &S2, const std::optional<std::string> &) {
                // one algorithm: the method of the base class is accepted and not needed
                if (py::isinstance<Ellipsoid>(S2)) {
                    return E.mink_diff(ellipsoid_of(S2));
                }
                return E.mink_diff(point_of(S2, "the vector"));
            },
            py::arg("S2"), py::arg("method") = py::none(), docs::Ellipsoid_mink_diff)
        .def(
            "unite",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) {
                    return E.unite(ellipsoid_of(S), method);
                }
                return E.unite(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "outer", docs::Ellipsoid_unite)
        .def("convex_hull", &Ellipsoid::convex_hull, py::arg("S"), docs::Ellipsoid_convex_hull)
        // the parallelotope around or inside the ellipsoid
        .def("zonotope", &Ellipsoid::zonotope, py::arg("method") = "outer:box",
             py::arg("number_of_generators") = py::none(), docs::Ellipsoid_zonotope)
        .def_property_readonly(
            "Q", [](const Ellipsoid &E) { return matrix(E.Q()); }, docs::Ellipsoid_Q)
        .def_property_readonly(
            "q", [](const Ellipsoid &E) { return values(E.q()); }, docs::Ellipsoid_q)
        .def_property_readonly("tol", &Ellipsoid::tol, docs::Ellipsoid_tol)
        .def("is_bounded", &Ellipsoid::is_bounded, docs::Ellipsoid_is_bounded)
        .def("is_full_dim", &Ellipsoid::is_full_dim, py::arg("tol") = py::none(),
             docs::Ellipsoid_is_full_dim)
        .def(
            "generators", [](const Ellipsoid &E) { return matrix(E.generators()); },
            docs::Ellipsoid_generators)
        // the generators and the norm of the ellipsoid
        .def(
            "ellipsoid_norm",
            [](const Ellipsoid &E, const py::object &p) {
                return values(E.ellipsoid_norm(point_of(p, "p")));
            },
            py::arg("p"), docs::Ellipsoid_ellipsoid_norm)
        .def("is_bigger", &Ellipsoid::is_bigger, py::arg("E2"), docs::Ellipsoid_is_bigger)
        .def(
            "is_bad_dir",
            [](const Ellipsoid &E, const Ellipsoid &E2, const py::object &L) {
                return E.is_bad_dir(E2, tensor_of(L, "L"));
            },
            py::arg("E2"), py::arg("L"), docs::Ellipsoid_is_bad_dir)
        .def_static(
            "enclose_points",
            [](const py::object &points, const std::string &method) {
                // an ellipsoid around points
                return Ellipsoid::enclose_points(point_of(points, "the points"), method);
            },
            py::arg("points"), py::arg("method") = "cov", docs::Ellipsoid_enclose_points)
        .def(
            "intersect_strip",
            [](const Ellipsoid &E, const py::object &C, const py::object &phi, const py::object &y,
               double sigma_sq_prev, const std::optional<std::string> &method) {
                const bool liu = py::isinstance<py::dict>(phi);
                if (method && *method != (liu ? "Liu2016" : "Gollamudi1996")) {
                    CORA_FAIL(Error::wrong_value,
                              "intersect_strip: the method '" + *method +
                                  "' does not go with this width (a number: 'Gollamudi1996', "
                                  "a dict of V and bar_V: 'Liu2016')");
                }
                const Tensor Ct = tensor_of(C, "C"), yt = point_of(y, "y");
                const auto result =
                    liu ? E.intersect_strip(Ct, strip_measurement_of(phi), yt, sigma_sq_prev)
                        : E.intersect_strip(Ct, py::cast<double>(phi), yt, sigma_sq_prev);
                // the strip intersection returns the ellipsoid and its sigma
                return py::make_tuple(result.first, result.second);
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("sigma_sq_prev") = 0.0,
            py::arg("method") = py::none(), docs::Ellipsoid_intersect_strip)
        .def(
            "intersect",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) {
                    return E.intersect(ellipsoid_of(S), method);
                }
                return E.intersect(point_of(S, "the point"));
            },
            py::arg("S"), py::arg("method") = "outer", docs::Ellipsoid_intersect_2)
        .def(
            "cart_prod",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) {
                    return E.cart_prod(ellipsoid_of(S), method);
                }
                // Cartesian product with an ellipsoid or a point
                return E.cart_prod(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "outer", docs::Ellipsoid_cart_prod)
        .def(
            "contains",
            [](const Ellipsoid &E, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S)) {
                    return py::bool_(E.contains(py::cast<Zonotope>(S), method, tol));
                }
                // the next step of the same case
                if (py::isinstance<Interval>(S)) {
                    return py::bool_(E.contains(py::cast<Interval>(S), method, tol));
                }
                if (py::isinstance<Ellipsoid>(S)) {
                    return py::bool_(E.contains(ellipsoid_of(S), method, tol));
                }
                return values(E.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Ellipsoid_contains)
        // the ellipsoid enclosing an ellipsoid or a set
        .def(
            "enclose",
            [](const Ellipsoid &E, const ContSet &S2) {
                // enclose with an ellipsoid or a set
                if (S2.class_id() == ClassId::ellipsoid) {
                    return object_of(Set(E.enclose(static_cast<const Ellipsoid &>(S2))));
                }
                return object_of(static_cast<const ContSet &>(E).enclose(S2));
            },
            py::arg("S2"), docs::Ellipsoid_enclose)
        .def(
            "enclose",
            [](const Ellipsoid &E, const py::object &M, const Ellipsoid &Eplus) {
                return E.enclose(tensor_of(M, "the matrix"), Eplus);
            },
            py::arg("M"), py::arg("Eplus"), docs::Ellipsoid_enclose_2);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
