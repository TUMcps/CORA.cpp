// bind_ellipsoid - the Python binding of ellipsoid
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/ellipsoid/methods.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bind_methods.h"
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
        CORA_FAIL(Error::wrong_value, "the method 'Liu2016' takes a dict with "
                                      "the matrices V and bar_V as the width");
    }
    const py::dict d = py::cast<py::dict>(o);
    for (const char *key : {"V", "bar_V"}) {
        if (!d.contains(key)) {
            CORA_FAIL(Error::wrong_field_value,
                      std::string("the model needs the key '") + key + "'");
        }
    }
    return {tensor_of(d["V"], "V"), tensor_of(d["bar_V"], "bar_V")};
}

/// An ellipsoid from a Python value: the ellipsoid itself.
Ellipsoid ellipsoid_of(const py::handle &o) { return py::cast<Ellipsoid>(o); }

/// A Ellipsoid from Python arguments.
auto aux_from_matrix(const py::object &Q, Tol tol) {
    return Ellipsoid(given(tensor_of(Q, "Q"), "Q"), tol);
}

/// A Ellipsoid from Python arguments.
auto aux_from_center_matrix(const py::object &q, const py::object &Q, Tol tol) {
    return Ellipsoid(given(point_of(q, "the center"), "the center"), given(tensor_of(Q, "Q"), "Q"),
                     tol);
}

/// Ellipsoid `empty_mask` for Python.
auto aux_empty_mask(const Ellipsoid &E) {
    const Shape q = E.q().shape();
    return empty_mask_array(E.empty_mask(), Shape(std::vector<int64_t>(q.begin(), q.end() - 1)));
}

/// Ellipsoid `boundary` for Python: the points and the directions.
auto aux_boundary(const Ellipsoid &E, int64_t N) {
    const auto [Y, L] = E.boundary(N);
    return py::make_tuple(matrix(Y), matrix(L));
}

/// Ellipsoid `cart_prod` for Python.
auto aux_cart_prod(const Ellipsoid &E, const py::object &S, const std::string &method) {
    if (py::isinstance<Ellipsoid>(S)) {
        return E.cart_prod(ellipsoid_of(S), method);
    }
    // Cartesian product with an ellipsoid or a point
    return E.cart_prod(point_of(S, "the point"), method);
}

/// Ellipsoid `contains` for Python.
py::object aux_contains(const Ellipsoid &E, const py::object &S, const std::string &method,
                        Tol tol) {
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
}

/// Ellipsoid `distance` for Python.
py::object aux_distance(const Ellipsoid &E, const py::object &S) {
    if (py::isinstance<Ellipsoid>(S)) {
        return py::float_(E.distance(ellipsoid_of(S)));
    }
    if (py::isinstance<Polytope>(S)) {
        return py::float_(E.distance(py::cast<Polytope>(S)));
    }
    return values(E.distance(point_of(S, "the points")));
}

/// Ellipsoid `ellipsoid_norm` for Python.
auto aux_ellipsoid_norm(const Ellipsoid &E, const py::object &p) {
    return values(E.ellipsoid_norm(point_of(p, "p")));
}

/// Ellipsoid `enclose` for Python.
auto aux_enclose(const Ellipsoid &E, const ContSet &S2) {
    // enclose with an ellipsoid or a set
    if (S2.class_id() == ClassId::ellipsoid) {
        return object_of(Set(E.enclose(static_cast<const Ellipsoid &>(S2))));
    }
    return object_of(static_cast<const ContSet &>(E).enclose(S2));
}

/// Ellipsoid `enclose` for Python.
auto aux_enclose_map(const Ellipsoid &E, const py::object &M, const Ellipsoid &Eplus) {
    return E.enclose(tensor_of(M, "the matrix"), Eplus);
}

/// Ellipsoid `enclose_points` for Python.
auto aux_enclose_points(const py::object &points, const std::string &method) {
    // an ellipsoid around points
    return Ellipsoid::enclose_points(point_of(points, "the points"), method);
}

/// Ellipsoid `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, const std::optional<int64_t> &dimension,
                         const py::object &center, bool is_degenerate) {
    return Ellipsoid::generate_random(
        rng, dimension,
        center.is_none() ? std::nullopt : std::optional<Tensor>(point_of(center, "center")),
        is_degenerate);
}

/// The ellipsoids of a Python list; a polytope enters as the ellipsoid around it, else a point.
std::vector<Ellipsoid> ellipsoids_of(const py::list &list) {
    std::vector<Ellipsoid> out;
    for (const py::handle &S : list) {
        if (py::isinstance<Ellipsoid>(S)) {
            out.push_back(ellipsoid_of(S));
        } else if (py::isinstance<Polytope>(S)) {
            out.emplace_back(py::cast<Polytope>(S));
        } else {
            const Tensor p = point_of(py::reinterpret_borrow<py::object>(S), "the point");
            out.emplace_back(p, p.zeros_like({p.shape().back(), p.shape().back()}));
        }
    }
    return out;
}

/// Whether the Python value is a list that starts with a set, not the coordinates of a point.
bool is_list_of_sets(const py::object &S) {
    return py::isinstance<py::list>(S) && py::len(S) > 0 && py::isinstance<ContSet>(py::list(S)[0]);
}

/// Ellipsoid `intersect` for Python.
auto aux_intersect(const Ellipsoid &E, const py::object &S, const std::string &method) {
    if (is_list_of_sets(S)) {
        return E.intersect(ellipsoids_of(S), method);
    }
    if (py::isinstance<Ellipsoid>(S)) {
        return E.intersect(ellipsoid_of(S), method);
    }
    if (py::isinstance<Polytope>(S)) {
        return E.intersect(py::cast<Polytope>(S), method);
    }
    return E.intersect(point_of(S, "the point"));
}

/// Ellipsoid `intersect_strip` for Python.
auto aux_intersect_strip(const Ellipsoid &E, const py::object &C, const py::object &phi,
                         const py::object &y, std::optional<double> sigma_sq_prev,
                         const std::optional<std::string> &method) {
    const bool liu = py::isinstance<py::dict>(phi);
    if (method && *method != (liu ? "Liu2016" : "Gollamudi1996")) {
        CORA_FAIL(Error::wrong_value,
                  "the method '" + *method +
                      "' does not go with this width (a number: 'Gollamudi1996', "
                      "a dict of V and bar_V: 'Liu2016')");
    }
    const Tensor Ct = tensor_of(C, "C"), yt = point_of(y, "y");
    // the level of an ellipsoid as it stands is 1 for Liu; Gollamudi only chooses its weight by it
    const double level = sigma_sq_prev.value_or(liu ? 1.0 : 0.0);
    const auto result = liu ? E.intersect_strip(Ct, strip_measurement_of(phi), yt, level)
                            : E.intersect_strip(Ct, py::cast<double>(phi), yt, level);
    // the strip intersection returns the ellipsoid and its sigma
    return py::make_tuple(result.first, result.second);
}

/// Ellipsoid `is_bad_dir` for Python.
auto aux_is_bad_dir(const Ellipsoid &E, const Ellipsoid &E2, const py::object &L) {
    return E.is_bad_dir(E2, tensor_of(L, "L"));
}

/// Ellipsoid `is_intersecting` for Python.
py::object aux_is_intersecting(const Ellipsoid &E, const py::object &S, const std::string &method,
                               Tol tol) {
    if (py::isinstance<Ellipsoid>(S)) {
        return py::bool_(E.is_intersecting(ellipsoid_of(S), method, tol));
    }
    return values(E.is_intersecting(point_of(S, "the points"), method, tol));
}

/// Ellipsoid `mink_diff` for Python.
auto aux_mink_diff(const Ellipsoid &E, const py::object &S2,
                   const std::optional<std::string> &method, const py::object &L) {
    if (py::isinstance<Ellipsoid>(S2)) {
        return E.mink_diff(ellipsoid_of(S2), method.value_or("outer"),
                           L.is_none() ? Tensor() : tensor_of(L, "L"));
    }
    return E.mink_diff(point_of(S2, "the vector"));
}

/// Ellipsoid `lmink_diff` for Python.
auto aux_lmink_diff(const Ellipsoid &E, const Ellipsoid &S2, const py::object &L,
                    const std::string &method) {
    return E.lmink_diff(S2, tensor_of(L, "L"), method);
}

/// Ellipsoid `lplus` for Python.
auto aux_lplus(const std::vector<Ellipsoid> &list, const py::object &L, const std::string &method) {
    return Ellipsoid::lplus(list, tensor_of(L, "L"), method);
}

/// Ellipsoid `plus` for Python.
auto aux_plus(const Ellipsoid &E, const py::object &S, const std::string &method,
              const py::object &L) {
    if (is_list_of_sets(S)) {
        return E.plus(ellipsoids_of(S), method, L.is_none() ? Tensor() : tensor_of(L, "L"));
    }
    if (py::isinstance<Ellipsoid>(S)) {
        return E.plus(ellipsoid_of(S), method, L.is_none() ? Tensor() : tensor_of(L, "L"));
    }
    return E.plus(point_of(S, "the vector"));
}

/// Ellipsoid `unite` for Python.
auto aux_unite(const Ellipsoid &E, const py::object &S, const std::string &method) {
    if (is_list_of_sets(S)) {
        return E.unite(ellipsoids_of(S), method);
    }
    if (py::isinstance<Polytope>(S)) {
        return E.unite(py::cast<Polytope>(S), method);
    }
    if (py::isinstance<Ellipsoid>(S)) {
        return E.unite(ellipsoid_of(S), method);
    }
    return E.unite(point_of(S, "the point"), method);
}

Zonotope aux_zonotope_by(const Ellipsoid &E, const py::function &method,
                         std::optional<int64_t> number_of_generators) {
    const auto given = given_method(sets::methods::ellipsoid_zonotope(), method);
    return E.zonotope(kGiven, number_of_generators);
}

Ellipsoid aux_enclose_points_by(const py::object &points, const py::function &method) {
    const auto given = given_method(sets::methods::ellipsoid_enclose_points(), method);
    return Ellipsoid::enclose_points(point_of(points, "the points"), kGiven);
}

py::object aux_plus_by(const Ellipsoid &E, const py::object &S, const py::function &method,
                       const py::object &L) {
    const auto given = given_method(sets::methods::ellipsoid_plus(), method);
    return py::cast(aux_plus(E, S, kGiven, L));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_ellipsoid(py::module_ &m) {
    py::class_<Ellipsoid, ContSet> cls(m, "Ellipsoid", docs::Ellipsoid);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const Interval &, const std::string &>(), py::arg("I"),
            py::arg("method") = "outer", docs::Ellipsoid_Ellipsoid_Interval_string)
        .def(py::init<const Zonotope &, const std::string &>(), py::arg("Z"),
             py::arg("method") = "outer:norm_bnd", docs::Ellipsoid_Ellipsoid_Zonotope_string)
        .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
             py::arg("method") = "outer", docs::Ellipsoid_Ellipsoid_Polytope_string)
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", docs::Ellipsoid_Ellipsoid_Capsule_string)
        .def(py::init<const PolyZonotope &, const std::string &>(), py::arg("pZ"),
             py::arg("method") = "bernstein", docs::Ellipsoid_Ellipsoid_PolyZonotope_string)
        .def(py::init(&aux_from_matrix), py::arg("Q"), py::arg("tol") = py::none(),
             docs::Ellipsoid_Ellipsoid_Tensor_Tol)
        .def(py::init(&aux_from_center_matrix), py::arg("q"), py::arg("Q"),
             py::arg("tol") = py::none(), docs::Ellipsoid_Ellipsoid_Tensor_Tensor_Tol);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "Q", [](const Ellipsoid &E) { return matrix(E.Q()); }, docs::Ellipsoid_Q)
        .def_property_readonly(
            "empty_mask", &aux_empty_mask,
            "Which members of the batch are empty, a bool array of the batch shape")
        .def_property_readonly(
            "q", [](const Ellipsoid &E) { return values(E.q()); }, docs::Ellipsoid_q)
        .def_property_readonly("tol", &Ellipsoid::tol, docs::Ellipsoid_tol)
        .def("is_empty", &Ellipsoid::is_empty, docs::Ellipsoid_is_empty);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("con_poly_zono", &Ellipsoid::con_poly_zono, docs::Ellipsoid_con_poly_zono)
        .def("level_set", &Ellipsoid::level_set, docs::Ellipsoid_level_set)
        .def("poly_zonotope", &Ellipsoid::poly_zonotope, docs::Ellipsoid_poly_zonotope)
        .def("polygon", &Ellipsoid::polygon, py::arg("N") = 1000, docs::Ellipsoid_polygon)
        .def("spectra_shadow", &Ellipsoid::spectra_shadow, docs::Ellipsoid_spectra_shadow)
        .def("zonotope", &aux_zonotope_by, py::arg("method"),
             py::arg("number_of_generators") = py::none(), docs::Ellipsoid_zonotope)
        .def("zonotope", &Ellipsoid::zonotope, py::arg("method") = "outer:box",
             py::arg("number_of_generators") = py::none(), docs::Ellipsoid_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def(
           "ball_radius", [](const Ellipsoid &E) { return values(E.ball_radius()); },
           docs::Ellipsoid_ball_radius)
        .def("boundary", &aux_boundary, py::arg("N"), docs::Ellipsoid_boundary)
        .def("cart_prod", &aux_cart_prod, py::arg("S"), py::arg("method") = "outer",
             docs::Ellipsoid_cart_prod_Ellipsoid_string)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Ellipsoid_contains_Tensor_string_Tol)
        .def("convex_hull", &Ellipsoid::convex_hull, py::arg("S"), docs::Ellipsoid_convex_hull)
        .def("distance", &aux_distance, py::arg("S"), docs::Ellipsoid_distance_Tensor)
        .def("ellipsoid_norm", &aux_ellipsoid_norm, py::arg("p"), docs::Ellipsoid_ellipsoid_norm)
        .def_static("empty", &Ellipsoid::empty, py::arg("n"), docs::Ellipsoid_empty)
        .def("enclose", &aux_enclose, py::arg("S2"), docs::Ellipsoid_enclose_Ellipsoid)
        .def("enclose", &aux_enclose_map, py::arg("M"), py::arg("Eplus"),
             docs::Ellipsoid_enclose_Tensor_Ellipsoid)
        .def_static("enclose_points", &aux_enclose_points_by, py::arg("points"), py::arg("method"),
                    docs::Ellipsoid_enclose_points)
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    py::arg("method") = "cov", docs::Ellipsoid_enclose_points)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("is_degenerate") = false, docs::Ellipsoid_generate_random)
        .def(
            "generators", [](const Ellipsoid &E) { return matrix(E.generators()); },
            docs::Ellipsoid_generators)
        .def("intersect", &aux_intersect, py::arg("S"), py::arg("method") = "outer",
             docs::Ellipsoid_intersect_Ellipsoid_string)
        .def("intersect_strip", &aux_intersect_strip, py::arg("C"), py::arg("phi"), py::arg("y"),
             py::arg("sigma_sq_prev") = py::none(), py::arg("method") = py::none(),
             docs::Ellipsoid_intersect_strip_Tensor_double_Tensor_double)
        .def("is_bad_dir", &aux_is_bad_dir, py::arg("E2"), py::arg("L"), docs::Ellipsoid_is_bad_dir)
        .def("is_bigger", &Ellipsoid::is_bigger, py::arg("E2"), docs::Ellipsoid_is_bigger)
        .def("is_bounded", &Ellipsoid::is_bounded, docs::Ellipsoid_is_bounded)
        .def("is_full_dim", &Ellipsoid::is_full_dim, py::arg("tol") = py::none(),
             docs::Ellipsoid_is_full_dim)
        .def("is_intersecting",
             py::overload_cast<const Zonotope &, const std::string &, Tol>(
                 &Ellipsoid::is_intersecting, py::const_),
             py::arg("S"), py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::Ellipsoid_is_intersecting_Zonotope_string_Tol)
        .def("is_intersecting",
             py::overload_cast<const Interval &, const std::string &, Tol>(
                 &Ellipsoid::is_intersecting, py::const_),
             py::arg("S"), py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::Ellipsoid_is_intersecting_Interval_string_Tol)
        .def("is_intersecting",
             py::overload_cast<const ConZonotope &, const std::string &, Tol>(
                 &Ellipsoid::is_intersecting, py::const_),
             py::arg("S"), py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::Ellipsoid_is_intersecting_ConZonotope_string_Tol)
        .def("is_intersecting",
             py::overload_cast<const ZonoBundle &, const std::string &, Tol>(
                 &Ellipsoid::is_intersecting, py::const_),
             py::arg("S"), py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::Ellipsoid_is_intersecting_ZonoBundle_string_Tol)
        .def("is_intersecting",
             py::overload_cast<const ConPolyZono &, const std::string &, Tol>(
                 &Ellipsoid::is_intersecting, py::const_),
             py::arg("S"), py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::Ellipsoid_is_intersecting_ConPolyZono_string_Tol)
        .def("is_intersecting",
             py::overload_cast<const PolyZonotope &, const std::string &, Tol>(
                 &Ellipsoid::is_intersecting, py::const_),
             py::arg("S"), py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::Ellipsoid_is_intersecting_PolyZonotope_string_Tol)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Ellipsoid_is_intersecting_Tensor_string_Tol)
        .def(
            "isequal",
            [](const Ellipsoid &E, const Ellipsoid &S, Tol tol) { return E.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(), docs::Ellipsoid_isequal)
        .def("isnan", &Ellipsoid::isnan, docs::Ellipsoid_isnan)
        .def("lmink_diff", &aux_lmink_diff, py::arg("S2"), py::arg("L"),
             py::arg("method") = "outer", docs::Ellipsoid_lmink_diff)
        .def_static("lplus", &aux_lplus, py::arg("list"), py::arg("L"), py::arg("method") = "outer",
                    docs::Ellipsoid_lplus)
        .def("mink_diff", &aux_mink_diff, py::arg("S2"), py::arg("method") = py::none(),
             py::arg("L") = py::none(), docs::Ellipsoid_mink_diff_Tensor)
        .def_static("origin", &Ellipsoid::origin, py::arg("n"), docs::Ellipsoid_origin)
        .def("plus", &aux_plus_by, py::arg("S"), py::arg("method"), py::arg("L") = py::none(),
             docs::Ellipsoid_plus_Ellipsoid_string_Tensor)
        .def("plus", &aux_plus, py::arg("S"), py::arg("method") = "outer:halder",
             py::arg("L") = py::none(), docs::Ellipsoid_plus_Ellipsoid_string_Tensor)
        .def(
            "semi_axes", [](const Ellipsoid &E, int64_t i) { return values(E.semi_axes(i)); },
            py::arg("i") = 1, docs::Ellipsoid_semi_axes)
        .def("unite", &aux_unite, py::arg("S"), py::arg("method") = "outer",
             docs::Ellipsoid_unite_Ellipsoid_string)
        .def(
            "volume",
            [](const Ellipsoid &E, const std::string &, int) { return values(E.volume()); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::Ellipsoid_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
