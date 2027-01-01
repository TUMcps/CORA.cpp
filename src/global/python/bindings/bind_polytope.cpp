// bind_polytope - the Python binding of polytope
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bind_methods.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polytope of the vertices (a matrix), the halfspaces (A, b) with the equalities (Ae, be) or
/// an interval.
Polytope polytope_of(const py::object &first, const py::object &b, const py::object &Ae,
                     const py::object &be) {
    if (Ae.is_none() != be.is_none()) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "give the equality matrix and the offset together");
    }
    if (py::isinstance<Interval>(first)) {
        return Polytope(py::cast<Interval>(first));
    }
    if (py::isinstance<EmptySet>(first)) {
        return Polytope(py::cast<EmptySet>(first));
    }
    if (py::isinstance<Fullspace>(first)) {
        return Polytope(py::cast<Fullspace>(first));
    }
    if (b.is_none()) {
        return Polytope(tensor_of(first, "the vertices V"));
    }
    if (Ae.is_none()) {
        return Polytope(tensor_of(first, "A"), point_of(b, "b"));
    }
    return Polytope(tensor_of(first, "A"), point_of(b, "b"), tensor_of(Ae, "Ae"),
                    point_of(be, "be"));
}

/// A polytope from Python: a Polytope, or an interval as one.
Polytope polytope_arg(const py::handle &o) {
    if (py::isinstance<Polytope>(o)) {
        return py::cast<Polytope>(o);
    }
    if (py::isinstance<Interval>(o)) {
        return Polytope(py::cast<Interval>(o));
    }
    CORA_FAIL(Error::wrong_value, "expected a Polytope or an Interval");
}

/// A Polytope from Python arguments.
auto aux_from_constraints(const py::object &first, const py::object &b, const py::object &Ae,
                          const py::object &be) {
    return polytope_of(first, b, Ae, be);
}

/// Polytope `con_zonotope` for Python.
auto aux_con_zonotope(const Polytope &P, const std::string &method,
                      const std::optional<Interval> &box) {
    // the polytope as a constrained zonotope
    return P.con_zonotope(method, box);
}

/// Polytope `cart_prod` for Python.
auto aux_cart_prod(const Polytope &P, const py::object &S) {
    if (py::isinstance<ContSet>(S)) {
        return P.cart_prod(polytope_arg(S));
    }
    return P.cart_prod(point_of(S, "the point"));
}

/// Polytope `elem_shape` for Python.
auto aux_elem_shape(const Polytope &P) {
    const Shape shape = P.elem_shape();
    return std::vector<int64_t>(shape.begin(), shape.end());
}

/// Polytope `vertex_matrices` for Python.
auto aux_vertex_matrices(const Polytope &P) { return matrix(P.vertex_matrices()); }

/// Polytope `matrix` for Python.
auto aux_matrix(const Array &W) { return Polytope::matrix(tensor_of(W, "the vertex matrices")); }

/// Polytope `linear_map` for Python.
auto aux_linear_map(const Polytope &P, const py::object &M) {
    if (py::isinstance<Interval>(M)) {
        return P.linear_map(py::cast<Interval>(M));
    }
    return P.linear_map(tensor_of(M, "the matrix"));
}

/// Polytope `matmul_right` for Python.
auto aux_matmul_right(const Polytope &P, const Array &N) {
    return P.matmul_right(tensor_of(N, "the matrix"));
}

/// Polytope `compact` for Python.
auto aux_compact(const Polytope &P, const std::optional<std::string> &method, Tol tol) {
    return P.compact(method.value_or("all"), tol);
}

/// Polytope `constraints` for Python.
auto aux_constraints(const Polytope &P) {
    const Polytope::Constraints C = P.constraints();
    // the halfspaces as a tuple
    return py::make_tuple(matrix(C.A), values(C.b), matrix(C.Ae), values(C.be));
}

/// Polytope `contains` for Python.
py::object aux_contains(const Polytope &P, const py::object &S, const std::string &method,
                        Tol tol) {
    if (py::isinstance<ContSet>(S)) {
        return py::bool_(P.contains(py::cast<const ContSet &>(S), method, tol));
    }
    return values(P.contains(point_of(S, "the points"), method, tol));
}

py::object aux_contains_by(const Polytope &Z, const py::object &S, const py::function &method,
                           Tol tol) {
    const auto given = given_method(sets::methods::polytope_contains(), method);
    return aux_contains(Z, S, kGiven, tol);
}

/// Polytope `convex_hull` for Python.
auto aux_convex_hull(const Polytope &P, const py::object &S) {
    if (py::isinstance<ContSet>(S)) {
        return P.convex_hull(polytope_arg(S));
    }
    return P.convex_hull(point_of(S, "the point"));
}

/// Polytope `distance` for Python.
py::object aux_distance(const Polytope &P, const py::object &S) {
    if (py::isinstance<Polytope>(S)) {
        return py::cast(P.distance(py::cast<Polytope>(S)));
    }
    return values(P.distance(point_of(S, "the points")));
}

/// Polytope `enclose` for Python.
auto aux_enclose(const Polytope &P, const ContSet &S2) {
    return object_of(static_cast<const ContSet &>(P).enclose(S2));
}

/// Polytope `enclose` for Python, with the map M and the summand Pplus.
Polytope aux_enclose_map(const Polytope &P, const py::object &M, const Polytope &Pplus) {
    return P.enclose(tensor_of(M, "M"), Pplus);
}
/// Polytope `enclose_points` for Python.
auto aux_enclose_points(const py::object &points) {
    // the hull of the points
    return Polytope::enclose_points(point_of(points, "the points"));
}

/// Polytope `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, std::optional<int64_t> dimension,
                         std::optional<int64_t> nr_constraints, std::optional<bool> is_degenerate,
                         std::optional<bool> is_bounded) {
    return Polytope::generate_random(rng, dimension, nr_constraints, is_degenerate, is_bounded);
}

/// Polytope `hausdorff_distance` for Python.
auto aux_hausdorff_distance(const Polytope &P, const py::object &S) {
    if (py::isinstance<Interval>(S)) {
        return P.hausdorff_distance(py::cast<Interval>(S));
    }
    if (py::isinstance<Polytope>(S)) {
        return P.hausdorff_distance(py::cast<Polytope>(S));
    }
    return P.hausdorff_distance(point_of(S, "the points"));
}

/// Polytope `intersect` for Python.
auto aux_intersect(const Polytope &P, const py::object &S, Tol tol) {
    if (py::isinstance<ContSet>(S)) {
        return P.intersect(polytope_arg(S));
    }
    // intersection with a polytope, an interval or a point
    return P.intersect(point_of(S, "the point"), tol);
}

/// Polytope `is_full_dim_subspace` for Python.
auto aux_is_full_dim_subspace(const Polytope &P, Tol tol) {
    const auto [full, subspace] = P.is_full_dim_subspace(tol);
    return py::make_tuple(full, matrix(subspace));
}

/// Polytope `is_intersecting` for Python.
py::object aux_is_intersecting(const Polytope &P, const py::object &S, const std::string &method,
                               Tol tol) {
    if (py::isinstance<Polytope>(S)) {
        return py::bool_(P.is_intersecting(py::cast<Polytope>(S), method, tol));
    }
    if (py::isinstance<Interval>(S)) {
        return py::bool_(P.is_intersecting(py::cast<Interval>(S), method, tol));
    }
    if (py::isinstance<Zonotope>(S)) {
        return py::bool_(P.is_intersecting(py::cast<Zonotope>(S), method, tol));
    }
    if (py::isinstance<ConZonotope>(S)) {
        return py::bool_(P.is_intersecting(py::cast<ConZonotope>(S), method, tol));
    }
    if (py::isinstance<ZonoBundle>(S)) {
        return py::bool_(P.is_intersecting(py::cast<ZonoBundle>(S), method, tol));
    }
    return values(P.is_intersecting(point_of(S, "the point"), method, tol));
}

/// Polytope `isequal` for Python.
auto aux_isequal(const Polytope &P, const py::object &S, Tol tol) {
    if (py::isinstance<Polytope>(S)) {
        return P.isequal(py::cast<Polytope>(S), tol);
    }
    if (py::isinstance<ContSet>(S)) {
        return P.isequal(py::cast<const ContSet &>(S), tol);
    }
    return P.isequal(point_of(S, "the point"), tol);
}

/// Polytope `reduce` for Python.
auto aux_reduce(const Polytope &P, int order, const std::string &method,
                std::optional<std::reference_wrapper<cora::Rng>> rng) {
    // without a generator, a fixed seed gives the same directions every time
    return P.reduce(order, method, rng ? &rng->get() : nullptr);
}

Polytope aux_reduce_by(const Polytope &P, int order, const py::function &method) {
    // the generator of a call without one
    cora::Rng rng(0);
    return call_python_method(sets::methods::polytope_reduce(), method, P.compact(), order, &rng);
}

/// Polytope `set_difference` for Python.
auto aux_set_difference(const Polytope &P, const Polytope &S) {
    py::list parts;
    // the pieces of the difference
    for (const Polytope &part : P.set_difference(S)) {
        parts.append(part);
    }
    return parts;
}

/// Polytope `unite` for Python.
auto aux_unite(const Polytope &P, const py::object &S) {
    if (py::isinstance<Polytope>(S)) {
        return P.unite(py::cast<Polytope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return P.unite(py::cast<Interval>(S));
    }
    return P.unite(point_of(S, "the point"));
}

Ellipsoid aux_ellipsoid_by(const Polytope &P, const py::function &method) {
    const auto given = given_method(sets::methods::polytope_ellipsoid(), method);
    return P.ellipsoid(kGiven);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_polytope(py::module_ &m) {
    py::class_<Polytope, ContSet> cls(m, "Polytope", docs::Polytope);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const Zonotope &, const std::string &>(), py::arg("Z"),
            py::arg("method") = "exact", docs::Polytope_Polytope_Zonotope_string)
        .def(py::init<const ConZonotope &>(), py::arg("cz"), docs::Polytope_Polytope_ConZonotope)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), docs::Polytope_Polytope_ZonoBundle)
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", docs::Polytope_Polytope_Capsule_string)
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), docs::Polytope_Polytope_PolyZonotope)
        .def(py::init(&aux_from_constraints), py::arg("A"), py::arg("b") = py::none(),
             py::arg("Ae") = py::none(), py::arg("be") = py::none(),
             docs::Polytope_Polytope_Tensor_Tensor_Tensor_Tensor)
        .def_static("matrix", &aux_matrix, py::arg("vertex_matrices"), docs::Polytope_matrix);


    // Basic ---------------------------------------------------------------------------------------

    cls.def("is_h_rep", &Polytope::is_h_rep, docs::Polytope_is_h_rep)
        .def("is_v_rep", &Polytope::is_v_rep, docs::Polytope_is_v_rep)
        .def_property_readonly(
            "A", [](const Polytope &P) { return matrix(P.A()); }, docs::Polytope_A)
        .def_property_readonly(
            "b", [](const Polytope &P) { return values(P.b()); }, docs::Polytope_b)
        .def_property_readonly(
            "Ae", [](const Polytope &P) { return matrix(P.Ae()); }, docs::Polytope_Ae)
        .def_property_readonly(
            "be", [](const Polytope &P) { return values(P.be()); }, docs::Polytope_be)
        .def_property_readonly("elem_rank", &Polytope::elem_rank, docs::Polytope_elem_rank);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("con_zonotope", &aux_con_zonotope, py::arg("method") = "exact:supportFunc",
            py::arg("box") = py::none(), docs::Polytope_con_zonotope)
        .def("con_poly_zono", &Polytope::con_poly_zono, docs::Polytope_con_poly_zono)
        .def("poly_zonotope", &Polytope::poly_zonotope, docs::Polytope_poly_zonotope)
        .def("level_set", &Polytope::level_set, docs::Polytope_level_set)
        .def("ellipsoid", &aux_ellipsoid_by, py::arg("method"), docs::Polytope_ellipsoid)
        .def("ellipsoid", &Polytope::ellipsoid, py::arg("method") = "outer",
             docs::Polytope_ellipsoid)
        .def("spectra_shadow", &Polytope::spectra_shadow, docs::Polytope_spectra_shadow)
        .def("zono_bundle", &Polytope::zono_bundle, docs::Polytope_zono_bundle)
        .def("zonotope", &Polytope::zonotope, py::arg("method") = "outer", docs::Polytope_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("vertex_matrices", &aux_vertex_matrices, docs::Polytope_vertex_matrices)
        .def("stacked", &Polytope::stacked, docs::Polytope_stacked)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::Polytope_linear_map_Tensor)
        .def("matmul", &Polytope::matmul, py::arg("Q"), docs::Polytope_matmul)
        .def("matmul_right", &aux_matmul_right, py::arg("N"), docs::Polytope_matmul_right)
        .def("interval_matrix", &Polytope::interval_matrix, docs::Polytope_interval_matrix)
        .def("mat_zonotope", &Polytope::mat_zonotope, docs::Polytope_mat_zonotope)
        .def("mat_polytope", &Polytope::mat_polytope, docs::Polytope_mat_polytope)
        .def_property_readonly("elem_shape", &aux_elem_shape, docs::Polytope_elem_shape)
        .def("box", &Polytope::box, docs::Polytope_box)
        .def("cart_prod", &aux_cart_prod, py::arg("S"), docs::Polytope_cart_prod_Polytope)
        .def(
            "center_by",
            [](const Polytope &P, const std::string &method) { return values(P.center(method)); },
            py::arg("method"),
            "The Chebyshev center ('chebyshev') or the mean of the vertices ('avg')")
        .def("compact", &aux_compact, py::arg("method") = py::none(), py::arg("tol") = py::none(),
             docs::Polytope_compact)
        .def("complement", &Polytope::complement, docs::Polytope_complement)
        .def("constraints", &aux_constraints, docs::Polytope_constraints)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Polytope_contains_Tensor_string_Tol)
        .def("contains", &aux_contains_by, py::arg("S"), py::arg("method"),
             py::arg("tol") = py::none(), docs::Polytope_contains_Tensor_string_Tol)
        .def("convex_hull", &aux_convex_hull, py::arg("S"), docs::Polytope_convex_hull_Polytope)
        .def("distance", &aux_distance, py::arg("S"), docs::Polytope_distance_Polytope)
        .def_static("empty", &Polytope::empty, py::arg("n"), docs::Polytope_empty)
        .def("enclose", &aux_enclose, py::arg("P2"), docs::Polytope_enclose_Polytope)
        .def("enclose", &aux_enclose_map, py::arg("M"), py::arg("Pplus"),
             docs::Polytope_enclose_Tensor_Polytope)
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    docs::Polytope_enclose_points)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("nr_constraints") = py::none(),
                    py::arg("is_degenerate") = py::none(), py::arg("is_bounded") = py::none(),
                    docs::Polytope_generate_random)
        .def("hausdorff_distance", &aux_hausdorff_distance, py::arg("S"),
             docs::Polytope_hausdorff_distance_Polytope)
        .def_static("inf", &Polytope::inf, py::arg("n"), docs::Polytope_inf)
        .def("intersect", &aux_intersect, py::arg("S"), py::arg("tol") = py::none(),
             docs::Polytope_intersect_Tensor_Tol)
        .def("is_full_dim_subspace", &aux_is_full_dim_subspace, py::arg("tol") = py::none(),
             docs::Polytope_is_full_dim_subspace)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Polytope_is_intersecting_Polytope_string_Tol)
        .def("isequal", &aux_isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Polytope_isequal_Polytope_Tol)
        .def("less_equal", &Polytope::less_equal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Polytope_less_equal)
        .def(
            "__le__", [](const Polytope &P, const ContSet &S) { return P.less_equal(S); },
            py::arg("S"), "Whether the polytope is a subset of S")
        .def("normalize_constraints", &Polytope::normalize_constraints, py::arg("type") = "b",
             docs::Polytope_normalize_constraints)
        .def_static("origin", &Polytope::origin, py::arg("n"), docs::Polytope_origin)
        .def("reduce", &aux_reduce, py::arg("order") = 1, py::arg("method") = "rand",
             py::arg("rng") = py::none(), docs::Polytope_reduce)
        .def("reduce", &aux_reduce_by, py::arg("order"), py::arg("method"), docs::Polytope_reduce)
        .def("reduce_over_domain", &Polytope::reduce_over_domain, py::arg("dom"),
             py::arg("type") = "outer", docs::Polytope_reduce_over_domain)
        .def("representsa", &Polytope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Polytope_representsa)
        .def_property_readonly("is_empty_object", &Polytope::is_empty_object,
                               docs::Polytope_is_empty_object)
        .def("set_difference", &aux_set_difference, py::arg("S"), docs::Polytope_set_difference)
        .def("unite", &aux_unite, py::arg("S"), docs::Polytope_unite_Polytope)
        .def_property_readonly(
            "V", [](const Polytope &P) { return matrix(P.V()); }, docs::Polytope_V)
        .def(
            "volume", [](const Polytope &P, const std::string &, int) { return P.volume(); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::Polytope_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
