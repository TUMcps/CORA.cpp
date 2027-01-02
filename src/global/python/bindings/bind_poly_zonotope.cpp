// bind_poly_zonotope - the Python binding of poly zonotope
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/methods.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/methods.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bind_methods.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of elements of the shape of the center; none for None.
Tensor aux_shaped_rows(const py::object &G, const Tensor &c, const char *name) {
    if (!G.is_none()) {
        return given(tensor_of(G, name), name);
    }
    Shape none{0};
    for (const int64_t size : c.shape()) {
        none.push_back(size);
    }
    return c.zeros_like(none);
}

/// A PolyZonotope from Python arguments.
auto aux_from_generators(const py::object &c, const py::object &G, const py::object &GI,
                         const py::object &E, const py::object &id, const ElemShape &elem_shape) {
    const Tensor center =
        given(elem_shape ? tensor_of(c, "the center") : point_of(c, "the center"), "the center");
    const Tensor dependent = elem_shape ? aux_shaped_rows(G, center, "G")
                                        : given(generators_from_python(G, center, "G"), "G");
    const auto h = std::size_t(dependent.shape()[0]);
    // the exponents, and new identifiers unless they are given
    Exponents exps = exponents_from_python(E, h);
    std::vector<int64_t> ids;
    if (id.is_none()) {
        const std::size_t p = exps.empty() ? 0 : exps.front().size();
        ids = PolyZonotope::fresh_ids(int64_t(p));
    } else {
        ids = py::cast<std::vector<int64_t>>(id);
    }
    if (elem_shape) {
        return PolyZonotope::tensor(center, dependent, aux_shaped_rows(GI, center, "GI"),
                                    std::move(exps), std::move(ids), *elem_shape);
    }
    return PolyZonotope(center, dependent, given(generators_from_python(GI, center, "GI"), "GI"),
                        std::move(exps), std::move(ids));
}

/// PolyZonotope `E` for Python.
auto aux_E(const PolyZonotope &P) {
    const auto p = P.num_factors(), h = P.num_dependent();
    py::array_t<int64_t> out({p, h});
    auto view = out.mutable_unchecked<2>();
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t j = 0; j < h; ++j) {
            view(i, j) = P.exponents()[std::size_t(j)][std::size_t(i)];
        }
    }
    return out;
}

/// PolyZonotope `cubic_map` for Python.
auto aux_cubic_map(const PolyZonotope &P, const py::list &T, const std::optional<Indices> &ind) {
    return P.cubic_map(matrices_of(T), ind.value_or(Indices{}));
}

/// PolyZonotope `enclose` for Python.
auto aux_enclose(const PolyZonotope &P, const ContSet &S) {
    return P.enclose(dynamic_cast<const PolyZonotope &>(S));
}

/// PolyZonotope `hausdorff_distance` for Python.
auto aux_hausdorff_distance(const PolyZonotope &P, const py::object &points, int64_t splits) {
    return P.hausdorff_distance(matrix_of(points, "the points"), splits);
}

/// PolyZonotope `get_subset` for Python.
auto aux_get_subset(const PolyZonotope &P, const std::vector<int64_t> &ids, const py::object &val) {
    if (py::isinstance<Interval>(val)) {
        return P.get_subset(ids, py::cast<Interval>(val));
    }
    return P.get_subset(ids, tensor_of(val, "val"));
}

/// PolyZonotope `is_intersecting` for Python.
auto aux_is_intersecting(const PolyZonotope &P, const Polytope &S, const std::string &method,
                         Tol tol) {
    return P.is_intersecting(S, method, tol);
}

/// PolyZonotope `isequal` for Python.
auto aux_isequal(const PolyZonotope &P, const py::object &S, Tol tol) {
    // a zonotope or an interval is compared as a polynomial zonotope
    if (py::isinstance<Zonotope>(S)) {
        return P.isequal(py::cast<Zonotope>(S), tol);
    }
    if (py::isinstance<Interval>(S)) {
        return P.isequal(py::cast<Interval>(S), tol);
    }
    return P.isequal(py::cast<PolyZonotope>(S), tol);
}

/// PolyZonotope `cart_prod` for Python.
auto aux_cart_prod(const PolyZonotope &P, const py::object &S) {
    if (py::isinstance<PolyZonotope>(S)) {
        return P.cart_prod(py::cast<PolyZonotope>(S));
    }
    return P.cart_prod(py::cast<Zonotope>(S));
}

/// PolyZonotope `linear_map` for Python.
auto aux_linear_map(const PolyZonotope &P, const py::object &M) {
    if (py::isinstance<Interval>(M)) {
        return P.linear_map(py::cast<Interval>(M));
    }
    return P.linear_map(tensor_of(M, "the matrix"));
}

/// PolyZonotope `plus` for Python.
auto aux_plus(const PolyZonotope &P, const py::object &S) {
    if (py::isinstance<PolyZonotope>(S)) {
        return P.plus(py::cast<PolyZonotope>(S));
    }
    if (py::isinstance<Zonotope>(S)) {
        return P.plus(py::cast<Zonotope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return P.plus(py::cast<Interval>(S));
    }
    return P.plus(point_of(S, "the point"));
}

/// PolyZonotope `contains_point_set` for Python.
auto aux_contains_point_set(const PolyZonotope &P, const py::object &points, int splits, int order,
                            Tol tol) {
    return P.contains_point_set(tensor_of(points, "points"), splits, order, tol);
}

/// PolyZonotope `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, std::optional<int64_t> dimension, const py::object &center,
                         std::optional<int64_t> nr_generators, std::optional<int64_t> nr_factors,
                         std::optional<int64_t> nr_ind_generators) {
    return PolyZonotope::generate_random(rng, dimension, optional_point(center, "center"),
                                         nr_generators, nr_factors, nr_ind_generators);
}

/// PolyZonotope `polytope` for Python: the corner hull, or the template polytope of directions.
auto aux_polytope(const PolyZonotope &P, const py::object &directions) {
    return directions.is_none() ? P.polytope() : P.polytope(tensor_of(directions, "directions"));
}

/// PolyZonotope `split` for Python: the pair of one dimension, or the pairs of all.
py::object aux_split(const PolyZonotope &P, const std::optional<int64_t> &dim) {
    return dim ? py::cast(P.split(*dim)) : py::cast(P.split());
}

/// PolyZonotope `polynomial_map` for Python.
auto aux_polynomial_map(const PolyZonotope &P, const py::object &coeff, const py::object &E) {
    const Tensor C = tensor_of(coeff, "coeff");
    return P.polynomial_map(C, exponents_from_python(E, std::size_t(C.shape()[1])));
}

/// PolyZonotope `quad_map` for Python.
auto aux_quad_map(const PolyZonotope &P, const std::vector<py::object> &Q) {
    // the matrices Q[i] of the map
    std::vector<Tensor> matrices;
    matrices.reserve(Q.size());
    for (const py::object &q : Q) {
        matrices.push_back(tensor_of(q, "a matrix of Q"));
    }
    return P.quad_map(matrices);
}

/// PolyZonotope `relax_exponents_graph` for Python.
auto aux_relax_exponents_graph(const PolyZonotope &P, int64_t eta) {
    return matrix(P.relax_exponents_graph(eta));
}

/// PolyZonotope `replace_id` for Python.
auto aux_replace_id(const PolyZonotope &P, const std::vector<int64_t> &old_ids,
                    const std::optional<std::vector<int64_t>> &new_ids) {
    return new_ids ? P.replace_id(old_ids, *new_ids) : P.replace_id(old_ids);
}

/// PolyZonotope `resolve` for Python.
auto aux_resolve(const PolyZonotope &P, const py::object &x,
                 const std::optional<std::vector<int64_t>> &ids) {
    return P.resolve(tensor_of(x, "x"), ids);
}

/// PolyZonotope `times` for Python: the product with a set, else the factors of ContSet.
py::object aux_times(const PolyZonotope &P, const py::object &factor) {
    if (py::isinstance<ContSet>(factor)) {
        return py::cast(P.times(py::cast<const ContSet &>(factor)));
    }
    if (is_number(factor)) {
        return object_of(P.ContSet::times(py::cast<double>(factor)));
    }
    return object_of(P.ContSet::times(point_of(factor, "the factor")));
}

/// PolyZonotope `sum` for Python.
auto aux_sum(const PolyZonotope &P, const std::vector<PolyZonotope> &list) { return P.sum(list); }

/// PolyZonotope `support_function` for Python; None as the method: the bound of
/// support_function(d).
auto aux_support_function(const PolyZonotope &S, const py::object &d, const std::string &type,
                          const std::optional<std::string> &method, int splits) {
    const Tensor dir = point_of(d, "the direction");
    return values(method ? S.support_function(dir, type, *method, splits)
                         : S.support_function(dir, type));
}

/// PolyZonotope `support_function_range` for Python.
Interval aux_support_function_range(const PolyZonotope &S, const py::object &d,
                                    const std::optional<std::string> &method, int splits) {
    const Tensor dir = point_of(d, "the direction");
    return method ? S.support_function_range(dir, *method, splits) : S.support_function_range(dir);
}

Ellipsoid aux_ellipsoid_by(const PolyZonotope &S, const py::function &method) {
    const auto given = given_method(sets::methods::poly_zonotope_support_function(), method);
    return S.ellipsoid(kGiven);
}

py::object aux_support_function_by(const PolyZonotope &S, const py::object &d,
                                   const std::string &type, const py::function &method,
                                   int splits) {
    const auto given = given_method(sets::methods::poly_zonotope_support_function(), method);
    return values(S.support_function(point_of(d, "the direction"), type, kGiven, splits));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_poly_zonotope(py::module_ &m) {
    py::class_<PolyZonotope, ContSet> cls(m, "PolyZonotope", docs::PolyZonotope);
    m.attr("PolyZonotope").attr("__array_ufunc__") = py::none();


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const Zonotope &>(), py::arg("Z"), docs::PolyZonotope_PolyZonotope_Zonotope)
        .def(py::init<const Interval &>(), py::arg("I"), docs::PolyZonotope_PolyZonotope_Interval)
        .def(py::init<const SpectraShadow &>(), py::arg("S"),
             docs::PolyZonotope_PolyZonotope_SpectraShadow)
        .def(py::init<const ConZonotope &>(), py::arg("cz"),
             docs::PolyZonotope_PolyZonotope_ConZonotope)
        .def(py::init<const Capsule &>(), py::arg("C"), docs::PolyZonotope_PolyZonotope_Capsule)
        .def(py::init<const Ellipsoid &>(), py::arg("E"), docs::PolyZonotope_PolyZonotope_Ellipsoid)
        .def(py::init<const Polytope &>(), py::arg("P"), docs::PolyZonotope_PolyZonotope_Polytope)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"),
             docs::PolyZonotope_PolyZonotope_ZonoBundle)
        .def(py::init<const std::vector<Taylm> &>(), py::arg("T"),
             docs::PolyZonotope_PolyZonotope_vectorTaylm)
        .def(py::init(&aux_from_generators), py::arg("c"), py::arg("G") = py::none(),
             py::arg("GI") = py::none(), py::arg("E") = py::none(), py::arg("id") = py::none(),
             py::arg("elem_shape") = py::none(),
             docs::PolyZonotope_PolyZonotope_Tensor_Tensor_Tensor_Exponents_vectorint64t);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "c", [](const PolyZonotope &P) { return matrix(P.shaped(P.center())); },
           "The center c (n)")
        .def_property_readonly(
            "center", [](const PolyZonotope &P) { return matrix(P.shaped(P.center())); },
            docs::PolyZonotope_center)
        .def_property_readonly(
            "G", [](const PolyZonotope &P) { return matrix(P.shaped(P.generators())); },
            "The dependent generators G (h, n), one per row")
        .def_property_readonly(
            "generators", [](const PolyZonotope &P) { return matrix(P.shaped(P.generators())); },
            docs::PolyZonotope_generators)
        .def_property_readonly(
            "GI",
            [](const PolyZonotope &P) { return matrix(P.shaped(P.independent_generators())); },
            "The independent generators GI (q, n), one per row")
        .def_property_readonly(
            "independent_generators",
            [](const PolyZonotope &P) { return matrix(P.shaped(P.independent_generators())); },
            docs::PolyZonotope_independent_generators)
        .def_property_readonly(
            "exponents", [](const py::object &P) -> py::object { return P.attr("E"); },
            docs::PolyZonotope_exponents)
        .def_property_readonly(
            "id", [](const PolyZonotope &P) { return P.ids(); }, "The identifiers (p)")
        .def_property_readonly(
            "ids", [](const PolyZonotope &P) { return P.ids(); }, docs::PolyZonotope_ids)
        .def_property_readonly("num_dependent", &PolyZonotope::num_dependent,
                               docs::PolyZonotope_num_dependent)
        .def_property_readonly("E", &aux_E, "The exponent matrix E (p, h)")
        .def_property_readonly("num_factors", &PolyZonotope::num_factors,
                               docs::PolyZonotope_num_factors);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("con_poly_zono", &PolyZonotope::con_poly_zono, docs::PolyZonotope_con_poly_zono)
        .def("ellipsoid", &PolyZonotope::ellipsoid, py::arg("method") = "bernstein",
             docs::PolyZonotope_ellipsoid)
        .def("ellipsoid", &aux_ellipsoid_by, py::arg("method"), docs::PolyZonotope_ellipsoid)
        .def("level_set", &PolyZonotope::level_set, py::arg("order") = 2,
             docs::PolyZonotope_level_set)
        .def("polytope", &aux_polytope, py::arg("directions") = py::none(),
             docs::PolyZonotope_polytope_none)
        .def("zonotope", &PolyZonotope::zonotope, docs::PolyZonotope_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("added_terms_hessian", &PolyZonotope::added_terms_hessian,
            py::arg("id_diff") = py::none(), py::arg("id_param") = std::vector<int64_t>{},
            py::arg("tol") = py::none(), docs::PolyZonotope_added_terms_hessian)
        .def("approx_volume_ratio", &PolyZonotope::approx_volume_ratio,
             py::arg("method") = "interval", docs::PolyZonotope_approx_volume_ratio)
        .def("cart_prod", &aux_cart_prod, py::arg("S"), docs::PolyZonotope_cart_prod_Zonotope)
        .def("compact", &PolyZonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(), docs::PolyZonotope_compact)
        .def("compact_gens", &PolyZonotope::compact_gens, docs::PolyZonotope_compact_gens)
        .def("convex_hull", py::overload_cast<>(&PolyZonotope::convex_hull, py::const_),
             docs::PolyZonotope_convex_hull_none)
        .def("convex_hull",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("S"), docs::PolyZonotope_convex_hull_PolyZonotope)
        .def("convex_hull",
             py::overload_cast<const Zonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("Z"), docs::PolyZonotope_convex_hull_Zonotope)
        .def("convex_hull",
             py::overload_cast<const Interval &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("I"), docs::PolyZonotope_convex_hull_Interval)
        .def("inner_approx", &PolyZonotope::inner_approx, py::arg("tol") = py::none(),
             docs::PolyZonotope_inner_approx)
        .def("contains", &contains_of<PolyZonotope>, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::ContSet_contains)
        .def("contains_certified", &PolyZonotope::contains_certified, py::arg("S"),
             py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::PolyZonotope_contains_certified)
        .def("contains_point_set", &aux_contains_point_set, py::arg("points"),
             py::arg("splits") = 4, py::arg("order") = 10, py::arg("tol") = py::none(),
             docs::PolyZonotope_contains_point_set)
        .def("cubic_map", &aux_cubic_map, py::arg("T"), py::arg("ind") = py::none(),
             docs::PolyZonotope_cubic_map)
        .def_static("empty", &PolyZonotope::empty, py::arg("n") = 0, docs::PolyZonotope_empty)
        .def("enclose", &aux_enclose, py::arg("S"), docs::PolyZonotope_enclose)
        .def("exact_plus", &PolyZonotope::exact_plus, py::arg("S"), docs::PolyZonotope_exact_plus)
        .def("fhandle", &PolyZonotope::fhandle, py::arg("ids") = py::none(),
             docs::PolyZonotope_fhandle)
        .def_static("fresh_ids", &PolyZonotope::fresh_ids, py::arg("count"),
                    docs::PolyZonotope_fresh_ids)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("nr_generators") = py::none(), py::arg("nr_factors") = py::none(),
                    py::arg("nr_ind_generators") = py::none(), docs::PolyZonotope_generate_random)
        .def("get_subset", &aux_get_subset, py::arg("id"), py::arg("val"),
             docs::PolyZonotope_get_subset_vectorint64t_Tensor)
        .def("hausdorff_distance", &aux_hausdorff_distance, py::arg("points"),
             py::arg("splits") = 4, docs::PolyZonotope_hausdorff_distance)
        .def("hessian_handle", &PolyZonotope::hessian_handle, py::arg("id_diff") = py::none(),
             py::arg("id_param") = std::vector<int64_t>{}, py::arg("tol") = py::none(),
             docs::PolyZonotope_hessian_handle)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::PolyZonotope_is_intersecting_Polytope_string_Tol)
        .def("is_polytope", &PolyZonotope::is_polytope, docs::PolyZonotope_is_polytope)
        .def("isequal", &aux_isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::PolyZonotope_isequal_PolyZonotope_Tol)
        .def("jacobian", &PolyZonotope::jacobian, py::arg("id") = py::none(),
             docs::PolyZonotope_jacobian)
        .def("jacobian_handle", &PolyZonotope::jacobian_handle, py::arg("id_diff") = py::none(),
             py::arg("id_param") = std::vector<int64_t>{}, docs::PolyZonotope_jacobian_handle)
        .def("linear_combination",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("S"), docs::PolyZonotope_linear_combination_PolyZonotope)
        .def("linear_combination",
             py::overload_cast<const Zonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("Z"), docs::PolyZonotope_linear_combination_Zonotope)
        .def("linear_combination",
             py::overload_cast<const Interval &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("I"), docs::PolyZonotope_linear_combination_Interval)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::PolyZonotope_linear_map_Tensor)
        .def("matrix_map", &PolyZonotope::matrix_map, py::arg("S"), py::arg("n"), py::arg("k"),
             py::arg("m"), docs::PolyZonotope_matrix_map)
        .def("no_indep", &PolyZonotope::no_indep, docs::PolyZonotope_no_indep)
        .def("only_id", &PolyZonotope::only_id, py::arg("id"), docs::PolyZonotope_only_id)
        .def_static("origin", &PolyZonotope::origin, py::arg("n"), docs::PolyZonotope_origin)
        .def("outer_approx", &PolyZonotope::outer_approx, py::arg("tol"), py::arg("id"),
             docs::PolyZonotope_outer_approx)
        .def("part_zonotope", &PolyZonotope::part_zonotope, py::arg("id"),
             docs::PolyZonotope_part_zonotope)
        .def("plus", &aux_plus, py::arg("S"), docs::PolyZonotope_plus_Zonotope)
        .def("polynomial_map", &aux_polynomial_map, py::arg("coeff"), py::arg("E"),
             docs::PolyZonotope_polynomial_map)
        .def("quad_map", &aux_quad_map, py::arg("Q"), docs::PolyZonotope_quad_map)
        .def("reduce", py::overload_cast<int>(&PolyZonotope::reduce, py::const_),
             py::arg("order") = 1, docs::PolyZonotope_reduce_int)
        .def("reduce",
             py::overload_cast<const std::string &, double>(&PolyZonotope::reduce, py::const_),
             py::arg("method"), py::arg("order") = 1, docs::PolyZonotope_reduce_string_double)
        .def("relax_exponents", &PolyZonotope::relax_exponents, py::arg("eta") = 1,
             docs::PolyZonotope_relax_exponents)
        .def("relax_exponents_graph", &aux_relax_exponents_graph, py::arg("eta") = 1,
             docs::PolyZonotope_relax_exponents_graph)
        .def("replace_id", &aux_replace_id, py::arg("id_old"), py::arg("id_new") = py::none(),
             docs::PolyZonotope_replace_id_vectorint64t_vectorint64t)
        .def("representsa", &PolyZonotope::representsa, py::arg("type"),
             py::arg("tol") = py::none(), docs::PolyZonotope_representsa)
        .def("resolve", &aux_resolve, py::arg("x"), py::arg("id") = py::none(),
             docs::PolyZonotope_resolve)
        .def("restore_id", &PolyZonotope::restore_id, py::arg("id"), docs::PolyZonotope_restore_id)
        .def("restructure", py::overload_cast<>(&PolyZonotope::restructure, py::const_),
             docs::PolyZonotope_restructure_none)
        .def("restructure",
             py::overload_cast<const std::string &, double, double>(&PolyZonotope::restructure,
                                                                    py::const_),
             py::arg("method"), py::arg("order"),
             py::arg("gen_order") = std::numeric_limits<double>::infinity(),
             docs::PolyZonotope_restructure_string_double_double)
        .def("rm_id", &PolyZonotope::rm_id, py::arg("id"), docs::PolyZonotope_rm_id)
        .def("split", &aux_split, py::arg("dim") = py::none(), docs::PolyZonotope_split_int64t)
        .def("split_dep_factor", &PolyZonotope::split_dep_factor, py::arg("id"),
             docs::PolyZonotope_split_dep_factor)
        .def("longest_gen_factor", &PolyZonotope::longest_gen_factor,
             docs::PolyZonotope_longest_gen_factor)
        .def("split_longest_gen", &PolyZonotope::split_longest_gen,
             docs::PolyZonotope_split_longest_gen)
        .def_static("stack", &PolyZonotope::stack, py::arg("sets"), docs::PolyZonotope_stack)
        .def("subs", &PolyZonotope::subs, py::arg("pZin"), py::arg("id") = py::none(),
             docs::PolyZonotope_subs)
        .def("sum", &aux_sum, py::arg("list"), docs::PolyZonotope_sum_vectorPolyZonotope)
        .def(
            "sum", [](const PolyZonotope &P, int64_t axis) { return P.sum(axis); }, py::arg("axis"),
            docs::PolyZonotope_sum_I)
        .def("with_elem_shape", &elem_shaped<PolyZonotope>, py::arg("shape"),
             docs::with_tensor_shape)
        .def("matmul", &PolyZonotope::matmul, py::arg("S"), docs::PolyZonotope_matmul)
        .def("exact_matmul", &PolyZonotope::exact_matmul, py::arg("S"),
             docs::PolyZonotope_exact_matmul)
        .def("times", &aux_times, py::arg("factor"), docs::PolyZonotope_times)
        .def("exact_times", &PolyZonotope::exact_times, py::arg("S"),
             docs::PolyZonotope_exact_times)
        .def("support_function", &aux_support_function, py::arg("d"), py::arg("type") = "upper",
             py::arg("method") = py::none(), py::arg("splits") = 8,
             docs::PolyZonotope_support_function)
        .def("support_function", &aux_support_function_by, py::arg("d"), py::arg("type"),
             py::arg("method"), py::arg("splits") = 8, docs::PolyZonotope_support_function)
        .def("support_function_range", &aux_support_function_range, py::arg("d"),
             py::arg("method") = py::none(), py::arg("splits") = 8,
             docs::PolyZonotope_support_function_range);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
