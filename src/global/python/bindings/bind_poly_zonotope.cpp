// bind_poly_zonotope - the Python binding of poly zonotope
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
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


// ===========================================  MAIN  =========================================== //

void bind_poly_zonotope(py::module_ &m) {
    py::class_<PolyZonotope, ContSet>(m, "PolyZonotope", docs::PolyZonotope)
        .def(py::init<const Zonotope &>(), py::arg("Z"), docs::PolyZonotope_PolyZonotope_9)
        .def(py::init<const Interval &>(), py::arg("I"), docs::PolyZonotope_PolyZonotope_10)
        .def(py::init<const ConZonotope &>(), py::arg("cz"), docs::PolyZonotope_PolyZonotope)
        .def(py::init<const Capsule &>(), py::arg("C"), docs::PolyZonotope_PolyZonotope_2)
        .def(py::init<const Ellipsoid &>(), py::arg("E"), docs::PolyZonotope_PolyZonotope_3)
        .def(py::init<const Polytope &>(), py::arg("P"), docs::PolyZonotope_PolyZonotope_4)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), docs::PolyZonotope_PolyZonotope_5)
        .def(py::init([](const py::object &c, const py::object &G, const py::object &GI,
                         const py::object &E, const py::object &id) {
                 const Tensor center = point_of(c, "the center");
                 const Tensor dependent = generators_from_python(G, center, "G");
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
                 return PolyZonotope(center, dependent, generators_from_python(GI, center, "GI"),
                                     std::move(exps), std::move(ids));
             }),
             py::arg("c"), py::arg("G") = py::none(), py::arg("GI") = py::none(),
             py::arg("E") = py::none(), py::arg("id") = py::none(),
             docs::PolyZonotope_PolyZonotope_6)
        // the stored parts as arrays
        .def_property_readonly(
            "c", [](const PolyZonotope &P) { return matrix(P.center()); }, "The center c (n)")
        .def_property_readonly(
            "G", [](const PolyZonotope &P) { return matrix(P.generators()); },
            "The dependent generators G (h, n), one per row")
        .def_property_readonly(
            "GI", [](const PolyZonotope &P) { return matrix(P.independent_generators()); },
            "The independent generators GI (q, n), one per row")
        // the exponents as the matrix E (p, h) of CORA
        .def_property_readonly(
            "E",
            [](const PolyZonotope &P) {
                const auto p = P.num_factors(), h = P.num_dependent();
                py::array_t<int64_t> out({p, h});
                auto view = out.mutable_unchecked<2>();
                for (int64_t i = 0; i < p; ++i) {
                    for (int64_t j = 0; j < h; ++j) {
                        view(i, j) = P.exponents()[std::size_t(j)][std::size_t(i)];
                    }
                }
                return out;
            },
            "The exponent matrix E (p, h)")
        .def_property_readonly(
            "id", [](const PolyZonotope &P) { return P.ids(); }, "The identifiers (p)")
        // the C++ names of the same parts (the CORA names above stay as aliases)
        .def_property_readonly(
            "center", [](const PolyZonotope &P) { return matrix(P.center()); },
            docs::PolyZonotope_center)
        .def_property_readonly(
            "generators", [](const PolyZonotope &P) { return matrix(P.generators()); },
            docs::PolyZonotope_generators)
        .def_property_readonly(
            "independent_generators",
            [](const PolyZonotope &P) { return matrix(P.independent_generators()); },
            docs::PolyZonotope_independent_generators)
        // the next step of the same case
        .def_property_readonly(
            "exponents", [](const py::object &P) -> py::object { return P.attr("E"); },
            docs::PolyZonotope_exponents)
        .def_property_readonly(
            "ids", [](const PolyZonotope &P) { return P.ids(); }, docs::PolyZonotope_ids)
        .def_property_readonly("num_dependent", &PolyZonotope::num_dependent,
                               docs::PolyZonotope_num_dependent)
        .def_property_readonly("num_factors", &PolyZonotope::num_factors,
                               docs::PolyZonotope_num_factors)
        .def("compact_gens", &PolyZonotope::compact_gens, docs::PolyZonotope_compact_gens)
        .def_static("origin", &PolyZonotope::origin, py::arg("n"), docs::PolyZonotope_origin)
        .def_static("fresh_ids", &PolyZonotope::fresh_ids, py::arg("count"),
                    docs::PolyZonotope_fresh_ids)
        // the conversion, the sums and the maps
        .def("zonotope", &PolyZonotope::zonotope, docs::PolyZonotope_zonotope)
        .def(
            "plus",
            [](const PolyZonotope &P, const py::object &S) {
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
            },
            py::arg("S"), docs::PolyZonotope_plus)
        // the sum with shared factors, and the maps
        .def("exact_plus", &PolyZonotope::exact_plus, py::arg("S"), docs::PolyZonotope_exact_plus)
        .def(
            "linear_map",
            [](const PolyZonotope &P, const py::object &M) {
                if (py::isinstance<Interval>(M)) {
                    return P.linear_map(py::cast<Interval>(M));
                }
                return P.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), docs::PolyZonotope_linear_map)
        // the hull, the product and the reduction
        .def(
            "enclose",
            [](const PolyZonotope &P, const ContSet &S) {
                return P.enclose(dynamic_cast<const PolyZonotope &>(S));
            },
            py::arg("S"), docs::PolyZonotope_enclose)
        .def("cart_prod", &PolyZonotope::cart_prod, py::arg("Z"), docs::PolyZonotope_cart_prod)
        .def("reduce", &PolyZonotope::reduce, py::arg("order") = 1, docs::PolyZonotope_reduce)
        // the quadratic map
        .def(
            "quad_map",
            [](const PolyZonotope &P, const std::vector<py::object> &Q) {
                // the matrices Q[i] of the map
                std::vector<Tensor> matrices;
                matrices.reserve(Q.size());
                for (const py::object &q : Q) {
                    matrices.push_back(tensor_of(q, "a matrix of Q"));
                }
                return P.quad_map(matrices);
            },
            py::arg("Q"), docs::PolyZonotope_quad_map)
        // the matrix product and the polynomial
        .def("matrix_map", &PolyZonotope::matrix_map, py::arg("S"), py::arg("n"), py::arg("k"),
             py::arg("m"), docs::PolyZonotope_matrix_map)
        .def(
            "polynomial_map",
            [](const PolyZonotope &P, const py::object &coeff, const py::object &E) {
                const Tensor C = tensor_of(coeff, "coeff");
                return P.polynomial_map(C, exponents_from_python(E, std::size_t(C.shape()[1])));
            },
            py::arg("coeff"), py::arg("E"), docs::PolyZonotope_polynomial_map)
        // cubic map
        .def(
            "cubic_map",
            [](const PolyZonotope &P, const py::list &T, const std::optional<Indices> &ind) {
                return P.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(), docs::PolyZonotope_cubic_map)
        .def("linear_combination",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("S"), docs::PolyZonotope_linear_combination)
        .def("linear_combination",
             py::overload_cast<const Zonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("Z"), docs::PolyZonotope_linear_combination_2)
        .def("linear_combination",
             py::overload_cast<const Interval &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("I"), docs::PolyZonotope_linear_combination_3)
        // the hull and the derivatives
        .def("convex_hull", py::overload_cast<>(&PolyZonotope::convex_hull, py::const_),
             docs::PolyZonotope_convex_hull)
        .def("convex_hull",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("S"), docs::PolyZonotope_convex_hull_2)
        .def("convex_hull",
             py::overload_cast<const Zonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("Z"), docs::PolyZonotope_convex_hull_3)
        .def("convex_hull",
             py::overload_cast<const Interval &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("I"), docs::PolyZonotope_convex_hull_4)
        .def("jacobian", &PolyZonotope::jacobian, py::arg("id") = py::none(),
             docs::PolyZonotope_jacobian)
        .def("outer_approx", &PolyZonotope::outer_approx, py::arg("tol"), py::arg("id"),
             docs::PolyZonotope_outer_approx)
        // the grouping by exponents
        .def("part_zonotope", &PolyZonotope::part_zonotope, py::arg("id"),
             docs::PolyZonotope_part_zonotope)
        // the canonical form
        .def(
            "compact",
            [](const PolyZonotope &P, const std::optional<std::string> &method, Tol) {
                if (method && *method != "all") {
                    CORA_FAIL(Error::no_specific_alg, "compact: a polynomial zonotope has the "
                                                      "method 'all' only, got '" +
                                                          *method + "'");
                }
                return P.compact();
            },
            py::arg("method") = py::none(), py::arg("tol") = py::none(), docs::PolyZonotope_compact)
        // the identifiers and the factors
        .def(
            "get_subset",
            [](const PolyZonotope &P, const std::vector<int64_t> &ids, const py::object &val) {
                if (py::isinstance<Interval>(val)) {
                    return P.get_subset(ids, py::cast<Interval>(val));
                }
                return P.get_subset(ids, tensor_of(val, "val"));
            },
            py::arg("id"), py::arg("val"), docs::PolyZonotope_get_subset)
        .def(
            "replace_id",
            [](const PolyZonotope &P, const std::vector<int64_t> &old_ids,
               const std::optional<std::vector<int64_t>> &new_ids) {
                return new_ids ? P.replace_id(old_ids, *new_ids) : P.replace_id(old_ids);
            },
            py::arg("id_old"), py::arg("id_new") = py::none(), docs::PolyZonotope_replace_id)
        // adding and removing factors
        .def("restore_id", &PolyZonotope::restore_id, py::arg("id"), docs::PolyZonotope_restore_id)
        .def("rm_id", &PolyZonotope::rm_id, py::arg("id"), docs::PolyZonotope_rm_id)
        .def("only_id", &PolyZonotope::only_id, py::arg("id"), docs::PolyZonotope_only_id)
        // the independent part, the empty set and the comparison
        .def("no_indep", &PolyZonotope::no_indep, docs::PolyZonotope_no_indep)
        .def_static("empty", &PolyZonotope::empty, py::arg("n") = 0, docs::PolyZonotope_empty)
        .def(
            "isequal",
            [](const PolyZonotope &P, const py::object &S, Tol tol) {
                // a zonotope or an interval is compared as a polynomial zonotope
                if (py::isinstance<Zonotope>(S)) {
                    return P.isequal(py::cast<Zonotope>(S), tol);
                }
                if (py::isinstance<Interval>(S)) {
                    return P.isequal(py::cast<Interval>(S), tol);
                }
                return P.isequal(py::cast<PolyZonotope>(S), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(), docs::PolyZonotope_isequal)
        // sums, stacks and substitutions
        .def(
            "sum",
            [](const PolyZonotope &P, const std::vector<PolyZonotope> &list) {
                return P.sum(list);
            },
            py::arg("list"), docs::PolyZonotope_sum)
        .def_static("stack", &PolyZonotope::stack, py::arg("sets"), docs::PolyZonotope_stack)
        // the factors fixed to values or replaced by polynomials
        .def(
            "resolve",
            [](const PolyZonotope &P, const py::object &x,
               const std::optional<std::vector<int64_t>> &ids) {
                return P.resolve(tensor_of(x, "x"), ids);
            },
            py::arg("x"), py::arg("id") = py::none(), docs::PolyZonotope_resolve)
        .def("subs", &PolyZonotope::subs, py::arg("pZin"), py::arg("id") = py::none(),
             docs::PolyZonotope_subs)
        // restructuring and the type test
        .def("restructure", &PolyZonotope::restructure, docs::PolyZonotope_restructure)
        .def("representsa", &PolyZonotope::representsa, py::arg("type"),
             py::arg("tol") = py::none(), docs::PolyZonotope_representsa)
        // the halves along a dependent factor
        .def("split_dep_factor", &PolyZonotope::split_dep_factor, py::arg("id"),
             docs::PolyZonotope_split_dep_factor)
        .def("split_longest_gen", &PolyZonotope::split_longest_gen,
             docs::PolyZonotope_split_longest_gen)
        // CORA's approximate test: False is certain
        .def(
            "is_intersecting",
            [](const PolyZonotope &P, const Polytope &S, const std::string &method, Tol tol) {
                return P.is_intersecting(S, method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::PolyZonotope_is_intersecting_2);
    m.attr("PolyZonotope").attr("__array_ufunc__") = py::none();
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
