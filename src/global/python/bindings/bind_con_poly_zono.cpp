// bind_con_poly_zono - the Python binding of con poly zono
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/methods.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/methods.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/taylm/taylm.h"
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

/// The exponents as a matrix (p, cols): one column per generator or monomial.
py::array_t<int64_t> exponents_to_python(const Exponents &E, int64_t p) {
    const auto cols = int64_t(E.size());
    py::array_t<int64_t> out({p, cols});
    auto view = out.mutable_unchecked<2>();
    for (int64_t i = 0; i < p; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            view(i, j) = E[std::size_t(j)][std::size_t(i)];
        }
    }
    return out;
}

/// The exponents of Python for `cols` columns of p entries: none is no column (p entries each).
Exponents exponents_or_none(const py::object &E, std::size_t cols, std::size_t p) {
    if (E.is_none() && cols == 0) {
        return {};
    }
    Exponents out = exponents_from_python(E, cols);
    // every column has an entry per factor
    for (const std::vector<int> &col : out) {
        if (col.size() != p) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "every exponent column needs one entry per factor");
        }
    }
    return out;
}

/// A PolyLevelSet from Python arguments.
auto aux_level_set_from_matrix(const py::object &A, const py::object &b, const py::object &R,
                               int64_t p) {
    const Tensor coeff = tensor_of(A, "A");
    return PolyLevelSet(coeff, point_of(b, "b"),
                        exponents_or_none(R, std::size_t(coeff.shape()[1]), std::size_t(p)), p);
}

/// PolyLevelSet `contains` for Python.
auto aux_contains(const PolyLevelSet &P, const py::object &x, Tol tol) {
    return values(P.contains(tensor_of(x, "the points"), tol));
}

/// A ConPolyZono from Python arguments.
auto aux_from_generators(const py::object &c, const py::object &G, const py::object &E,
                         const py::object &A, const py::object &b, const py::object &EC,
                         const py::object &GI, const py::object &id) {
    const Tensor center = given(point_of(c, "the center"), "the center");
    const Tensor dependent = given(generators_from_python(G, center, "G"), "G");
    const auto h = std::size_t(dependent.shape()[0]);
    Exponents exps = exponents_from_python(E, h);
    // new identifiers unless they are given
    std::vector<int64_t> ids;
    if (id.is_none()) {
        const std::size_t p = exps.empty() ? 0 : exps.front().size();
        ids = PolyZonotope::fresh_ids(int64_t(p));
    } else {
        ids = py::cast<std::vector<int64_t>>(id);
    }
    // the rows: none without A
    const Tensor coeff = A.is_none() ? center.zeros_like({0, 0}) : given(tensor_of(A, "A"), "A");
    const Tensor rhs = b.is_none() ? center.zeros_like({0}) : given(point_of(b, "b"), "b");
    Exponents cexps = exponents_or_none(EC, std::size_t(coeff.shape()[1]), ids.size());
    return ConPolyZono(center, dependent, std::move(exps), coeff, rhs, std::move(cexps),
                       given(generators_from_python(GI, center, "GI"), "GI"), ids);
}

/// ConPolyZono `E` for Python.
auto aux_E(const ConPolyZono &S) {
    return exponents_to_python(S.exponents(), int64_t(S.ids().size()));
}

/// ConPolyZono `EC` for Python.
auto aux_EC(const ConPolyZono &S) {
    return exponents_to_python(S.constraint_exponents(), int64_t(S.ids().size()));
}

/// ConPolyZono `unite` for Python: with a constrained polynomial zonotope or a set that converts.
auto aux_unite(const ConPolyZono &S, const py::object &other) {
    if (py::isinstance<PolyZonotope>(other)) {
        return S.unite(py::cast<PolyZonotope>(other));
    }
    if (py::isinstance<Zonotope>(other)) {
        return S.unite(py::cast<Zonotope>(other));
    }
    if (py::isinstance<ConZonotope>(other)) {
        return S.unite(py::cast<ConZonotope>(other));
    }
    if (py::isinstance<Interval>(other)) {
        return S.unite(py::cast<Interval>(other));
    }
    return S.unite(py::cast<ConPolyZono>(other));
}

/// ConPolyZono `enclose` for Python: with a matrix and a zonotope or an interval.
auto aux_enclose_map(const ConPolyZono &S, const py::object &M, const py::object &other) {
    return py::isinstance<Zonotope>(other)
               ? S.enclose(tensor_of(M, "the matrix"), py::cast<Zonotope>(other))
               : S.enclose(tensor_of(M, "the matrix"), py::cast<Interval>(other));
}

/// ConPolyZono `enclose` for Python: a ContSet, as the base class takes it.
auto aux_enclose(const ConPolyZono &S, const ContSet &T) {
    return S.enclose(dynamic_cast<const ConPolyZono &>(T));
}

/// ConPolyZono `isequal` for Python.
auto aux_isequal(const ConPolyZono &S, const py::object &T, Tol tol) {
    return S.isequal(py::cast<ConPolyZono>(T), tol);
}

/// ConPolyZono `linear_map` for Python.
auto aux_linear_map(const ConPolyZono &S, const py::object &M) {
    return S.linear_map(tensor_of(M, "the matrix"));
}

/// ConPolyZono `plus` for Python.
auto aux_plus(const ConPolyZono &S, const py::object &T) {
    if (py::isinstance<ConPolyZono>(T)) {
        return S.plus(py::cast<ConPolyZono>(T));
    }
    if (py::isinstance<Zonotope>(T)) {
        return S.plus(py::cast<Zonotope>(T));
    }
    return S.plus(point_of(T, "the point"));
}

/// ConPolyZono `is_intersecting` for Python: any set it has a test for.
auto aux_is_intersecting(const ConPolyZono &P, const ContSet &S, Tol tol) {
    return P.is_intersecting(S, tol);
}

/// ConPolyZono `mink_diff` for Python.
auto aux_mink_diff(const ConPolyZono &P, const py::object &S,
                   const std::optional<std::string> &method) {
    if (py::isinstance<ContSet>(S)) {
        return object_of(P.mink_diff(set_of(S), method));
    }
    return py::cast(P.mink_diff(point_of(S, "the point")));
}

/// ConPolyZono `quad_map` for Python.
auto aux_quad_map(const ConPolyZono &S, const std::vector<py::object> &Q) {
    // the matrices Q[i] of the map
    std::vector<Tensor> matrices;
    matrices.reserve(Q.size());
    for (const py::object &q : Q) {
        matrices.push_back(tensor_of(q, "a matrix of Q"));
    }
    return S.quad_map(matrices);
}

/// ConPolyZono `support_function` for Python; None as the method: the bound of support_function(d).
auto aux_support_function(const ConPolyZono &S, const py::object &d, const std::string &type,
                          const std::optional<std::string> &method, int splits) {
    const Tensor dir = point_of(d, "the direction");
    return values(method ? S.support_function(dir, type, *method, splits)
                         : S.support_function(dir, type));
}

/// ConPolyZono `support_function_range` for Python.
Interval aux_support_function_range(const ConPolyZono &S, const py::object &d,
                                    const std::optional<std::string> &method, int splits) {
    const Tensor dir = point_of(d, "the direction");
    return method ? S.support_function_range(dir, *method, splits) : S.support_function_range(dir);
}

/// ConPolyZono `interval` for Python; None as the method: the closed form without the constraints.
Interval aux_interval(const ConPolyZono &S, const std::optional<std::string> &method) {
    return method ? S.interval(*method) : S.interval();
}

ConPolyZono aux_rescale_by(const ConPolyZono &S, const py::function &method) {
    const auto given = given_method(sets::methods::con_poly_zono_contraction(), method);
    return S.rescale(kGiven);
}

Zonotope aux_zonotope_by(const ConPolyZono &S, const py::function &method) {
    const auto given = given_method(sets::methods::con_poly_zono_contraction(), method);
    return S.zonotope(kGiven);
}

ConZonotope aux_con_zonotope_by(const ConPolyZono &S, const std::string &type,
                                const py::function &method) {
    const auto given = given_method(sets::methods::con_poly_zono_contraction(), method);
    return S.con_zonotope(type, kGiven);
}

Polytope aux_polytope_by(const ConPolyZono &S, const std::string &type,
                         const py::function &method) {
    const auto given = given_method(sets::methods::con_poly_zono_contraction(), method);
    return S.polytope(type, kGiven);
}

bool aux_is_empty_by(const ConPolyZono &S, const py::function &method, int iterations, int splits) {
    const auto given = given_method(sets::methods::con_poly_zono_contraction(), method);
    return S.is_empty_by_contraction(kGiven, iterations, splits);
}

Interval aux_interval_by(const ConPolyZono &S, const py::function &method) {
    const auto given = given_method(sets::methods::con_poly_zono_interval(), method);
    return S.interval(kGiven);
}

Ellipsoid aux_ellipsoid_by(const ConPolyZono &S, const py::function &method) {
    const auto given = given_method(sets::methods::poly_zonotope_support_function(), method);
    return S.ellipsoid(kGiven);
}

py::object aux_support_function_by(const ConPolyZono &S, const py::object &d,
                                   const std::string &type, const py::function &method,
                                   int splits) {
    const auto given = given_method(sets::methods::con_poly_zono_support_function(), method);
    return values(S.support_function(point_of(d, "the direction"), type, kGiven, splits));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_con_poly_zono(py::module_ &m) {
    // PolyLevelSet --------------------------------------------------------------------------------

    py::class_<PolyLevelSet>(m, "PolyLevelSet", docs::PolyLevelSet)
        .def(py::init(&aux_level_set_from_matrix), py::arg("A"), py::arg("b"), py::arg("R"),
             py::arg("p"), docs::PolyLevelSet_PolyLevelSet)
        .def_property_readonly(
            "A", [](const PolyLevelSet &P) { return matrix(P.A()); }, docs::PolyLevelSet_A)
        .def_property_readonly(
            "b", [](const PolyLevelSet &P) { return matrix(P.b()); }, docs::PolyLevelSet_b)
        .def_property_readonly(
            "R",
            [](const PolyLevelSet &P) { return exponents_to_python(P.exponents(), P.num_vars()); },
            "The exponents (p, q) of the monomials")
        .def_property_readonly("num_rows", &PolyLevelSet::num_rows, docs::PolyLevelSet_num_rows)
        .def_property_readonly("num_vars", &PolyLevelSet::num_vars, docs::PolyLevelSet_num_vars)
        .def("lhs", &PolyLevelSet::lhs, py::arg("ids"), docs::PolyLevelSet_lhs)
        .def("level_set", &PolyLevelSet::level_set, docs::PolyLevelSet_level_set)
        .def("contains", &aux_contains, py::arg("x"), py::arg("tol") = py::none(),
             docs::PolyLevelSet_contains)
        .def("cart_prod", &PolyLevelSet::cart_prod, py::arg("P"), docs::PolyLevelSet_cart_prod)
        .def("compact", &PolyLevelSet::compact, docs::PolyLevelSet_compact)
        .def("get_subset", &PolyLevelSet::get_subset, py::arg("k"), py::arg("cen"), py::arg("rad"),
             docs::PolyLevelSet_get_subset);

    py::class_<ConPolyZono, ContSet> cls(m, "ConPolyZono", docs::ConPolyZono);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const Zonotope &>(), py::arg("Z"), docs::ConPolyZono_ConPolyZono_Zonotope)
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"),
             docs::ConPolyZono_ConPolyZono_PolyZonotope)
        .def(py::init<const ConZonotope &>(), py::arg("cz"),
             docs::ConPolyZono_ConPolyZono_ConZonotope)
        .def(py::init<const Ellipsoid &>(), py::arg("E"), docs::ConPolyZono_ConPolyZono_Ellipsoid)
        .def(py::init<const Capsule &>(), py::arg("C"), docs::ConPolyZono_ConPolyZono_Capsule)
        .def(py::init<const Polytope &>(), py::arg("P"), docs::ConPolyZono_ConPolyZono_Polytope)
        .def(py::init<const Interval &>(), py::arg("I"), docs::ConPolyZono_ConPolyZono_Interval)
        .def(py::init<const SpectraShadow &>(), py::arg("S"),
             docs::ConPolyZono_ConPolyZono_SpectraShadow)
        .def(py::init<const std::vector<Taylm> &>(), py::arg("T"),
             docs::ConPolyZono_ConPolyZono_vectorTaylm)
        .def(py::init<PolyZonotope, PolyLevelSet>(), py::arg("pZ"), py::arg("cons"),
             docs::ConPolyZono_ConPolyZono_PolyZonotope_PolyLevelSet)
        .def(
            py::init(&aux_from_generators), py::arg("c"), py::arg("G") = py::none(),
            py::arg("E") = py::none(), py::arg("A") = py::none(), py::arg("b") = py::none(),
            py::arg("EC") = py::none(), py::arg("GI") = py::none(), py::arg("id") = py::none(),
            docs::
                ConPolyZono_ConPolyZono_Tensor_Tensor_Exponents_Tensor_Tensor_Exponents_Tensor_vectorint64t);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("poly_part", &ConPolyZono::poly_part, docs::ConPolyZono_poly_part)
        .def_property_readonly("constraints", &ConPolyZono::constraints,
                               docs::ConPolyZono_constraints)
        .def_property_readonly(
            "c", [](const ConPolyZono &S) { return matrix(S.c()); }, docs::ConPolyZono_c)
        .def_property_readonly(
            "G", [](const ConPolyZono &S) { return matrix(S.generators()); },
            "The dependent generators G (h, n), one per row")
        .def_property_readonly("E", &aux_E, "The exponent matrix E (p, h)")
        .def_property_readonly(
            "GI", [](const ConPolyZono &S) { return matrix(S.independent_generators()); },
            "The independent generators GI (r, n), one per row")
        .def_property_readonly(
            "id", [](const ConPolyZono &S) { return S.ids(); }, "The identifiers (p)")
        .def_property_readonly(
            "A", [](const ConPolyZono &S) { return matrix(S.A()); }, docs::ConPolyZono_A)
        .def_property_readonly(
            "b", [](const ConPolyZono &S) { return matrix(S.b()); }, docs::ConPolyZono_b)
        .def_property_readonly("EC", &aux_EC,
                               "The exponents EC (p, q) of the constraint's monomials")
        .def("poly_zonotope", &ConPolyZono::poly_zonotope, docs::ConPolyZono_poly_zonotope);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("con_zonotope", &ConPolyZono::con_zonotope, py::arg("method") = "all",
            py::arg("contraction") = "linearize", docs::ConPolyZono_con_zonotope)
        .def("ellipsoid", &ConPolyZono::ellipsoid, py::arg("method") = "split",
             docs::ConPolyZono_ellipsoid)
        .def("interval", &aux_interval, py::arg("method") = py::none(), docs::ConPolyZono_interval)
        .def("polytope", &ConPolyZono::polytope, py::arg("method") = "all",
             py::arg("contraction") = "linearize", docs::ConPolyZono_polytope)
        .def("zonotope", &ConPolyZono::zonotope, py::arg("method") = "linearize",
             docs::ConPolyZono_zonotope)
        .def("zonotope", &aux_zonotope_by, py::arg("method"),
             "By an own contraction of the factors")
        .def("con_zonotope", &aux_con_zonotope_by, py::arg("method"), py::arg("contraction"),
             "By an own contraction of the factors")
        .def("polytope", &aux_polytope_by, py::arg("method"), py::arg("contraction"),
             "By an own contraction of the factors")
        .def("interval", &aux_interval_by, py::arg("method"), "The interval by a function f(S)")
        .def("ellipsoid", &aux_ellipsoid_by, py::arg("method"),
             "The ellipsoid with a bound f(S, d)");


    // Operations ----------------------------------------------------------------------------------

    cls.def("cart_prod", &ConPolyZono::cart_prod, py::arg("S"), docs::ConPolyZono_cart_prod)
        .def("compact", &ConPolyZono::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(), docs::ConPolyZono_compact)
        .def("convex_hull", &ConPolyZono::convex_hull, py::arg("S"), docs::ConPolyZono_convex_hull)
        .def("enclose", &aux_enclose, py::arg("S"), docs::ConPolyZono_enclose_ConPolyZono)
        .def("enclose", &aux_enclose_map, py::arg("M"), py::arg("S"),
             docs::ConPolyZono_enclose_Tensor_Zonotope)
        .def_static("empty", &ConPolyZono::empty, py::arg("n"), docs::ConPolyZono_empty)
        .def("exact_plus", &ConPolyZono::exact_plus, py::arg("S"), docs::ConPolyZono_exact_plus)
        .def_static("generate_random", &ConPolyZono::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("nr_generators") = py::none(),
                    py::arg("nr_constraints") = py::none(), py::arg("nr_factors") = py::none(),
                    py::arg("nr_ind_generators") = py::none(), docs::ConPolyZono_generate_random)
        .def("get_subset", &ConPolyZono::get_subset, py::arg("id"), py::arg("val"),
             docs::ConPolyZono_get_subset)
        .def("intersect", &ConPolyZono::intersect, py::arg("S"), docs::ConPolyZono_intersect)
        .def("dependent", &ConPolyZono::dependent, docs::ConPolyZono_dependent)
        .def("isequal", &aux_isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::ConPolyZono_isequal)
        .def("linear_combination", &ConPolyZono::linear_combination, py::arg("S"),
             docs::ConPolyZono_linear_combination)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::ConPolyZono_linear_map)
        .def_static("origin", &ConPolyZono::origin, py::arg("n"), docs::ConPolyZono_origin)
        .def("plus", &aux_plus, py::arg("S"), docs::ConPolyZono_plus_ConPolyZono)
        .def("contains", &contains_of<ConPolyZono>, py::arg("S"), py::arg("method") = "approx",
             py::arg("tol") = py::none(), docs::ContSet_contains)
        .def("contains_certified", &ConPolyZono::contains_certified, py::arg("S"),
             py::arg("method") = "approx", py::arg("tol") = py::none(),
             docs::ConPolyZono_contains_certified)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("tol") = py::none(),
             docs::ConPolyZono_is_intersecting_ContSet_Tol)
        .def("mink_diff", &aux_mink_diff, py::arg("S2"), py::arg("method") = py::none(),
             docs::ConPolyZono_mink_diff)
        .def("quad_map", &aux_quad_map, py::arg("Q"), docs::ConPolyZono_quad_map)
        .def("reduce", &ConPolyZono::reduce, py::arg("order") = 1, docs::ConPolyZono_reduce)
        .def("representsa", &ConPolyZono::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::ConPolyZono_representsa)
        .def("reduce_constraints", &ConPolyZono::reduce_constraints, py::arg("nr_con") = py::none(),
             docs::ConPolyZono_reduce_constraints)
        .def("rescale", &ConPolyZono::rescale, py::arg("method") = "forwardBackward",
             docs::ConPolyZono_rescale)
        .def("rescale", &aux_rescale_by, py::arg("method"), "By an own contraction of the factors")
        .def("split", &ConPolyZono::split, py::arg("dim"), py::arg("I") = py::none(),
             docs::ConPolyZono_split)
        .def("split_dep_factor", &ConPolyZono::split_dep_factor, py::arg("id"),
             docs::ConPolyZono_split_dep_factor)
        .def("longest_gen_factor", &ConPolyZono::longest_gen_factor,
             docs::ConPolyZono_longest_gen_factor)
        .def("is_empty_by_contraction", &ConPolyZono::is_empty_by_contraction,
             py::arg("method") = "linearize", py::arg("iterations") = 1, py::arg("splits") = 0,
             docs::ConPolyZono_is_empty_by_contraction)
        .def("is_empty_by_contraction", &aux_is_empty_by, py::arg("method"),
             py::arg("iterations") = 1, py::arg("splits") = 0,
             "By an own contraction of the factors")
        .def("split_longest_gen", &ConPolyZono::split_longest_gen,
             docs::ConPolyZono_split_longest_gen)
        .def("support_function", &aux_support_function, py::arg("d"), py::arg("type") = "upper",
             py::arg("method") = py::none(), py::arg("splits") = 8,
             docs::ConPolyZono_support_function)
        .def("support_function", &aux_support_function_by, py::arg("d"), py::arg("type"),
             py::arg("method"), py::arg("splits") = 8, "The bound by a function f(S, d, splits)")
        .def("support_function_range", &aux_support_function_range, py::arg("d"),
             py::arg("method") = py::none(), py::arg("splits") = 8,
             docs::ConPolyZono_support_function_range)
        .def("unite", &aux_unite, py::arg("S"), docs::ConPolyZono_unite_ConPolyZono);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
