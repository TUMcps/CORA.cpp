// bind_con_zonotope - the Python binding of con zonotope
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/con_zonotope/methods.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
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

/// The operators with numbers and arrays: s * S, M * S and M @ S (the linear map), S + v, S - v,
/// -S. What an operator does not understand it hands back to Python
/// (NotImplemented), which raises the TypeError.


// ConZonotope -------------------------------------------------------------------------------------

/// A constrained zonotope from Python: a ConZonotope, or a zonotope or an interval as one.
ConZonotope con_zonotope_of(const py::handle &o) {
    if (py::isinstance<ConZonotope>(o)) {
        return py::cast<ConZonotope>(o);
    }
    if (py::isinstance<Zonotope>(o)) {
        return ConZonotope(py::cast<Zonotope>(o));
    }
    if (py::isinstance<Interval>(o)) {
        return ConZonotope(py::cast<Interval>(o));
    }
    CORA_FAIL(Error::wrong_value, "expected a ConZonotope, a Zonotope or an Interval");
}

/// A ConZonotope from Python arguments.
auto aux_from_constraints(const py::object &c, const py::object &G, const py::object &A,
                          const py::object &b, const ElemShape &elem_shape) {
    // constraints are given together or not at all
    if (A.is_none() != b.is_none()) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "give the constraint matrix and the offset together");
    }
    if (elem_shape) {
        const Tensor center = given(tensor_of(c, "the center"), "the center");
        const Tensor G_rows = given(tensor_of(G, "G"), "G");
        return A.is_none() ? ConZonotope::tensor(center, G_rows, *elem_shape)
                           : ConZonotope::tensor(center, G_rows, tensor_of(A, "A"),
                                                 point_of(b, "b"), *elem_shape);
    }
    if (A.is_none()) {
        return ConZonotope(given(point_of(c, "the center"), "the center"),
                           given(tensor_of(G, "G"), "G"));
    }
    // the set with its constraints
    return ConZonotope(given(point_of(c, "the center"), "the center"),
                       given(tensor_of(G, "G"), "G"), given(tensor_of(A, "A"), "A"),
                       given(point_of(b, "b"), "b"));
}

/// ConZonotope `approximate_bounds` for Python.
auto aux_approximate_bounds(const py::object &c, const py::object &G, const py::object &A,
                            const py::object &b, const py::object &dr, int num_union_const,
                            const std::string &method, int max_iter, bool batch_union,
                            const std::string &order, int dual_max_iter, double dual_step_size) {
    ConZonotope::BoundsOptions options;
    options.dual_max_iter = dual_max_iter;
    options.dual_step_size = dual_step_size;
    options.method = method;
    options.order = order;
    options.max_iter = max_iter;
    options.batch_union = batch_union;
    const ConZonotope::Bounds r = ConZonotope::approximate_bounds(
        point_of(c, "c"), tensor_of(G, "G"), tensor_of(A, "A"), point_of(b, "b"),
        dr.is_none() ? std::nullopt : std::optional<Tensor>(point_of(dr, "dr")), num_union_const,
        options);
    // the bounds of a constrained zonotope
    return py::make_tuple(values(r.l), values(r.u), values(r.bl), values(r.bu));
}

/// ConZonotope `cart_prod` for Python.
auto aux_cart_prod(const ConZonotope &Z, const py::object &S) {
    if (py::isinstance<ContSet>(S)) {
        return Z.cart_prod(con_zonotope_of(S));
    }
    // Cartesian products
    return Z.cart_prod(point_of(S, "the point"));
}

/// ConZonotope `con_intersect` for Python.
auto aux_con_intersect(const ConZonotope &Z, const ConZonotope &Z2, const py::object &M) {
    return Z.con_intersect(Z2, tensor_of(M, "M"));
}

/// ConZonotope `contains` for Python.
py::object aux_contains(const ConZonotope &Z, const py::object &S, const std::string &method,
                        Tol tol) {
    if (py::isinstance<ConZonotope>(S)) {
        return py::bool_(Z.contains(py::cast<ConZonotope>(S), method, tol));
    }
    if (py::isinstance<Zonotope>(S)) {
        return py::bool_(Z.contains(py::cast<Zonotope>(S), method, tol));
    }
    if (py::isinstance<Interval>(S)) {
        return py::bool_(Z.contains(py::cast<Interval>(S), method, tol));
    }
    // a set of another class
    if (py::isinstance<ContSet>(S)) {
        const ContSet &other = py::cast<const ContSet &>(S);
        return py::bool_(Z.contains(other, method, tol));
    }
    return values(Z.contains(point_of(S, "the points"), method, tol));
}

/// ConZonotope `contains` for Python, a search with its own random numbers.
py::object aux_contains_rng(const ConZonotope &Z, const py::object &S, const std::string &method,
                            cora::Rng &rng, const std::optional<int64_t> &max_eval, Tol tol) {
    return py::bool_(Z.contains(py::cast<ConZonotope>(S), method, rng, max_eval, tol));
}

py::object aux_contains_by(const ConZonotope &Z, const py::object &S, const py::function &method,
                           Tol tol) {
    const auto given = given_method(sets::methods::con_zonotope_contains(), method);
    return aux_contains(Z, S, kGiven, tol);
}

/// ConZonotope `convex_hull` for Python.
auto aux_convex_hull(const ConZonotope &Z, const py::object &S, const std::string &method) {
    if (py::isinstance<py::list>(S)) {
        std::vector<ConZonotope> others;
        for (const py::handle &o : S) {
            others.push_back(con_zonotope_of(o));
        }
        return Z.convex_hull(others);
    }
    if (py::isinstance<ContSet>(S)) {
        return Z.convex_hull(con_zonotope_of(S), method);
    }
    return Z.convex_hull(point_of(S, "the point"), method);
}

/// ConZonotope `cubic_map` for Python.
auto aux_cubic_map(const ConZonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
    return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
}

/// ConZonotope `cubic_map` for Python.
auto aux_cubic_map_zonotopes(const ConZonotope &Z, const ConZonotope &Z2, const ConZonotope &Z3,
                             const py::list &T, const std::optional<Indices> &ind) {
    return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
}

/// ConZonotope `enclose` for Python.
auto aux_enclose(const ConZonotope &Z, const py::object &first, const py::object &second) {
    if (second.is_none()) {
        return Z.enclose(py::cast<ConZonotope>(first));
    }
    // enclose with a set or a point
    if (py::isinstance<ConZonotope>(second)) {
        return Z.enclose(tensor_of(first, "M"), py::cast<ConZonotope>(second));
    }
    return Z.enclose(tensor_of(first, "M"), point_of(second, "t"));
}

/// ConZonotope `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, std::optional<int64_t> dimension, const py::object &center,
                         std::optional<int64_t> nr_generators,
                         std::optional<int64_t> nr_constraints) {
    return ConZonotope::generate_random(rng, dimension, optional_point(center, "center"),
                                        nr_generators, nr_constraints);
}

/// ConZonotope `intersect` for Python.
auto aux_intersect(const ConZonotope &Z, const py::object &S) {
    return Z.intersect(con_zonotope_of(S));
}

/// ConZonotope `intersect_strip` for Python.
auto aux_intersect_strip(const ConZonotope &Z, const py::object &C, const py::object &phi,
                         const py::object &y, const py::object &method) {
    // the strip intersection
    const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"), yt = point_of(y, "y");
    if (py::isinstance<py::str>(method)) {
        return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
    }
    if (py::isinstance<py::dict>(method)) {
        const py::dict d = py::cast<py::dict>(method);
        const auto field = [&](const char *key) {
            if (!d.contains(key)) {
                CORA_FAIL(Error::wrong_field_value,
                          std::string("the observer needs the key '") + key + "'");
            }
            return tensor_of(d[key], key);
        };
        return Z.intersect_strip(Ct, pt, yt, {field("E"), field("F"), field("A"), field("C")});
    }
    // the strip intersection with a gain matrix
    return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
}

/// ConZonotope `is_full_dim_subspace` for Python.
auto aux_is_full_dim_subspace(const ConZonotope &Z, Tol tol) {
    const auto [res, subspace] = Z.is_full_dim_subspace(tol);
    // the full-dimensional subspace
    return py::make_tuple(res, matrix(subspace));
}

/// ConZonotope `is_intersecting` for Python.
py::object aux_is_intersecting(const ConZonotope &Z, const py::object &S, const std::string &method,
                               Tol tol) {
    // intersection with sets or points
    if (py::isinstance<ContSet>(S)) {
        return py::bool_(Z.is_intersecting(con_zonotope_of(S), method, tol));
    }
    return values(Z.is_intersecting(point_of(S, "the points"), method, tol));
}

/// ConZonotope `isequal` for Python.
auto aux_isequal(const ConZonotope &Z, const py::object &S, Tol tol) {
    if (py::isinstance<Interval>(S)) {
        return Z.isequal(py::cast<Interval>(S), tol);
    }
    return Z.isequal(con_zonotope_of(S), tol);
}

/// ConZonotope `mink_diff` for Python.
auto aux_mink_diff(const ConZonotope &Z, const py::object &S2,
                   const std::optional<std::string> &method) {
    if (py::isinstance<ContSet>(S2)) {
        return object_of(Z.mink_diff(set_of(S2), method));
    }
    return py::cast(Z.mink_diff(point_of(S2, "the point")));
}

/// ConZonotope `plus` for Python.
auto aux_plus(const ConZonotope &Z, const py::object &S) {
    if (py::isinstance<ContSet>(S)) {
        return Z.plus(con_zonotope_of(S));
    }
    // sums
    return Z.plus(point_of(S, "the point"));
}

/// ConZonotope `quad_map` for Python.
auto aux_quad_map(const ConZonotope &Z, const ConZonotope &Z2, const py::list &Q) {
    // quadratic maps
    return Z.quad_map(Z2, matrix_list_of(Q));
}

/// ConZonotope `reduce` for Python.
auto aux_reduce(const ConZonotope &Z, double order, const std::string &method) {
    return Z.reduce(order, method);
}

/// ConZonotope `linear_map` for Python.
auto aux_linear_map(const ConZonotope &Z, const py::object &M) {
    if (py::isinstance<Interval>(M)) {
        return Z.linear_map(py::cast<Interval>(M));
    }
    return Z.linear_map(tensor_of(M, "the matrix"));
}

/// ConZonotope `unite` for Python.
auto aux_unite(const ConZonotope &Z, const py::object &S, const std::string &method,
               const std::optional<int> &order) {
    if (py::isinstance<py::list>(S) || py::isinstance<py::tuple>(S)) {
        std::vector<ConZonotope> others;
        for (const py::handle &o : S) {
            others.push_back(con_zonotope_of(o));
        }
        return Z.unite(others, method, order);
    }
    if (py::isinstance<ContSet>(S)) {
        return Z.unite(con_zonotope_of(S), method, order);
    }
    // union
    return Z.unite(point_of(S, "the point"), method, order);
}

Zonotope aux_zonotope_by(const ConZonotope &Z, const py::function &method) {
    const auto given = given_method(sets::methods::con_zonotope_zonotope(), method);
    return Z.zonotope(kGiven);
}

py::object aux_mink_diff_by(const ConZonotope &Z, const py::object &S2,
                            const py::function &method) {
    const auto given = given_method(sets::methods::con_zonotope_mink_diff(), method);
    return aux_mink_diff(Z, S2, std::string(kGiven));
}

py::object aux_strip_by(const ConZonotope &Z, const py::object &C, const py::object &phi,
                        const py::object &y, const py::function &method) {
    const auto given = given_method(sets::methods::con_zonotope_intersect_strip(), method);
    return py::cast(
        Z.intersect_strip(tensor_of(C, "C"), point_of(phi, "phi"), point_of(y, "y"), kGiven));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_con_zonotope(py::module_ &m) {
    py::class_<ConZonotope, ContSet> cls(m, "ConZonotope", docs::ConZonotope);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_constraints), py::arg("c"), py::arg("G"), py::arg("A") = py::none(),
            py::arg("b") = py::none(), py::arg("elem_shape") = py::none(),
            docs::ConZonotope_ConZonotope_Tensor_Tensor_Tensor_Tensor)
        .def(py::init<const Zonotope &>(), py::arg("Z"), docs::ConZonotope_ConZonotope_Zonotope)
        .def(py::init<const Polytope &, const std::string &, const std::optional<Interval> &>(),
             py::arg("P"), py::arg("method") = "exact:supportFunc", py::arg("box") = py::none(),
             docs::ConZonotope_ConZonotope_Polytope_string_optionalInterval)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"),
             docs::ConZonotope_ConZonotope_ZonoBundle)
        .def(py::init<const Interval &>(), py::arg("I"), docs::ConZonotope_ConZonotope_Interval)
        .def(py::init<const SpectraShadow &>(), py::arg("S"),
             docs::ConZonotope_ConZonotope_SpectraShadow);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "c", [](const ConZonotope &Z) { return matrix(Z.shaped(Z.c())); }, docs::ConZonotope_c)
        .def_property_readonly(
            "generators", [](const ConZonotope &Z) { return matrix(Z.shaped(Z.generators())); },
            docs::ConZonotope_generators)
        .def_property_readonly(
            "A", [](const ConZonotope &Z) { return matrix(Z.A()); }, docs::ConZonotope_A)
        .def_property_readonly(
            "b", [](const ConZonotope &Z) { return values(Z.b()); }, docs::ConZonotope_b);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("with_elem_shape", &elem_shaped<ConZonotope>, py::arg("shape"), docs::with_tensor_shape)
        .def("con_poly_zono", &ConZonotope::con_poly_zono, docs::ConZonotope_con_poly_zono)
        .def("poly_zonotope", &ConZonotope::poly_zonotope, docs::ConZonotope_poly_zonotope)
        .def("polytope", &ConZonotope::polytope, docs::ConZonotope_polytope)
        .def("spectra_shadow", &ConZonotope::spectra_shadow, docs::ConZonotope_spectra_shadow)
        .def("zono_bundle", &ConZonotope::zono_bundle, docs::ConZonotope_zono_bundle)
        .def("zonotope", &aux_zonotope_by, py::arg("method"), docs::ConZonotope_zonotope)
        .def("zonotope", &ConZonotope::zonotope, py::arg("method") = "nullSpace",
             docs::ConZonotope_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def_static("approximate_bounds", &aux_approximate_bounds, py::arg("c"), py::arg("G"),
                   py::arg("A"), py::arg("b"), py::arg("dr") = py::none(),
                   py::arg("num_union_const") = 1, py::arg("method") = "fourier-motzkin",
                   py::arg("max_iter") = 4, py::arg("batch_union") = true,
                   py::arg("order") = "cora", py::arg("dual_max_iter") = 0,
                   py::arg("dual_step_size") = 1.0, docs::ConZonotope_approximate_bounds)
        .def("cart_prod", &aux_cart_prod, py::arg("S"), docs::ConZonotope_cart_prod_ConZonotope)
        .def("compact", &ConZonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(), docs::ConZonotope_compact)
        .def("con_intersect", &aux_con_intersect, py::arg("Z2"), py::arg("M"),
             docs::ConZonotope_con_intersect)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::ConZonotope_contains_Tensor_string_Tol)
        .def("contains", &aux_contains_by, py::arg("S"), py::arg("method"),
             py::arg("tol") = py::none(), docs::ConZonotope_contains_Tensor_string_Tol)
        .def("contains", &aux_contains_rng, py::arg("S"), py::arg("method"), py::arg("rng"),
             py::arg("max_eval") = py::none(), py::arg("tol") = py::none(),
             docs::ConZonotope_contains_ConZonotope_string_Rng_optionalint64t_Tol)
        .def("convex_hull", &aux_convex_hull, py::arg("S"), py::arg("method") = "exact:Raghuraman",
             docs::ConZonotope_convex_hull_ConZonotope_string)
        .def("cubic_map", &aux_cubic_map, py::arg("T"), py::arg("ind") = py::none(),
             docs::ConZonotope_cubic_map_vectorvectorTensor_vectorvectorint64t)
        .def(
            "cubic_map", &aux_cubic_map_zonotopes, py::arg("Z2"), py::arg("Z3"), py::arg("T"),
            py::arg("ind") = py::none(),
            docs::
                ConZonotope_cubic_map_ConZonotope_ConZonotope_vectorvectorTensor_vectorvectorint64t)
        .def_static("empty", &ConZonotope::empty, py::arg("n"), docs::ConZonotope_empty)
        .def("enclose", &aux_enclose, py::arg("S"), py::arg("t") = py::none(),
             docs::ConZonotope_enclose_Tensor_ConZonotope)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("nr_generators") = py::none(), py::arg("nr_constraints") = py::none(),
                    docs::ConZonotope_generate_random)
        .def("intersect", &aux_intersect, py::arg("S"), docs::ConZonotope_intersect_ConZonotope)
        .def("intersect_strip", &aux_strip_by, py::arg("C"), py::arg("phi"), py::arg("y"),
             py::arg("method"), docs::ConZonotope_intersect_strip_Tensor_Tensor_Tensor_string)
        .def("intersect_strip", &aux_intersect_strip, py::arg("C"), py::arg("phi"), py::arg("y"),
             py::arg("method") = "normGen",
             docs::ConZonotope_intersect_strip_Tensor_Tensor_Tensor_string)
        .def("is_bounded", &ConZonotope::is_bounded, docs::ConZonotope_is_bounded)
        .def("is_full_dim", &ConZonotope::is_full_dim, py::arg("tol") = py::none(),
             docs::ConZonotope_is_full_dim)
        .def("is_full_dim_subspace", &aux_is_full_dim_subspace, py::arg("tol") = py::none(),
             docs::ConZonotope_is_full_dim_subspace)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::ConZonotope_is_intersecting_ConZonotope_string_Tol)
        .def("isequal", &aux_isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::ConZonotope_isequal_ConZonotope_Tol)
        .def("mink_diff", &aux_mink_diff_by, py::arg("S2"), py::arg("method"),
             docs::ConZonotope_mink_diff)
        .def("mink_diff", &aux_mink_diff, py::arg("S2"), py::arg("method") = py::none(),
             docs::ConZonotope_mink_diff)
        .def_static("origin", &ConZonotope::origin, py::arg("n"), docs::ConZonotope_origin)
        .def("plus", &aux_plus, py::arg("S"), docs::ConZonotope_plus_ConZonotope)
        .def(
            "quad_map",
            [](const ConZonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), docs::ConZonotope_quad_map_vectorTensor)
        .def("quad_map", &aux_quad_map, py::arg("Z2"), py::arg("Q"),
             docs::ConZonotope_quad_map_ConZonotope_vectorTensor)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::ConZonotope_linear_map_Tensor)
        .def("reduce", &aux_reduce, py::arg("order") = 1, py::arg("method") = "girard",
             docs::ConZonotope_reduce)
        .def("representsa", &ConZonotope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::ConZonotope_representsa)
        .def("rescale", &ConZonotope::rescale, py::arg("method") = "exact",
             docs::ConZonotope_rescale)
        .def("reduce_constraints", &ConZonotope::reduce_constraints, py::arg("nr_con") = py::none(),
             docs::ConZonotope_reduce_constraints)
        .def("split", py::overload_cast<>(&ConZonotope::split, py::const_),
             docs::ConZonotope_split_none)
        .def("split", py::overload_cast<int64_t>(&ConZonotope::split, py::const_), py::arg("N"),
             docs::ConZonotope_split_int64t)
        .def("unite", &aux_unite, py::arg("S"), py::arg("method") = "linprog",
             py::arg("order") = py::none(),
             docs::ConZonotope_unite_vectorConZonotope_string_optionalint);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
