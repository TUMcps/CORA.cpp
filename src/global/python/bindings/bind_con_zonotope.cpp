// bind_con_zonotope - the Python binding of con zonotope
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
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

/// The operators with numbers and arrays: s * S, M * S and M @ S (the linear map), S + v, S - v,
/// -S. What an operator does not understand it hands back to Python
/// (NotImplemented), which raises the TypeError.


// ConZonotope -------------------------------------------------------------------------------------

/// A constrained zonotope from Python: a ConZonotope, or a zonotope or a box as one.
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
    CORA_FAIL(Error::wrong_value, "cora: expected a ConZonotope, a Zonotope or an Interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_con_zonotope(py::module_ &m) {
    py::class_<ConZonotope, ContSet>(m, "ConZonotope", docs::ConZonotope)
        .def(py::init([](const py::object &c, const py::object &G, const py::object &A,
                         const py::object &b) {
                 // constraints are given together or not at all
                 if (A.is_none() != b.is_none()) {
                     CORA_FAIL(Error::wrong_input_in_constructor,
                               "ConZonotope: give the constraint matrix and the offset together");
                 }
                 if (A.is_none()) {
                     return ConZonotope(point_of(c, "the center"), tensor_of(G, "G"));
                 }
                 // the set with its constraints
                 return ConZonotope(point_of(c, "the center"), tensor_of(G, "G"), tensor_of(A, "A"),
                                    point_of(b, "b"));
             }),
             py::arg("c"), py::arg("G"), py::arg("A") = py::none(), py::arg("b") = py::none(),
             docs::ConZonotope_ConZonotope_2)
        // the conversions of the other sets
        .def(py::init<const Zonotope &>(), py::arg("Z"), docs::ConZonotope_ConZonotope_4)
        .def(py::init<const Polytope &, const std::string &, const std::optional<Interval> &>(),
             py::arg("P"), py::arg("method") = "exact:supportFunc", py::arg("box") = py::none(),
             docs::ConZonotope_ConZonotope_3)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), docs::ConZonotope_ConZonotope_6)
        .def(py::init<const Interval &>(), py::arg("I"), docs::ConZonotope_ConZonotope_7)
        .def_static(
            "from_matrix",
            [](const py::object &Z, const py::object &A, const py::object &b) {
                if (A.is_none() != b.is_none()) {
                    CORA_FAIL(Error::wrong_input_in_constructor,
                              "ConZonotope: give the constraint matrix and the offset together");
                }
                return ConZonotope::from_matrix(
                    tensor_of(Z, "Z"),
                    A.is_none() ? std::nullopt : std::optional<Tensor>(tensor_of(A, "A")),
                    b.is_none() ? std::nullopt : std::optional<Tensor>(point_of(b, "b")));
            },
            py::arg("Z"), py::arg("A") = py::none(), py::arg("b") = py::none(),
            docs::ConZonotope_from_matrix)
        // the empty set is a constrained zonotope without generators
        .def_static("empty", &ConZonotope::empty, py::arg("n"), docs::ConZonotope_empty)
        // the stored data, one generator per row
        .def_property_readonly(
            "c", [](const ConZonotope &Z) { return matrix(Z.c()); }, docs::ConZonotope_c)
        .def_property_readonly(
            "generators", [](const ConZonotope &Z) { return matrix(Z.generators()); },
            docs::ConZonotope_generators)
        .def_property_readonly(
            "A", [](const ConZonotope &Z) { return matrix(Z.A()); }, docs::ConZonotope_A)
        .def_property_readonly(
            "b", [](const ConZonotope &Z) { return values(Z.b()); }, docs::ConZonotope_b)
        // properties
        .def("is_bounded", &ConZonotope::is_bounded, docs::ConZonotope_is_bounded)
        .def("is_full_dim", &ConZonotope::is_full_dim, py::arg("tol") = py::none(),
             docs::ConZonotope_is_full_dim)
        .def(
            "is_full_dim_subspace",
            [](const ConZonotope &Z, Tol tol) {
                const auto [res, subspace] = Z.is_full_dim_subspace(tol);
                // the full-dimensional subspace
                return py::make_tuple(res, matrix(subspace));
            },
            py::arg("tol") = py::none(), docs::ConZonotope_is_full_dim_subspace)
        .def(
            "contains",
            [](const ConZonotope &Z, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S)) {
                    return py::bool_(Z.contains(py::cast<Zonotope>(S), method, tol));
                }
                if (py::isinstance<Interval>(S)) {
                    return py::bool_(Z.contains(py::cast<Interval>(S), method, tol));
                }
                return values(Z.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::ConZonotope_contains)
        .def_static("origin", &ConZonotope::origin, py::arg("n"), docs::ConZonotope_origin)
        // a random set with its constraints
        .def_static(
            "generate_random",
            [](cora::Rng &rng, std::optional<int64_t> dimension, const py::object &center,
               std::optional<int64_t> nr_generators, std::optional<int64_t> nr_constraints) {
                return ConZonotope::generate_random(rng, dimension,
                                                    optional_point(center, "center"), nr_generators,
                                                    nr_constraints);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("nr_generators") = py::none(), py::arg("nr_constraints") = py::none(),
            docs::ConZonotope_generate_random)
        // the conversions of a constrained zonotope
        .def("con_poly_zono", &ConZonotope::con_poly_zono, docs::ConZonotope_con_poly_zono)
        .def("zonotope", &ConZonotope::zonotope, py::arg("method") = "nullSpace",
             docs::ConZonotope_zonotope)
        // the other forms of the same set
        .def("zono_bundle", &ConZonotope::zono_bundle, docs::ConZonotope_zono_bundle)
        .def("polytope", &ConZonotope::polytope, docs::ConZonotope_polytope)
        // random points of either type
        .def(
            "rand_point",
            [](const ConZonotope &Z, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(Z.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            docs::ConZonotope_rand_point)
        .def(
            "plus",
            [](const ConZonotope &Z, const py::object &S) {
                if (py::isinstance<ContSet>(S)) {
                    return Z.plus(con_zonotope_of(S));
                }
                // sums
                return Z.plus(point_of(S, "the point"));
            },
            py::arg("S"), docs::ConZonotope_plus)
        .def(
            "reduce",
            [](const ConZonotope &Z, int order, const std::string &method) {
                return Z.reduce(order, method);
            },
            py::arg("order") = 1, py::arg("method") = "girard", docs::ConZonotope_reduce)
        .def(
            "quad_map",
            [](const ConZonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), docs::ConZonotope_quad_map)
        .def(
            "quad_map",
            [](const ConZonotope &Z, const ConZonotope &Z2, const py::list &Q) {
                // quadratic maps
                return Z.quad_map(Z2, matrix_list_of(Q));
            },
            py::arg("Z2"), py::arg("Q"), docs::ConZonotope_quad_map_2)
        .def("rescale", &ConZonotope::rescale, py::arg("method") = "exact",
             docs::ConZonotope_rescale)
        .def("representsa", &ConZonotope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::ConZonotope_representsa)
        .def(
            "isequal",
            [](const ConZonotope &Z, const py::object &S, Tol tol) {
                if (py::isinstance<Interval>(S)) {
                    return Z.isequal(py::cast<Interval>(S), tol);
                }
                return Z.isequal(con_zonotope_of(S), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(), docs::ConZonotope_isequal)
        .def(
            "is_intersecting",
            [](const ConZonotope &Z, const py::object &S, const std::string &method, Tol tol) {
                // intersection with sets or points
                if (py::isinstance<ContSet>(S)) {
                    return Z.is_intersecting(con_zonotope_of(S), method, tol);
                }
                return Z.is_intersecting(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::ConZonotope_is_intersecting)
        .def("split", py::overload_cast<>(&ConZonotope::split, py::const_),
             docs::ConZonotope_split_2)
        .def("split", py::overload_cast<int64_t>(&ConZonotope::split, py::const_), py::arg("N"),
             docs::ConZonotope_split)
        .def(
            "unite",
            [](const ConZonotope &Z, const py::object &S, const std::string &method,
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
            },
            py::arg("S"), py::arg("method") = "linprog", py::arg("order") = py::none(),
            docs::ConZonotope_unite)
        .def(
            "mink_diff",
            [](const ConZonotope &Z, const py::object &S2,
               const std::optional<std::string> &method) {
                if (py::isinstance<ContSet>(S2)) {
                    return object_of(Z.mink_diff(set_of(S2), method));
                }
                return py::cast(Z.mink_diff(point_of(S2, "the point")));
            },
            py::arg("S2"), py::arg("method") = py::none(), docs::ConZonotope_mink_diff)
        .def("compact", &ConZonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(), docs::ConZonotope_compact)
        .def(
            "cart_prod",
            [](const ConZonotope &Z, const py::object &S) {
                if (py::isinstance<ContSet>(S)) {
                    return Z.cart_prod(con_zonotope_of(S));
                }
                // Cartesian products
                return Z.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), docs::ConZonotope_cart_prod)
        .def(
            "intersect",
            [](const ConZonotope &Z, const py::object &S) {
                return Z.intersect(con_zonotope_of(S));
            },
            py::arg("S"), docs::ConZonotope_intersect)
        .def(
            "con_intersect",
            [](const ConZonotope &Z, const ConZonotope &Z2, const py::object &M) {
                return Z.con_intersect(Z2, tensor_of(M, "M"));
            },
            py::arg("Z2"), py::arg("M"), docs::ConZonotope_con_intersect)
        .def(
            "enclose",
            [](const ConZonotope &Z, const py::object &first, const py::object &second) {
                if (second.is_none()) {
                    return Z.enclose(py::cast<ConZonotope>(first));
                }
                // enclose with a set or a point
                if (py::isinstance<ConZonotope>(second)) {
                    return Z.enclose(tensor_of(first, "M"), py::cast<ConZonotope>(second));
                }
                return Z.enclose(tensor_of(first, "M"), point_of(second, "t"));
            },
            py::arg("S"), py::arg("t") = py::none(), docs::ConZonotope_enclose_2)
        .def(
            "convex_hull",
            [](const ConZonotope &Z, const py::object &S, const std::string &method) {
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
            },
            py::arg("S"), py::arg("method") = "exact:Raghuraman", docs::ConZonotope_convex_hull)
        // the cubic map
        .def(
            "cubic_map",
            [](const ConZonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
                return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(), docs::ConZonotope_cubic_map)
        .def(
            "cubic_map",
            [](const ConZonotope &Z, const ConZonotope &Z2, const ConZonotope &Z3,
               const py::list &T, const std::optional<Indices> &ind) {
                return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("Z2"), py::arg("Z3"), py::arg("T"), py::arg("ind") = py::none(),
            docs::ConZonotope_cubic_map_2)
        .def(
            "intersect_strip",
            [](const ConZonotope &Z, const py::object &C, const py::object &phi,
               const py::object &y, const py::object &method) {
                // the strip intersection
                const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"),
                             yt = point_of(y, "y");
                if (py::isinstance<py::str>(method)) {
                    return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
                }
                if (py::isinstance<py::dict>(method)) {
                    const py::dict d = py::cast<py::dict>(method);
                    const auto field = [&](const char *key) {
                        if (!d.contains(key)) {
                            CORA_FAIL(Error::wrong_field_value,
                                      std::string("intersect_strip: the observer needs the key '") +
                                          key + "'");
                        }
                        return tensor_of(d[key], key);
                    };
                    return Z.intersect_strip(Ct, pt, yt,
                                             {field("E"), field("F"), field("A"), field("C")});
                }
                // the strip intersection with a gain matrix
                return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("method") = "normGen",
            docs::ConZonotope_intersect_strip)
        .def_static(
            "approximate_bounds",
            [](const py::object &c, const py::object &G, const py::object &A, const py::object &b,
               const py::object &dr, int num_union_const, const std::string &method, int max_iter,
               bool batch_union, const std::string &order) {
                ConZonotope::BoundsOptions options;
                options.method = method;
                options.order = order;
                options.max_iter = max_iter;
                options.batch_union = batch_union;
                const ConZonotope::Bounds r = ConZonotope::approximate_bounds(
                    point_of(c, "c"), tensor_of(G, "G"), tensor_of(A, "A"), point_of(b, "b"),
                    dr.is_none() ? std::nullopt : std::optional<Tensor>(point_of(dr, "dr")),
                    num_union_const, options);
                // the bounds of a constrained zonotope
                return py::make_tuple(values(r.l), values(r.u), values(r.bl), values(r.bu));
            },
            py::arg("c"), py::arg("G"), py::arg("A"), py::arg("b"), py::arg("dr") = py::none(),
            py::arg("num_union_const") = 1, py::arg("method") = "fourier-motzkin",
            py::arg("max_iter") = 4, py::arg("batch_union") = true, py::arg("order") = "cora",
            docs::ConZonotope_approximate_bounds);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
