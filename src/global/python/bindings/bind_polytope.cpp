// bind_polytope - the Python binding of polytope
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"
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
                  "Polytope: give the equality matrix and the offset together");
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
    CORA_FAIL(Error::wrong_value, "cora: expected a Polytope or an Interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_polytope(py::module_ &m) {
    py::class_<Polytope, ContSet>(m, "Polytope", docs::Polytope)
        .def(py::init<const Zonotope &>(), py::arg("Z"), docs::Polytope_Polytope_8)
        .def(py::init<const ConZonotope &>(), py::arg("cz"),
             // the next step of the same case
             docs::Polytope_Polytope_9)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), docs::Polytope_Polytope_10)
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", docs::Polytope_Polytope_3)
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), docs::Polytope_Polytope)
        .def(py::init([](const py::object &first, const py::object &b, const py::object &Ae,
                         const py::object &be) { return polytope_of(first, b, Ae, be); }),
             py::arg("A"), py::arg("b") = py::none(), py::arg("Ae") = py::none(),
             py::arg("be") = py::none(), docs::Polytope_Polytope_4)
        .def_static("empty", &Polytope::empty, py::arg("n"), docs::Polytope_empty)
        .def_static("inf", &Polytope::inf, py::arg("n"), docs::Polytope_inf)
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                // the hull of the points
                return Polytope::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), docs::Polytope_enclose_points)
        .def_property_readonly(
            "A", [](const Polytope &P) { return matrix(P.A()); }, docs::Polytope_A)
        .def_property_readonly(
            "b", [](const Polytope &P) { return values(P.b()); }, docs::Polytope_b)
        .def_property_readonly(
            "Ae", [](const Polytope &P) { return matrix(P.Ae()); }, docs::Polytope_Ae)
        .def_property_readonly(
            "be", [](const Polytope &P) { return values(P.be()); }, docs::Polytope_be)
        .def_property_readonly(
            "V", [](const Polytope &P) { return matrix(P.V()); }, docs::Polytope_V)
        .def(
            "constraints",
            [](const Polytope &P) {
                const Polytope::Constraints C = P.constraints();
                // the halfspaces as a tuple
                return py::make_tuple(matrix(C.A), values(C.b), matrix(C.Ae), values(C.be));
            },
            docs::Polytope_constraints)
        .def("box", &Polytope::box, docs::Polytope_box)
        .def("is_h_rep", &Polytope::is_h_rep, docs::Polytope_is_h_rep)
        .def("is_v_rep", &Polytope::is_v_rep, docs::Polytope_is_v_rep)
        .def(
            "center_by",
            [](const Polytope &P, const std::string &method) { return values(P.center(method)); },
            py::arg("method"),
            // the next step of the same case
            "The Chebyshev center ('chebyshev') or the mean of the vertices ('avg')")
        .def(
            "compact",
            [](const Polytope &P, const std::optional<std::string> &method, Tol tol) {
                return P.compact(method.value_or("all"), tol);
            },
            py::arg("method") = py::none(), py::arg("tol") = py::none(), docs::Polytope_compact)
        .def(
            "con_zonotope",
            [](const Polytope &P, const std::string &method, const std::optional<Interval> &box) {
                // the polytope as a constrained zonotope
                return P.con_zonotope(method, box);
            },
            py::arg("method") = "exact:supportFunc", py::arg("box") = py::none(),
            docs::Polytope_con_zonotope)
        .def(
            "contains",
            [](const Polytope &P, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<ContSet>(S)) {
                    return py::bool_(P.contains(py::cast<const ContSet &>(S), method, tol));
                }
                return values(P.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Polytope_contains)
        .def(
            "intersect",
            [](const Polytope &P, const py::object &S, Tol tol) {
                if (py::isinstance<ContSet>(S)) {
                    return P.intersect(polytope_arg(S));
                }
                // intersection with a polytope, an interval or a point
                return P.intersect(point_of(S, "the point"), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(), docs::Polytope_intersect_3)
        .def(
            "cart_prod",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<ContSet>(S)) {
                    return P.cart_prod(polytope_arg(S));
                }
                return P.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), docs::Polytope_cart_prod)
        .def(
            "convex_hull",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<ContSet>(S)) {
                    return P.convex_hull(polytope_arg(S));
                }
                return P.convex_hull(point_of(S, "the point"));
            },
            py::arg("S"), docs::Polytope_convex_hull)
        // enclose with a set
        .def(
            "enclose",
            [](const Polytope &P, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(P).enclose(S2));
            },
            py::arg("P2"), docs::Polytope_enclose)
        .def(
            "hausdorff_distance",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<Interval>(S)) {
                    return P.hausdorff_distance(py::cast<Interval>(S));
                }
                if (py::isinstance<Polytope>(S)) {
                    return P.hausdorff_distance(py::cast<Polytope>(S));
                }
                return P.hausdorff_distance(point_of(S, "the points"));
            },
            py::arg("S"), docs::Polytope_hausdorff_distance)
        // the second batch: the statics, the queries, the maps and the conversions
        .def_static("origin", &Polytope::origin, py::arg("n"), docs::Polytope_origin)
        .def_static(
            "generate_random",
            [](cora::Rng &rng, std::optional<int64_t> dimension,
               std::optional<int64_t> nr_constraints, std::optional<bool> is_degenerate,
               std::optional<bool> is_bounded) {
                return Polytope::generate_random(rng, dimension, nr_constraints, is_degenerate,
                                                 is_bounded);
            },
            py::arg("rng"), py::arg("dimension") = py::none(),
            py::arg("nr_constraints") = py::none(), py::arg("is_degenerate") = py::none(),
            py::arg("is_bounded") = py::none(), docs::Polytope_generate_random)
        // the queries
        .def("representsa", &Polytope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Polytope_representsa)
        .def("volume", &Polytope::volume, docs::Polytope_volume)
        .def(
            "is_full_dim_subspace",
            [](const Polytope &P, Tol tol) {
                const auto [full, subspace] = P.is_full_dim_subspace(tol);
                return py::make_tuple(full, matrix(subspace));
            },
            py::arg("tol") = py::none(), docs::Polytope_is_full_dim_subspace)
        // the comparisons with sets and points
        .def(
            "isequal",
            [](const Polytope &P, const py::object &S, Tol tol) {
                if (py::isinstance<Polytope>(S)) {
                    return P.isequal(py::cast<Polytope>(S), tol);
                }
                if (py::isinstance<ContSet>(S)) {
                    return P.isequal(py::cast<const ContSet &>(S), tol);
                }
                return P.isequal(point_of(S, "the point"), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(), docs::Polytope_isequal)
        // the intersection test by the class of the operand
        .def(
            "is_intersecting",
            [](const Polytope &P, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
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
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Polytope_is_intersecting)
        // containment in a set, as a method and as the operator
        .def("less_equal", &Polytope::less_equal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Polytope_less_equal)
        .def(
            "__le__", [](const Polytope &P, const ContSet &S) { return P.less_equal(S); },
            py::arg("S"), "Whether the polytope is a subset of S")
        // the distance and the sets built from the set
        .def(
            "distance",
            [](const Polytope &P, const py::object &S) -> py::object {
                if (py::isinstance<Polytope>(S)) {
                    return py::cast(P.distance(py::cast<Polytope>(S)));
                }
                return values(P.distance(point_of(S, "the points")));
            },
            py::arg("S"), docs::Polytope_distance)
        // the sets built from the set
        .def(
            "unite",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<Polytope>(S)) {
                    return P.unite(py::cast<Polytope>(S));
                }
                if (py::isinstance<Interval>(S)) {
                    return P.unite(py::cast<Interval>(S));
                }
                return P.unite(point_of(S, "the point"));
            },
            py::arg("S"), docs::Polytope_unite)
        // the normal forms and the reductions
        .def("complement", &Polytope::complement, docs::Polytope_complement)
        .def("normalize_constraints", &Polytope::normalize_constraints, py::arg("type") = "b",
             docs::Polytope_normalize_constraints)
        .def("reduce_over_domain", &Polytope::reduce_over_domain, py::arg("dom"),
             py::arg("type") = "outer", docs::Polytope_reduce_over_domain)
        .def(
            "reduce",
            [](const Polytope &P, int order, const std::string &method,
               std::optional<std::reference_wrapper<cora::Rng>> rng) {
                // without a generator, a fixed seed gives the same directions every time
                return P.reduce(order, method, rng ? &rng->get() : nullptr);
            },
            py::arg("order") = 1, py::arg("method") = "rand", py::arg("rng") = py::none(),
            docs::Polytope_reduce)
        .def(
            "set_difference",
            [](const Polytope &P, const Polytope &S) {
                py::list parts;
                // the pieces of the difference
                for (const Polytope &part : P.set_difference(S)) {
                    parts.append(part);
                }
                return parts;
            },
            py::arg("S"), docs::Polytope_set_difference)
        // the conversions and the samples
        .def("zonotope", &Polytope::zonotope, py::arg("method") = "outer", docs::Polytope_zonotope)
        .def("zono_bundle", &Polytope::zono_bundle, docs::Polytope_zono_bundle)
        .def("ellipsoid", &Polytope::ellipsoid, py::arg("method") = "outer",
             docs::Polytope_ellipsoid)
        .def(
            "rand_point",
            [](const Polytope &P, int64_t num_samples, const std::string &type,
               std::optional<std::reference_wrapper<cora::Rng>> rng) {
                return matrix(rng ? P.rand_point(num_samples, type, rng->get())
                                  : P.rand_point(num_samples, type));
            },
            py::arg("num_samples") = 1, py::arg("type") = "standard", py::arg("rng") = py::none(),
            docs::Polytope_rand_point);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
