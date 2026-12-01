// bind_polytope - the Python binding of polytope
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

/// The polytope of the vertices (a matrix), the halfspaces (A, b) with the equalities (Ae, be) or
/// a box.
Polytope polytope_of(const py::object &first, const py::object &b, const py::object &Ae,
                     const py::object &be) {
    if (Ae.is_none() != be.is_none())
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Polytope: give the equality matrix and the offset together");
    if (py::isinstance<Interval>(first)) return Polytope(py::cast<Interval>(first));
    if (py::isinstance<EmptySet>(first)) return Polytope(py::cast<EmptySet>(first));
    if (py::isinstance<Fullspace>(first)) return Polytope(py::cast<Fullspace>(first));
    if (b.is_none()) return Polytope(tensor_of(first, "the vertices V"));
    if (Ae.is_none()) return Polytope(tensor_of(first, "A"), point_of(b, "b"));
    return Polytope(tensor_of(first, "A"), point_of(b, "b"), tensor_of(Ae, "Ae"),
                    point_of(be, "be"));
}

/// A polytope from Python: a Polytope, or a box as one.
Polytope polytope_arg(const py::handle &o) {
    if (py::isinstance<Polytope>(o)) return py::cast<Polytope>(o);
    if (py::isinstance<Interval>(o)) return Polytope(py::cast<Interval>(o));
    CORA_FAIL(Error::wrong_value, "cora: expected a Polytope or an Interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_polytope(py::module_ &m) {
    py::class_<Polytope, ContSet>(
        m, "Polytope", "The polytope {x : A x <= b, Ae x = be} or the hull of vertices V.")
        .def(py::init<const Zonotope &>(), py::arg("Z"), "The polytope of a zonotope")
        .def(py::init<const ConZonotope &>(), py::arg("cz"),
             // the next step of the same case
             "The polytope of a constrained zonotope")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "The polytope of a bundle")
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", "The polytope of a capsule")
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), "Not supported, see the message")
        .def(py::init([](const py::object &first, const py::object &b, const py::object &Ae,
                         const py::object &be) { return polytope_of(first, b, Ae, be); }),
             py::arg("A"), py::arg("b") = py::none(), py::arg("Ae") = py::none(),
             py::arg("be") = py::none(),
             "Polytope(V): vertices (p, n); Polytope(A, b[, Ae, be]): halfspaces; Polytope(I): a "
             "box")
        .def_static("empty", &Polytope::empty, py::arg("n"), "The empty set of n dimensions")
        .def_static("inf", &Polytope::inf, py::arg("n"), "R^n")
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                // the hull of the points
                return Polytope::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), "The hull of the points (N, n), one per row, by its extreme points")
        .def_property_readonly(
            "A", [](const Polytope &P) { return matrix(P.A()); },
            "The inequality matrix (..., m, n)")
        .def_property_readonly(
            "b", [](const Polytope &P) { return values(P.b()); }, "The inequality offset (..., m)")
        .def_property_readonly(
            "Ae", [](const Polytope &P) { return matrix(P.Ae()); },
            "The equality matrix (..., me, n)")
        .def_property_readonly(
            "be", [](const Polytope &P) { return values(P.be()); }, "The equality offset (..., me)")
        .def_property_readonly(
            "V", [](const Polytope &P) { return matrix(P.V()); },
            "The vertices (..., p, n), one per row")
        .def(
            "constraints",
            [](const Polytope &P) {
                const Polytope::Constraints C = P.constraints();
                // the halfspaces as a tuple
                return py::make_tuple(matrix(C.A), values(C.b), matrix(C.Ae), values(C.be));
            },
            "(A, b, Ae, be): the halfspaces, from the vertices if need be")
        .def("box", &Polytope::box, "The polytope of the tightest box")
        .def("is_h_rep", &Polytope::is_h_rep, "Whether the halfspace representation is stored")
        .def("is_v_rep", &Polytope::is_v_rep, "Whether the vertex representation is stored")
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
            py::arg("method") = py::none(), py::arg("tol") = py::none(),
            "Without redundancy: all (default), A, Ae, aligned, zeros, AtoAe or V")
        .def(
            "con_zonotope",
            [](const Polytope &P, const std::string &method, const std::optional<Interval> &box) {
                // the polytope as a constrained zonotope
                return P.con_zonotope(method, box);
            },
            py::arg("method") = "exact:supportFunc", py::arg("box") = py::none(),
            "The polytope as a constrained zonotope: exact:supportFunc or exact:vertices")
        .def(
            "contains",
            [](const Polytope &P, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<ContSet>(S))
                    return P.contains(py::cast<const ContSet &>(S), method, tol);
                return P.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the polytope contains the points (..., n) or a set")
        .def(
            "intersect",
            [](const Polytope &P, const py::object &S, Tol tol) {
                if (py::isinstance<ContSet>(S)) return P.intersect(polytope_arg(S));
                // intersection with a polytope, a box or a point
                return P.intersect(point_of(S, "the point"), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "The intersection with a polytope, a box or a point")
        .def(
            "cart_prod",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return P.cart_prod(polytope_arg(S));
                return P.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), "The Cartesian product with a polytope, a box or a point")
        .def(
            "convex_hull",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return P.convex_hull(polytope_arg(S));
                return P.convex_hull(point_of(S, "the point"));
            },
            py::arg("S"), "The convex hull with a polytope, a box or a point")
        // enclose with a set
        .def(
            "enclose",
            [](const Polytope &P, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(P).enclose(S2));
            },
            py::arg("P2"), "The convex hull of the polytope and P2")
        .def(
            "hausdorff_distance",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<Interval>(S)) return P.hausdorff_distance(py::cast<Interval>(S));
                if (py::isinstance<Polytope>(S)) return P.hausdorff_distance(py::cast<Polytope>(S));
                return P.hausdorff_distance(point_of(S, "the points"));
            },
            py::arg("S"), "The Hausdorff distance to a polytope, a box or the points (N, n)")
        // the second batch: the statics, the queries, the maps and the conversions
        .def_static("origin", &Polytope::origin, py::arg("n"), "The origin of R^n as a polytope")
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
            py::arg("is_bounded") = py::none(),
            "A random polytope; unset properties are drawn from the generator")
        // the queries
        .def("representsa", &Polytope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the polytope is also a set of the CORA type ('origin', 'point', "
             "'emptySet', 'fullspace', 'interval', 'zonotope', ...)")
        .def("volume", &Polytope::volume, "The volume (0 if it is not full-dimensional)")
        .def(
            "is_full_dim_subspace",
            [](const Polytope &P, Tol tol) {
                const auto [full, subspace] = P.is_full_dim_subspace(tol);
                return py::make_tuple(full, matrix(subspace));
            },
            py::arg("tol") = py::none(),
            "(full, subspace): whether the polytope is full-dimensional, else an orthonormal "
            "basis of the subspace it spans")
        // the comparisons with sets and points
        .def(
            "isequal",
            [](const Polytope &P, const py::object &S, Tol tol) {
                if (py::isinstance<Polytope>(S)) return P.isequal(py::cast<Polytope>(S), tol);
                if (py::isinstance<ContSet>(S)) return P.isequal(py::cast<const ContSet &>(S), tol);
                return P.isequal(point_of(S, "the point"), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether the polytope equals a set or a point")
        // the intersection test by the class of the operand
        .def(
            "is_intersecting",
            [](const Polytope &P, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Polytope>(S))
                    return P.is_intersecting(py::cast<Polytope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return P.is_intersecting(py::cast<Interval>(S), method, tol);
                if (py::isinstance<Zonotope>(S))
                    return P.is_intersecting(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<ConZonotope>(S))
                    return P.is_intersecting(py::cast<ConZonotope>(S), method, tol);
                if (py::isinstance<ZonoBundle>(S))
                    return P.is_intersecting(py::cast<ZonoBundle>(S), method, tol);
                return P.is_intersecting(point_of(S, "the point"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the polytope and a set or a point intersect; type 'exact' or 'approx'")
        // containment in a set, as a method and as the operator
        .def("less_equal", &Polytope::less_equal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether the polytope is a subset of S")
        .def(
            "__le__", [](const Polytope &P, const ContSet &S) { return P.less_equal(S); },
            py::arg("S"), "Whether the polytope is a subset of S")
        // the distance and the sets built from the set
        .def(
            "distance",
            [](const Polytope &P, const py::object &S) -> py::object {
                if (py::isinstance<Polytope>(S)) return py::cast(P.distance(py::cast<Polytope>(S)));
                return values(P.distance(point_of(S, "the points")));
            },
            py::arg("S"), "The distance to a polytope or the signed distance to points (..., n)")
        // the sets built from the set
        .def(
            "unite",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<Polytope>(S)) return P.unite(py::cast<Polytope>(S));
                if (py::isinstance<Interval>(S)) return P.unite(py::cast<Interval>(S));
                return P.unite(point_of(S, "the point"));
            },
            py::arg("S"), "The convex hull of the union with a polytope, a box or points")
        // the normal forms and the reductions
        .def("complement", &Polytope::complement, "The union of the complementary halfspaces")
        .def("normalize_constraints", &Polytope::normalize_constraints, py::arg("type") = "b",
             "Rows of unit norm ('A') or of unit offset ('b')")
        .def("reduce_over_domain", &Polytope::reduce_over_domain, py::arg("dom"),
             py::arg("type") = "outer", "Drops the constraints that are inactive on the box dom")
        .def(
            "reduce",
            [](const Polytope &P, int order, const std::string &method,
               std::optional<std::reference_wrapper<cora::Rng>> rng) {
                // without a generator, a fixed seed gives the same directions every time
                return P.reduce(order, method, rng ? &rng->get() : nullptr);
            },
            py::arg("order") = 1, py::arg("method") = "rand", py::arg("rng") = py::none(),
            "An enclosing polytope with at most order * dim constraints")
        .def(
            "set_difference",
            [](const Polytope &P, const Polytope &S) {
                py::list parts;
                // the pieces of the difference
                for (const Polytope &part : P.set_difference(S)) parts.append(part);
                return parts;
            },
            py::arg("S"), "Polytopes whose union is the set difference (CORA's mldivide)")
        // the conversions and the samples
        .def("zonotope", &Polytope::zonotope, py::arg("method") = "outer",
             "A zonotope that encloses the polytope")
        .def("zono_bundle", &Polytope::zono_bundle, "The polytope as a zonotope bundle")
        .def("ellipsoid", &Polytope::ellipsoid, py::arg("method") = "outer",
             "An ellipsoid that encloses the polytope")
        .def(
            "rand_point",
            [](const Polytope &P, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(P.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard' or 'extreme'");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
