// bind_con_zonotope - the Python binding of con zonotope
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

/// The operators with numbers and arrays, as CORA writes them: s * S, M * S and M @ S (the linear
/// map), S + v, S - v, -S. What an operator does not understand it hands back to Python
/// (NotImplemented), which raises the TypeError.


// ConZonotope -------------------------------------------------------------------------------------

/// A constrained zonotope from Python: a ConZonotope, or a zonotope or a box as one.
ConZonotope con_zonotope_of(const py::handle &o) {
    if (py::isinstance<ConZonotope>(o)) return py::cast<ConZonotope>(o);
    if (py::isinstance<Zonotope>(o)) return ConZonotope(py::cast<Zonotope>(o));
    if (py::isinstance<Interval>(o)) return ConZonotope(py::cast<Interval>(o));
    CORA_FAIL(Error::wrong_value, "cora: expected a ConZonotope, a Zonotope or an Interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_con_zonotope(py::module_ &m) {
    py::class_<ConZonotope, ContSet>(m, "ConZonotope",
                                     "The constrained zonotope {c + G x : |x|_inf <= 1, A x = b}.")
        .def(
            py::init([](const py::object &c, const py::object &G, const py::object &A,
                        const py::object &b) {
                // constraints are given together or not at all
                if (A.is_none() != b.is_none())
                    CORA_FAIL(Error::wrong_input_in_constructor,
                              "ConZonotope: give the constraint matrix and the offset together");
                if (A.is_none()) return ConZonotope(point_of(c, "the center"), tensor_of(G, "G"));
                // the set with its constraints
                return ConZonotope(point_of(c, "the center"), tensor_of(G, "G"), tensor_of(A, "A"),
                                   point_of(b, "b"));
            }),
            py::arg("c"), py::arg("G"), py::arg("A") = py::none(), py::arg("b") = py::none(),
            "center c (..., n), generators G (..., m, n), one per row, and the constraints A x = b")
        // the conversions of the other sets
        .def(py::init<const Zonotope &>(), py::arg("Z"), "A zonotope as a constrained zonotope")
        .def(py::init<const Polytope &, const std::string &, const std::optional<Interval> &>(),
             py::arg("P"), py::arg("method") = "exact:supportFunc", py::arg("box") = py::none(),
             "The constrained zonotope of a polytope")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "The constrained zonotope of a bundle")
        .def(py::init<const Interval &>(), py::arg("I"), "A box as a constrained zonotope")
        .def_static(
            "from_matrix",
            [](const py::object &Z, const py::object &A, const py::object &b) {
                if (A.is_none() != b.is_none())
                    CORA_FAIL(Error::wrong_input_in_constructor,
                              "ConZonotope: give the constraint matrix and the offset together");
                return ConZonotope::from_matrix(
                    tensor_of(Z, "Z"),
                    A.is_none() ? std::nullopt : std::optional<Tensor>(tensor_of(A, "A")),
                    b.is_none() ? std::nullopt : std::optional<Tensor>(point_of(b, "b")));
            },
            py::arg("Z"), py::arg("A") = py::none(), py::arg("b") = py::none(),
            "CORA's legacy form: Z = [c G] (..., n, 1 + m)")
        // the empty set is a constrained zonotope without generators
        .def_static("empty", &ConZonotope::empty, py::arg("n"),
                    "The empty set of n dimensions: no generators and the constraint 0 = 1")
        // the stored data, one generator per row
        .def_property_readonly(
            "c", [](const ConZonotope &Z) { return matrix(Z.c()); }, "The stored center c (..., n)")
        .def_property_readonly(
            "generators", [](const ConZonotope &Z) { return matrix(Z.generators()); },
            "The generators (..., m, n), one per row")
        .def_property_readonly(
            "A", [](const ConZonotope &Z) { return matrix(Z.A()); },
            "The constraint matrix (..., p, m)")
        .def_property_readonly(
            "b", [](const ConZonotope &Z) { return values(Z.b()); },
            "The constraint offset (..., p)")
        // properties
        .def("is_bounded", &ConZonotope::is_bounded, "Always true")
        .def("is_full_dim", &ConZonotope::is_full_dim, py::arg("tol") = py::none(),
             "Whether the set has a nonempty interior")
        .def(
            "is_full_dim_subspace",
            [](const ConZonotope &Z, Tol tol) {
                const auto [res, subspace] = Z.is_full_dim_subspace(tol);
                // the full-dimensional subspace
                return py::make_tuple(res, matrix(subspace));
            },
            py::arg("tol") = py::none(),
            "(res, subspace): is_full_dim and a basis (n, r) of the span")
        .def(
            "contains",
            [](const ConZonotope &Z, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Zonotope>(S))
                    return Z.contains(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return Z.contains(py::cast<Interval>(S), method, tol);
                return Z.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the set contains the points (N, n), a zonotope or a box; method 'exact'")
        .def_static("origin", &ConZonotope::origin, py::arg("n"), "The set {0} of n dimensions")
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
            "A random set: dimension (default that of center, else 1..10), center, nr_generators "
            "(default 2 * dimension) and nr_constraints (default random)")
        // the conversions of a constrained zonotope
        .def("zonotope", &ConZonotope::zonotope, py::arg("method") = "nullSpace",
             "A zonotope that contains the set; method 'nullSpace' (default) or 'reduce'")
        // the other forms of the same set
        .def("zono_bundle", &ConZonotope::zono_bundle, "The same set as a zonotope bundle")
        .def("polytope", &ConZonotope::polytope, "The same set in halfspace form")
        // random points of either type
        .def(
            "rand_point",
            [](const ConZonotope &Z, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(Z.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard' or 'extreme'")
        .def(
            "plus",
            [](const ConZonotope &Z, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return Z.plus(con_zonotope_of(S));
                // sums
                return Z.plus(point_of(S, "the point"));
            },
            py::arg("S"),
            "The Minkowski sum with a constrained zonotope, a zonotope, a box or a point")
        .def(
            "reduce",
            [](const ConZonotope &Z, int order, const std::string &method) {
                return Z.reduce(order, method);
            },
            py::arg("order") = 1, py::arg("method") = "girard",
            "A set that encloses Z with about order * dim generators (Girard's rule on [G; A])")
        .def(
            "quad_map",
            [](const ConZonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "An enclosure of (x' Q[i] x) for x in Z; Q[i] are (n, n) matrices")
        .def(
            "quad_map",
            [](const ConZonotope &Z, const ConZonotope &Z2, const py::list &Q) {
                // quadratic maps
                return Z.quad_map(Z2, matrix_list_of(Q));
            },
            py::arg("Z2"), py::arg("Q"), "An enclosure of (x1' Q[i] x2) for x1 in Z, x2 in Z2")
        .def("rescale", &ConZonotope::rescale, py::arg("method") = "exact",
             "The same set with every factor scaled to its range; method 'exact' or 'iter'")
        .def("representsa", &ConZonotope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the set is also a set of the CORA type ('origin', 'point', 'interval', "
             "'zonotope', 'emptySet', ...)")
        .def(
            "isequal",
            [](const ConZonotope &Z, const py::object &S, Tol tol) {
                if (py::isinstance<Interval>(S)) return Z.isequal(py::cast<Interval>(S), tol);
                return Z.isequal(con_zonotope_of(S), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether S (a constrained zonotope, a zonotope or a box) is the same set, up to tol")
        .def(
            "is_intersecting",
            [](const ConZonotope &Z, const py::object &S, const std::string &method, Tol tol) {
                // intersection with sets or points
                if (py::isinstance<ContSet>(S))
                    return Z.is_intersecting(con_zonotope_of(S), method, tol);
                return Z.is_intersecting(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether Z and a set or points (N, n) intersect; 'exact' (default) or 'approx'")
        .def("split", py::overload_cast<>(&ConZonotope::split, py::const_),
             "One pair of halves of the set cut at the box center per coordinate")
        .def("split", py::overload_cast<int64_t>(&ConZonotope::split, py::const_), py::arg("N"),
             "The halves of the set cut at the center of the box in coordinate N")
        .def(
            "unite",
            [](const ConZonotope &Z, const py::object &S, const std::string &method,
               const std::optional<int> &order) {
                if (py::isinstance<py::list>(S) || py::isinstance<py::tuple>(S)) {
                    std::vector<ConZonotope> others;
                    for (const py::handle &o : S) others.push_back(con_zonotope_of(o));
                    return Z.unite(others, method, order);
                }
                if (py::isinstance<ContSet>(S)) return Z.unite(con_zonotope_of(S), method, order);
                // union
                return Z.unite(point_of(S, "the point"), method, order);
            },
            py::arg("S"), py::arg("method") = "linprog", py::arg("order") = py::none(),
            "A set without constraints that contains the union with S (a set, a point or a list)")
        .def(
            "mink_diff",
            [](const ConZonotope &Z, const py::object &S2,
               const std::optional<std::string> &method) {
                if (py::isinstance<ContSet>(S2)) return object_of(Z.mink_diff(set_of(S2), method));
                return py::cast(Z.mink_diff(point_of(S2, "the point")));
            },
            py::arg("S2"), py::arg("method") = py::none(),
            "The Minkowski difference {x | x + S2 in Z} with a zonotope, a box or a point")
        .def("compact", &ConZonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(),
             "Without the rows 0 = 0 and the generators that are zero and in no constraint")
        .def(
            "cart_prod",
            [](const ConZonotope &Z, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return Z.cart_prod(con_zonotope_of(S));
                // Cartesian products
                return Z.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"),
            "The Cartesian product with a constrained zonotope, a zonotope, a box or a point")
        .def(
            "intersect",
            [](const ConZonotope &Z, const py::object &S) {
                return Z.intersect(con_zonotope_of(S));
            },
            py::arg("S"), "The intersection with a constrained zonotope, a zonotope or a box")
        .def(
            "con_intersect",
            [](const ConZonotope &Z, const ConZonotope &Z2, const py::object &M) {
                return Z.con_intersect(Z2, tensor_of(M, "M"));
            },
            py::arg("Z2"), py::arg("M"), "The points x of the set with M x in Z2")
        .def(
            "enclose",
            [](const ConZonotope &Z, const py::object &first, const py::object &second) {
                if (second.is_none()) return Z.enclose(py::cast<ConZonotope>(first));
                // enclose with a set or a point
                if (py::isinstance<ConZonotope>(second))
                    return Z.enclose(tensor_of(first, "M"), py::cast<ConZonotope>(second));
                return Z.enclose(tensor_of(first, "M"), point_of(second, "t"));
            },
            py::arg("S"), py::arg("t") = py::none(),
            "Encloses the set and a linear image of it: enclose(Z2), or enclose(M, S) for M Z + S "
            "with a constrained zonotope or a point S")
        .def(
            "convex_hull",
            [](const ConZonotope &Z, const py::object &S, const std::string &method) {
                if (py::isinstance<py::list>(S)) {
                    std::vector<ConZonotope> others;
                    for (const py::handle &o : S) others.push_back(con_zonotope_of(o));
                    return Z.convex_hull(others);
                }
                if (py::isinstance<ContSet>(S)) return Z.convex_hull(con_zonotope_of(S), method);
                return Z.convex_hull(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "exact:Raghuraman",
            "The exact convex hull with a set, a point or a list of constrained zonotopes")
        // the cubic map
        .def(
            "cubic_map",
            [](const ConZonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
                return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k of output i")
        .def(
            "cubic_map",
            [](const ConZonotope &Z, const ConZonotope &Z2, const ConZonotope &Z3,
               const py::list &T, const std::optional<Indices> &ind) {
                return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("Z2"), py::arg("Z3"), py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of (x1' T[i] x2) x3 for x1 in Z, x2 in Z2, x3 in Z3")
        .def(
            "intersect_strip",
            [](const ConZonotope &Z, const py::object &C, const py::object &phi,
               const py::object &y, const py::object &method) {
                // the strip intersection
                const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"),
                             yt = point_of(y, "y");
                if (py::isinstance<py::str>(method))
                    return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
                if (py::isinstance<py::dict>(method)) {
                    const py::dict d = py::cast<py::dict>(method);
                    const auto field = [&](const char *key) {
                        if (!d.contains(key))
                            CORA_FAIL(Error::wrong_field_value,
                                      std::string("intersect_strip: the observer needs the key '") +
                                          key + "'");
                        return tensor_of(d[key], key);
                    };
                    return Z.intersect_strip(Ct, pt, yt,
                                             {field("E"), field("F"), field("A"), field("C")});
                }
                // the strip intersection with a gain matrix
                return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("method") = "normGen",
            "The intersection with |C x - y| <= phi; method: a name, a gain (n, k) or a dict with "
            "the observer matrices E, F, A, C ('wang-FRad')")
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
            "(l, u, bl, bu): bounds of c + G x + [-dr, dr], |x|_inf <= 1, A x <= b for a batch (c "
            "(..., n), G (..., m, n), b (..., p)); the first num_union_const rows are a union; "
            "order 'cora' or 'coralean' (Fourier-Motzkin's sums in CORALean's order)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
