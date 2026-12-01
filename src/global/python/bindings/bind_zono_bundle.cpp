// bind_zono_bundle - the Python binding of zono bundle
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

/// The zonotopes of a Python list: Zonotope objects.
std::vector<Zonotope> zonotopes_of(const py::handle &list) {
    std::vector<Zonotope> out;
    for (const py::handle &o : py::reinterpret_borrow<py::sequence>(list)) {
        if (!py::isinstance<Zonotope>(o))
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "ZonoBundle: the first input argument has to be a list of Zonotope objects.");
        out.push_back(py::cast<Zonotope>(o));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_zono_bundle(py::module_ &m) {
    py::class_<ZonoBundle, ContSet>(m, "ZonoBundle",
                                    "The intersection of a list of zonotopes (a zonotope bundle).")
        .def(py::init<const ConZonotope &>(), py::arg("cz"), "The bundle of a constrained zonotope")
        .def(py::init<const Polytope &>(), py::arg("P"), "The bundle of a polytope")
        .def(py::init([](const py::object &zonotopes) {
                 // a zonotope or a box is a bundle of one member
                 if (py::isinstance<Zonotope>(zonotopes))
                     return ZonoBundle::from(py::cast<Zonotope>(zonotopes));
                 if (py::isinstance<Interval>(zonotopes))
                     return ZonoBundle::from(py::cast<Interval>(zonotopes));
                 return ZonoBundle(zonotopes_of(zonotopes));
             }),
             py::arg("zonotopes"),
             "The intersection of a list of zonotopes (one dimension, at least one); a zonotope or "
             "a box gives a bundle of one member")
        .def_property_readonly(
            "zonotopes",
            [](const ZonoBundle &bundle) {
                py::list out;
                // the member zonotopes as a list
                for (const Zonotope &Z : bundle.zonotopes()) out.append(Z);
                return out;
            },
            "The member zonotopes")
        .def_property_readonly("parallel_sets", &ZonoBundle::parallel_sets,
                               "The number of member zonotopes")
        .def_static("empty", &ZonoBundle::empty, py::arg("n"),
                    "The empty set of n >= 1 dimensions: two zonotopes {0} and {e_1}")
        // the maps, sums and conversions of a bundle
        .def_static("origin", &ZonoBundle::origin, py::arg("n"), "The set {0} of n dimensions")
        .def_static(
            "generate_random",
            [](cora::Rng &rng, std::optional<int64_t> dimension,
               std::optional<int64_t> nr_zonotopes) {
                return ZonoBundle::generate_random(rng, dimension, nr_zonotopes);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("nr_zonotopes") = py::none(),
            "A random bundle of nr_zonotopes (default 2..5) zonotopes with a common point")
        .def("con_zonotope", &ZonoBundle::con_zonotope, "The same set as a constrained zonotope")
        // the other forms of the same set
        .def("zonotope", &ZonoBundle::zonotope, "The member of least volume")
        .def("polytope", &ZonoBundle::polytope, "The intersection of the polytopes of the members")
        // maps and sums
        .def(
            "linear_map",
            [](const ZonoBundle &Z, const py::object &M) {
                return Z.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M Z for a matrix (..., k, n): every member mapped")
        // the sum with a point or a set
        .def(
            "plus",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.plus(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.plus(py::cast<Interval>(S));
                if (py::isinstance<ZonoBundle>(S)) return Z.plus(py::cast<ZonoBundle>(S));
                return Z.plus(point_of(S, "the point"));
            },
            py::arg("S"), "The Minkowski sum with a bundle, a zonotope, a box or a point")
        .def(
            "quad_map",
            [](const ZonoBundle &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "An enclosure of (x' Q[i] x) for x in Z; Q[i] are (n, n) matrices")
        // fewer generators in every member
        .def(
            "reduce",
            [](const ZonoBundle &Z, int order, const std::string &method) {
                return Z.reduce(order, method);
            },
            py::arg("order") = 1, py::arg("method") = "girard",
            "Every member reduced to about order * dim generators (Girard)")
        // replacing a member, the type of the set, and the pieces of a split
        .def("replace", &ZonoBundle::replace, py::arg("index"), py::arg("Z"),
             "The bundle with member `index` (0-based) replaced by the zonotope Z")
        .def("representsa", &ZonoBundle::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the bundle is also a set of the CORA type ('origin', 'interval', "
             "'emptySet', 'polytope', ...)")
        .def("split", py::overload_cast<>(&ZonoBundle::split, py::const_),
             "One pair of pieces cut at the middle of the box per coordinate")
        .def("split", py::overload_cast<int64_t>(&ZonoBundle::split, py::const_), py::arg("N"),
             "The pieces cut at the middle of coordinate N of the box around the bundle")
        // the union and random points
        .def(
            "unite",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.unite(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.unite(py::cast<Interval>(S));
                return Z.unite(py::cast<ZonoBundle>(S));
            },
            py::arg("S"), "A bundle that contains the union with a bundle, a zonotope or a box")
        // random points of either type
        .def(
            "rand_point",
            [](const ZonoBundle &Z, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(Z.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard' or 'extreme'")
        .def(
            "contains",
            [](const ZonoBundle &Z, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Zonotope>(S))
                    return Z.contains(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return Z.contains(py::cast<Interval>(S), method, tol);
                if (py::isinstance<ZonoBundle>(S))
                    return Z.contains(py::cast<ZonoBundle>(S), method, tol);
                // the points
                return Z.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the bundle contains the points (N, n), a zonotope, a box or a bundle")
        .def(
            "is_intersecting",
            [](const ZonoBundle &Z, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Zonotope>(S))
                    return Z.is_intersecting(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return Z.is_intersecting(py::cast<Interval>(S), method, tol);
                if (py::isinstance<ZonoBundle>(S))
                    return Z.is_intersecting(py::cast<ZonoBundle>(S), method, tol);
                return Z.is_intersecting(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the bundle and the points, zonotope, box or bundle S intersect")
        .def("isequal", &ZonoBundle::isequal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether the bundles are the same set, up to tol")
        // intersection with a zonotope or a box
        .def(
            "intersect",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.intersect(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.intersect(py::cast<Interval>(S));
                return Z.intersect(py::cast<ZonoBundle>(S));
            },
            py::arg("S"),
            "The intersection with a bundle, a zonotope or a box: the members of both")
        .def(
            "cart_prod",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.cart_prod(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.cart_prod(py::cast<Interval>(S));
                if (py::isinstance<ZonoBundle>(S)) return Z.cart_prod(py::cast<ZonoBundle>(S));
                return Z.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), "The Cartesian product with a bundle, a zonotope, a box or a point")
        // enclose with a set
        .def(
            "enclose",
            [](const ZonoBundle &Z, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(Z).enclose(S2));
            },
            py::arg("S2"), "A bundle that encloses both, member by member")
        .def(
            "enclose",
            [](const ZonoBundle &Z, const py::object &M, const py::object &S) {
                if (py::isinstance<Zonotope>(S))
                    return Z.enclose(tensor_of(M, "the matrix"), py::cast<Zonotope>(S));
                return Z.enclose(tensor_of(M, "the matrix"), py::cast<ZonoBundle>(S));
            },
            py::arg("M"), py::arg("S"),
            "A bundle that encloses Z and M Z + S for a zonotope or a bundle S");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
