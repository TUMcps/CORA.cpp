// bind_poly_zonotope - the Python binding of poly zonotope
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


// ===========================================  MAIN  =========================================== //

void bind_poly_zonotope(py::module_ &m) {
    py::class_<PolyZonotope, ContSet>(
        m, "PolyZonotope",
        "The polynomial zonotope c + sum_j (prod_i a_i^E[i,j]) G[:,j] "
        "+ GI b with factors a_i, b in [-1, 1].")
        .def(py::init<const Zonotope &>(), py::arg("Z"), "A zonotope: its generators are dependent")
        .def(py::init<const Interval &>(), py::arg("I"), "A box: a dependent generator per axis")
        .def(py::init<const ConZonotope &>(), py::arg("cz"), "Not supported, see the message")
        .def(py::init<const Capsule &>(), py::arg("C"), "Not supported, see the message")
        .def(py::init<const Ellipsoid &>(), py::arg("E"), "Not supported, see the message")
        .def(py::init<const Polytope &>(), py::arg("P"), "Not supported, see the message")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "Not supported, see the message")
        .def(py::init([](const py::object &c, const py::object &G, const py::object &GI,
                         const py::object &E, const py::object &id) {
                 const Tensor center = point_of(c, "the center");
                 const Tensor dependent = generators_from_python(G, center, "G");
                 const auto h = std::size_t(dependent.shape()[0]);
                 // the exponents, and the identifiers 1..p unless they are given
                 Exponents exps = exponents_from_python(E, h);
                 std::vector<int64_t> ids;
                 if (id.is_none()) {
                     const std::size_t p = exps.empty() ? 0 : exps.front().size();
                     for (std::size_t i = 0; i < p; ++i) ids.push_back(int64_t(i) + 1);
                 } else {
                     ids = py::cast<std::vector<int64_t>>(id);
                 }
                 return PolyZonotope(center, dependent, generators_from_python(GI, center, "GI"),
                                     std::move(exps), std::move(ids));
             }),
             py::arg("c"), py::arg("G") = py::none(), py::arg("GI") = py::none(),
             py::arg("E") = py::none(), py::arg("id") = py::none(),
             "center c (n), dependent generators G (h, n), independent generators GI (q, n), "
             "exponents E (p, h; default the identity) and identifiers id (p; default 1..p)")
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
                for (int64_t i = 0; i < p; ++i)
                    for (int64_t j = 0; j < h; ++j)
                        view(i, j) = P.exponents()[std::size_t(j)][std::size_t(i)];
                return out;
            },
            "The exponent matrix E (p, h)")
        .def_property_readonly(
            "id", [](const PolyZonotope &P) { return P.ids(); }, "The identifiers (p)")
        // the C++ names of the same parts (the CORA names above stay as aliases)
        .def_property_readonly(
            "center", [](const PolyZonotope &P) { return matrix(P.center()); },
            "The center (n), as c")
        .def_property_readonly(
            "generators", [](const PolyZonotope &P) { return matrix(P.generators()); },
            "The dependent generators (h, n), one per row, as G")
        .def_property_readonly(
            "independent_generators",
            [](const PolyZonotope &P) { return matrix(P.independent_generators()); },
            "The independent generators (q, n), one per row, as GI")
        // the next step of the same case
        .def_property_readonly(
            "exponents", [](const py::object &P) -> py::object { return P.attr("E"); },
            "The exponent matrix (p, h), as E")
        .def_property_readonly(
            "ids", [](const PolyZonotope &P) { return P.ids(); }, "The identifiers (p), as id")
        .def_property_readonly("num_dependent", &PolyZonotope::num_dependent,
                               "The number h of dependent generators")
        .def_property_readonly("num_factors", &PolyZonotope::num_factors, "The number p of factors")
        .def("compact_gens", &PolyZonotope::compact_gens,
             "The dependent generators of equal exponents added into one")
        .def_static("origin", &PolyZonotope::origin, py::arg("n"), "The set {0} of n dimensions")
        // the conversion, the sums and the maps
        .def("zonotope", &PolyZonotope::zonotope, "A zonotope that holds the set")
        .def(
            "plus",
            [](const PolyZonotope &P, const py::object &S) {
                if (py::isinstance<PolyZonotope>(S)) return P.plus(py::cast<PolyZonotope>(S));
                if (py::isinstance<Zonotope>(S)) return P.plus(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return P.plus(py::cast<Interval>(S));
                return P.plus(point_of(S, "the point"));
            },
            py::arg("S"),
            "The sum with a zonotope, a box or a point (they join the independent part) or with a "
            "polynomial zonotope (on factors of its own)")
        // the sum with shared factors, and the maps
        .def("exact_plus", &PolyZonotope::exact_plus, py::arg("S"),
             "The sum in which equal identifiers are one factor")
        .def(
            "linear_map",
            [](const PolyZonotope &P, const py::object &M) {
                if (py::isinstance<Interval>(M)) return P.linear_map(py::cast<Interval>(M));
                return P.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M * P for a matrix, or [M] * P for an interval matrix")
        // the hull, the product and the reduction
        .def(
            "enclose",
            [](const PolyZonotope &P, const ContSet &S) {
                return P.enclose(dynamic_cast<const PolyZonotope &>(S));
            },
            py::arg("S"),
            "A polynomial zonotope that holds the segments between the points of both")
        .def("cart_prod", &PolyZonotope::cart_prod, py::arg("Z"),
             "The Cartesian product with a zonotope (its generators are independent)")
        .def("reduce", &PolyZonotope::reduce, py::arg("order") = 1,
             "A set with at most order * dim generators that holds the set (Girard)")
        // the quadratic map
        .def(
            "quad_map",
            [](const PolyZonotope &P, const std::vector<py::object> &Q) {
                // the matrices Q[i] of the map
                std::vector<Tensor> matrices;
                matrices.reserve(Q.size());
                for (const py::object &q : Q) matrices.push_back(tensor_of(q, "a matrix of Q"));
                return P.quad_map(matrices);
            },
            py::arg("Q"), "The image under z_i = x' Q[i] x")
        // the matrix product and the polynomial
        .def("matrix_map", &PolyZonotope::matrix_map, py::arg("S"), py::arg("n"), py::arg("k"),
             py::arg("m"), "The product of two sets that hold n x k and k x m matrices by column")
        .def(
            "polynomial_map",
            [](const PolyZonotope &P, const py::object &coeff, const py::object &E) {
                const Tensor C = tensor_of(coeff, "coeff");
                return P.polynomial_map(C, exponents_from_python(E, std::size_t(C.shape()[1])));
            },
            py::arg("coeff"), py::arg("E"),
            "The image under z_i = sum_t coeff[i, t] prod_j x_j^E[j, t]")
        // cubic map
        .def(
            "cubic_map",
            [](const PolyZonotope &P, const py::list &T, const std::optional<Indices> &ind) {
                return P.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(),
            "The image under z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k of output i")
        .def("linear_combination",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("S"), "The points (1 - t)/2 x + (1 + t)/2 y of this set and S")
        .def("linear_combination",
             py::overload_cast<const Zonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("Z"), "The same for a zonotope")
        .def("linear_combination",
             py::overload_cast<const Interval &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("I"), "The same for a box")
        // the hull and the derivatives
        .def("convex_hull", py::overload_cast<>(&PolyZonotope::convex_hull, py::const_),
             "The segments between two points of the set (CORA's convHull_ with one argument)")
        .def("convex_hull",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("S"), "A set that contains this set and S")
        .def("convex_hull",
             py::overload_cast<const Zonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("Z"), "The same for a zonotope")
        .def("convex_hull",
             py::overload_cast<const Interval &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("I"), "The same for a box")
        .def("jacobian", &PolyZonotope::jacobian, py::arg("id") = py::none(),
             "The derivative of the dependent part along each factor id")
        .def("outer_approx", &PolyZonotope::outer_approx, py::arg("tol"), py::arg("id"),
             "The set with the dependent generators below tol boxed")
        // the grouping by exponents
        .def("part_zonotope", &PolyZonotope::part_zonotope, py::arg("id"),
             "A set that holds the set, its generators grouped by the exponents of the factors id")
        // the canonical form
        .def(
            "compact",
            [](const PolyZonotope &P, const std::optional<std::string> &method, Tol) {
                if (method && *method != "all")
                    CORA_FAIL(Error::no_specific_alg, "compact: a polynomial zonotope has the "
                                                      "method 'all' only, got '" +
                                                          *method + "'");
                return P.compact();
            },
            py::arg("method") = py::none(), py::arg("tol") = py::none(),
            "The set without zero generators and unused factors (method 'all')")
        // the identifiers and the factors
        .def(
            "get_subset",
            [](const PolyZonotope &P, const std::vector<int64_t> &ids, const py::object &val) {
                if (py::isinstance<Interval>(val))
                    return P.get_subset(ids, py::cast<Interval>(val));
                return P.get_subset(ids, tensor_of(val, "val"));
            },
            py::arg("id"), py::arg("val"),
            "The subset for the factors id at the values val (a vector) or in the boxes val")
        .def(
            "replace_id",
            [](const PolyZonotope &P, const std::vector<int64_t> &old_ids,
               const std::optional<std::vector<int64_t>> &new_ids) {
                return new_ids ? P.replace_id(old_ids, *new_ids) : P.replace_id(old_ids);
            },
            py::arg("id_old"), py::arg("id_new") = py::none(),
            "Renames the identifiers id_old to id_new; with one argument all identifiers become it")
        // adding and removing factors
        .def("restore_id", &PolyZonotope::restore_id, py::arg("id"),
             "Adds the identifiers the set lacks, as unused factors")
        .def("rm_id", &PolyZonotope::rm_id, py::arg("id"),
             "Removes the factors id: they are fixed to 1")
        .def("only_id", &PolyZonotope::only_id, py::arg("id"),
             "The part that depends on the factors id alone and the remainder")
        // the independent part, the empty set and the comparison
        .def("no_indep", &PolyZonotope::no_indep, "The set without its independent generators")
        .def_static("empty", &PolyZonotope::empty, py::arg("n") = 0,
                    "Not supported: a polynomial zonotope has no empty member")
        .def(
            "isequal",
            [](const PolyZonotope &P, const py::object &S, Tol tol) {
                // a zonotope or a box is compared as a polynomial zonotope
                if (py::isinstance<Zonotope>(S)) return P.isequal(py::cast<Zonotope>(S), tol);
                if (py::isinstance<Interval>(S)) return P.isequal(py::cast<Interval>(S), tol);
                return P.isequal(py::cast<PolyZonotope>(S), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether the set equals a polynomial zonotope, a zonotope or a box up to tol")
        // sums, stacks and substitutions
        .def(
            "sum",
            [](const PolyZonotope &P, const std::vector<PolyZonotope> &list) {
                return P.sum(list);
            },
            py::arg("list"), "The sum with polynomial zonotopes over shared factors")
        .def_static("stack", &PolyZonotope::stack, py::arg("sets"),
                    "The polynomial zonotopes one below the other, shared factors staying shared")
        // the factors fixed to values or replaced by polynomials
        .def(
            "resolve",
            [](const PolyZonotope &P, const py::object &x,
               const std::optional<std::vector<int64_t>> &ids) {
                return P.resolve(tensor_of(x, "x"), ids);
            },
            py::arg("x"), py::arg("id") = py::none(),
            "The set with the factors id set to the values x")
        .def("subs", &PolyZonotope::subs, py::arg("pZin"), py::arg("id") = py::none(),
             "The factors id replaced by the coordinates of pZin")
        // restructuring and the type test
        .def("restructure", &PolyZonotope::restructure,
             "A set without independent generators that holds the set")
        .def("representsa", &PolyZonotope::representsa, py::arg("type"),
             py::arg("tol") = py::none(), "Whether the set is also a set of the CORA type")
        // the halves along a dependent factor
        .def("split_dep_factor", &PolyZonotope::split_dep_factor, py::arg("id"),
             "The halves along the factor with the identifier id: alpha becomes (alpha +- 1) / 2")
        .def("split_longest_gen", &PolyZonotope::split_longest_gen,
             "The halves along the factor of the longest dependent generator")
        // CORA's approximate test: False is certain
        .def(
            "is_intersecting",
            [](const PolyZonotope &P, const Polytope &S, const std::string &method, Tol tol) {
                return P.is_intersecting(S, method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "False if the set certainly misses the polytope, else True");
    m.attr("PolyZonotope").attr("__array_ufunc__") = py::none();
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
