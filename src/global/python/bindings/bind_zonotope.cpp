// bind_zonotope - the Python binding of zonotope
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

// the next step of the same case
void bind_zonotope(py::module_ &m) {
    py::class_<Zonotope, ContSet>(m, "Zonotope", "The zonotope {c + G b : |b|_inf <= 1}.")
        .def(py::init<const Interval &>(), py::arg("I"), "A box as a zonotope")
        .def(py::init<const Capsule &>(), py::arg("C"), "A zonotope that holds a capsule")
        .def(py::init<const ConZonotope &, const std::string &>(), py::arg("cz"),
             py::arg("method") = "nullSpace", "A zonotope that holds a constrained zonotope")
        .def(py::init<const Ellipsoid &, const std::string &>(), py::arg("E"),
             py::arg("method") = "outer:box", "A zonotope that holds or lies in an ellipsoid")
        .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
             py::arg("method") = "outer", "A zonotope that holds a polytope")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "The member of least volume")
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), "A zonotope that holds the set")
        .def(py::init([](const Array &c, const Array &G) {
                 return Zonotope(point_of(c, "the center"), tensor_of(G, "the generators"));
             }),
             py::arg("center"), py::arg("generators"),
             "center (..., n) and generators (..., m, n), one generator per row")
        // the list filter and the conversions of a zonotope
        .def_static("filter_out", &Zonotope::filter_out, py::arg("zonotopes"),
                    "The indices (0-based) of the zonotopes that no other zonotope contains")
        // the simplex around it, and the matrix zonotope of its columns
        .def("simplex", &Zonotope::simplex, "A simplex (as a Polytope) that contains the zonotope")
        .def("polytope", &Zonotope::polytope, "The same set in halfspace form")
        .def("mat_zonotope", &Zonotope::mat_zonotope,
             "The same set as a matrix zonotope of n x 1 matrices")
        // matrix zonotopes: sets of matrices
        .def_static(
            "matrix",
            [](const Array &C, const Array &G) {
                return Zonotope::matrix(tensor_of(C, "the center"), tensor_of(G, "the generators"));
            },
            py::arg("center"), py::arg("generators"),
            "A matrix zonotope: the center C (..., rows, cols), the generators G (..., h, rows, "
            "cols)")
        .def_static("from_interval_matrix", &Zonotope::from_interval_matrix, py::arg("A"),
                    "An interval matrix as a matrix zonotope: one generator per entry")
        // the kind of its elements, the stacked matrices, the transpose and the corners
        .def_property_readonly("elem_rank", &Zonotope::elem_rank,
                               "1 for a set of vectors, 2 for a set of matrices")
        .def_property_readonly(
            "batch_shape",
            [](const Zonotope &Z) {
                const Shape shape = Z.batch_shape();
                return std::vector<int64_t>(shape.begin(), shape.end());
            },
            "The shape of the batch of sets, () for one set")
        .def_property_readonly(
            "elem_shape",
            [](const Zonotope &Z) {
                const Shape shape = Z.elem_shape();
                return std::vector<int64_t>(shape.begin(), shape.end());
            },
            "The shape of one element: (n) for vectors, (rows, cols) for matrices")
        .def_property_readonly("nr_generators", &Zonotope::nr_generators,
                               "The number of generators")
        .def(
            // the next step of the same case
            "corners", [](const Zonotope &Z) { return values(Z.corners()); },
            "The corners c + G s for every sign vector s in {-1, 1}^m, as rows (..., 2^m, n)")
        .def("stacked", &Zonotope::stacked,
             "The zonotope of the stacked matrices of a matrix zonotope, column by column")
        .def("transpose", &Zonotope::transpose, "The transposed matrices of a matrix zonotope")
        .def(
            "vertex_matrices",
            [](const Zonotope &A) {
                py::list matrices;
                for (const Tensor &V : A.vertex_matrices()) matrices.append(matrix(V));
                return matrices;
            },
            "The corner matrices of a matrix zonotope, one (K, rows, cols) array per batch member")
        // batches and random zonotopes
        .def_static("stack", &Zonotope::stack, py::arg("zonotopes"),
                    "A batch of zonotopes as one; fewer generators are padded with zeros")
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const std::optional<int64_t> &nr_generators, const std::string &distribution) {
                return Zonotope::generate_random(rng, dimension, optional_point(center, "center"),
                                                 nr_generators, distribution);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("nr_generators") = py::none(), py::arg("distribution") = "uniform",
            "A random zonotope: the dimension (default that of center, else random in 1..10), a "
            "center, the number of generators (default 2 * dimension) and the distribution of "
            "their lengths ('uniform', 'exp' or 'gamma')")
        // the center and the generators of the zonotope
        .def_property_readonly(
            "center", [](const Zonotope &Z) { return matrix(Z.center()); },
            "The center c (..., n), of a matrix zonotope C (..., rows, cols)")
        .def_property_readonly(
            "generators", [](const Zonotope &Z) { return matrix(Z.generators()); },
            "The generators (..., m, n), one per row; of a matrix zonotope (..., h, rows, cols)")
        // points and maps
        .def(
            "rand_point",
            [](const Zonotope &Z, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(Z.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (..., N, n); type 'standard' or 'extreme'")
        .def(
            "linear_map",
            [](const Zonotope &Z, const py::object &M) {
                if (py::isinstance<Interval>(M)) return Z.linear_map(py::cast<Interval>(M));
                return Z.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M Z for a matrix (..., k, n), or an interval matrix")
        .def("plus", py::overload_cast<const Zonotope &>(&Zonotope::plus, py::const_),
             py::arg("Z2"), "The Minkowski sum with a zonotope or a box")
        // sums with other sets
        .def("plus", py::overload_cast<const Interval &>(&Zonotope::plus, py::const_), py::arg("I"),
             "The Minkowski sum with a zonotope or a box")
        .def("linear_combination", &Zonotope::linear_combination, py::arg("Z2"),
             "The zonotope of the convex combinations of this one and Z2")
        .def("reduce", &Zonotope::reduce, py::arg("order") = 1,
             "At most order * n generators; the smallest are enclosed by a box (Girard)")
        // the reduction by the share of the box
        .def("reduce_adaptive", &Zonotope::reduce_adaptive, py::arg("diag_percent"),
             "The generators of least Girard metric within diag_percent of the box's norm are "
             "enclosed by a box (CORA's reduce(Z, 'adaptive', diag_percent))")
        .def("reduce_pca", &Zonotope::reduce_pca,
             "The box of the generators in their principal axes (CORA's reduce(Z, 'pca', 1))")
        .def("abs", &Zonotope::abs, "|c| and |G| entrywise (not the image of the set)")
        .def("box", &Zonotope::box, "The box around the zonotope, as a zonotope")
        .def("compact", &Zonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(),
             "Without zero generators ('zeros'); 'all' also merges aligned ones; 'aligned': as is")
        .def(
            "cart_prod",
            [](const Zonotope &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.cart_prod(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.cart_prod(py::cast<Interval>(S));
                return Z.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), "The Cartesian product with a zonotope, a box or a point")
        // enclose with a set
        .def(
            "enclose",
            [](const Zonotope &Z, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(Z).enclose(S2));
            },
            py::arg("S2"), "A zonotope that encloses both")
        .def(
            "enclose",
            [](const Zonotope &Z, const py::object &M, const Zonotope &Zplus) {
                return Z.enclose(tensor_of(M, "the matrix"), Zplus);
            },
            py::arg("M"), py::arg("Zplus"), "A zonotope that encloses Z and M Z + Zplus")
        .def(
            "convex_hull",
            [](const Zonotope &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.convex_hull(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.convex_hull(py::cast<Interval>(S));
                return Z.convex_hull(point_of(S, "the point"));
            },
            py::arg("S"), "A zonotope that encloses the convex hull with a zonotope, box or point")
        // intersect with a box or a zonotope
        .def(
            "intersect",
            [](const Zonotope &Z, const py::object &S, const std::string &method) {
                if (py::isinstance<Interval>(S)) return Z.intersect(py::cast<Interval>(S), method);
                return Z.intersect(py::cast<Zonotope>(S), method);
            },
            py::arg("S"), py::arg("method") = "conZonotope",
            "A zonotope that encloses the intersection: boxes exactly, else method 'averaging'")
        .def(
            "constraints_satisfied",
            [](const Zonotope &Z, const py::object &C, const py::object &d) {
                return Z.constraints_satisfied(tensor_of(C, "C"), point_of(d, "d"));
            },
            py::arg("C"), py::arg("d"), "True if C x < d is certain for the whole zonotope")
        .def(
            "cubic_map",
            [](const Zonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
                // the cubic map
                return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k of output i")
        .def(
            "cubic_map",
            [](const Zonotope &Z, const Zonotope &Z2, const Zonotope &Z3, const py::list &T,
               const std::optional<Indices> &ind) {
                return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("Z2"), py::arg("Z3"), py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of (x1' T[i] x2) x3 for x1 in Z, x2 in Z2, x3 in Z3")
        .def(
            "hausdorff_distance_to_box",
            [](const Zonotope &Z, const std::optional<std::string> &method) {
                return values(Z.hausdorff_distance_to_box(method));
            },
            py::arg("method") = py::none(),
            "A bound on the Hausdorff distance to the box: 'exact' (n <= 3), 'naive', 'wgreedy', "
            "'wopt'")
        // dominant directions
        .def(
            "dominant_directions",
            [](const Zonotope &Z, const std::optional<int> &filter_length1,
               const std::optional<int> &filter_length2) {
                return matrix(Z.dominant_directions(filter_length1, filter_length2));
            },
            py::arg("filter_length1") = py::none(), py::arg("filter_length2") = py::none(),
            "n generators (columns) that span a tight parallelotope around the zonotope")
        .def(
            "tensor_multiplication",
            [](const Zonotope &Z, const py::object &M, const Indices &perm, const Indices &comb,
               const std::vector<int64_t> &map) {
                return Z.tensor_multiplication(tensor_of(M, "M"), {perm, comb, map});
            },
            py::arg("M"), py::arg("perm"), py::arg("comb"), py::arg("map"),
            "(0, H) enclosing {sum_jkl M[i, j, k, l] x_j x_k x_l} for a zonotope centered at 0; "
            "perm (ordered generator triples), comb (its row count: the generators of H) and map")
        // tensor multiplication
        .def(
            "tensor_multiplication_zono",
            [](const Zonotope &Z, const py::object &M_center, const py::list &M_generators,
               const Indices &perm, const Indices &comb, const std::vector<int64_t> &map) {
                std::vector<Tensor> generators;
                for (const py::handle &M : M_generators)
                    generators.push_back(tensor_of(M, "a generator of M"));
                return Z.tensor_multiplication_zono(tensor_of(M_center, "M_center"), generators,
                                                    {perm, comb, map});
            },
            py::arg("M_center"), py::arg("M_generators"), py::arg("perm"), py::arg("comb"),
            py::arg("map"), "tensor_multiplication for a tensor zonotope: the sum over its parts")
        .def(
            "underapproximate",
            [](const Zonotope &Z, const py::object &S) {
                return matrix(S.is_none() ? Z.underapproximate()
                                          : Z.underapproximate(tensor_of(S, "S")));
            },
            py::arg("S") = py::none(),
            "Vertices c +- sum_j sign(s_i' g_j) g_j, rows (2k, n) for the directions S (k, n)")
        // the volume
        .def(
            "volume",
            [](const Zonotope &Z, const std::string &method, int order) {
                return values(Z.volume(method, order));
            },
            py::arg("method") = "exact", py::arg("order") = 5,
            "The volume: 'exact' (sum over the n-subsets of generators) or 'alamo' (a lower bound)")
        .def(
            "zonotope_norm",
            [](const Zonotope &Z, const py::object &p) {
                return values(Z.zonotope_norm(point_of(p, "p")));
            },
            py::arg("p"), "The norm of p with the zonotope centered at 0 as unit ball")
        .def(
            "zonotope_norm_minimizer",
            [](const Zonotope &Z, const py::object &p) {
                const auto [value, beta] = Z.zonotope_norm_minimizer(point_of(p, "p"));
                return py::make_tuple(values(value), values(beta));
            },
            py::arg("p"), "(norm, beta): the norm of p and the coefficients that reach it")
        // containment and norm minimizers
        .def(
            "contains",
            [](const Zonotope &Z, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(Z.contains(py::cast<Zonotope>(S), method, tol));
                if (py::isinstance<Interval>(S))
                    return py::bool_(Z.contains(py::cast<Interval>(S), method, tol));
                return values(Z.contains(point_of(S, "the points"), method, tol));
            },
            // the next step of the same case
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the zonotope contains the points (..., n), a zonotope or a box; a bool array "
            "of the "
            "points' shape for points")
        // the point where a ray leaves the zonotope
        .def(
            "boundary_point",
            [](const Zonotope &Z, const py::object &dir, const std::optional<py::object> &start) {
                return values(
                    start ? Z.boundary_point(point_of(dir, "dir"), point_of(*start, "start"))
                          : Z.boundary_point(point_of(dir, "dir")));
            },
            py::arg("dir"), py::arg("start") = py::none(),
            "Where the ray from start (default: the center) in direction dir leaves the zonotope")
        // exact sums
        .def(
            "exact_plus",
            [](const Zonotope &Z, const Zonotope &Z2, const std::optional<int64_t> &k) {
                return Z.exact_plus(Z2, k);
            },
            py::arg("Z2"), py::arg("k") = py::none(),
            "The sum with the first min(m, m2, k) generators added pairwise (a subset of the plus)")
        .def(
            "generator_length",
            [](const Zonotope &Z) { return matrix(Z.generator_length().squeeze(-2)); },
            "The Euclidean length of every generator, (..., m)")
        .def("is_bounded", &Zonotope::is_bounded, "Always true")
        .def("is_full_dim", &Zonotope::is_full_dim, py::arg("tol") = py::none(),
             "Whether the generators span the space (singular values up to tol count as zero)")
        .def(
            "is_full_dim_subspace",
            [](const Zonotope &Z, Tol tol) {
                const auto [res, subspace] = Z.is_full_dim_subspace(tol);
                // the full-dimensional subspace
                return py::make_tuple(res, matrix(subspace));
            },
            py::arg("tol") = py::none(),
            "(res, subspace): is_full_dim and a basis (n, r) of the span")
        // equality with a zonotope, a box or a point
        .def(
            "isequal",
            [](const Zonotope &Z, const py::object &S, Tol tol) {
                if (py::isinstance<Zonotope>(S)) return Z.isequal(py::cast<Zonotope>(S), tol);
                if (py::isinstance<Interval>(S)) return Z.isequal(py::cast<Interval>(S), tol);
                return Z.isequal(point_of(S, "the point"), tol);
                // the next step of the same case
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether S (a zonotope, a box or a point) is the same set, up to tol")
        .def(
            "is_intersecting",
            [](const Zonotope &Z, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(Z.is_intersecting(py::cast<Zonotope>(S), method, tol));
                if (py::isinstance<Interval>(S))
                    return py::bool_(Z.is_intersecting(py::cast<Interval>(S), method, tol));
                // intersection with sets or points
                return values(Z.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether Z and a zonotope, a box or points intersect; 'exact' (default) or 'approx'")
        .def(
            "minnorm",
            [](const Zonotope &Z) {
                const auto [value, x] = Z.minnorm();
                return py::make_tuple(values(value), values(x));
            },
            "(val, x): the distance from the center to the boundary and the nearest boundary point")
        .def(
            "intersect_strip",
            [](const Zonotope &Z, const py::object &C, const py::object &phi, const py::object &y,
               const py::object &method) {
                const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"),
                             yt = point_of(y, "y");
                if (py::isinstance<py::str>(method))
                    return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
                if (py::isinstance<py::dict>(method)) {
                    // the options of a dict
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
                return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("method") = "normGen",
            "Encloses the intersection with |C x - y| <= phi; method: a name, a gain (n, k) or "
            "a dict with the observer matrices E, F, A, C ('wang-FRad')")
        .def_static(
            "enclose_points",
            [](const py::object &points, const py::object &method) {
                // enclose points with a method
                if (py::isinstance<py::str>(method))
                    return Zonotope::enclose_points(point_of(points, "the points"),
                                                    py::cast<std::string>(method));
                return Zonotope::enclose_points(point_of(points, "the points"),
                                                tensor_of(method, "the frame U"));
            },
            py::arg("points"), py::arg("method") = "maiga",
            "A zonotope containing the points (N, n): 'maiga', 'stursberg', or the frame U (n, n)")
        .def_static(
            "enclose_many",
            [](const std::vector<Zonotope> &Zs, const py::object &direction) {
                const auto [Z, inverse] =
                    Zonotope::enclose_many(Zs, point_of(direction, "direction"));
                return py::make_tuple(Z, matrix(inverse));
            },
            py::arg("zonotopes"), py::arg("direction"),
            "(Z, rot_inv): a box oriented along the direction around the zonotopes, and the "
            "inverse of its frame")
        // Minkowski difference
        .def(
            "mink_diff",
            [](const Zonotope &Z, const py::object &S2, const std::optional<std::string> &method) {
                // no method: CORA's default "approx"
                const std::string mode = method.value_or("approx");
                if (py::isinstance<Zonotope>(S2)) return Z.mink_diff(py::cast<Zonotope>(S2), mode);
                if (py::isinstance<Interval>(S2)) return Z.mink_diff(py::cast<Interval>(S2), mode);
                return Z.mink_diff(point_of(S2, "the point"), mode);
            },
            py::arg("S2"), py::arg("method") = py::none(),
            "The Minkowski difference with a zonotope, a box or a point; methods: approx, inner, "
            "exact, outer, outer:coarse")
        .def_static("origin", &Zonotope::origin, py::arg("n"), "The zonotope {0} of n dimensions")
        .def(
            "ball_radius", [](const Zonotope &Z) { return values(Z.ball_radius()); },
            "A bound on the distance from the center: the norm of the radius of the box")
        .def("rank", &Zonotope::rank, py::arg("tol") = py::none(),
             "The rank of the generators; singular values up to tol count as zero")
        .def("representsa", &Zonotope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the zonotope is also a set of the CORA type ('origin', 'point', 'interval', "
             "'parallelotope', 'capsule', 'zonotope', ...)")
        // projection and rotation
        .def("project_high_dim", &Zonotope::project_high_dim, py::arg("N"), py::arg("dims"),
             "In N dimensions, with state i at position dims[i] and zeros elsewhere")
        .def("rotate", &Zonotope::rotate, py::arg("dims"), py::arg("angle"),
             "Turned by angle (radians) in the plane of the two states dims")
        .def(
            "quad_map",
            [](const Zonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "An enclosure of (x' Q[i] x) for x in Z; Q[i] are (n, n) matrices")
        .def(
            "quad_map",
            [](const Zonotope &Z, const Zonotope &Z2, const py::list &Q) {
                return Z.quad_map(Z2, matrix_list_of(Q));
            },
            py::arg("Z2"), py::arg("Q"), "An enclosure of (x1' Q[i] x2) for x1 in Z, x2 in Z2")
        .def("split", py::overload_cast<>(&Zonotope::split, py::const_),
             "One pair of halves of the box around Z per coordinate")
        .def("split", py::overload_cast<int64_t>(&Zonotope::split, py::const_), py::arg("N"),
             "The halves of the box around Z cut at the center of coordinate N")
        .def("split", py::overload_cast<int64_t, int>(&Zonotope::split, py::const_), py::arg("N"),
             py::arg("max_order"), "The halves along generator N of Z reduced to max_order")
        // splitting
        .def(
            "split",
            [](const Zonotope &Z, const py::object &dir) { return Z.split(point_of(dir, "dir")); },
            py::arg("dir"), "The halves cut by a plane through the center normal to dir")
        // the number overload first: an object parameter would take it as aux_dir
        .def(
            "split",
            [](const Zonotope &Z, const py::object &a, double d) {
                return Z.split(point_of(a, "a"), d);
            },
            py::arg("a"), py::arg("d"),
            "The pieces on the two sides of the plane a'x = d, or Z alone if the plane misses it")
        .def(
            "split",
            [](const Zonotope &Z, const py::object &orig_dir, const py::object &aux_dir) {
                // split along a direction
                return Z.split(point_of(orig_dir, "orig_dir"), point_of(aux_dir, "aux_dir"));
            },
            py::arg("orig_dir"), py::arg("aux_dir"),
            "The halves cut normal to aux_dir without its part along orig_dir")
        .def("split_first_gen", &Zonotope::split_first_gen,
             "The halves along the generator of the largest sum |g_j' g_k|")
        .def("split_longest_gen", &Zonotope::split_longest_gen,
             "The halves along the longest generator, c + g/2 first")
        .def("reduce_under_approx", &Zonotope::reduce_under_approx, py::arg("method"),
             py::arg("order"),
             "A zonotope inside Z with at most order * n generators: 'yang', 'raghuraman', "
             "'kochdumper'")
        .def(
            "unite",
            [](const Zonotope &Z, const py::object &S, const std::string &method,
               const std::optional<int> &order) {
                if (py::isinstance<Zonotope>(S))
                    return Z.unite(py::cast<Zonotope>(S), method, order);
                if (py::isinstance<Interval>(S))
                    return Z.unite(py::cast<Interval>(S), method, order);
                // a list of zonotopes is a union
                if (py::isinstance<py::list>(S) || py::isinstance<py::tuple>(S))
                    return Z.unite(py::cast<std::vector<Zonotope>>(S), method, order);
                return Z.unite(point_of(S, "the point"), method, order);
            },
            py::arg("S"), py::arg("method") = "linprog", py::arg("order") = py::none(),
            "A zonotope that contains the union with S (a zonotope, a box, a point or a list of "
            "zonotopes); methods linprog, iterative, parallelotope");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
