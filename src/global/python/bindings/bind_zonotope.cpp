// bind_zonotope - the Python binding of zonotope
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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

// the next step of the same case
void bind_zonotope(py::module_ &m) {
    py::
        class_<Zonotope, ContSet>(m, "Zonotope", docs::Zonotope)
            .def(py::init<const Interval &>(), py::arg("I"), docs::Zonotope_Zonotope_2)
            .def(py::init<const Capsule &>(), py::arg("C"), docs::Zonotope_Zonotope_3)
            .def(py::init<const ConZonotope &, const std::string &>(), py::arg("cz"),
                 py::arg("method") = "nullSpace", docs::Zonotope_Zonotope)
            .def(py::init<const Ellipsoid &, const std::string &>(), py::arg("E"),
                 py::arg("method") = "outer:box", docs::Zonotope_Zonotope)
            .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
                 py::arg("method") = "outer", docs::Zonotope_Zonotope)
            .def(py::init<const ZonoBundle &>(), py::arg("zB"), docs::Zonotope_Zonotope_7)
            .def(py::init<const PolyZonotope &>(), py::arg("pZ"), docs::Zonotope_Zonotope_8)
            .def(py::init([](const Array &c, const Array &G) {
                     return Zonotope(point_of(c, "the center"), tensor_of(G, "the generators"));
                 }),
                 py::arg("center"), py::arg("generators"), docs::Zonotope_Zonotope)
            // the list filter and the conversions of a zonotope
            .def_static("filter_out", &Zonotope::filter_out, py::arg("zonotopes"),
                        docs::Zonotope_filter_out)
            // the simplex around it, and the matrix zonotope of its columns
            .def("simplex", &Zonotope::simplex, docs::Zonotope_simplex)
            .def("capsule", &Zonotope::capsule, docs::Zonotope_capsule)
            .def("con_poly_zono", &Zonotope::con_poly_zono, docs::Zonotope_con_poly_zono)
            .def("ellipsoid", &Zonotope::ellipsoid, py::arg("method") = "outer:norm_bnd",
                 docs::Zonotope_ellipsoid)
            .def("poly_zonotope", &Zonotope::poly_zonotope, docs::Zonotope_poly_zonotope)
            .def("polytope", &Zonotope::polytope, docs::Zonotope_polytope)
            .def("mat_zonotope", &Zonotope::mat_zonotope, docs::Zonotope_mat_zonotope)
            // matrix zonotopes: sets of matrices
            .def_static(
                "matrix",
                [](const Array &C, const Array &G) {
                    return Zonotope::matrix(tensor_of(C, "the center"),
                                            tensor_of(G, "the generators"));
                },
                py::arg("center"), py::arg("generators"), docs::Zonotope_matrix)
            .def_static("from_interval_matrix", &Zonotope::from_interval_matrix, py::arg("A"),
                        docs::Zonotope_from_interval_matrix)
            // the kind of its elements, the stacked matrices, the transpose and the corners
            .def_property_readonly("elem_rank", &Zonotope::elem_rank, docs::Zonotope_elem_rank)
            .def_property_readonly(
                "batch_shape",
                [](const Zonotope &Z) {
                    const Shape shape = Z.batch_shape();
                    return std::vector<int64_t>(shape.begin(), shape.end());
                },
                docs::Zonotope_batch_shape)
            .def_property_readonly(
                "elem_shape",
                [](const Zonotope &Z) {
                    const Shape shape = Z.elem_shape();
                    return std::vector<int64_t>(shape.begin(), shape.end());
                },
                docs::Zonotope_elem_shape)
            .def_property_readonly("nr_generators", &Zonotope::nr_generators,
                                   docs::Zonotope_nr_generators)
            .def(
                // the next step of the same case
                "corners", [](const Zonotope &Z) { return values(Z.corners()); },
                docs::Zonotope_corners)
            .def("stacked", &Zonotope::stacked, docs::Zonotope_stacked)
            .def("transpose", &Zonotope::transpose, docs::Zonotope_transpose)
            .def(
                "vertex_matrices",
                [](const Zonotope &A) {
                    py::list matrices;
                    for (const Tensor &V : A.vertex_matrices()) {
                        matrices.append(matrix(V));
                    }
                    return matrices;
                },
                docs::Zonotope_vertex_matrices)
            // batches and random zonotopes
            .def_static("stack", &Zonotope::stack, py::arg("zonotopes"), docs::Zonotope_stack)
            .def_static(
                "generate_random",
                [](cora::Rng &rng, const std::optional<int64_t> &dimension,
                   const py::object &center, const std::optional<int64_t> &nr_generators,
                   const std::string &distribution) {
                    return Zonotope::generate_random(rng, dimension,
                                                     optional_point(center, "center"),
                                                     nr_generators, distribution);
                },
                py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                py::arg("nr_generators") = py::none(), py::arg("distribution") = "uniform",
                docs::Zonotope_generate_random)
            // the center and the generators of the zonotope
            .def_property_readonly(
                "center", [](const Zonotope &Z) { return matrix(Z.center()); },
                docs::Zonotope_center)
            .def_property_readonly(
                "generators", [](const Zonotope &Z) { return matrix(Z.generators()); },
                docs::Zonotope_generators)
            // points and maps
            .def(
                "rand_point",
                [](const Zonotope &Z, int64_t num_samples, const std::string &type,
                   std::optional<std::reference_wrapper<cora::Rng>> rng) {
                    return matrix(rng ? Z.rand_point(num_samples, type, rng->get())
                                      : Z.rand_point(num_samples, type));
                },
                py::arg("num_samples") = 1, py::arg("type") = "standard",
                py::arg("rng") = py::none(), docs::Zonotope_rand_point)
            .def(
                "linear_map",
                [](const Zonotope &Z, const py::object &M) {
                    if (py::isinstance<Interval>(M)) {
                        return Z.linear_map(py::cast<Interval>(M));
                    }
                    return Z.linear_map(tensor_of(M, "the matrix"));
                },
                py::arg("M"), docs::Zonotope_linear_map)
            .def("plus", py::overload_cast<const Zonotope &>(&Zonotope::plus, py::const_),
                 py::arg("Z2"), docs::Zonotope_plus)
            // sums with other sets
            .def("plus", py::overload_cast<const Interval &>(&Zonotope::plus, py::const_),
                 py::arg("I"), docs::Zonotope_plus_2)
            .def("linear_combination", &Zonotope::linear_combination, py::arg("Z2"),
                 docs::Zonotope_linear_combination)
            .def("reduce", &Zonotope::reduce, py::arg("order") = 1, docs::Zonotope_reduce)
            // the reduction by the share of the interval
            .def("reduce_adaptive", &Zonotope::reduce_adaptive, py::arg("diag_percent"),
                 docs::Zonotope_reduce_adaptive)
            .def("reduce_pca", &Zonotope::reduce_pca, docs::Zonotope_reduce_pca)
            .def("abs", &Zonotope::abs, docs::Zonotope_abs)
            .def("box", &Zonotope::box, docs::Zonotope_box)
            .def("compact", &Zonotope::compact, py::arg("method") = py::none(),
                 py::arg("tol") = py::none(), docs::Zonotope_compact)
            .def(
                "cart_prod",
                [](const Zonotope &Z, const py::object &S) {
                    if (py::isinstance<Zonotope>(S)) {
                        return Z.cart_prod(py::cast<Zonotope>(S));
                    }
                    if (py::isinstance<Interval>(S)) {
                        return Z.cart_prod(py::cast<Interval>(S));
                    }
                    return Z.cart_prod(point_of(S, "the point"));
                },
                py::arg("S"), docs::Zonotope_cart_prod)
            // enclose with a set
            .def(
                "enclose",
                [](const Zonotope &Z, const ContSet &S2) {
                    return object_of(static_cast<const ContSet &>(Z).enclose(S2));
                },
                py::arg("S2"), docs::Zonotope_enclose)
            .def(
                "enclose",
                [](const Zonotope &Z, const py::object &M, const Zonotope &Zplus) {
                    return Z.enclose(tensor_of(M, "the matrix"), Zplus);
                },
                py::arg("M"), py::arg("Zplus"), docs::Zonotope_enclose_2)
            .def(
                "convex_hull",
                [](const Zonotope &Z, const py::object &S) {
                    if (py::isinstance<Zonotope>(S)) {
                        return Z.convex_hull(py::cast<Zonotope>(S));
                    }
                    if (py::isinstance<Interval>(S)) {
                        return Z.convex_hull(py::cast<Interval>(S));
                    }
                    return Z.convex_hull(point_of(S, "the point"));
                },
                py::arg("S"), docs::Zonotope_convex_hull)
            // intersect with an interval or a zonotope
            .def(
                "intersect",
                [](const Zonotope &Z, const py::object &S, const std::string &method) {
                    if (py::isinstance<Interval>(S)) {
                        return Z.intersect(py::cast<Interval>(S), method);
                    }
                    return Z.intersect(py::cast<Zonotope>(S), method);
                },
                py::arg("S"), py::arg("method") = "conZonotope", docs::Zonotope_intersect)
            .def(
                "constraints_satisfied",
                [](const Zonotope &Z, const py::object &C, const py::object &d) {
                    return Z.constraints_satisfied(tensor_of(C, "C"), point_of(d, "d"));
                },
                py::arg("C"), py::arg("d"), docs::Zonotope_constraints_satisfied)
            .def(
                "cubic_map",
                [](const Zonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
                    // the cubic map
                    return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
                },
                py::arg("T"), py::arg("ind") = py::none(), docs::Zonotope_cubic_map)
            .def(
                "cubic_map",
                [](const Zonotope &Z, const Zonotope &Z2, const Zonotope &Z3, const py::list &T,
                   const std::optional<Indices> &ind) {
                    return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
                },
                py::arg("Z2"), py::arg("Z3"), py::arg("T"), py::arg("ind") = py::none(),
                docs::Zonotope_cubic_map_2)
            .def(
                "hausdorff_distance_to_box",
                [](const Zonotope &Z, const std::optional<std::string> &method) {
                    return values(Z.hausdorff_distance_to_box(method));
                },
                py::arg("method") = py::none(), docs::Zonotope_hausdorff_distance_to_box)
            // dominant directions
            .def(
                "dominant_directions",
                [](const Zonotope &Z, const std::optional<int> &filter_length1,
                   const std::optional<int> &filter_length2) {
                    return matrix(Z.dominant_directions(filter_length1, filter_length2));
                },
                py::arg("filter_length1") = py::none(), py::arg("filter_length2") = py::none(),
                docs::Zonotope_dominant_directions)
            .def(
                "tensor_multiplication",
                [](const Zonotope &Z, const py::object &M, const Indices &perm, const Indices &comb,
                   const std::vector<int64_t> &map) {
                    return Z.tensor_multiplication(tensor_of(M, "M"), {perm, comb, map});
                },
                py::arg("M"), py::arg("perm"), py::arg("comb"), py::arg("map"),
                docs::Zonotope_tensor_multiplication)
            // tensor multiplication
            .def(
                "tensor_multiplication_zono",
                [](const Zonotope &Z, const py::object &M_center, const py::list &M_generators,
                   const Indices &perm, const Indices &comb, const std::vector<int64_t> &map) {
                    std::vector<Tensor> generators;
                    for (const py::handle &M : M_generators) {
                        generators.push_back(tensor_of(M, "a generator of M"));
                    }
                    return Z.tensor_multiplication_zono(tensor_of(M_center, "M_center"), generators,
                                                        {perm, comb, map});
                },
                py::arg("M_center"), py::arg("M_generators"), py::arg("perm"), py::arg("comb"),
                py::arg("map"), docs::Zonotope_tensor_multiplication_zono)
            .def(
                "underapproximate",
                [](const Zonotope &Z, const py::object &S) {
                    return matrix(S.is_none() ? Z.underapproximate()
                                              : Z.underapproximate(tensor_of(S, "S")));
                },
                py::arg("S") = py::none(), docs::Zonotope_underapproximate_2)
            // the volume
            .def(
                "volume",
                [](const Zonotope &Z, const std::string &method, int order) {
                    return values(Z.volume(method, order));
                },
                py::arg("method") = "exact", py::arg("order") = 5, docs::Zonotope_volume)
            .def(
                "zonotope_norm",
                [](const Zonotope &Z, const py::object &p) {
                    return values(Z.zonotope_norm(point_of(p, "p")));
                },
                py::arg("p"), docs::Zonotope_zonotope_norm)
            .def(
                "zonotope_norm_minimizer",
                [](const Zonotope &Z, const py::object &p) {
                    const auto [value, beta] = Z.zonotope_norm_minimizer(point_of(p, "p"));
                    return py::make_tuple(values(value), values(beta));
                },
                py::arg("p"), docs::Zonotope_zonotope_norm_minimizer)
            // containment and norm minimizers
            .def(
                "contains",
                [](const Zonotope &Z, const py::object &S, const std::string &method,
                   Tol tol) -> py::object {
                    if (py::isinstance<Zonotope>(S)) {
                        return py::bool_(Z.contains(py::cast<Zonotope>(S), method, tol));
                    }
                    if (py::isinstance<Interval>(S)) {
                        return py::bool_(Z.contains(py::cast<Interval>(S), method, tol));
                    }
                    return values(Z.contains(point_of(S, "the points"), method, tol));
                },
                // the next step of the same case
                py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
                docs::Zonotope_contains)
            // the point where a ray leaves the zonotope
            .def(
                "boundary_point",
                [](const Zonotope &Z, const py::object &dir,
                   const std::optional<py::object> &start) {
                    return values(
                        start ? Z.boundary_point(point_of(dir, "dir"), point_of(*start, "start"))
                              : Z.boundary_point(point_of(dir, "dir")));
                },
                py::arg("dir"), py::arg("start") = py::none(), docs::Zonotope_boundary_point_2)
            // exact sums
            .def(
                "exact_plus",
                [](const Zonotope &Z, const Zonotope &Z2, const std::optional<int64_t> &k) {
                    return Z.exact_plus(Z2, k);
                },
                py::arg("Z2"), py::arg("k") = py::none(), docs::Zonotope_exact_plus)
            .def(
                "generator_length",
                [](const Zonotope &Z) { return matrix(Z.generator_length().squeeze(-2)); },
                docs::Zonotope_generator_length)
            .def("is_bounded", &Zonotope::is_bounded, docs::Zonotope_is_bounded)
            .def("is_full_dim", &Zonotope::is_full_dim, py::arg("tol") = py::none(),
                 docs::Zonotope_is_full_dim)
            .def(
                "is_full_dim_subspace",
                [](const Zonotope &Z, Tol tol) {
                    const auto [res, subspace] = Z.is_full_dim_subspace(tol);
                    // the full-dimensional subspace
                    return py::make_tuple(res, matrix(subspace));
                },
                py::arg("tol") = py::none(), docs::Zonotope_is_full_dim_subspace)
            // equality with a zonotope, an interval or a point
            .def(
                "isequal",
                [](const Zonotope &Z, const py::object &S, Tol tol) {
                    if (py::isinstance<Zonotope>(S)) {
                        return Z.isequal(py::cast<Zonotope>(S), tol);
                    }
                    if (py::isinstance<Interval>(S)) {
                        return Z.isequal(py::cast<Interval>(S), tol);
                    }
                    return Z.isequal(point_of(S, "the point"), tol);
                    // the next step of the same case
                },
                py::arg("S"), py::arg("tol") = py::none(), docs::Zonotope_isequal)
            .def(
                "is_intersecting",
                [](const Zonotope &Z, const py::object &S, const std::string &method,
                   Tol tol) -> py::object {
                    if (py::isinstance<Zonotope>(S)) {
                        return py::bool_(Z.is_intersecting(py::cast<Zonotope>(S), method, tol));
                    }
                    if (py::isinstance<Interval>(S)) {
                        return py::bool_(Z.is_intersecting(py::cast<Interval>(S), method, tol));
                    }
                    // intersection with sets or points
                    return values(Z.is_intersecting(point_of(S, "the points"), method, tol));
                },
                py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
                docs::Zonotope_is_intersecting)
            .def(
                "minnorm",
                [](const Zonotope &Z) {
                    const auto [value, x] = Z.minnorm();
                    return py::make_tuple(values(value), values(x));
                },
                docs::Zonotope_minnorm)
            .def(
                "intersect_strip",
                [](const Zonotope &Z, const py::object &C, const py::object &phi,
                   const py::object &y, const py::object &method) {
                    const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"),
                                 yt = point_of(y, "y");
                    if (py::isinstance<py::str>(method)) {
                        return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
                    }
                    if (py::isinstance<py::dict>(method)) {
                        // the options of a dict
                        const py::dict d = py::cast<py::dict>(method);
                        const auto field = [&](const char *key) {
                            if (!d.contains(key)) {
                                CORA_FAIL(
                                    Error::wrong_field_value,
                                    std::string("intersect_strip: the observer needs the key '") +
                                        key + "'");
                            }
                            return tensor_of(d[key], key);
                        };
                        return Z.intersect_strip(Ct, pt, yt,
                                                 {field("E"), field("F"), field("A"), field("C")});
                    }
                    return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
                },
                py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("method") = "normGen",
                docs::Zonotope_intersect_strip)
            .def_static(
                "enclose_points",
                [](const py::object &points, const py::object &method) {
                    // enclose points with a method
                    if (py::isinstance<py::str>(method)) {
                        return Zonotope::enclose_points(point_of(points, "the points"),
                                                        py::cast<std::string>(method));
                    }
                    return Zonotope::enclose_points(point_of(points, "the points"),
                                                    tensor_of(method, "the frame U"));
                },
                py::arg("points"), py::arg("method") = "maiga", docs::Zonotope_enclose_points)
            .def_static(
                "enclose_many",
                [](const std::vector<Zonotope> &Zs, const py::object &direction) {
                    const auto [Z, inverse] =
                        Zonotope::enclose_many(Zs, point_of(direction, "direction"));
                    return py::make_tuple(Z, matrix(inverse));
                },
                py::arg("zonotopes"), py::arg("direction"), docs::Zonotope_enclose_many)
            // Minkowski difference
            .def(
                "mink_diff",
                [](const Zonotope &Z, const py::object &S2,
                   const std::optional<std::string> &method) {
                    // no method: CORA's default "approx"
                    const std::string mode = method.value_or("approx");
                    if (py::isinstance<Zonotope>(S2)) {
                        return Z.mink_diff(py::cast<Zonotope>(S2), mode);
                    }
                    if (py::isinstance<Interval>(S2)) {
                        return Z.mink_diff(py::cast<Interval>(S2), mode);
                    }
                    return Z.mink_diff(point_of(S2, "the point"), mode);
                },
                py::arg("S2"), py::arg("method") = py::none(), docs::Zonotope_mink_diff)
            .def_static("origin", &Zonotope::origin, py::arg("n"), docs::Zonotope_origin)
            .def(
                "ball_radius", [](const Zonotope &Z) { return values(Z.ball_radius()); },
                docs::Zonotope_ball_radius)
            .def("rank", &Zonotope::rank, py::arg("tol") = py::none(), docs::Zonotope_rank)
            .def("representsa", &Zonotope::representsa, py::arg("type"),
                 py::arg("tol") = py::none(), docs::Zonotope_representsa)
            // projection and rotation
            .def("project_high_dim", &Zonotope::project_high_dim, py::arg("N"), py::arg("dims"),
                 docs::Zonotope_project_high_dim)
            .def("rotate", &Zonotope::rotate, py::arg("dims"), py::arg("angle"),
                 docs::Zonotope_rotate)
            .def(
                "quad_map",
                [](const Zonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
                py::arg("Q"), docs::Zonotope_quad_map)
            .def(
                "quad_map",
                [](const Zonotope &Z, const Zonotope &Z2, const py::list &Q) {
                    return Z.quad_map(Z2, matrix_list_of(Q));
                },
                py::arg("Z2"), py::arg("Q"), docs::Zonotope_quad_map_2)
            .def("split", py::overload_cast<>(&Zonotope::split, py::const_), docs::Zonotope_split_2)
            .def("split", py::overload_cast<int64_t>(&Zonotope::split, py::const_), py::arg("N"),
                 docs::Zonotope_split)
            .def("split", py::overload_cast<int64_t, int>(&Zonotope::split, py::const_),
                 py::arg("N"), py::arg("max_order"), docs::Zonotope_split_3)
            // splitting
            .def(
                "split",
                [](const Zonotope &Z,
                   const py::object &dir) { return Z.split(point_of(dir, "dir")); },
                py::arg("dir"), docs::Zonotope_split)
            // the number overload first: an object parameter would take it as aux_dir
            .def(
                "split",
                [](const Zonotope &Z, const py::object &a,
                   double d) { return Z.split(point_of(a, "a"), d); },
                py::arg("a"), py::arg("d"), docs::Zonotope_split_3)
            .def(
                "split",
                [](const Zonotope &Z, const py::object &orig_dir, const py::object &aux_dir) {
                    // split along a direction
                    return Z.split(point_of(orig_dir, "orig_dir"), point_of(aux_dir, "aux_dir"));
                },
                py::arg("orig_dir"), py::arg("aux_dir"), docs::Zonotope_split_3)
            .def("split_first_gen", &Zonotope::split_first_gen, docs::Zonotope_split_first_gen)
            .def("split_longest_gen", &Zonotope::split_longest_gen,
                 docs::Zonotope_split_longest_gen)
            .def("reduce_under_approx", &Zonotope::reduce_under_approx, py::arg("method"),
                 py::arg("order"), docs::Zonotope_reduce_under_approx)
            .def(
                "unite",
                [](const Zonotope &Z, const py::object &S, const std::string &method,
                   const std::optional<int> &order) {
                    if (py::isinstance<Zonotope>(S)) {
                        return Z.unite(py::cast<Zonotope>(S), method, order);
                    }
                    if (py::isinstance<Interval>(S)) {
                        return Z.unite(py::cast<Interval>(S), method, order);
                    }
                    // a list of zonotopes is a union
                    if (py::isinstance<py::list>(S) || py::isinstance<py::tuple>(S)) {
                        return Z.unite(py::cast<std::vector<Zonotope>>(S), method, order);
                    }
                    return Z.unite(point_of(S, "the point"), method, order);
                },
                py::arg("S"), py::arg("method") = "linprog", py::arg("order") = py::none(),
                docs::Zonotope_unite);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
