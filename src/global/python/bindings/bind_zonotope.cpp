// bind_zonotope - the Python binding of zonotope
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
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/methods.h"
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

/// A Zonotope from Python arguments.
auto aux_from_center_generators(const Array &c, const Array &G, const ElemShape &elem_shape,
                                const std::optional<std::vector<int64_t>> &id) {
    if (elem_shape) {
        const Tensor center = given(tensor_of(c, "the center"), "the center");
        const Tensor generators = given(tensor_of(G, "the generators"), "the generators");
        return id ? Zonotope::tensor(center, generators, *elem_shape, *id)
                  : Zonotope::tensor(center, generators, *elem_shape);
    }
    const Tensor center = given(point_of(c, "the center"), "the center");
    const Tensor generators = given(tensor_of(G, "the generators"), "the generators");
    return id ? Zonotope(center, generators, *id) : Zonotope(center, generators);
}

/// Zonotope `ids` for Python: None without identifiers.
std::optional<std::vector<int64_t>> aux_ids(const Zonotope &Z) {
    return Z.has_ids() ? std::optional(Z.ids()) : std::nullopt;
}

/// Zonotope `matrix` for Python.
auto aux_matrix(const Array &C, const Array &G) {
    return Zonotope::matrix(tensor_of(C, "the center"), tensor_of(G, "the generators"));
}

/// Zonotope `elem_shape` for Python.
auto aux_elem_shape(const Zonotope &Z) {
    const Shape shape = !Z.tensor_elements() ? Z.elem_shape() : Z.tensor_shape();
    return std::vector<int64_t>(shape.begin(), shape.end());
}

/// Zonotope `batch_shape` for Python.
auto aux_batch_shape(const Zonotope &Z) {
    const Shape shape = Z.batch_shape();
    return std::vector<int64_t>(shape.begin(), shape.end());
}

/// Zonotope `boundary_point` for Python.
auto aux_boundary_point(const Zonotope &Z, const py::object &dir,
                        const std::optional<py::object> &start) {
    return values(start ? Z.boundary_point(point_of(dir, "dir"), point_of(*start, "start"))
                        : Z.boundary_point(point_of(dir, "dir")));
}

/// Zonotope `cart_prod` for Python.
auto aux_cart_prod(const Zonotope &Z, const py::object &S) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.cart_prod(py::cast<Zonotope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return Z.cart_prod(py::cast<Interval>(S));
    }
    return Z.cart_prod(point_of(S, "the point"));
}

/// Zonotope `constraints_satisfied` for Python.
auto aux_constraints_satisfied(const Zonotope &Z, const py::object &C, const py::object &d) {
    return Z.constraints_satisfied(tensor_of(C, "C"), point_of(d, "d"));
}

/// Zonotope `contains` for Python.
py::object aux_contains(const Zonotope &Z, const py::object &S, const std::string &method,
                        Tol tol) {
    if (py::isinstance<Ellipsoid>(S)) {
        return py::bool_(Z.contains(py::cast<Ellipsoid>(S), method, tol));
    }
    if (py::isinstance<Zonotope>(S)) {
        return py::bool_(Z.contains(py::cast<Zonotope>(S), method, tol));
    }
    if (py::isinstance<Interval>(S)) {
        return py::bool_(Z.contains(py::cast<Interval>(S), method, tol));
    }
    if (py::isinstance<ContSet>(S)) {
        return py::bool_(Z.contains(py::cast<const ContSet &>(S), method, tol));
    }
    return values(Z.contains(point_of(S, "the points"), method, tol));
}

/// Zonotope `contains` for Python, a search with its own random numbers.
py::object aux_contains_rng(const Zonotope &Z, const py::object &S, const std::string &method,
                            cora::Rng &rng, const std::optional<int64_t> &max_eval, Tol tol) {
    if (py::isinstance<Ellipsoid>(S)) {
        return py::bool_(Z.contains(py::cast<Ellipsoid>(S), method, rng, max_eval, tol));
    }
    return py::bool_(Z.contains(py::cast<Zonotope>(S), method, rng, max_eval, tol));
}

py::object aux_contains_by(const Zonotope &Z, const py::object &S, const py::function &method,
                           Tol tol) {
    const auto given = given_method(sets::methods::zonotope_contains(), method);
    return aux_contains(Z, S, kGiven, tol);
}

/// Zonotope `convex_hull` for Python.
auto aux_convex_hull(const Zonotope &Z, const py::object &S) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.convex_hull(py::cast<Zonotope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return Z.convex_hull(py::cast<Interval>(S));
    }
    return Z.convex_hull(point_of(S, "the point"));
}

/// Zonotope `cubic_map` for Python.
auto aux_cubic_map(const Zonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
    // the cubic map
    return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
}

/// Zonotope `cubic_map` for Python.
auto aux_cubic_map_zonotopes(const Zonotope &Z, const Zonotope &Z2, const Zonotope &Z3,
                             const py::list &T, const std::optional<Indices> &ind) {
    return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
}

/// Zonotope `dominant_directions` for Python.
auto aux_dominant_directions(const Zonotope &Z, const std::optional<int> &filter_length1,
                             const std::optional<int> &filter_length2) {
    return matrix(Z.dominant_directions(filter_length1, filter_length2));
}

/// Zonotope `enclose` for Python.
auto aux_enclose(const Zonotope &Z, const ContSet &S2) {
    return object_of(static_cast<const ContSet &>(Z).enclose(S2));
}

/// Zonotope `enclose` for Python.
auto aux_enclose_map(const Zonotope &Z, const py::object &M, const Zonotope &Zplus) {
    return Z.enclose(tensor_of(M, "the matrix"), Zplus);
}

/// Zonotope `enclose_many` for Python.
auto aux_enclose_many(const std::vector<Zonotope> &Zs, const py::object &direction) {
    const auto [Z, inverse] = Zonotope::enclose_many(Zs, point_of(direction, "direction"));
    return py::make_tuple(Z, matrix(inverse));
}

/// Zonotope `enclose_points` for Python.
auto aux_enclose_points(const py::object &points, const py::object &method) {
    // enclose points with a method
    if (py::isinstance<py::str>(method)) {
        return Zonotope::enclose_points(point_of(points, "the points"),
                                        py::cast<std::string>(method));
    }
    return Zonotope::enclose_points(point_of(points, "the points"),
                                    tensor_of(method, "the frame U"));
}

/// Zonotope `exact_plus` for Python.
auto aux_exact_plus(const Zonotope &Z, const Zonotope &Z2, const std::optional<int64_t> &k) {
    return Z.exact_plus(Z2, k);
}

/// Zonotope `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, const std::optional<int64_t> &dimension,
                         const py::object &center, const std::optional<int64_t> &nr_generators,
                         const std::string &distribution) {
    return Zonotope::generate_random(rng, dimension, optional_point(center, "center"),
                                     nr_generators, distribution);
}

/// Zonotope `hausdorff_distance_to_box` for Python.
auto aux_hausdorff_distance_to_box(const Zonotope &Z, const std::optional<std::string> &method) {
    return values(Z.hausdorff_distance_to_box(method));
}

/// Zonotope `intersect` for Python.
auto aux_intersect(const Zonotope &Z, const py::object &S, const std::string &method) {
    if (py::isinstance<Interval>(S)) {
        return Z.intersect(py::cast<Interval>(S), method);
    }
    return Z.intersect(py::cast<Zonotope>(S), method);
}

/// Zonotope `intersect_strip` for Python.
auto aux_intersect_strip(const Zonotope &Z, const py::object &C, const py::object &phi,
                         const py::object &y, const py::object &method) {
    const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"), yt = point_of(y, "y");
    if (py::isinstance<py::str>(method)) {
        return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
    }
    if (py::isinstance<py::dict>(method)) {
        // the options of a dict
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
    return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
}

/// Zonotope `is_full_dim_subspace` for Python.
auto aux_is_full_dim_subspace(const Zonotope &Z, Tol tol) {
    const auto [res, subspace] = Z.is_full_dim_subspace(tol);
    // the full-dimensional subspace
    return py::make_tuple(res, matrix(subspace));
}

/// Zonotope `is_intersecting` for Python.
py::object aux_is_intersecting(const Zonotope &Z, const py::object &S, const std::string &method,
                               Tol tol) {
    if (py::isinstance<Zonotope>(S)) {
        return py::bool_(Z.is_intersecting(py::cast<Zonotope>(S), method, tol));
    }
    if (py::isinstance<Interval>(S)) {
        return py::bool_(Z.is_intersecting(py::cast<Interval>(S), method, tol));
    }
    // intersection with sets or points
    return values(Z.is_intersecting(point_of(S, "the points"), method, tol));
}

/// Zonotope `isequal` for Python.
auto aux_isequal(const Zonotope &Z, const py::object &S, Tol tol) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.isequal(py::cast<Zonotope>(S), tol);
    }
    if (py::isinstance<Interval>(S)) {
        return Z.isequal(py::cast<Interval>(S), tol);
    }
    return Z.isequal(point_of(S, "the point"), tol);
    // the next step of the same case
}

/// Zonotope `linear_map` for Python.
auto aux_linear_map(const Zonotope &Z, const py::object &M) {
    if (py::isinstance<Interval>(M)) {
        return Z.linear_map(py::cast<Interval>(M));
    }
    return Z.linear_map(tensor_of(M, "the matrix"));
}

/// Zonotope `split_bundle` for Python.
auto aux_split_bundle(const Zonotope &Z, const py::object &dir) {
    return Z.split_bundle(tensor_of(dir, "the direction"));
}

/// Zonotope `mink_diff` for Python.
py::object aux_mink_diff(const Zonotope &Z, const py::object &S2,
                         const std::optional<std::string> &method) {
    // no method: "inner" (CORA's default "approx" is not inner)
    const std::string mode = method.value_or("inner");
    if (py::isinstance<Zonotope>(S2)) {
        return py::cast(Z.mink_diff(py::cast<Zonotope>(S2), mode));
    }
    if (py::isinstance<Interval>(S2)) {
        return py::cast(Z.mink_diff(py::cast<Interval>(S2), mode));
    }
    // a set of another class is enclosed by a zonotope, for an inner method
    if (py::isinstance<ContSet>(S2)) {
        const ContSet &other = py::cast<const ContSet &>(S2);
        return object_of(Z.mink_diff(other, mode));
    }
    return py::cast(Z.mink_diff(point_of(S2, "the point"), mode));
}

/// Zonotope `minnorm` for Python.
auto aux_minnorm(const Zonotope &Z) {
    const auto [value, x] = Z.minnorm();
    return py::make_tuple(values(value), values(x));
}

/// Zonotope `quad_map` for Python.
auto aux_quad_map(const Zonotope &Z, const Zonotope &Z2, const py::list &Q) {
    return Z.quad_map(Z2, matrix_list_of(Q));
}

/// Zonotope `split` for Python.
auto aux_split(const Zonotope &Z, const py::object &dir) { return Z.split(point_of(dir, "dir")); }

/// Zonotope `split` for Python.
auto aux_split_hyperplane(const Zonotope &Z, const py::object &a, double d) {
    return Z.split(point_of(a, "a"), d);
}

/// Zonotope `split` for Python.
auto aux_split_along(const Zonotope &Z, const py::object &orig_dir, const py::object &aux_dir) {
    // split along a direction
    return Z.split(point_of(orig_dir, "orig_dir"), point_of(aux_dir, "aux_dir"));
}

/// Zonotope `tensor_multiplication` for Python.
auto aux_tensor_multiplication(const Zonotope &Z, const py::object &M, const Indices &perm,
                               const Indices &comb, const std::vector<int64_t> &map) {
    return Z.tensor_multiplication(tensor_of(M, "M"), {perm, comb, map});
}

/// Zonotope `tensor_multiplication_zono` for Python.
auto aux_tensor_multiplication_zono(const Zonotope &Z, const py::object &M_center,
                                    const py::list &M_generators, const Indices &perm,
                                    const Indices &comb, const std::vector<int64_t> &map) {
    std::vector<Tensor> generators;
    for (const py::handle &M : M_generators) {
        generators.push_back(tensor_of(M, "a generator of M"));
    }
    return Z.tensor_multiplication_zono(tensor_of(M_center, "M_center"), generators,
                                        {perm, comb, map});
}

/// Zonotope `underapproximate` for Python.
auto aux_underapproximate(const Zonotope &Z, const py::object &S) {
    return matrix(S.is_none() ? Z.underapproximate() : Z.underapproximate(tensor_of(S, "S")));
}

/// Zonotope `unite` for Python.
auto aux_unite(const Zonotope &Z, const py::object &S, const std::string &method,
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
}

/// Zonotope `vertex_matrices` for Python.
auto aux_vertex_matrices(const Zonotope &A) {
    py::list matrices;
    for (const Tensor &V : A.vertex_matrices()) {
        matrices.append(matrix(V));
    }
    return matrices;
}

/// Zonotope `volume` for Python.
auto aux_volume(const Zonotope &Z, const std::string &method, int order) {
    return values(Z.volume(method, order));
}

/// Zonotope `zonotope_norm` for Python.
auto aux_zonotope_norm(const Zonotope &Z, const py::object &p) {
    return values(Z.zonotope_norm(point_of(p, "p")));
}

/// Zonotope `zonotope_norm_minimizer` for Python.
auto aux_zonotope_norm_minimizer(const Zonotope &Z, const py::object &p) {
    const auto [value, beta] = Z.zonotope_norm_minimizer(point_of(p, "p"));
    return py::make_tuple(values(value), values(beta));
}

/// The reduction by a Python function in place of a name.
Zonotope aux_reduce_by(const Zonotope &Z, const py::function &method, int order) {
    return call_python_method(methods::zonotope_reduce(), method, Z, order,
                              methods::ReductionArguments{double(order), {}, {}, 1});
}

Zonotope aux_reduce_under_by(const Zonotope &Z, const py::function &method, double order) {
    return call_python_method(methods::zonotope_reduce_under_approx(), method, Z, order);
}

py::object aux_mink_diff_by(const Zonotope &Z, const py::object &S2, const py::function &method) {
    const auto given = given_method(sets::methods::zonotope_mink_diff(), method);
    return aux_mink_diff(Z, S2, std::string(kGiven));
}

py::object aux_unite_by(const Zonotope &Z, const py::object &S, const py::function &method,
                        const std::optional<int> &order) {
    const auto given = given_method(sets::methods::zonotope_unite(), method);
    return py::cast(aux_unite(Z, S, kGiven, order));
}

py::object aux_intersect_by(const Zonotope &Z, const py::object &S, const py::function &method) {
    const auto given = given_method(sets::methods::zonotope_intersect(), method);
    return py::cast(aux_intersect(Z, S, kGiven));
}

Ellipsoid aux_ellipsoid_by(const Zonotope &Z, const py::function &method) {
    const auto given = given_method(sets::methods::zonotope_ellipsoid(), method);
    return Z.ellipsoid(kGiven);
}

Polytope aux_polytope_by(const Zonotope &Z, const py::function &method) {
    const auto given = given_method(sets::methods::zonotope_polytope(), method);
    return Z.polytope(kGiven);
}

Zonotope aux_enclose_points_by(const py::object &points, const py::function &method) {
    const auto given = given_method(sets::methods::zonotope_enclose_points(), method);
    return Zonotope::enclose_points(point_of(points, "the points"), std::string(kGiven));
}

py::object aux_strip_by(const Zonotope &Z, const py::object &C, const py::object &phi,
                        const py::object &y, const py::function &method) {
    const auto given = given_method(sets::methods::zonotope_intersect_strip(), method);
    return py::cast(
        Z.intersect_strip(tensor_of(C, "C"), point_of(phi, "phi"), point_of(y, "y"), kGiven));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_zonotope(py::module_ &m) {
    py::class_<AdaptiveReduction>(m, "AdaptiveReduction", docs::AdaptiveReduction)
        .def_readonly("zonotope", &AdaptiveReduction::zonotope, docs::AdaptiveReduction_zonotope)
        .def_readonly("error", &AdaptiveReduction::error, docs::AdaptiveReduction_error)
        .def_readonly("reduced", &AdaptiveReduction::reduced, docs::AdaptiveReduction_reduced);

    py::class_<Zonotope, ContSet> cls(m, "Zonotope", docs::Zonotope);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const SpectraShadow &>(), py::arg("S"), docs::Zonotope_Zonotope_SpectraShadow)
        .def(py::init<const Interval &>(), py::arg("I"), docs::Zonotope_Zonotope_Interval)
        .def(py::init<const Capsule &>(), py::arg("C"), docs::Zonotope_Zonotope_Capsule)
        .def(py::init<const ConZonotope &, const std::string &>(), py::arg("cz"),
             py::arg("method") = "nullSpace", docs::Zonotope_Zonotope_ConZonotope_string)
        .def(py::init<const Ellipsoid &, const std::string &>(), py::arg("E"),
             py::arg("method") = "outer:box", docs::Zonotope_Zonotope_Ellipsoid_string)
        .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
             py::arg("method") = "outer", docs::Zonotope_Zonotope_Polytope_string)
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), docs::Zonotope_Zonotope_ZonoBundle)
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), docs::Zonotope_Zonotope_PolyZonotope)
        .def(py::init(&aux_from_center_generators), py::arg("center"), py::arg("generators"),
             py::arg("elem_shape") = py::none(), py::arg("id") = py::none(),
             docs::Zonotope_Zonotope_Tensor_Tensor_vectorint64t)
        .def_static("matrix", &aux_matrix, py::arg("center"), py::arg("generators"),
                    docs::Zonotope_matrix);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "center", [](const Zonotope &Z) { return matrix(Z.shaped(Z.center())); },
           docs::Zonotope_center)
        .def_property_readonly(
            "generators", [](const Zonotope &Z) { return matrix(Z.shaped(Z.generators())); },
            docs::Zonotope_generators)
        .def_property_readonly("id", &aux_ids, docs::Zonotope_ids)
        .def_property_readonly("ids", &aux_ids, docs::Zonotope_ids)
        .def_property_readonly(
            "elem_rank", [](const Zonotope &Z) { return aux_elem_shape(Z).size(); },
            docs::Zonotope_elem_rank)
        .def_property_readonly("elem_shape", &aux_elem_shape, docs::Zonotope_elem_shape)
        .def_property_readonly("batch_shape", &aux_batch_shape, docs::Zonotope_batch_shape)
        .def_property_readonly("nr_generators", &Zonotope::nr_generators,
                               docs::Zonotope_nr_generators);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("with_elem_shape", &elem_shaped<Zonotope>, py::arg("shape"), docs::with_tensor_shape)
        .def("capsule", &Zonotope::capsule, docs::Zonotope_capsule)
        .def("con_poly_zono", &Zonotope::con_poly_zono, docs::Zonotope_con_poly_zono)
        .def("spectra_shadow", &Zonotope::spectra_shadow, docs::Zonotope_spectra_shadow)
        .def("ellipsoid", &aux_ellipsoid_by, py::arg("method"), docs::Zonotope_ellipsoid)
        .def("ellipsoid", &Zonotope::ellipsoid, py::arg("method") = "outer:norm_bnd",
             docs::Zonotope_ellipsoid)
        .def("poly_zonotope", &Zonotope::poly_zonotope, docs::Zonotope_poly_zonotope)
        .def("polytope", &aux_polytope_by, py::arg("method"), docs::Zonotope_polytope)
        .def("polytope", &Zonotope::polytope, py::arg("method") = "exact", docs::Zonotope_polytope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("abs", &Zonotope::abs, docs::Zonotope_abs)
        .def(
            "ball_radius", [](const Zonotope &Z) { return values(Z.ball_radius()); },
            docs::Zonotope_ball_radius)
        .def("boundary_point", &aux_boundary_point, py::arg("dir"), py::arg("start") = py::none(),
             docs::Zonotope_boundary_point_Tensor_Tensor)
        .def("box", &Zonotope::box, docs::Zonotope_box)
        .def("cart_prod", &aux_cart_prod, py::arg("S"), docs::Zonotope_cart_prod_Zonotope)
        .def("compact", &Zonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(), docs::Zonotope_compact)
        .def("constraints_satisfied", &aux_constraints_satisfied, py::arg("C"), py::arg("d"),
             docs::Zonotope_constraints_satisfied)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Zonotope_contains_Tensor_string_Tol)
        .def("contains", &aux_contains_by, py::arg("S"), py::arg("method"),
             py::arg("tol") = py::none(), docs::Zonotope_contains_Tensor_string_Tol)
        .def("contains", &aux_contains_rng, py::arg("S"), py::arg("method"), py::arg("rng"),
             py::arg("max_eval") = py::none(), py::arg("tol") = py::none(),
             docs::Zonotope_contains_Zonotope_string_Rng_optionalint64t_Tol)
        .def("convex_hull", &aux_convex_hull, py::arg("S"), docs::Zonotope_convex_hull_Zonotope)
        .def(
            "corners", [](const Zonotope &Z) { return values(Z.corners()); },
            docs::Zonotope_corners)
        .def("cubic_map", &aux_cubic_map, py::arg("T"), py::arg("ind") = py::none(),
             docs::Zonotope_cubic_map_vectorvectorTensor_vectorvectorint64t)
        .def("cubic_map", &aux_cubic_map_zonotopes, py::arg("Z2"), py::arg("Z3"), py::arg("T"),
             py::arg("ind") = py::none(),
             docs::Zonotope_cubic_map_Zonotope_Zonotope_vectorvectorTensor_vectorvectorint64t)
        .def("dominant_directions", &aux_dominant_directions,
             py::arg("filter_length1") = py::none(), py::arg("filter_length2") = py::none(),
             docs::Zonotope_dominant_directions)
        .def("enclose", &aux_enclose, py::arg("S2"), docs::Zonotope_enclose_Zonotope)
        .def("enclose", &aux_enclose_map, py::arg("M"), py::arg("Zplus"),
             docs::Zonotope_enclose_Tensor_Zonotope)
        .def_static("enclose_many", &aux_enclose_many, py::arg("zonotopes"), py::arg("direction"),
                    docs::Zonotope_enclose_many)
        .def_static("enclose_points", &aux_enclose_points_by, py::arg("points"), py::arg("method"),
                    docs::Zonotope_enclose_points_Tensor_string)
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    py::arg("method") = "maiga", docs::Zonotope_enclose_points_Tensor_string)
        .def("exact_plus", &aux_exact_plus, py::arg("Z2"), py::arg("k") = py::none(),
             docs::Zonotope_exact_plus)
        .def_static("filter_out", &Zonotope::filter_out, py::arg("zonotopes"),
                    docs::Zonotope_filter_out)
        .def_static("from_interval_matrix", &Zonotope::from_interval_matrix, py::arg("A"),
                    docs::Zonotope_from_interval_matrix)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("nr_generators") = py::none(), py::arg("distribution") = "uniform",
                    docs::Zonotope_generate_random)
        .def(
            "generator_length",
            [](const Zonotope &Z) { return matrix(Z.generator_length().squeeze(-2)); },
            docs::Zonotope_generator_length)
        .def("hausdorff_distance_to_box", &aux_hausdorff_distance_to_box,
             py::arg("method") = py::none(), docs::Zonotope_hausdorff_distance_to_box)
        .def("intersect", &aux_intersect_by, py::arg("S"), py::arg("method"),
             docs::Zonotope_intersect_Zonotope_string)
        .def("intersect", &aux_intersect, py::arg("S"), py::arg("method") = "conZonotope",
             docs::Zonotope_intersect_Zonotope_string)
        .def("intersect_strip", &aux_strip_by, py::arg("C"), py::arg("phi"), py::arg("y"),
             py::arg("method"), docs::Zonotope_intersect_strip_Tensor_Tensor_Tensor_string)
        .def("intersect_strip", &aux_intersect_strip, py::arg("C"), py::arg("phi"), py::arg("y"),
             py::arg("method") = "normGen",
             docs::Zonotope_intersect_strip_Tensor_Tensor_Tensor_string)
        .def("is_bounded", &Zonotope::is_bounded, docs::Zonotope_is_bounded)
        .def("is_full_dim", &Zonotope::is_full_dim, py::arg("tol") = py::none(),
             docs::Zonotope_is_full_dim)
        .def("is_full_dim_subspace", &aux_is_full_dim_subspace, py::arg("tol") = py::none(),
             docs::Zonotope_is_full_dim_subspace)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Zonotope_is_intersecting_Zonotope_string_Tol)
        .def("isequal", &aux_isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Zonotope_isequal_Zonotope_Tol)
        .def("linear_combination", &Zonotope::linear_combination, py::arg("Z2"),
             docs::Zonotope_linear_combination)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::Zonotope_linear_map_Tensor)
        .def("mat_zonotope", &Zonotope::mat_zonotope, docs::Zonotope_mat_zonotope)
        .def("mat_polytope", &Zonotope::mat_polytope, docs::Zonotope_mat_polytope)
        .def("reshape", &Zonotope::reshape, py::arg("rows"), py::arg("cols"),
             docs::Zonotope_reshape)
        .def("mink_diff", &aux_mink_diff_by, py::arg("S2"), py::arg("method"),
             docs::Zonotope_mink_diff_Zonotope_string)
        .def("mink_diff", &aux_mink_diff, py::arg("S2"), py::arg("method") = py::none(),
             docs::Zonotope_mink_diff_Zonotope_string)
        .def("minnorm", &aux_minnorm, docs::Zonotope_minnorm)
        .def_static("origin", &Zonotope::origin, py::arg("n"), docs::Zonotope_origin)
        .def("plus", py::overload_cast<const Zonotope &>(&Zonotope::plus, py::const_),
             py::arg("Z2"), docs::Zonotope_plus_Zonotope)
        .def("plus", py::overload_cast<const Interval &>(&Zonotope::plus, py::const_), py::arg("I"),
             docs::Zonotope_plus_Interval)
        .def("project_high_dim", &Zonotope::project_high_dim, py::arg("N"), py::arg("dims"),
             docs::Zonotope_project_high_dim)
        .def(
            "quad_map",
            [](const Zonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), docs::Zonotope_quad_map_vectorTensor)
        .def("quad_map", &aux_quad_map, py::arg("Z2"), py::arg("Q"),
             docs::Zonotope_quad_map_Zonotope_vectorTensor)
        .def("rank", &Zonotope::rank, py::arg("tol") = py::none(), docs::Zonotope_rank)
        .def("reduce", py::overload_cast<int>(&Zonotope::reduce, py::const_), py::arg("order") = 1,
             docs::Zonotope_reduce_int)
        .def("reduce",
             py::overload_cast<const std::string &, double, std::optional<int>, std::optional<int>,
                               int>(&Zonotope::reduce, py::const_),
             py::arg("method"), py::arg("order") = 1, py::arg("filter_length1") = py::none(),
             py::arg("filter_length2") = py::none(), py::arg("option") = 1,
             docs::Zonotope_reduce_string_double_optionalint_optionalint_int)
        .def("reduce", &aux_reduce_by, py::arg("method"), py::arg("order") = 1,
             docs::Zonotope_reduce_int)
        .def("reduce_combastel", &Zonotope::reduce_combastel, py::arg("order") = 1,
             docs::Zonotope_reduce_combastel)
        .def("reduce_const_opt", &Zonotope::reduce_const_opt, py::arg("order") = 1,
             docs::Zonotope_reduce_const_opt)
        .def("reduce_idx", &Zonotope::reduce_idx, py::arg("idx"), docs::Zonotope_reduce_idx)
        .def("reduce_meth_a", &Zonotope::reduce_meth_a, py::arg("order") = 1,
             docs::Zonotope_reduce_meth_a)
        .def("reduce_meth_b", &Zonotope::reduce_meth_b, py::arg("order") = 1,
             py::arg("filter_length") = py::none(), docs::Zonotope_reduce_meth_b)
        .def("reduce_meth_c", &Zonotope::reduce_meth_c, py::arg("order") = 1,
             py::arg("filter_length1") = py::none(), py::arg("filter_length2") = py::none(),
             docs::Zonotope_reduce_meth_c)
        .def("reduce_meth_e", &Zonotope::reduce_meth_e, py::arg("intersections") = 1,
             docs::Zonotope_reduce_meth_e)
        .def("reduce_meth_f", &Zonotope::reduce_meth_f, docs::Zonotope_reduce_meth_f)
        .def("reduce_redistribute", &Zonotope::reduce_redistribute, py::arg("order") = 1,
             docs::Zonotope_reduce_redistribute)
        .def("reduce_cluster", &Zonotope::reduce_cluster, py::arg("order") = 1,
             py::arg("option") = 1, docs::Zonotope_reduce_cluster)
        .def("reduce_min_sub", &Zonotope::reduce_min_sub, py::arg("method"),
             py::arg("order") = py::none(), py::arg("compose_volume") = false,
             docs::Zonotope_reduce_min_sub)
        .def("reduce_scott", &Zonotope::reduce_scott, py::arg("order") = 1,
             docs::Zonotope_reduce_scott)
        .def("reduce_valero", &Zonotope::reduce_valero, py::arg("order") = 1,
             docs::Zonotope_reduce_valero)
        .def(
            "norm_maximizer", [](const Zonotope &Z) { return values(Z.norm_maximizer()); },
            docs::Zonotope_norm_maximizer)
        .def(
            "orth_vectors", [](const Zonotope &Z) { return values(Z.orth_vectors()); },
            docs::Zonotope_orth_vectors)
        .def("volume_ratio", &Zonotope::volume_ratio, py::arg("P"), py::arg("dims") = py::none(),
             docs::Zonotope_volume_ratio)
        .def("reduce_scale", &Zonotope::reduce_scale, py::arg("order") = 1,
             docs::Zonotope_reduce_scale)
        .def("reduce_scale_hausdorff", &Zonotope::reduce_scale_hausdorff, py::arg("order") = 1,
             docs::Zonotope_reduce_scale_hausdorff)
        .def("reduce_adaptive", &Zonotope::reduce_adaptive, py::arg("diag_percent"),
             docs::Zonotope_reduce_adaptive)
        .def("reduce_adaptive_report", &Zonotope::reduce_adaptive_report, py::arg("diag_percent"),
             docs::Zonotope_reduce_adaptive_report)
        .def("reduce_pca", &Zonotope::reduce_pca, py::arg("order") = 1, docs::Zonotope_reduce_pca)
        .def("reduce_sadraddini", &Zonotope::reduce_sadraddini, py::arg("order") = 1,
             docs::Zonotope_reduce_sadraddini)
        .def("reduce_under_approx", &Zonotope::reduce_under_approx, py::arg("method"),
             py::arg("order"), docs::Zonotope_reduce_under_approx)
        .def("reduce_under_approx", &aux_reduce_under_by, py::arg("method"), py::arg("order"),
             docs::Zonotope_reduce_under_approx)
        .def("representsa", &Zonotope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Zonotope_representsa)
        .def("rotate", &Zonotope::rotate, py::arg("dims"), py::arg("angle"), docs::Zonotope_rotate)
        .def("simplex", &Zonotope::simplex, docs::Zonotope_simplex)
        .def("split", py::overload_cast<>(&Zonotope::split, py::const_), docs::Zonotope_split_none)
        .def("split", py::overload_cast<int64_t>(&Zonotope::split, py::const_), py::arg("N"),
             docs::Zonotope_split_int64t)
        .def("split", py::overload_cast<int64_t, int>(&Zonotope::split, py::const_), py::arg("N"),
             py::arg("max_order"), docs::Zonotope_split_int64t_int)
        .def("split", &aux_split, py::arg("dir"), docs::Zonotope_split_Tensor)
        .def("split", &aux_split_hyperplane, py::arg("a"), py::arg("d"),
             docs::Zonotope_split_Tensor_double)
        .def("split", &aux_split_along, py::arg("orig_dir"), py::arg("aux_dir"),
             docs::Zonotope_split_Tensor_Tensor)
        .def("split_bundle", &aux_split_bundle, py::arg("dir"), docs::Zonotope_split_bundle)
        .def("facet_generators", &Zonotope::facet_generators, docs::Zonotope_facet_generators)
        .def("split_first_gen", &Zonotope::split_first_gen, docs::Zonotope_split_first_gen)
        .def("split_longest_gen", &Zonotope::split_longest_gen, docs::Zonotope_split_longest_gen)
        .def_static("stack", &Zonotope::stack, py::arg("zonotopes"), docs::Zonotope_stack)
        .def("stacked", &Zonotope::stacked, docs::Zonotope_stacked)
        .def("tensor_multiplication", &aux_tensor_multiplication, py::arg("M"), py::arg("perm"),
             py::arg("comb"), py::arg("map"), docs::Zonotope_tensor_multiplication)
        .def("tensor_multiplication_zono", &aux_tensor_multiplication_zono, py::arg("M_center"),
             py::arg("M_generators"), py::arg("perm"), py::arg("comb"), py::arg("map"),
             docs::Zonotope_tensor_multiplication_zono)
        .def("transpose", &Zonotope::transpose, docs::Zonotope_transpose)
        .def("underapproximate", &aux_underapproximate, py::arg("S") = py::none(),
             docs::Zonotope_underapproximate_Tensor)
        .def("unite", &aux_unite_by, py::arg("S"), py::arg("method"), py::arg("order") = py::none(),
             docs::Zonotope_unite_vectorZonotope_string_optionalint)
        .def("unite", &aux_unite, py::arg("S"), py::arg("method") = "linprog",
             py::arg("order") = py::none(), docs::Zonotope_unite_vectorZonotope_string_optionalint)
        .def("vertex_matrices", &aux_vertex_matrices, docs::Zonotope_vertex_matrices)
        .def("volume", &aux_volume, py::arg("method") = "exact", py::arg("order") = 5,
             docs::Zonotope_volume)
        .def("zonotope_norm", &aux_zonotope_norm, py::arg("p"), docs::Zonotope_zonotope_norm)
        .def("zonotope_norm_minimizer", &aux_zonotope_norm_minimizer, py::arg("p"),
             docs::Zonotope_zonotope_norm_minimizer);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
