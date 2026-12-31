// bind_interval - the Python binding of interval
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "global/python/bindings/bindings.h"

#include <array>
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

/// The intervals of a list whose items are intervals or points (arrays, as point intervals).
std::vector<Interval> intervals_of(const py::list &items) {
    std::vector<Interval> Is;
    for (const py::handle &item : items) {
        if (py::isinstance<Interval>(item)) {
            Is.push_back(py::cast<Interval>(item));
        } else {
            const Tensor p = point_of(item, "the number");
            Is.emplace_back(p, p);
        }
    }
    return Is;
}

/// A Interval from Python arguments.
auto aux_from_bounds(const Array &inf, const Array &sup, const ElemShape &elem_shape) {
    if (elem_shape) {
        return Interval::tensor(given(tensor_of(inf, "inf"), "inf"),
                                given(tensor_of(sup, "sup"), "sup"), *elem_shape);
    }
    // an interval from its bounds
    return Interval(given(point_of(inf, "inf"), "inf"), given(point_of(sup, "sup"), "sup"));
}

/// Interval `matrix` for Python.
auto aux_matrix(const Array &inf, const Array &sup) {
    return Interval::matrix(tensor_of(inf, "inf"), tensor_of(sup, "sup"));
}

/// Interval `boundary_point` for Python.
auto aux_boundary_point(const Interval &I, const py::object &dir, const py::object &start) {
    std::optional<Tensor> from;
    // the start point defaults to the center
    if (!start.is_none()) {
        from = point_of(start, "the start point");
    }
    return values(I.boundary_point(point_of(dir, "dir"), from));
}

/// Interval `cart_prod` for Python.
auto aux_cart_prod(const Interval &I, const py::object &other) {
    if (py::isinstance<Interval>(other)) {
        return I.cart_prod(py::cast<Interval>(other));
    }
    return I.cart_prod(point_of(other, "the point"));
}

/// Interval `contains` for Python.
auto aux_contains(const Interval &I, const py::object &p, const std::string &method, Tol tol) {
    return values(I.contains(point_of(p, "the point"), method, tol));
}

/// Interval `contains` for Python.
auto aux_contains_array(const Interval &I, const py::object &p, Tol tol) {
    // a point (..., n) of an interval, or a matrix (..., r, c) of an interval matrix
    return values(I.contains(point_of(p, "the point"), tol));
}

/// Interval `enclose_points` for Python.
auto aux_enclose_points(const py::object &points) {
    return Interval::enclose_points(point_of(points, "the points"));
}

/// Interval `enlarge` for Python.
auto aux_enlarge(const Interval &I, const py::object &factor) {
    if (is_number(factor)) {
        return I.enlarge(py::cast<double>(factor));
    }
    return I.enlarge(point_of(factor, "the factor"));
}

/// Interval `from_center_delta` for Python.
auto aux_from_center_delta(const py::object &center, const py::object &delta) {
    return Interval::from_center_delta(tensor_of(center, "center"), tensor_of(delta, "delta"));
}

/// Interval `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, const std::optional<int64_t> &dimension,
                         const py::object &center, const py::object &max_radius) {
    // a random interval
    std::optional<Tensor> c, r;
    if (!center.is_none()) {
        c = point_of(center, "center");
    }
    if (!max_radius.is_none()) {
        r = point_of(max_radius, "max_radius");
    }
    return Interval::generate_random(rng, dimension, c, r);
}

/// Interval `generate_random_matrix` for Python.
auto aux_generate_random_matrix(cora::Rng &rng,
                                const std::optional<std::array<int64_t, 2>> &dimension,
                                const py::object &center, const py::object &max_radius) {
    std::optional<Tensor> c, r;
    if (!center.is_none()) {
        c = tensor_of(center, "center");
    }
    // one number is the radius of every entry
    if (!max_radius.is_none()) {
        r = is_number(max_radius) ? Tensor::from_data({py::cast<double>(max_radius)}, {1, 1})
                                  : tensor_of(max_radius, "max_radius");
    }
    return Interval::generate_random_matrix(rng, dimension, c, r);
}

/// Interval `is_intersecting` for Python.
auto aux_is_intersecting(const Interval &I, const py::object &other, const std::string &method,
                         Tol tol) {
    if (py::isinstance<Interval>(other)) {
        return values(I.is_intersecting(py::cast<Interval>(other), method, tol));
    }
    return values(I.is_intersecting(point_of(other, "the point"), method, tol));
}

/// Interval `grid_points` for Python: one number of values, or one per coordinate.
auto aux_grid_points(const Interval &I, const py::object &segments) {
    const std::vector<int64_t> counts = py::isinstance<py::int_>(segments)
                                            ? std::vector<int64_t>{py::cast<int64_t>(segments)}
                                            : py::cast<std::vector<int64_t>>(segments);
    return matrix(I.grid_points(counts));
}

/// Interval `isequal` for Python.
auto aux_isequal(const Interval &I, const py::object &other, Tol tol) {
    if (py::isinstance<Interval>(other)) {
        return values(I.isequal(py::cast<Interval>(other), tol));
    }
    return values(I.isequal(point_of(other, "the point"), tol));
}

/// Interval `kron` for Python.
auto aux_kron(const Interval &I, const py::object &other, bool left) {
    if (py::isinstance<Interval>(other)) {
        return I.kron(py::cast<Interval>(other));
    }
    const Tensor A = matrix_of(other, "the factor");
    return left ? Interval::kron(A, I) : I.kron(A);
}

/// Interval `linear_map` for Python.
auto aux_linear_map(const Interval &I, const py::object &M) {
    return I.linear_map(tensor_of(M, "the matrix"));
}

/// Interval `matmul` for Python.
auto aux_matmul(const Interval &A, const py::object &B) {
    if (py::isinstance<Interval>(B)) {
        return A.matmul(py::cast<Interval>(B));
    }
    return A.matmul(matrix_of(B, "the matrix"));
}

/// Interval `max` for Python.
py::object aux_max(const Interval &I, const py::object &other) {
    if (other.is_none()) {
        return values(I.max());
    }
    if (py::isinstance<ContSet>(other)) {
        return py::cast(I.max(py::cast<const ContSet &>(other)));
    }
    return py::cast(I.max(operand(I, other, "the operand")));
}

/// Interval `min` for Python.
py::object aux_min(const Interval &I, const py::object &other) {
    if (other.is_none()) {
        return values(I.min());
    }
    if (py::isinstance<ContSet>(other)) {
        return py::cast(I.min(py::cast<const ContSet &>(other)));
    }
    // minima of two intervals
    return py::cast(I.min(operand(I, other, "the operand")));
}

/// Interval `mink_diff` for Python.
auto aux_mink_diff(const Interval &I, const py::object &S,
                   const std::optional<std::string> &method) {
    if (py::isinstance<Interval>(S)) {
        return I.mink_diff(py::cast<Interval>(S));
    }
    if (py::isinstance<ContSet>(S)) {
        return I.mink_diff(py::cast<const ContSet &>(S), method);
    }
    return I.mink_diff(point_of(S, "the point"));
}

/// Interval `minus` for Python.
auto aux_minus(const Interval &I, const py::object &other) {
    if (py::isinstance<Interval>(other)) {
        return I.minus(py::cast<Interval>(other));
    }
    return I.minus(operand(I, other, "the subtrahend"));
}

/// Interval `power` for Python.
auto aux_power(const Interval &I, const py::object &e) {
    if (py::isinstance<Interval>(e)) {
        return I.power(py::cast<Interval>(e));
    }
    if (is_number(e)) {
        return I.power(py::cast<double>(e));
    }
    return I.power(point_of(e, "the exponent"));
}

/// Interval `power_of` for Python.
auto aux_power_of(const py::object &base, const Interval &exponent) {
    return Interval::power(operand(exponent, base, "the base"), exponent);
}

/// Interval `quad_map` for Python.
auto aux_quad_map(const Interval &I, const Interval &I2, const py::list &Q) {
    return I.quad_map(I2, matrix_list_of(Q));
}

/// Interval `rdivide` for Python.
auto aux_rdivide(const Interval &I, const py::object &other) {
    if (py::isinstance<Interval>(other)) {
        return I.rdivide(py::cast<Interval>(other));
    }
    return I.rdivide(operand(I, other, "the denominator"));
}

/// Interval `rdivide_of` for Python.
auto aux_rdivide_of(const py::object &numerator, const Interval &denominator) {
    return Interval::rdivide(operand(denominator, numerator, "the numerator"), denominator);
}

/// Interval `round` for Python.
auto aux_round(const Interval &I, int64_t digits, const std::string &type) {
    return I.round(digits, type);
}

/// Interval `times` for Python.
auto aux_times(const Interval &I, const py::object &other) {
    if (py::isinstance<Interval>(other)) {
        return I.times(py::cast<Interval>(other));
    }
    return I.times(operand(I, other, "the factor"));
}

/// Interval `unite` for Python.
auto aux_unite(const Interval &I, const py::object &other) {
    if (py::isinstance<Interval>(other)) {
        return I.unite(py::cast<Interval>(other));
    }
    // union with an interval or a point
    return I.unite(point_of(other, "the point"));
}

/// Interval `vertex_matrices` for Python.
auto aux_vertex_matrices(const Interval &A) {
    py::list matrices;
    for (const Tensor &V : A.vertex_matrices()) {
        matrices.append(matrix(V));
    }
    return matrices;
}

/// The positions that a Python int, slice or list names among n entries.
std::vector<int64_t> aux_positions(const py::handle &key, int64_t n) {
    std::vector<int64_t> indices;
    if (py::isinstance<py::slice>(key)) {
        size_t start = 0, stop = 0, step = 0, count = 0;
        if (!key.cast<py::slice>().compute(static_cast<size_t>(n), &start, &stop, &step, &count)) {
            PyErr_Clear();
            CORA_FAIL(Error::wrong_value, "the slice has a step of zero");
        }
        for (size_t i = 0; i < count; ++i, start += step) {
            indices.push_back(static_cast<int64_t>(start));
        }
        return indices;
    }
    indices = py::isinstance<py::int_>(key) ? std::vector<int64_t>{key.cast<int64_t>()}
                                            : key.cast<std::vector<int64_t>>();
    // a negative position counts from the end
    for (int64_t &i : indices) {
        i += i < 0 ? n : 0;
    }
    return indices;
}

/// I[key]: the entries of a vector or the rows of a matrix; I[rows, cols] of a matrix.
Interval aux_getitem(const Interval &I, const py::object &key) {
    const int first = -static_cast<int>(I.elem_rank());
    if (I.elem_rank() == 2 && py::isinstance<py::tuple>(key)) {
        const auto pair = key.cast<std::pair<py::object, py::object>>();
        return I.take(aux_positions(pair.first, I.inf().size(-2)), -2)
            .take(aux_positions(pair.second, I.inf().size(-1)), -1);
    }
    return I.take(aux_positions(key, I.inf().size(first)), first);
}
/// Interval `elem_shape` for Python.
std::vector<int64_t> aux_elem_shape(const Interval &I) {
    return !I.tensor_elements() ? I.elem_shape() : I.tensor_shape();
}

/// Interval `reshape` for Python.
Interval aux_reshape(const Interval &I, const std::vector<int64_t> &shape) {
    return I.reshape(Shape(shape));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_interval(py::module_ &m) {
    py::class_<Interval, ContSet> cls(m, "Interval", docs::Interval);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_bounds), py::arg("inf"), py::arg("sup"),
            py::arg("elem_shape") = py::none(), docs::Interval_Interval)
        .def_static("matrix", &aux_matrix, py::arg("inf"), py::arg("sup"), docs::Interval_matrix);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "inf", [](const Interval &I) { return values(I.shaped(I.inf())); }, docs::Interval_inf)
        .def_property_readonly(
            "sup", [](const Interval &I) { return values(I.shaped(I.sup())); }, docs::Interval_sup)
        .def_property_readonly(
            "empty_mask",
            [](const Interval &I) { return empty_mask_array(I.empty_mask(), I.batch_shape()); },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def("is_empty", &Interval::is_empty, docs::Interval_is_empty);


    // Conversions ---------------------------------------------------------------------------------

    cls.def(
        "with_elem_shape",
        [](const Interval &S, const std::vector<int64_t> &shape) {
            return with_tensor_shape(S, shape);
        },
        py::arg("shape"), docs::with_tensor_shape);

    cls.def("capsule", &Interval::capsule, docs::Interval_capsule)
        .def("con_poly_zono", &Interval::con_poly_zono, docs::Interval_con_poly_zono)
        .def("ellipsoid", &Interval::ellipsoid, py::arg("method") = "outer",
             docs::Interval_ellipsoid)
        .def("polytope", &Interval::polytope, docs::Interval_polytope)
        .def("spectra_shadow", &Interval::spectra_shadow, docs::Interval_spectra_shadow)
        .def("zonotope", &Interval::zonotope, docs::Interval_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def_property_readonly("elem_shape", &aux_elem_shape, docs::Interval_elem_shape)
        .def("length", &Interval::length, docs::Interval_length)
        .def("__len__", &Interval::length)
        .def("is_scalar", &Interval::is_scalar, docs::Interval_is_scalar)
        .def("reshape", &aux_reshape, py::arg("shape"), docs::Interval_reshape)
        .def("take", &Interval::take, py::arg("indices"), py::arg("axis") = -1, docs::Interval_take)
        .def("assign", &Interval::assign, py::arg("indices"), py::arg("values"),
             py::arg("axis") = -1, docs::Interval_assign)
        .def("__getitem__", &aux_getitem)
        .def("affine", &Interval::affine, py::arg("name") = py::none(),
             py::arg("opt_method") = "int", py::arg("eps") = py::none(),
             py::arg("tolerance") = py::none(), docs::Interval_affine)
        .def("mat_polytope", &Interval::mat_polytope, docs::Interval_mat_polytope)
        .def("abs", &Interval::abs, docs::Interval_abs)
        .def("__abs__", &Interval::abs)
        .def("acos", &Interval::acos, docs::Interval_acos)
        .def("acosh", &Interval::acosh, docs::Interval_acosh)
        .def("asin", &Interval::asin, docs::Interval_asin)
        .def("asinh", &Interval::asinh, docs::Interval_asinh)
        .def("atan", &Interval::atan, docs::Interval_atan)
        .def("atan2", &Interval::atan2, py::arg("I2"), docs::Interval_atan2)
        .def("atanh", &Interval::atanh, docs::Interval_atanh)
        .def(
            "ball_radius", [](const Interval &I) { return values(I.ball_radius()); },
            docs::Interval_ball_radius)
        .def("boundary_point", &aux_boundary_point, py::arg("dir"), py::arg("start") = py::none(),
             docs::Interval_boundary_point)
        .def("cart_prod", &aux_cart_prod, py::arg("other"), docs::Interval_cart_prod_Interval)
        .def_static("cat", &Interval::cat, py::arg("dim"), py::arg("intervals"), docs::Interval_cat)
        .def("contains", &aux_contains, py::arg("p"), py::arg("method"),
             py::arg("tol") = py::none(), docs::Interval_contains_Tensor_string_Tol)
        .def("contains", &aux_contains_array, py::arg("p"), py::arg("tol") = py::none(),
             docs::Interval_contains_Tensor_Tol)
        .def("convex_hull", &Interval::convex_hull, py::arg("I2"), docs::Interval_convex_hull)
        .def("cos", &Interval::cos, docs::Interval_cos)
        .def("cosh", &Interval::cosh, docs::Interval_cosh)
        .def("ctranspose", &Interval::ctranspose, docs::Interval_ctranspose)
        .def("diag", &Interval::diag, py::arg("k") = 0, docs::Interval_diag)
        .def("dirac", &Interval::dirac, py::arg("n") = 0, docs::Interval_dirac)
        .def("divide", &Interval::divide, py::arg("d"), docs::Interval_divide)
        .def_static("empty", &Interval::empty, py::arg("n"), docs::Interval_empty)
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    docs::Interval_enclose_points)
        .def("enlarge", &aux_enlarge, py::arg("factor"), docs::Interval_enlarge_Tensor)
        .def("exact_square", &Interval::exact_square, docs::Interval_exact_square)
        .def("exp", &Interval::exp, docs::Interval_exp)
        .def_static("from_center_delta", &aux_from_center_delta, py::arg("center"),
                    py::arg("delta"), docs::Interval_from_center_delta)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("max_radius") = py::none(), docs::Interval_generate_random)
        .def_static("generate_random_matrix", &aux_generate_random_matrix, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("center") = py::none(),
                    py::arg("max_radius") = py::none(), docs::Interval_generate_random_matrix)
        .def("grid_points", &aux_grid_points, py::arg("segments"), docs::Interval_grid_points)
        .def_property_readonly(
            "half_width", [](const Interval &I) { return values(I.half_width()); },
            docs::Interval_half_width)
        .def_static(
            "horzcat", [](const py::list &items) { return Interval::horzcat(intervals_of(items)); },
            py::arg("items"), docs::Interval_horzcat)
        .def(
            "infimum", [](const Interval &I) { return values(I.infimum()); },
            docs::Interval_infimum)
        .def(
            "infinity_norm", [](const Interval &A) { return values(A.infinity_norm()); },
            docs::Interval_infinity_norm)
        .def("intersect", &Interval::intersect, py::arg("I2"), docs::Interval_intersect)
        .def("interval_matrix", &Interval::interval_matrix, docs::Interval_interval_matrix)
        .def(
            "is_bounded", [](const Interval &I) { return values(I.is_bounded()); },
            docs::Interval_is_bounded)
        .def(
            "is_full_dim", [](const Interval &I, Tol tol) { return values(I.is_full_dim(tol)); },
            py::arg("tol") = py::none(), docs::Interval_is_full_dim)
        .def("is_intersecting", &aux_is_intersecting, py::arg("other"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::Interval_is_intersecting_Interval_string_Tol)
        .def("isequal", &aux_isequal, py::arg("other"), py::arg("tol") = py::none(),
             docs::Interval_isequal_Interval_Tol)
        .def("isnan", &Interval::isnan, docs::Interval_isnan)
        .def("kron", &aux_kron, py::arg("other"), py::arg("left") = false,
             docs::Interval_kron_Tensor_Interval)
        .def("less", &Interval::less, py::arg("I2"), docs::Interval_less)
        .def("less_equal", &Interval::less_equal, py::arg("I2"), docs::Interval_less_equal)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::Interval_linear_map)
        .def("log", &Interval::log, docs::Interval_log)
        .def("matmul", &aux_matmul, py::arg("B"), docs::Interval_matmul_Interval)
        .def("matrix_power", &Interval::matrix_power, py::arg("exponent"),
             docs::Interval_matrix_power)
        .def("max", &aux_max, py::arg("other") = py::none(), docs::Interval_max_ContSet)
        .def("min", &aux_min, py::arg("other") = py::none(), docs::Interval_min_ContSet)
        .def("mink_diff", &aux_mink_diff, py::arg("S"), py::arg("method") = py::none(),
             docs::Interval_mink_diff_ContSet_optionalstring)
        .def("minus", &aux_minus, py::arg("other"), docs::Interval_minus_Interval)
        .def_static("origin", &Interval::origin, py::arg("n"), docs::Interval_origin)
        .def("partition", &Interval::partition, py::arg("splits"), docs::Interval_partition)
        .def("plus", &Interval::plus, py::arg("I2"), docs::Interval_plus)
        .def("power", &aux_power, py::arg("exponent"), docs::Interval_power_double)
        .def_static("power_of", &aux_power_of, py::arg("base"), py::arg("exponent"),
                    "Numbers to the power of an interval")
        .def("prod", &Interval::prod, py::arg("dim") = py::none(), docs::Interval_prod)
        .def("project_high_dim", &Interval::project_high_dim, py::arg("N"), py::arg("proj"),
             docs::Interval_project_high_dim)
        .def(
            "quad_map",
            [](const Interval &I, const py::list &Q) { return I.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), docs::Interval_quad_map_vectorTensor)
        .def("quad_map", &aux_quad_map, py::arg("I2"), py::arg("Q"),
             docs::Interval_quad_map_Interval_vectorTensor)
        .def("rdivide", &aux_rdivide, py::arg("denominator"), docs::Interval_rdivide_Tensor)
        .def_static("rdivide_of", &aux_rdivide_of, py::arg("numerator"), py::arg("denominator"),
                    "Numbers over an interval, entrywise")
        .def("reduce", &Interval::reduce, py::arg("order") = 1, docs::Interval_reduce)
        .def("representsa", &Interval::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Interval_representsa)
        .def("round", &aux_round, py::arg("digits") = 0, py::arg("type") = "decimals",
             docs::Interval_round)
        .def("sign", &Interval::sign, docs::Interval_sign)
        .def("sin", &Interval::sin, docs::Interval_sin)
        .def("sinh", &Interval::sinh, docs::Interval_sinh)
        .def(
            "split", [](const Interval &I, int64_t n) { return I.split(n); }, py::arg("n"),
            docs::Interval_split)
        .def("sqrt", &Interval::sqrt, docs::Interval_sqrt)
        .def_static("stack", &Interval::stack, py::arg("intervals"), docs::Interval_stack)
        .def("sum", &Interval::sum, py::arg("dim") = py::none(), docs::Interval_sum)
        .def(
            "supremum", [](const Interval &I) { return values(I.supremum()); },
            docs::Interval_supremum)
        .def("tan", &Interval::tan, docs::Interval_tan)
        .def("tanh", &Interval::tanh, docs::Interval_tanh)
        .def("times", &aux_times, py::arg("other"), docs::Interval_times_Interval)
        .def("transpose", &Interval::transpose, docs::Interval_transpose)
        .def_property_readonly("T", &Interval::transpose, "The transposed interval")
        .def("tril", &Interval::tril, py::arg("K") = 0, docs::Interval_tril)
        .def("triu", &Interval::triu, py::arg("K") = 0, docs::Interval_triu)
        .def_static("unbounded", &Interval::unbounded, py::arg("n"), docs::Interval_unbounded)
        .def("unite", &aux_unite, py::arg("other"), docs::Interval_unite_Interval)
        .def_static(
            "vertcat", [](const py::list &items) { return Interval::vertcat(intervals_of(items)); },
            py::arg("items"), docs::Interval_vertcat)
        .def("vertex_matrices", &aux_vertex_matrices, docs::Interval_vertex_matrices)
        .def(
            "volume",
            [](const Interval &I, const std::string &, int) { return values(I.volume()); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::Interval_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
