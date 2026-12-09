// bind_interval - the Python binding of interval
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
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

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_interval(py::module_ &m) {
    py::class_<Interval, ContSet>(m, "Interval", docs::Interval)
        .def(py::init([](const Array &inf, const Array &sup) {
                 // an interval from its bounds
                 return Interval(point_of(inf, "inf"), point_of(sup, "sup"));
             }),
             py::arg("inf"), py::arg("sup"), docs::Interval_Interval)
        .def_static(
            "matrix",
            [](const Array &inf, const Array &sup) {
                return Interval::matrix(tensor_of(inf, "inf"), tensor_of(sup, "sup"));
            },
            py::arg("inf"), py::arg("sup"), docs::Interval_matrix)
        .def_static("stack", &Interval::stack, py::arg("intervals"), docs::Interval_stack)
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const py::object &max_radius) {
                // a random interval
                std::optional<Tensor> c, r;
                if (!center.is_none()) {
                    c = point_of(center, "center");
                }
                if (!max_radius.is_none()) {
                    r = point_of(max_radius, "max_radius");
                }
                return Interval::generate_random(rng, dimension, c, r);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("max_radius") = py::none(), docs::Interval_generate_random)
        // the bounds, the half-widths and the empty members, of the storage layout
        .def_property_readonly(
            "inf", [](const Interval &I) { return values(I.inf()); }, docs::Interval_inf)
        .def_property_readonly(
            "sup", [](const Interval &I) { return values(I.sup()); }, docs::Interval_sup)
        .def_property_readonly(
            "half_width", [](const Interval &I) { return values(I.half_width()); },
            docs::Interval_half_width)
        // the empty members as numpy booleans
        .def_property_readonly(
            "empty_mask",
            [](const Interval &I) { return empty_mask_array(I.empty_mask(), I.batch_shape()); },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def("is_empty", &Interval::is_empty, docs::Interval_is_empty)
        .def(
            "linear_map",
            [](const Interval &I, const py::object &M) {
                return I.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), docs::Interval_linear_map)
        // the interval enclosure of all points
        .def("plus", &Interval::plus, py::arg("I2"), docs::Interval_plus)
        .def_static("unbounded", &Interval::unbounded, py::arg("n"), docs::Interval_unbounded)
        .def("abs", &Interval::abs, docs::Interval_abs)
        .def("__abs__", &Interval::abs)
        .def("intersect", &Interval::intersect, py::arg("I2"), docs::Interval_intersect)
        .def(
            "cart_prod",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) {
                    return I.cart_prod(py::cast<Interval>(other));
                }
                return I.cart_prod(point_of(other, "the point"));
            },
            py::arg("other"), docs::Interval_cart_prod)
        .def_static("cat", &Interval::cat, py::arg("dim"), py::arg("intervals"), docs::Interval_cat)
        .def(
            "boundary_point",
            [](const Interval &I, const py::object &dir, const py::object &start) {
                std::optional<Tensor> from;
                // the start point defaults to the center
                if (!start.is_none()) {
                    from = point_of(start, "the start point");
                }
                return values(I.boundary_point(point_of(dir, "dir"), from));
            },
            py::arg("dir"), py::arg("start") = py::none(), docs::Interval_boundary_point)
        .def("acos", &Interval::acos, docs::Interval_acos)
        .def("asin", &Interval::asin, docs::Interval_asin)
        .def("atan", &Interval::atan, docs::Interval_atan)
        .def("acosh", &Interval::acosh, docs::Interval_acosh)
        .def("asinh", &Interval::asinh, docs::Interval_asinh)
        .def("atanh", &Interval::atanh, docs::Interval_atanh)
        .def("atan2", &Interval::atan2, py::arg("I2"), docs::Interval_atan2)
        .def("cos", &Interval::cos, docs::Interval_cos)
        .def("cosh", &Interval::cosh, docs::Interval_cosh)
        .def("exp", &Interval::exp, docs::Interval_exp)
        .def("convex_hull", &Interval::convex_hull, py::arg("I2"), docs::Interval_convex_hull)
        // hull of the points
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Interval::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), docs::Interval_enclose_points)
        .def_static("empty", &Interval::empty, py::arg("n"), docs::Interval_empty)
        .def_static(
            "horzcat", [](const py::list &items) { return Interval::horzcat(intervals_of(items)); },
            py::arg("items"), docs::Interval_horzcat)
        .def_static(
            "vertcat", [](const py::list &items) { return Interval::vertcat(intervals_of(items)); },
            py::arg("items"), docs::Interval_vertcat)
        .def(
            "enlarge",
            [](const Interval &I, const py::object &factor) {
                if (is_number(factor)) {
                    return I.enlarge(py::cast<double>(factor));
                }
                return I.enlarge(point_of(factor, "the factor"));
            },
            py::arg("factor"), docs::Interval_enlarge)
        // transposes
        .def("ctranspose", &Interval::ctranspose, docs::Interval_ctranspose)
        .def("transpose", &Interval::transpose, docs::Interval_transpose)
        .def_property_readonly("T", &Interval::transpose, "The transposed interval")
        .def(
            "supremum", [](const Interval &I) { return values(I.supremum()); },
            docs::Interval_supremum)
        .def(
            "split", [](const Interval &I, int64_t n) { return I.split(n); }, py::arg("n"),
            docs::Interval_split)
        .def("sum", &Interval::sum, py::arg("dim") = py::none(), docs::Interval_sum)
        .def("tril", &Interval::tril, py::arg("K") = 0, docs::Interval_tril)
        .def("triu", &Interval::triu, py::arg("K") = 0, docs::Interval_triu)
        .def(
            "volume", [](const Interval &I) { return values(I.volume()); }, docs::Interval_volume)
        // the conversions of an interval
        .def("capsule", &Interval::capsule, docs::Interval_capsule)
        .def("con_poly_zono", &Interval::con_poly_zono, docs::Interval_con_poly_zono)
        .def("ellipsoid", &Interval::ellipsoid, py::arg("method") = "outer",
             docs::Interval_ellipsoid)
        .def("polytope", &Interval::polytope, docs::Interval_polytope)
        .def("zonotope", &Interval::zonotope, docs::Interval_zonotope)
        .def("sqrt", &Interval::sqrt, docs::Interval_sqrt)
        // tangent functions
        .def("tan", &Interval::tan, docs::Interval_tan)
        .def("tanh", &Interval::tanh, docs::Interval_tanh)
        .def(
            "times",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) {
                    return I.times(py::cast<Interval>(other));
                }
                return I.times(operand(I, other, "the factor"));
            },
            py::arg("other"), docs::Interval_times)
        .def("diag", &Interval::diag, py::arg("k") = 0, docs::Interval_diag)
        .def("dirac", &Interval::dirac, py::arg("n") = 0, docs::Interval_dirac)
        .def(
            "infimum", [](const Interval &I) { return values(I.infimum()); },
            docs::Interval_infimum)
        // the interval matrix of an interval
        .def("interval_matrix", &Interval::interval_matrix, docs::Interval_interval_matrix)
        // the predicates of a batch of intervals answer a bool array, one flag per interval
        .def(
            "is_bounded", [](const Interval &I) { return values(I.is_bounded()); },
            docs::Interval_is_bounded)
        // predicates of the interval
        .def(
            "is_full_dim", [](const Interval &I, Tol tol) { return values(I.is_full_dim(tol)); },
            py::arg("tol") = py::none(), docs::Interval_is_full_dim)
        // meeting and equality, too, answer a mask
        .def(
            "is_intersecting",
            [](const Interval &I, const py::object &other, const std::string &method, Tol tol) {
                if (py::isinstance<Interval>(other)) {
                    return values(I.is_intersecting(py::cast<Interval>(other), method, tol));
                }
                return values(I.is_intersecting(point_of(other, "the point"), method, tol));
            },
            py::arg("other"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::Interval_is_intersecting_2)
        .def(
            "isequal",
            [](const Interval &I, const py::object &other, Tol tol) {
                if (py::isinstance<Interval>(other)) {
                    return values(I.isequal(py::cast<Interval>(other), tol));
                }
                return values(I.isequal(point_of(other, "the point"), tol));
            },
            py::arg("other"), py::arg("tol") = py::none(), docs::Interval_isequal)
        // comparisons of intervals
        .def("less_equal", &Interval::less_equal, py::arg("I2"), docs::Interval_less_equal)
        .def("less", &Interval::less, py::arg("I2"), docs::Interval_less)
        .def(
            "minus",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) {
                    return I.minus(py::cast<Interval>(other));
                }
                return I.minus(operand(I, other, "the subtrahend"));
            },
            py::arg("other"), docs::Interval_minus)
        .def("divide", &Interval::divide, py::arg("d"), docs::Interval_divide)
        .def(
            "kron",
            [](const Interval &I, const py::object &other, bool left) {
                if (py::isinstance<Interval>(other)) {
                    return I.kron(py::cast<Interval>(other));
                }
                const Tensor A = matrix_of(other, "the factor");
                return left ? Interval::kron(A, I) : I.kron(A);
            },
            py::arg("other"), py::arg("left") = false, docs::Interval_kron_3)
        // matrix powers and maxima
        .def("matrix_power", &Interval::matrix_power, py::arg("exponent"),
             docs::Interval_matrix_power)
        .def(
            "max",
            [](const Interval &I, const py::object &other) -> py::object {
                if (other.is_none()) {
                    return values(I.max());
                }
                if (py::isinstance<ContSet>(other)) {
                    return py::cast(I.max(py::cast<const ContSet &>(other)));
                }
                return py::cast(I.max(operand(I, other, "the operand")));
            },
            py::arg("other") = py::none(), docs::Interval_max)
        .def(
            "min",
            [](const Interval &I, const py::object &other) -> py::object {
                if (other.is_none()) {
                    return values(I.min());
                }
                if (py::isinstance<ContSet>(other)) {
                    return py::cast(I.min(py::cast<const ContSet &>(other)));
                }
                // minima of two intervals
                return py::cast(I.min(operand(I, other, "the operand")));
            },
            py::arg("other") = py::none(), docs::Interval_min)
        .def(
            "mink_diff",
            [](const Interval &I, const py::object &S, const std::optional<std::string> &method) {
                if (py::isinstance<Interval>(S)) {
                    return I.mink_diff(py::cast<Interval>(S));
                }
                if (py::isinstance<ContSet>(S)) {
                    return I.mink_diff(py::cast<const ContSet &>(S), method);
                }
                return I.mink_diff(point_of(S, "the point"));
            },
            py::arg("S"), py::arg("method") = py::none(), docs::Interval_mink_diff_3)
        .def(
            "unite",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) {
                    return I.unite(py::cast<Interval>(other));
                }
                // union with an interval or a point
                return I.unite(point_of(other, "the point"));
            },
            py::arg("other"), docs::Interval_unite)
        .def_static("origin", &Interval::origin, py::arg("n"), docs::Interval_origin)
        .def(
            "quad_map",
            [](const Interval &I, const py::list &Q) { return I.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), docs::Interval_quad_map)
        .def(
            "quad_map",
            [](const Interval &I, const Interval &I2, const py::list &Q) {
                return I.quad_map(I2, matrix_list_of(Q));
            },
            py::arg("I2"), py::arg("Q"), docs::Interval_quad_map_2)
        .def("log", &Interval::log, docs::Interval_log)
        .def("sin", &Interval::sin, docs::Interval_sin)
        .def("sinh", &Interval::sinh, docs::Interval_sinh)
        .def("sign", &Interval::sign, docs::Interval_sign)
        // signs and rounding
        .def(
            "round",
            [](const Interval &I, int64_t digits, const std::string &type) {
                return I.round(digits, type);
            },
            py::arg("digits") = 0, py::arg("type") = "decimals", docs::Interval_round)
        .def(
            "ball_radius", [](const Interval &I) { return values(I.ball_radius()); },
            docs::Interval_ball_radius)
        .def(
            "power",
            [](const Interval &I, const py::object &e) {
                if (py::isinstance<Interval>(e)) {
                    return I.power(py::cast<Interval>(e));
                }
                if (is_number(e)) {
                    return I.power(py::cast<double>(e));
                }
                return I.power(point_of(e, "the exponent"));
            },
            py::arg("exponent"), docs::Interval_power)
        // powers of an interval
        .def_static(
            "power_of",
            [](const py::object &base, const Interval &exponent) {
                return Interval::power(operand(exponent, base, "the base"), exponent);
            },
            py::arg("base"), py::arg("exponent"), "Numbers to the power of an interval")
        .def(
            "rdivide",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) {
                    return I.rdivide(py::cast<Interval>(other));
                }
                return I.rdivide(operand(I, other, "the denominator"));
            },
            py::arg("denominator"), docs::Interval_rdivide)
        .def_static(
            "rdivide_of",
            [](const py::object &numerator, const Interval &denominator) {
                return Interval::rdivide(operand(denominator, numerator, "the numerator"),
                                         denominator);
            },
            py::arg("numerator"), py::arg("denominator"), "Numbers over an interval, entrywise")
        // products and partitions
        .def("prod", &Interval::prod, py::arg("dim") = py::none(), docs::Interval_prod)
        .def("partition", &Interval::partition, py::arg("splits"), docs::Interval_partition)
        .def("project_high_dim", &Interval::project_high_dim, py::arg("N"), py::arg("proj"),
             docs::Interval_project_high_dim)
        .def("reduce", &Interval::reduce, py::arg("order") = 1, docs::Interval_reduce)
        .def("representsa", &Interval::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Interval_representsa)
        // CORA's method first ('exact' or 'approx'), then without it
        .def(
            "contains",
            [](const Interval &I, const py::object &p, const std::string &method, Tol tol) {
                return values(I.contains(point_of(p, "the point"), method, tol));
            },
            py::arg("p"), py::arg("method"), py::arg("tol") = py::none(), docs::Interval_contains_2)
        .def(
            "contains",
            [](const Interval &I, const py::object &p, Tol tol) {
                // a point (..., n) of an interval, or a matrix (..., r, c) of an interval matrix
                return values(I.contains(point_of(p, "the point"), tol));
            },
            py::arg("p"), py::arg("tol") = py::none(), docs::Interval_contains)
        // interval matrices: CORA's intervalMatrix is an Interval of matrix bounds
        .def_static(
            "from_center_delta",
            [](const py::object &center, const py::object &delta) {
                return Interval::from_center_delta(tensor_of(center, "center"),
                                                   tensor_of(delta, "delta"));
            },
            py::arg("center"), py::arg("delta"), docs::Interval_from_center_delta)
        // a random interval matrix (CORA's intervalMatrix.generateRandom)
        .def_static(
            "generate_random_matrix",
            [](cora::Rng &rng, const std::optional<std::array<int64_t, 2>> &dimension,
               const py::object &center, const py::object &max_radius) {
                std::optional<Tensor> c, r;
                if (!center.is_none()) {
                    c = tensor_of(center, "center");
                }
                // one number is the radius of every entry
                if (!max_radius.is_none()) {
                    r = is_number(max_radius)
                            ? Tensor::from_data({py::cast<double>(max_radius)}, {1, 1})
                            : tensor_of(max_radius, "max_radius");
                }
                return Interval::generate_random_matrix(rng, dimension, c, r);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("max_radius") = py::none(), docs::Interval_generate_random_matrix)
        // products, the exact square, the norm and the vertices of an interval matrix
        .def(
            "matmul",
            [](const Interval &A, const py::object &B) {
                if (py::isinstance<Interval>(B)) {
                    return A.matmul(py::cast<Interval>(B));
                }
                return A.matmul(matrix_of(B, "the matrix"));
            },
            py::arg("B"), docs::Interval_matmul)
        .def("exact_square", &Interval::exact_square, docs::Interval_exact_square)
        .def(
            "infinity_norm", [](const Interval &A) { return values(A.infinity_norm()); },
            docs::Interval_infinity_norm)
        // the vertices, as a list of matrices per batch member
        .def(
            "vertex_matrices",
            [](const Interval &A) {
                py::list matrices;
                for (const Tensor &V : A.vertex_matrices()) {
                    matrices.append(matrix(V));
                }
                return matrices;
            },
            docs::Interval_vertex_matrices);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
