// bind_interval - the Python binding of interval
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
    py::class_<Interval, ContSet>(m, "Interval",
                                  "A box, or a matrix of intervals: inf <= x <= sup.")
        .def(py::init([](const Array &inf, const Array &sup) {
                 // a box from its bounds
                 return Interval(point_of(inf, "inf"), point_of(sup, "sup"));
             }),
             py::arg("inf"), py::arg("sup"), "The box of the vectors inf <= sup (..., n)")
        .def_static(
            "matrix",
            [](const Array &inf, const Array &sup) {
                return Interval::matrix(tensor_of(inf, "inf"), tensor_of(sup, "sup"));
            },
            py::arg("inf"), py::arg("sup"), "An interval matrix: bounds (..., r, c)")
        .def_static("stack", &Interval::stack, py::arg("intervals"),
                    "A batch of intervals as one; the batch is the leading dimension")
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const py::object &max_radius) {
                // a random box
                std::optional<Tensor> c, r;
                if (!center.is_none()) c = point_of(center, "center");
                if (!max_radius.is_none()) r = point_of(max_radius, "max_radius");
                return Interval::generate_random(rng, dimension, c, r);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("max_radius") = py::none(),
            "A random box: the dimension (default that of center or max_radius, else random in "
            "1..10), a center and the maximum radii (a vector or one number)")
        // the bounds, the half-widths and the empty members, of the storage layout
        .def_property_readonly(
            "inf", [](const Interval &I) { return values(I.inf()); },
            "The lower bounds (..., n), (..., r, c) for an interval matrix")
        .def_property_readonly(
            "sup", [](const Interval &I) { return values(I.sup()); },
            "The upper bounds (..., n), (..., r, c) for an interval matrix")
        .def_property_readonly(
            "half_width", [](const Interval &I) { return values(I.half_width()); },
            "The half-widths (sup - inf) / 2 of the shape of the bounds (CORA's rad)")
        // the empty members as numpy booleans
        .def_property_readonly(
            "empty_mask",
            [](const Interval &I) { return empty_mask_array(I.empty_mask(), I.batch_shape()); },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def("is_empty", &Interval::is_empty, "Whether the interval is empty (every member)")
        .def(
            "linear_map",
            [](const Interval &I, const py::object &M) {
                return I.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M I enclosed by its interval hull")
        // the box of all points
        .def("plus", &Interval::plus, py::arg("I2"), "The sum with an interval, as a box")
        .def_static("unbounded", &Interval::unbounded, py::arg("n"),
                    "The box (-Inf, Inf)^n (CORA: interval.Inf)")
        .def("abs", &Interval::abs, "The image under the elementwise absolute value")
        .def("__abs__", &Interval::abs)
        .def("intersect", &Interval::intersect, py::arg("I2"),
             "The intersection; empty (empty_mask) if the boxes are disjoint")
        .def(
            "cart_prod",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.cart_prod(py::cast<Interval>(other));
                return I.cart_prod(point_of(other, "the point"));
            },
            py::arg("other"), "The Cartesian product with an interval or a point")
        .def_static("cat", &Interval::cat, py::arg("dim"), py::arg("intervals"),
                    "The intervals joined along dim (1: stacked, 2: side by side)")
        .def(
            "boundary_point",
            [](const Interval &I, const py::object &dir, const py::object &start) {
                std::optional<Tensor> from;
                // the start point defaults to the center
                if (!start.is_none()) from = point_of(start, "the start point");
                return values(I.boundary_point(point_of(dir, "dir"), from));
            },
            py::arg("dir"), py::arg("start") = py::none(),
            "The point where the ray from start (default: the center) along dir leaves the box")
        .def("acos", &Interval::acos, "The image under the arccosine")
        .def("asin", &Interval::asin, "The image under the arcsine")
        .def("atan", &Interval::atan, "The image under the arctangent")
        .def("acosh", &Interval::acosh, "The image under the inverse hyperbolic cosine")
        .def("asinh", &Interval::asinh, "The image under the inverse hyperbolic sine")
        .def("atanh", &Interval::atanh, "The image under the inverse hyperbolic tangent")
        .def("atan2", &Interval::atan2, py::arg("I2"),
             "The hull of atan2(y, x) at the four corners, y from this interval, x from I2")
        .def("cos", &Interval::cos, "The image under the cosine (CORA's case analysis)")
        .def("cosh", &Interval::cosh, "The image under the hyperbolic cosine")
        .def("exp", &Interval::exp, "The image under the exponential")
        .def("convex_hull", &Interval::convex_hull, py::arg("I2"),
             "The hull of two boxes; an empty one returns the other")
        // hull of the points
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Interval::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), "The smallest box around the points, the rows of (..., N, n)")
        .def_static("empty", &Interval::empty, py::arg("n"), "The empty interval of n dimensions")
        .def_static(
            "horzcat", [](const py::list &items) { return Interval::horzcat(intervals_of(items)); },
            py::arg("items"), "Intervals (or points, as arrays) joined side by side")
        .def_static(
            "vertcat", [](const py::list &items) { return Interval::vertcat(intervals_of(items)); },
            py::arg("items"), "Intervals (or points, as arrays) stacked")
        .def(
            "enlarge",
            [](const Interval &I, const py::object &factor) {
                if (is_number(factor)) return I.enlarge(py::cast<double>(factor));
                return I.enlarge(point_of(factor, "the factor"));
            },
            py::arg("factor"), "The box scaled about its center by a number or per dimension")
        // transposes
        .def("ctranspose", &Interval::ctranspose, "The transpose of an interval matrix")
        .def("transpose", &Interval::transpose, "The transpose of an interval matrix")
        .def_property_readonly("T", &Interval::transpose, "The transposed box")
        .def(
            "supremum", [](const Interval &I) { return values(I.supremum()); }, "The upper bound")
        .def(
            "split", [](const Interval &I, int64_t n) { return I.split(n); }, py::arg("n"),
            "The two halves of the box cut at the center of coordinate n (0-based)")
        .def("sum", &Interval::sum, py::arg("dim") = py::none(),
             "The sum of the entries along dim (1: down the rows, 2: along the columns)")
        .def("tril", &Interval::tril, py::arg("K") = 0,
             "The lower triangular part from the K-th diagonal on")
        .def("triu", &Interval::triu, py::arg("K") = 0,
             "The upper triangular part from the K-th diagonal on")
        .def(
            "volume", [](const Interval &I) { return values(I.volume()); },
            "The product of the widths of the box")
        .def("zonotope", &Interval::zonotope,
             "The zonotope with the center and the radius as generators")
        .def("sqrt", &Interval::sqrt, "The image under the square root")
        // tangent functions
        .def("tan", &Interval::tan,
             "The image under the tangent (the line where a pole may lie inside)")
        .def("tanh", &Interval::tanh, "The image under the hyperbolic tangent")
        .def(
            "times",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.times(py::cast<Interval>(other));
                return I.times(operand(I, other, "the factor"));
            },
            py::arg("other"), "The entrywise product with a box or with numbers (CORA's .*)")
        .def("diag", &Interval::diag, py::arg("k") = 0,
             "A vector as a diagonal matrix, a matrix as its k-th diagonal")
        .def("dirac", &Interval::dirac, py::arg("n") = 0,
             "The n-th derivative of the Dirac delta on the box")
        .def(
            "infimum", [](const Interval &I) { return values(I.infimum()); }, "The lower bound")
        // the interval matrix of a box
        .def("interval_matrix", &Interval::interval_matrix,
             "The interval matrix [c - r, c + r] of the center and the radius")
        // the predicates of a batch of boxes answer a bool array, one flag per box
        .def(
            "is_bounded", [](const Interval &I) { return values(I.is_bounded()); },
            "Whether no bound is infinite; a bool array of the batch shape for a batch")
        // predicates of the box
        .def(
            "is_full_dim", [](const Interval &I, Tol tol) { return values(I.is_full_dim(tol)); },
            py::arg("tol") = py::none(),
            "Whether the box has a nonempty interior; tol=None: the repository tolerance")
        // meeting and equality, too, answer a mask
        .def(
            "is_intersecting",
            [](const Interval &I, const py::object &other, const std::string &method, Tol tol) {
                if (py::isinstance<Interval>(other))
                    return values(I.is_intersecting(py::cast<Interval>(other), method, tol));
                return values(I.is_intersecting(point_of(other, "the point"), method, tol));
            },
            py::arg("other"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the box meets another box or contains a point, up to tol")
        .def(
            "isequal",
            [](const Interval &I, const py::object &other, Tol tol) {
                if (py::isinstance<Interval>(other))
                    return values(I.isequal(py::cast<Interval>(other), tol));
                return values(I.isequal(point_of(other, "the point"), tol));
            },
            py::arg("other"), py::arg("tol") = py::none(),
            "Whether the bounds agree up to tol; infinite bounds must be the same")
        // comparisons of boxes
        .def("less_equal", &Interval::less_equal, py::arg("I2"), "Whether the box lies in I2")
        .def("less", &Interval::less, py::arg("I2"), "Whether the box lies strictly in I2")
        .def(
            "minus",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.minus(py::cast<Interval>(other));
                return I.minus(operand(I, other, "the subtrahend"));
            },
            py::arg("other"), "The difference with a box, a number or a point")
        .def("divide", &Interval::divide, py::arg("d"),
             "The box divided by a number (CORA's mrdivide); d = 0 gives the whole line")
        .def(
            "kron",
            [](const Interval &I, const py::object &other, bool left) {
                if (py::isinstance<Interval>(other)) return I.kron(py::cast<Interval>(other));
                const Tensor A = matrix_of(other, "the factor");
                return left ? Interval::kron(A, I) : I.kron(A);
            },
            py::arg("other"), py::arg("left") = false,
            "The Kronecker product with a box or a matrix; left=True puts the matrix first")
        // matrix powers and maxima
        .def("matrix_power", &Interval::matrix_power, py::arg("exponent"),
             "The power of a square interval matrix")
        .def(
            "max",
            [](const Interval &I, const py::object &other) -> py::object {
                if (other.is_none()) return values(I.max());
                if (py::isinstance<ContSet>(other))
                    return py::cast(I.max(py::cast<const ContSet &>(other)));
                return py::cast(I.max(operand(I, other, "the operand")));
            },
            py::arg("other") = py::none(),
            "The elementwise larger of two boxes; without an argument the upper bound")
        .def(
            "min",
            [](const Interval &I, const py::object &other) -> py::object {
                if (other.is_none()) return values(I.min());
                if (py::isinstance<ContSet>(other))
                    return py::cast(I.min(py::cast<const ContSet &>(other)));
                // minima of two boxes
                return py::cast(I.min(operand(I, other, "the operand")));
            },
            py::arg("other") = py::none(),
            "The elementwise smaller of two boxes; without an argument the lower bound")
        .def(
            "mink_diff",
            [](const Interval &I, const py::object &S, const std::optional<std::string> &method) {
                if (py::isinstance<Interval>(S)) return I.mink_diff(py::cast<Interval>(S));
                if (py::isinstance<ContSet>(S))
                    return I.mink_diff(py::cast<const ContSet &>(S), method);
                return I.mink_diff(point_of(S, "the point"));
            },
            py::arg("S"), py::arg("method") = py::none(),
            "The box of x with x + S in the box; empty if there is none")
        .def(
            "unite",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.unite(py::cast<Interval>(other));
                // union with a box or a point
                return I.unite(point_of(other, "the point"));
            },
            py::arg("other"), "The smallest box around the box and a box or a point")
        .def_static("origin", &Interval::origin, py::arg("n"), "The box {0} of n dimensions")
        .def(
            "quad_map",
            [](const Interval &I, const py::list &Q) { return I.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "The box around (x' Q[i] x) for x in the box; Q[i] are (n, n) matrices")
        .def(
            "quad_map",
            [](const Interval &I, const Interval &I2, const py::list &Q) {
                return I.quad_map(I2, matrix_list_of(Q));
            },
            py::arg("I2"), py::arg("Q"), "The box around (x1' Q[i] x2) for x1 in the box, x2 in I2")
        .def("log", &Interval::log, "The image under the natural logarithm")
        .def("sin", &Interval::sin, "The image under the sine (CORA: cos(I - pi/2))")
        .def("sinh", &Interval::sinh, "The image under the hyperbolic sine")
        .def("sign", &Interval::sign, "The hull of the sign of the bounds")
        // signs and rounding
        .def(
            "round",
            [](const Interval &I, int64_t digits, const std::string &type) {
                return I.round(digits, type);
            },
            py::arg("digits") = 0, py::arg("type") = "decimals",
            "The bounds rounded to digits decimals, halves away from zero")
        .def(
            "ball_radius", [](const Interval &I) { return values(I.ball_radius()); },
            "The radius of the ball around the center that encloses the box (CORA's radius)")
        .def(
            "power",
            [](const Interval &I, const py::object &e) {
                if (py::isinstance<Interval>(e)) return I.power(py::cast<Interval>(e));
                if (is_number(e)) return I.power(py::cast<double>(e));
                return I.power(point_of(e, "the exponent"));
            },
            py::arg("exponent"),
            "The elementwise power: exponent a number, an array of the shape of the bounds or a "
            "box")
        // powers of a box
        .def_static(
            "power_of",
            [](const py::object &base, const Interval &exponent) {
                return Interval::power(operand(exponent, base, "the base"), exponent);
            },
            py::arg("base"), py::arg("exponent"), "Numbers to the power of a box")
        .def(
            "rdivide",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.rdivide(py::cast<Interval>(other));
                return I.rdivide(operand(I, other, "the denominator"));
            },
            py::arg("denominator"), "The entrywise quotient with a box or numbers (CORA's ./)")
        .def_static(
            "rdivide_of",
            [](const py::object &numerator, const Interval &denominator) {
                return Interval::rdivide(operand(denominator, numerator, "the numerator"),
                                         denominator);
            },
            py::arg("numerator"), py::arg("denominator"), "Numbers over a box, entrywise")
        // products and partitions
        .def("prod", &Interval::prod, py::arg("dim") = py::none(),
             "The product of the rows (dim=1) or the columns (dim=2) of an interval matrix")
        .def("partition", &Interval::partition, py::arg("splits"),
             "The splits^n boxes of an equal grid cut of the box")
        .def("project_high_dim", &Interval::project_high_dim, py::arg("N"), py::arg("proj"),
             "The box in N dimensions at the coordinates proj (0-based), [0, 0] elsewhere")
        .def("reduce", &Interval::reduce, py::arg("order") = 1,
             "The box itself: an interval has no generators to reduce")
        .def("representsa", &Interval::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the box is also a set of the CORA type, e.g. 'point', 'origin', 'zonotope'")
        // CORA's method first ('exact' or 'approx'), then without it
        .def(
            "contains",
            [](const Interval &I, const py::object &p, const std::string &method, Tol tol) {
                return values(I.contains(point_of(p, "the point"), method, tol));
            },
            py::arg("p"), py::arg("method"), py::arg("tol") = py::none(),
            "Whether p is in the box enlarged by tol; method is 'exact' or 'approx'")
        .def(
            "contains",
            [](const Interval &I, const py::object &p, Tol tol) {
                // a point (..., n) of a box, or a matrix (..., r, c) of an interval matrix
                return values(I.contains(point_of(p, "the point"), tol));
            },
            py::arg("p"), py::arg("tol") = py::none(),
            "Whether p (a point, or a matrix of an interval matrix) is in the box enlarged by tol; "
            "a bool array of the batch shape for a batch")
        // interval matrices: CORA's intervalMatrix is an Interval of matrix bounds
        .def_static(
            "from_center_delta",
            [](const py::object &center, const py::object &delta) {
                return Interval::from_center_delta(tensor_of(center, "center"),
                                                   tensor_of(delta, "delta"));
            },
            py::arg("center"), py::arg("delta"),
            "The interval matrix C +- |D| (CORA's intervalMatrix(C, D))")
        // a random interval matrix (CORA's intervalMatrix.generateRandom)
        .def_static(
            "generate_random_matrix",
            [](cora::Rng &rng, const std::optional<std::array<int64_t, 2>> &dimension,
               const py::object &center, const py::object &max_radius) {
                std::optional<Tensor> c, r;
                if (!center.is_none()) c = tensor_of(center, "center");
                // one number is the radius of every entry
                if (!max_radius.is_none())
                    r = is_number(max_radius)
                            ? Tensor::from_data({py::cast<double>(max_radius)}, {1, 1})
                            : tensor_of(max_radius, "max_radius");
                return Interval::generate_random_matrix(rng, dimension, c, r);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("max_radius") = py::none(),
            "A random interval matrix: the dimension (rows, cols), a center and the radii")
        // products, the exact square, the norm and the vertices of an interval matrix
        .def(
            "matmul",
            [](const Interval &A, const py::object &B) {
                if (py::isinstance<Interval>(B)) return A.matmul(py::cast<Interval>(B));
                return A.matmul(matrix_of(B, "the matrix"));
            },
            py::arg("B"), "[A] [B] or [A] M: the product of interval matrices (CORA's mtimes)")
        .def("exact_square", &Interval::exact_square, "The entrywise range of M @ M")
        .def(
            "infinity_norm", [](const Interval &A) { return values(A.infinity_norm()); },
            "The largest absolute row sum of abs(A)")
        // the vertices, as a list of matrices per batch member
        .def(
            "vertex_matrices",
            [](const Interval &A) {
                py::list matrices;
                for (const Tensor &V : A.vertex_matrices()) matrices.append(matrix(V));
                return matrices;
            },
            "The distinct vertex matrices of an interval matrix, one (K, rows, cols) array per "
            "batch member");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
