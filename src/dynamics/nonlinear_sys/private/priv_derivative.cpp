// priv_derivative - the derivatives of dynamics with partial operations or divisions
//
// The steps of reach are those of CORALean only if the trees it evaluates are: the derivative of
// a / b is (a' - (a / b) b') / b, log, atan and sqrt divide the derivative of the argument, a zero
// summand, factor or numerator, a factor 1 and a^0, a^1 are dropped. For every f, the Jacobians at
// a point are the midpoints of their enclosures (a division is a multiplication by the
// reciprocal). The rules of Expr::diff, which a total f without a division keeps, give the same
// numbers; its derivative of a / c, (a' c) / (c c), does not. A zero or one that a rule wrote is
// the constant 0 or 1, which Expr's operators drop; constants that they fold give the same number
// to the last bit.
//
// See also: priv_domain.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORALean's derivative rules (DynExpr.diff).
// CORA.cpp: coracpp/nonlinearSys/derivative_rules
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprDiff.lean, DynExprEncloseFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/nonlinear_sys/private/priv_domain.h"

#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_evaluator.h"

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The rules ---------------------------------------------------------------------------------------

/// a - b, a zero operand dropped (step_sub).
Expr aux_minus(const Expr &a, const Expr &b) {
    if (b.is_zero()) {
        return a;
    }
    return a.is_zero() ? -b : a - b;
}

/// a / b, a zero numerator a zero (step_div).
Expr aux_over(const Expr &a, const Expr &b) { return a.is_zero() ? Expr(0.0) : a / b; }

/// The derivative of e, an operation of two operands.
Expr aux_binary(const Expr &e, const ExprView &v, int i) {
    const Expr da = priv_diff(v.a, i), db = priv_diff(v.b, i);
    switch (v.op) {
    case ExprOp::add:
        return da + db;
    case ExprOp::sub:
        return aux_minus(da, db);
    case ExprOp::mul:
        return da * v.b + v.a * db;
    default:
        break;
    }
    // (a' - (a / b) b') / b: the divisor once per term, no power of it
    return aux_over(aux_minus(da, e * db), v.b);
}

/// The derivative of an operation that CORALean has, of one operand, given that of the operand.
std::optional<Expr> aux_unary(const ExprView &v, const Expr &da) {
    switch (v.op) {
    case ExprOp::neg:
        return -da;
    case ExprOp::pow:
        return Expr(double(v.index)) * pow(v.a, v.index - 1) * da;
    case ExprOp::sin:
        return cos(v.a) * da;
    case ExprOp::cos:
        return -(sin(v.a) * da);
    case ExprOp::exp:
        return exp(v.a) * da;
    // the functions with a domain: the derivative of the argument over a divisor
    case ExprOp::log:
        return aux_over(da, v.a);
    case ExprOp::atan:
        return aux_over(da, 1 + pow(v.a, 2));
    case ExprOp::tan:
        return (1 + pow(tan(v.a), 2)) * da;
    case ExprOp::rpow:
        if (v.value == 0.5) {
            return aux_over(da, Expr(2.0) * sqrt(v.a));
        }
        return std::nullopt;
    default:
        return std::nullopt;
    }
}

/// The derivative of the other functions by the rule of Expr, the chain rule on da.
Expr aux_other(const ExprView &v, const Expr &da) {
    const Expr x = Expr::var(0);
    const Expr outer = v.op == ExprOp::rpow ? pow(x, v.value) : Expr::function(v.op, x);
    return substitute(outer.diff(0), {v.a}) * da;
}


// The enclosure -----------------------------------------------------------------------------------

/// The range of a power of the range a: the bounds multiplied out factor by factor.
Range aux_power(const Range &a, int n) {
    const auto factors = [n](const Tensor &b) {
        Tensor out = b;
        for (int k = 1; k < n; ++k) {
            out = out.multiply(b);
        }
        return out;
    };
    const Tensor p = factors(a.lo), q = factors(a.hi);
    if (n % 2 == 1) {
        return {p, q};
    }
    const bool straddles = a.lo.item() <= 0 && a.hi.item() >= 0;
    return {straddles ? a.lo.zeros_like() : p.minimum(q), p.maximum(q)};
}

/// The range of the square root of the range a >= 0: below a / sqrt(a), 0 at 0.
Range aux_sqrt(const Range &a) {
    const Tensor lo = a.lo.item() > 0 ? a.lo.divide(a.lo.sqrt()) : a.lo.zeros_like();
    return {lo, a.hi.sqrt()};
}

/// Encloses the powers and the square roots of the tree into the memo of the evaluator, the inner
/// ones first: the evaluator does the rest as Expr::enclose.
void aux_enclose_nodes(const Expr &e, Evaluator<Range> &evaluate,
                       std::unordered_set<const void *> &seen) {
    const ExprView v = e.view();
    if (v.op == ExprOp::constant || v.op == ExprOp::var || !seen.insert(e.id()).second) {
        return;
    }
    aux_enclose_nodes(v.a, evaluate, seen);
    if (v.op == ExprOp::add || v.op == ExprOp::sub || v.op == ExprOp::mul || v.op == ExprOp::div) {
        aux_enclose_nodes(v.b, evaluate, seen);
        return;
    }
    const auto *node = static_cast<const Expr::Node *>(e.id());
    if (v.op == ExprOp::rpow && v.value == 0.5) {
        evaluate.memo.emplace(node, aux_sqrt(evaluate(v.a)));
    } else if (v.op == ExprOp::pow && v.index > 0) {
        evaluate.memo.emplace(node, aux_power(evaluate(v.a), v.index));
    } else if (v.op == ExprOp::pow) {
        const Range one(v.a.is_zero() ? evaluate(v.a).lo : evaluate(v.a).lo.ones_like());
        evaluate.memo.emplace(node, priv_div(one, aux_power(evaluate(v.a), -v.index)));
    }
}


// The variables -----------------------------------------------------------------------------------

/// The entries of a range of columns as ranges (1, 1).
std::vector<Range> aux_entries(const Range &x) {
    const std::vector<Tensor> lo = priv_column_entries(x.lo), hi = priv_column_entries(x.hi);
    std::vector<Range> z;
    z.reserve(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        z.emplace_back(lo[i], hi[i]);
    }
    return z;
}

/// Appends the entries of u, if there are inputs.
void aux_append(std::vector<Range> &z, const std::optional<Range> &u) {
    if (u) {
        for (Range &e : aux_entries(*u)) {
            z.push_back(std::move(e));
        }
    }
}

/// The point u (m) as a range of a column, none without inputs.
std::optional<Range> aux_point(const std::optional<Tensor> &u) {
    if (!u) {
        return std::nullopt;
    }
    return Range(u->expand_dims(-1));
}

/// The range of one expression.
Range aux_enclose_one(const Expr &e, Evaluator<Range> &evaluate,
                      std::unordered_set<const void *> &seen) {
    aux_enclose_nodes(e, evaluate, seen);
    return evaluate(e);
}


// The slope ---------------------------------------------------------------------------------------

/// The bounds of a product of two intervals: the least and the greatest of the four products.
std::pair<double, double> aux_times(double al, double au, double bl, double bu) {
    const double p[4] = {al * bl, al * bu, au * bl, au * bu};
    return {std::min({p[0], p[1], p[2], p[3]}), std::max({p[0], p[1], p[2], p[3]})};
}

/// ([J] - mid [J]) (I - p) of one row of the block of the columns from `first`, summed from the
/// last column.
std::pair<double, double> aux_slope_row(const std::vector<Range> &J, std::size_t first,
                                        const Box &I, const Vec &point) {
    Vec lo(point.size()), hi(point.size());
    for (std::size_t k = 0; k < point.size(); ++k) {
        const double l = J[first + k].lo.item(), u = J[first + k].hi.item(), A = (l + u) * 0.5;
        std::tie(lo[k], hi[k]) = aux_times(l - A, u - A, I.lo[k] - point[k], I.hi[k] - point[k]);
    }
    return {priv_sum_up(lo), priv_sum_up(hi)};
}


// The matrices ------------------------------------------------------------------------------------

/// The point u as a column range, none without inputs.
std::optional<Range> aux_point_of(const Tensor &like, const Vec &u) {
    if (u.empty()) {
        return std::nullopt;
    }
    return Range(priv_column(like, u));
}

/// The term of every row: that of the states, then that of the inputs added.
Box aux_slope(const std::vector<Range> &J, const Box &X, const std::optional<Box> &U, const Vec &xs,
              const Vec &us, int64_t r) {
    const std::size_t n = xs.size(), d = n + us.size();
    Box out{Vec(std::size_t(r)), Vec(std::size_t(r))};
    for (std::size_t i = 0; i < std::size_t(r); ++i) {
        const auto x = aux_slope_row(J, i * d, X, xs);
        const auto u = U ? aux_slope_row(J, i * d + n, *U, us) : std::make_pair(0.0, 0.0);
        out.lo[i] = x.first + u.first;
        out.hi[i] = x.second + u.second;
    }
    return out;
}

/// The ranges (1, 1) as a range of a column.
Range aux_column(const std::vector<Range> &F) {
    std::vector<Tensor> lo, hi;
    for (const Range &r : F) {
        lo.push_back(r.lo);
        hi.push_back(r.hi);
    }
    return {Tensor::concat(lo, -2), Tensor::concat(hi, -2)};
}

/// The expressions that are not the constant 0.
std::vector<Expr> aux_nonzero(const std::vector<Expr> &exprs) {
    std::vector<Expr> out;
    for (const Expr &e : exprs) {
        if (!e.is_zero()) {
            out.push_back(e);
        }
    }
    return out;
}

/// One entry per expression: its range, none for the constant 0.
Hessians aux_spread(const std::vector<Expr> &exprs, const std::vector<Range> &ranges) {
    Hessians out;
    out.reserve(exprs.size());
    std::size_t next = 0;
    for (const Expr &e : exprs) {
        out.push_back(e.is_zero() ? std::nullopt : std::optional<Range>(ranges[next++]));
    }
    return out;
}


/// The midpoints of the enclosures of the columns `first`, ..., `first + cols - 1` of the rows of
/// the Jacobian J of d variables, (rows, cols).
Tensor aux_midpoints(const std::vector<Range> &J, int64_t d, int64_t first, int64_t rows,
                     int64_t cols, const Tensor &like) {
    if (cols == 0) {
        return like.zeros_like({rows, 0});
    }
    std::vector<Tensor> lines;
    for (int64_t i = 0; i < rows; ++i) {
        std::vector<Tensor> line;
        for (int64_t j = first; j < first + cols; ++j) {
            line.push_back(J[std::size_t(i * d + j)].mid());
        }
        lines.push_back(Tensor::concat(line, -1));
    }
    return Tensor::concat(lines, -2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The entries of a column (n, 1) as n tensors of shape (1, 1).
std::vector<Tensor> priv_column_entries(const Tensor &column) {
    // 1. the entries are the slices of the transposed row
    const Tensor row = column.matrix_transpose();
    // 2. the entries
    std::vector<Tensor> out;
    out.reserve(std::size_t(column.shape()[0]));
    // 3. one slice per entry
    for (int64_t i = 0; i < column.shape()[0]; ++i) {
        out.push_back(row.slice(-1, i, i + 1));
    }
    // 4. the entries
    return out;
}

Expr priv_diff(const Expr &e, int i) {
    // 1. the node
    const ExprView v = e.view();
    // 2. a constant or a variable
    if (v.op == ExprOp::constant || v.op == ExprOp::var) {
        return Expr(v.op == ExprOp::var && v.index == i ? 1.0 : 0.0);
    }
    // 3. sum, difference, product and quotient
    if (v.op == ExprOp::add || v.op == ExprOp::sub || v.op == ExprOp::mul || v.op == ExprOp::div) {
        return aux_binary(e, v, i);
    }
    // 4. a function of one operand
    const Expr da = priv_diff(v.a, i);
    const std::optional<Expr> own = aux_unary(v, da);
    // 5. CORALean's rule, else Expr's
    return own ? *own : aux_other(v, da);
}

std::vector<Range> priv_enclose(const std::vector<Expr> &exprs, const std::vector<Range> &z) {
    // 1. one evaluator for all, so that shared nodes are enclosed once
    Evaluator<Range> evaluate{z, z.front().lo};
    std::unordered_set<const void *> seen;
    // 2. the ranges, powers and square roots first
    std::vector<Range> out;
    out.reserve(exprs.size());
    // 3. each expression
    for (const Expr &e : exprs) {
        out.push_back(aux_enclose_one(e, evaluate, seen));
    }
    // 4. the ranges
    return out;
}

std::vector<Range> priv_range_variables(const Range &x, const std::optional<Range> &u) {
    // 1. the entries of x
    std::vector<Range> z = aux_entries(x);
    // 2. then those of u
    aux_append(z, u);
    // 3. all variables
    return z;
}

Box priv_slope(const NonlinearSys &sys, const Tensor &like, const Box &X,
               const std::optional<Box> &U, const Vec &x_star, const Vec &u_star) {
    // 1. without a square root the Jacobians at a point are points, the term is 0
    if (!priv_model(sys).slope) {
        return {};
    }
    // 2. the Jacobian over the point
    const std::vector<Range> J = priv_enclose(
        priv_model(sys).jacobian,
        priv_range_variables(Range(priv_column(like, x_star)), aux_point_of(like, u_star)));
    priv_check_finite(J);
    // 3. its rows times the deviations of the states and of the inputs
    return aux_slope(J, X, U, x_star, u_star, sys.output_dim());
}

Range priv_field_enclosure(const NonlinearSys &sys, const Range &x, const std::optional<Range> &u) {
    // 1. the ranges of the components; Expr's enclosure where nothing rounds differently
    const std::vector<Range> z = priv_range_variables(x, u);
    const std::vector<Range> F = priv_model(sys).rounded ? priv_enclose(sys.expressions(), z)
                                                         : Expr::enclose(sys.expressions(), z);
    priv_check_finite(F);
    // 2. joined into a column
    return aux_column(F);
}

Hessians priv_hessian_enclosure(const NonlinearSys &sys, const Range &x,
                                const std::optional<Range> &u) {
    // 1. the entries that are not the constant 0, enclosed in one pass
    const std::vector<Expr> &H = priv_model(sys).hessian;
    const std::vector<Range> z = priv_range_variables(x, u);
    const std::vector<Range> ranges = priv_model(sys).rounded ? priv_enclose(aux_nonzero(H), z)
                                                              : Expr::enclose(aux_nonzero(H), z);
    // 2. which must be finite
    priv_check_finite(ranges);
    // 3. one entry per expression, none for a zero
    return aux_spread(H, ranges);
}

Jacobians priv_jacobians(const NonlinearSys &sys, const Tensor &x, const std::optional<Tensor> &u) {
    // 1. the enclosures over the point: a / b is a * (1 / b) there, not the value of the quotient
    const std::optional<Range> u_point = aux_point(u);
    const std::vector<Range> J = priv_enclose(
        priv_model(sys).jacobian, priv_range_variables(Range(x.expand_dims(-1)), u_point));
    priv_check_finite(J);
    // 2. the midpoints: by the states, then by the inputs
    const int64_t n = sys.dim(), m = sys.input_dim(), r = sys.output_dim();
    return {aux_midpoints(J, n + m, 0, r, n, x), aux_midpoints(J, n + m, n, r, m, x), Tensor()};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
