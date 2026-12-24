// diff - the derivative of an expression with respect to a variable
//
// The symbolic derivative by the rules of sum, difference, product, quotient and chain: the
// derivative of a constant is 0, of the variable i is 1 and of another variable 0; a power n a^(n -
// 1) and a real power p a^(p - 1) times the derivative of a (p a^p / a where p - 1 is no double);
// the elementary functions as their own files say. The result is built with the operators, so that
// constants fold (0 + x, 1 * x, 2 * 3) and the result shares subtrees with the expression instead
// of copying them.
//
// Syntax:
//           d = f.diff(i);
//
// Inputs:
//           f - an expression
//           i - the index of the variable, 0-based
//
// Outputs:
//           d - the derivative of f with respect to the variable i, an expression
//
// See also: eval_tensor, enclose, is_zero

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORALean: Global/ExprFloat.lean
// CORALean: Global/ExprDiffFloatHasDerivAt.lean
// CORA.cpp: coracpp/expr/diff

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/directed_rounding.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <cmath>

namespace cora::tensor {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The derivative of an operation of two arguments, given the derivative da of the first.
Expr aux_diff_binary(ExprOp op, const Expr &a, const Expr &b, int i, const Expr &da) {
    switch (op) {
    case ExprOp::add:
        return da + b.diff(i);
    case ExprOp::sub:
        return da - b.diff(i);
    case ExprOp::mul:
        return da * b + a * b.diff(i);
    case ExprOp::div:
        return (da * b - a * b.diff(i)) / (b * b);
    default:
        break;
    }
    CORA_FAIL(Error::report_to_dev, "an expression node of an unknown operation");
}

/// a^(p - 1) for a real power a^p; a^p / a where p - 1 is no double, so that the tree stays exact.
Expr aux_power_below(const Expr &a, double p) {
    if (detail::sub_up(p, 1) == detail::sub_down(p, 1)) {
        return pow(a, p - 1);
    }
    // the nodes themselves: a base that is the constant 0 does not raise here
    const Expr power = ExprMaker::make(ExprOp::rpow, a, ExprMaker::make(ExprOp::constant), p);
    return ExprMaker::make(ExprOp::div, power, a);
}

/// The derivative of an operation of one argument by the chain rule, given the derivative da of
/// the argument.
Expr aux_diff_unary(ExprOp op, const Expr &a, int index, double value, const Expr &da) {
    const Expr one(1.0);
    switch (op) {
    // the unary operations
    case ExprOp::neg:
        return -da;
    case ExprOp::pow:
        return Expr(double(index)) * pow(a, index - 1) * da;
    case ExprOp::rpow:
        return Expr(value) * aux_power_below(a, value) * da;
    case ExprOp::sin:
        return cos(a) * da;
    case ExprOp::cos:
        return -(sin(a) * da);
    case ExprOp::tan:
        return (1 + pow(tan(a), 2)) * da; // the derivative 1 + tan^2
    case ExprOp::exp:
        return exp(a) * da;
    case ExprOp::log:
        return (one / a) * da;
    // the inverse trigonometric functions
    case ExprOp::asin:
        return (one / sqrt(one - pow(a, 2))) * da;
    case ExprOp::acos:
        return (-(one / sqrt(one - pow(a, 2)))) * da;
    case ExprOp::atan:
        return (one / (pow(a, 2) + one)) * da;
    // the hyperbolic functions and their inverses
    case ExprOp::sinh:
        return (cosh(a))*da;
    case ExprOp::cosh:
        return (sinh(a))*da;
    case ExprOp::tanh:
        return (one - pow(tanh(a), 2)) * da;
    case ExprOp::asinh:
        return (one / sqrt(pow(a, 2) + one)) * da;
    case ExprOp::acosh:
        return (one / (sqrt(a - one) * sqrt(a + one))) * da;
    case ExprOp::atanh:
        return (-(one / (pow(a, 2) - one))) * da;
    default:
        break;
    }
    CORA_FAIL(Error::report_to_dev, "an expression node of an unknown operation");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Expr Expr::diff(int i) const {
    // 1. the node
    const Node &n = *node_;
    // 2. a constant does not change
    if (n.op == ExprOp::constant) {
        return Expr(0.0);
    }
    // 3. a variable changes by one if it is the one
    if (n.op == ExprOp::var) {
        return Expr(n.index == i ? 1.0 : 0.0);
    }
    // 4. the chain rule needs the inner derivative for every operation
    const Expr da = n.a.diff(i);
    // 5. sum, difference, product and quotient rule
    if (n.op == ExprOp::add || n.op == ExprOp::sub || n.op == ExprOp::mul || n.op == ExprOp::div) {
        return aux_diff_binary(n.op, n.a, n.b, i, da);
    }
    // 6. the chain rule of the elementary functions
    return aux_diff_unary(n.op, n.a, n.index, n.value, da);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
