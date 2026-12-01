// diff - the diff of Expr
//
// Syntax:
//           res = E.diff(i);
//
// Inputs:
//           i - a int
//
// Outputs:
//           res - an Expr
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

Expr Expr::diff(int i) const {
    const Node &n = *node_;
    if (n.op == ExprOp::constant) return Expr(0.0);
    if (n.op == ExprOp::var) return Expr(n.index == i ? 1.0 : 0.0);
    const Expr one(1.0);
    const Expr da = n.a.diff(i); // the chain rule needs the inner derivative for every operation
    switch (n.op) {
    case ExprOp::add:
        return da + n.b.diff(i);
    case ExprOp::sub:
        return da - n.b.diff(i);
    case ExprOp::mul:
        return da * n.b + n.a * n.b.diff(i);
    case ExprOp::div:
        return (da * n.b - n.a * n.b.diff(i)) / (n.b * n.b);
    // the unary operations
    case ExprOp::neg:
        return -da;
    case ExprOp::pow:
        return Expr(double(n.index)) * pow(n.a, n.index - 1) * da;
    case ExprOp::rpow:
        return Expr(n.value) * pow(n.a, n.value - 1) * da;
    case ExprOp::sin:
        return cos(n.a) * da;
    case ExprOp::cos:
        return -(sin(n.a) * da);
    case ExprOp::tan:
        return (1 + pow(tan(n.a), 2)) * da; // CORA's symbolic derivative, tan^2 + 1
    case ExprOp::exp:
        return exp(n.a) * da;
    case ExprOp::log:
        return (one / n.a) * da;
    // the inverse trigonometric functions
    case ExprOp::asin:
        return (one / sqrt(one - pow(n.a, 2))) * da;
    case ExprOp::acos:
        return (-(one / sqrt(one - pow(n.a, 2)))) * da;
    case ExprOp::atan:
        return (one / (pow(n.a, 2) + one)) * da;
    // the hyperbolic functions and their inverses
    case ExprOp::sinh:
        return (cosh(n.a))*da;
    case ExprOp::cosh:
        return (sinh(n.a))*da;
    case ExprOp::tanh:
        return (one - pow(tanh(n.a), 2)) * da;
    case ExprOp::asinh:
        return (one / sqrt(pow(n.a, 2) + one)) * da;
    case ExprOp::acosh:
        return (one / (sqrt(n.a - one) * sqrt(n.a + one))) * da;
    case ExprOp::atanh:
        return (-(one / (pow(n.a, 2) - one))) * da;
    default:
        break;
    }
    CORA_FAIL(Error::report_to_dev, "cora: an expression node of an unknown operation");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
