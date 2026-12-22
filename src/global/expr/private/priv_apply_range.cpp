// priv_apply_range - the range of one node of an expression from the ranges of its operands
//
// The rules of Expr::enclose: the four operations, powers and the elementary functions, each by
// its monotone branches (sin and cos by their peaks, tan between its poles). No theorem of
// CORALean covers them as they are: CORALean trees (priv_dyn_expr) enclose sin and cos by a
// midpoint form, the square root below as a / sqrt(a) and powers in another order.
//
// Syntax:
//           Range v = priv_apply(n, a, b);
//
// Inputs:
//           n - the node: its operation, its constant and its index
//           a - the range of the first operand (...)
//           b - the range of the second operand (...); unused by a unary operation
//
// Outputs:
//           v - the range of the node (...)
//
// See also: priv_apply.h, priv_dyn_expr.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/range

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_apply.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/sets/interval/interval.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_interval_function.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_pow.h"
#include "global/expr/private/priv_rpow.h"
#include "global/expr/private/priv_tan.h"
#include "global/expr/private/priv_trig.h"

using namespace cora::sets;

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The range of a node from the ranges of its operands.
// NOLINT(length): one case per operation
Range priv_apply(const Expr::Node &n, const Range &a, const Range &b) {
    // 1. the operation of the node, applied to its operand ranges
    switch (n.op) {
    case ExprOp::add:
        return a + b;
    case ExprOp::sub:
        return a - b;
    case ExprOp::mul:
        return a * b;
    case ExprOp::div:
        return priv_div(a, b);
    case ExprOp::neg:
        return {a.hi * -1.0, a.lo * -1.0};
    case ExprOp::pow:
        return priv_pow(a, n.index);
    case ExprOp::rpow:
        return priv_rpow(a, n.value);
    case ExprOp::sin:
        // the trigonometric functions and their inverses
        return priv_trig(a, false);
    case ExprOp::cos:
        return priv_trig(a, true);
    case ExprOp::tan:
        return priv_tan(a);
    case ExprOp::exp:
        return {a.lo.exp(), a.hi.exp()};
    case ExprOp::log:
        return priv_interval_function(&Interval::log, a);
    case ExprOp::asin:
        return priv_interval_function(&Interval::asin, a);
    case ExprOp::acos:
        return priv_interval_function(&Interval::acos, a);
    case ExprOp::atan:
        return priv_interval_function(&Interval::atan, a);
    case ExprOp::sinh:
        // the hyperbolic functions and their inverses
        return priv_interval_function(&Interval::sinh, a);
    case ExprOp::cosh:
        return priv_interval_function(&Interval::cosh, a);
    case ExprOp::tanh:
        return priv_interval_function(&Interval::tanh, a);
    case ExprOp::asinh:
        return priv_interval_function(&Interval::asinh, a);
    case ExprOp::acosh:
        return priv_interval_function(&Interval::acosh, a);
    case ExprOp::atanh:
        return priv_interval_function(&Interval::atanh, a);
    default:
        break;
    }
    // 2. no other operation exists
    CORA_FAIL(Error::report_to_dev, "an expression node of an unknown operation");
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
