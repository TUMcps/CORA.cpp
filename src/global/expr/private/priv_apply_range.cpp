// priv_apply_range - the range of one node of an expression from the ranges of its operands
//
// The rules of Expr::enclose for the operations of the trees (priv_dyn_expr): the four operations,
// negation, integer powers, sin, cos, tan, atan, exp, log and the square root, each bit for bit
// the interval operation that DynExpr.encloseFloat takes, at nearest. Every other operation is
// priv_apply_outside.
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
// See also: priv_apply.h, priv_apply_outside.cpp, priv_dyn_expr.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprEncloseFloat.lean
// CORALean: ContDynamics/NonlinearSys/Theorems/DynExprEncloseFloatMemOfIsInDomain.lean
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_apply.h"

#include "cora/global/expr.h"
#include "cora/sets/interval/interval.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_interval_function.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_pow.h"
#include "global/expr/private/priv_sqrt.h"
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
        // the square root is an operation of the trees, another real power is not
        return n.value == 0.5 ? priv_sqrt(a) : priv_apply_outside(n, a);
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
    case ExprOp::atan:
        return priv_interval_function(&Interval::atan, a);
    default:
        break;
    }
    // 2. the operations that the trees lack
    return priv_apply_outside(n, a);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
