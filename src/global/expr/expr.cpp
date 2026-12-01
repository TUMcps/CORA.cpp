// expr - the constructors of Expr
//
// The trees of expressions, their derivative, and their evaluation at tensors and over boxes.
//
// Syntax:
//           see expr.h
//
// See also: cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA derives the dynamics with the symbolic toolbox.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/error.h"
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

Expr::Expr(double value)
    : node_(std::make_shared<const Node>(Node{ExprOp::constant, value, 0, {}, {}})) {}

Expr Expr::var(int i) {
    if (i < 0) CORA_FAIL(Error::wrong_value, "cora: the index of a variable is 0, 1, 2, ...");
    return ExprMaker::make(ExprOp::var, Expr(), Expr(), 0, i);
}

Expr Expr::function(ExprOp op, const Expr &a) {
    switch (op) {
    case ExprOp::sin:
        return sin(a);
    case ExprOp::cos:
        return cos(a);
    case ExprOp::tan:
        return tan(a);
    case ExprOp::exp:
        return exp(a);
    case ExprOp::log:
        return log(a);
    // the inverse trigonometric functions
    case ExprOp::asin:
        return asin(a);
    case ExprOp::acos:
        return acos(a);
    case ExprOp::atan:
        return atan(a);
    // the hyperbolic functions and their inverses
    case ExprOp::sinh:
        return sinh(a);
    case ExprOp::cosh:
        return cosh(a);
    case ExprOp::tanh:
        return tanh(a);
    case ExprOp::asinh:
        return asinh(a);
    case ExprOp::acosh:
        return acosh(a);
    case ExprOp::atanh:
        return atanh(a);
    default:
        break;
    }
    CORA_FAIL(Error::wrong_value, "Expr::function: the operation is not a function of one operand");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
