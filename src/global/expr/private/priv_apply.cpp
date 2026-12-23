// priv_apply - the value of one node of an expression from those of its operands
//
// The value of a node of an expression from the values of its operands, on tensors; a node has an
// operation, a constant and an index (the exponent of a power). The ranges are priv_apply_range.
//
// Syntax:
//           Tensor v = priv_apply(n, a, b);
//           Range v = priv_apply(n, a, b);
//
// Inputs:
//           n - the node: its operation, its constant and its index
//           a - the value of the first operand (...)
//           b - the value of the second operand (...); unused by a unary operation
//
// Outputs:
//           v - the value of the node (...)
//
// See also: priv_apply.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/evalPoint

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_apply.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_power.h"

#include <cmath>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The value of a node from the values of its operands, computed on tensors.
// NOLINT(length): one case per operation
Tensor priv_apply(const Expr::Node &n, const Tensor &a, const Tensor &b) {
    // 1. the operation of the node, applied to its operands
    switch (n.op) {
    case ExprOp::add:
        return a + b;
    case ExprOp::sub:
        return a - b;
    case ExprOp::mul:
        return a.multiply(b);
    case ExprOp::div:
        return a.divide(b);
    case ExprOp::neg:
        return a * -1.0;
    case ExprOp::pow:
        return priv_power(a, n.index);
    case ExprOp::rpow:
        return n.value == 0.5 ? a.sqrt() : a.pow(n.value);
    case ExprOp::sin:
        // the trigonometric functions and their inverses
        return a.sin();
    case ExprOp::cos:
        return a.cos();
    case ExprOp::tan:
        return a.tan();
    case ExprOp::exp:
        return a.exp();
    case ExprOp::log:
        return a.log();
    case ExprOp::asin:
        return a.asin();
    case ExprOp::acos:
        return a.acos();
    case ExprOp::atan:
        return a.atan();
    case ExprOp::sinh:
        // the hyperbolic functions and their inverses
        return a.sinh();
    case ExprOp::cosh:
        return a.cosh();
    case ExprOp::tanh:
        return a.tanh();
    case ExprOp::asinh:
        return a.asinh();
    case ExprOp::acosh:
        return a.acosh();
    case ExprOp::atanh:
        return a.atanh();
    default:
        break;
    }
    // 2. no other operation exists
    CORA_FAIL(Error::report_to_dev, "an expression node of an unknown operation");
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
