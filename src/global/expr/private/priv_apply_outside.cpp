// priv_apply_outside - the range of an operation that the trees lack
//
// asin, acos, the hyperbolic functions, their inverses and a real power other than the square root:
// DynExpr has no such operation, so no theorem covers their ranges.
//
// Syntax:
//           Range v = priv_apply_outside(n, a);
//
// Inputs:
//           n - the node: its operation and its constant
//           a - the range of the operand (...)
//
// Outputs:
//           v - the range of the node (...)
//
// See also: priv_apply.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/range

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_apply.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/sets/interval/interval.h"
#include "global/expr/private/priv_interval_function.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_rpow.h"

using namespace cora::sets;

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The range of a node whose operation the trees lack.
// NOLINT(length): one case per operation
Range priv_apply_outside(const Expr::Node &n, const Range &a) {
    // 1. the operation of the node, applied to its operand range
    switch (n.op) {
    case ExprOp::rpow:
        return priv_rpow(a, n.value);
    case ExprOp::asin:
        return priv_interval_function(&Interval::asin, a);
    case ExprOp::acos:
        return priv_interval_function(&Interval::acos, a);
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
