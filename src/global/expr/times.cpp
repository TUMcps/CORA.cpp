// times - the product of two expressions, with constants folded
//
// 0 times anything is 0 (also for an infinite or NaN value), 1 * b is b, a * 1 is a, two constants
// multiply to a constant where the product is exact; otherwise a node of the tree. The operator
// a * b calls it.
//
// Syntax:
//           p = times(a, b);
//
// Inputs:
//           a - an expression
//           b - an expression
//
// Outputs:
//           p - the expression a * b
//
// See also: plus, rdivide, operators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: the algorithm behind an operator of Expr
// CORALean: Global/ExprFloat.lean
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Expr times(const Expr &a, const Expr &b) {
    // 1. 0 times anything is 0
    if (ExprMaker::is_const(a, 0) || ExprMaker::is_const(b, 0)) {
        return Expr(0.0);
    }
    // 2. 1 * b is b
    if (ExprMaker::is_const(a, 1)) {
        return b;
    }
    // 3. a * 1 is a
    if (ExprMaker::is_const(b, 1)) {
        return a;
    }
    // 4. two constants multiply where the result is exact
    if (ExprMaker::multiplies_exactly(a, b)) {
        return Expr(ExprMaker::node(a).value * ExprMaker::node(b).value);
    }
    // 5. else a product node
    return ExprMaker::make(ExprOp::mul, a, b);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
