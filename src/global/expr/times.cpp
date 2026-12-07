// times - the product of two Expr, with constants folded
//
// Syntax:
//           c = times(a, b);
//
// Inputs:
//           a - an Expr
//           b - an Expr
//
// Outputs:
//           c - an Expr
//
// See also: expr, operators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the algorithm behind an operator of Expr

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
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
    // 4. two constants multiply
    if (ExprMaker::is_const(a) && ExprMaker::is_const(b)) {
        return Expr(ExprMaker::node(a).value * ExprMaker::node(b).value);
    }
    // 5. else a product node
    return ExprMaker::make(ExprOp::mul, a, b);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
