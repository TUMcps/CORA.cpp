// plus - the sum of two Expr, with constants folded
//
// Syntax:
//           c = plus(a, b);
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

Expr plus(const Expr &a, const Expr &b) {
    // 1. 0 + b is b
    if (ExprMaker::is_const(a, 0)) {
        return b;
    }
    // 2. a + 0 is a
    if (ExprMaker::is_const(b, 0)) {
        return a;
    }
    // 3. two constants add up
    if (ExprMaker::is_const(a) && ExprMaker::is_const(b)) {
        return Expr(ExprMaker::node(a).value + ExprMaker::node(b).value);
    }
    // 4. else a sum node
    return ExprMaker::make(ExprOp::add, a, b);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
