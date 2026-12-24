// plus - the sum of two expressions, with constants folded
//
// 0 + b is b, a + 0 is a, two constants add to a constant where the sum is exact; otherwise a node
// of the tree. The operator a + b calls it.
//
// Syntax:
//           s = plus(a, b);
//
// Inputs:
//           a - an expression
//           b - an expression
//
// Outputs:
//           s - the expression a + b
//
// See also: times, rdivide, operators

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

Expr plus(const Expr &a, const Expr &b) {
    // 1. 0 + b is b
    if (ExprMaker::is_const(a, 0)) {
        return b;
    }
    // 2. a + 0 is a
    if (ExprMaker::is_const(b, 0)) {
        return a;
    }
    // 3. two constants add up where the result is exact
    if (ExprMaker::adds_exactly(a, b)) {
        return Expr(ExprMaker::node(a).value + ExprMaker::node(b).value);
    }
    // 4. else a sum node
    return ExprMaker::make(ExprOp::add, a, b);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
