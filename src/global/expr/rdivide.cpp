// rdivide - the quotient of two expressions, with constants folded
//
// 0 / b is 0, a / 1 is a; otherwise a node of the tree, also for two constants. A division by the
// constant 0 raises Error::out_of_domain; a range around 0 is an error only when the expression is
// enclosed. The operator a / b calls it.
//
// Syntax:
//           q = rdivide(a, b);
//
// Inputs:
//           a - an expression, the numerator
//           b - an expression, the denominator
//
// Outputs:
//           q - the expression a / b
//
// See also: plus, times, operators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the algorithm behind an operator of Expr
// CORALean: Global/ExprFloat.lean
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Expr rdivide(const Expr &a, const Expr &b) {
    // 1. a division by 0 has no value
    if (ExprMaker::is_const(b, 0)) {
        CORA_FAIL(Error::out_of_domain, "an expression divides by the constant 0");
    }
    // 2. 0 / b is 0
    if (ExprMaker::is_const(a, 0)) {
        return Expr(0.0);
    }
    // 3. a / 1 is a
    if (ExprMaker::is_const(b, 1)) {
        return a;
    }
    // 4. else a quotient node
    return ExprMaker::make(ExprOp::div, a, b);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
