// rdivide - the quotient of two Expr, with constants folded
//
// Syntax:
//           c = rdivide(a, b);
//
// Inputs:
//           a - an Expr
//           b - an Expr
//
// Outputs:
//           c - an Expr
//
// See also: expr, operators

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: the algorithm behind an operator of Expr

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Expr rdivide(const Expr &a, const Expr &b) {
    if (ExprMaker::is_const(b, 0))
        CORA_FAIL(Error::out_of_domain, "cora: an expression divides by the constant 0");
    if (ExprMaker::is_const(a, 0)) return Expr(0.0);
    if (ExprMaker::is_const(b, 1)) return a;
    return ExprMaker::make(ExprOp::div, a, b);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
