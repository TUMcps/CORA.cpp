// atan - the arctangent of an expression
//
// A node of the expression tree; nothing is computed yet. Evaluated on tensors it is the
// elementwise arctangent. Over a range it is the interval operation of Interval, which checks the
// domain and raises Error::out_of_domain outside it. Its derivative, as diff forms it, is 1 / (a^2
// + 1) times the derivative of a.
//
// Syntax:
//           b = atan(a);
//
// Inputs:
//           a - an expression, the argument
//
// Outputs:
//           b - the expression atan(a)
//
// See also: asin, tan, Interval::atan

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"

#include <cmath>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Expr atan(const Expr &a) { return ExprMaker::make(ExprOp::atan, a); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
