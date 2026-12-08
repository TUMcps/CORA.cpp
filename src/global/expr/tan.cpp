// tan - the tangent of an expression
//
// A node of the expression tree; nothing is computed yet. Evaluated on tensors it is the
// elementwise tangent. Over a range it is [tan(lo), tan(hi)], increasing between the poles; a range
// that holds a pole, or is as wide as pi, raises Error::out_of_domain. Its derivative, as diff
// forms it, is 1 + tan(a)^2 times the derivative of a.
//
// Syntax:
//           b = tan(a);
//
// Inputs:
//           a - an expression, the argument
//
// Outputs:
//           b - the expression tan(a)
//
// See also: sin, cos, atan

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

Expr tan(const Expr &a) { return ExprMaker::make(ExprOp::tan, a); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
