// sin - the sine of an expression
//
// A node of the expression tree; nothing is computed yet. Evaluated on tensors it is the
// elementwise sine. Over a range it is the values at the two ends, moved to -1 or 1 where a minimum
// or a maximum lies inside the range (a range of width 2 pi or more gives [-1, 1]). Its derivative,
// as diff forms it, is cos(a) times the derivative of a.
//
// Syntax:
//           b = sin(a);
//
// Inputs:
//           a - an expression, the argument
//
// Outputs:
//           b - the expression sin(a)
//
// See also: cos, tan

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

// The functions are plain nodes; diff knows their derivatives.
Expr sin(const Expr &a) { return ExprMaker::make(ExprOp::sin, a); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
