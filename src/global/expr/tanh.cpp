// tanh - the hyperbolic tangent of an expression
//
// A node of the expression tree; nothing is computed yet. Evaluated on tensors it is the
// elementwise hyperbolic tangent. Over a range it is the interval operation of Interval, which
// checks the domain and raises Error::out_of_domain outside it. Its derivative, as diff forms it,
// is (1 - tanh(a)^2) times the derivative of a.
//
// Syntax:
//           b = tanh(a);
//
// Inputs:
//           a - an expression, the argument
//
// Outputs:
//           b - the expression tanh(a)
//
// See also: atanh, sinh, Interval::tanh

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

Expr tanh(const Expr &a) { return ExprMaker::make(ExprOp::tanh, a); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
