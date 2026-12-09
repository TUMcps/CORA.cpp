// sinh - the hyperbolic sine of an expression
//
// A node of the expression tree; nothing is computed yet. Evaluated on tensors it is the
// elementwise hyperbolic sine. Over a range it is the interval operation of Interval, which checks
// the domain and raises Error::out_of_domain outside it. Its derivative, as diff forms it, is
// cosh(a) times the derivative of a.
//
// Syntax:
//           b = sinh(a);
//
// Inputs:
//           a - an expression, the argument
//
// Outputs:
//           b - the expression sinh(a)
//
// See also: cosh, asinh, Interval::sinh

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

Expr sinh(const Expr &a) { return ExprMaker::make(ExprOp::sinh, a); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
