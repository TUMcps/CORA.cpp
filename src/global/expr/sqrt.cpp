// sqrt - the square root of an expression
//
// The power a^(1/2): a node that evaluates the square root on tensors and, over a range, takes the
// square roots of the bounds, which needs a >= 0, else Error::out_of_domain. The derivative is
// 1/2 a^(-1/2) times the derivative of a.
//
// Syntax:
//           b = sqrt(a);
//
// Inputs:
//           a - an expression, nonnegative where it is enclosed
//
// Outputs:
//           b - the expression sqrt(a)
//
// See also: pow, square

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Expr sqrt(const Expr &a) { return pow(a, 0.5); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
