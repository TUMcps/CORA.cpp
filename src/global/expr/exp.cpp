// exp - the exponential of an expression
//
// A node of the expression tree; nothing is computed yet. Evaluated on tensors it is the
// elementwise exponential. Over a range it is [exp(lo), exp(hi)], increasing. Its derivative, as
// diff forms it, is exp(a) times the derivative of a.
//
// Syntax:
//           b = exp(a);
//
// Inputs:
//           a - an expression, the argument
//
// Outputs:
//           b - the expression exp(a)
//
// See also: log, pow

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

Expr exp(const Expr &a) { return ExprMaker::make(ExprOp::exp, a); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
