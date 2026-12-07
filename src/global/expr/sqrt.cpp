// sqrt - the sqrt of Expr
//
// Syntax:
//           res = sqrt(a);
//
// Inputs:
//           a - an Expr
//
// Outputs:
//           res - an Expr
//
// See also: expr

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
