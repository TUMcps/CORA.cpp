// square - the square of Expr
//
// Syntax:
//           res = square(a);
//
// Inputs:
//           a - a Range
//
// Outputs:
//           res - a Range
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

Range square(const Range &a) {
    const Tensor p = a.lo.multiply(a.lo), q = a.hi.multiply(a.hi);
    // The smallest square is 0 if the range contains 0, else at the nearer end.
    const Tensor dist = a.lo.maximum(0.0) + (a.hi * -1.0).maximum(0.0);
    return {dist.multiply(dist), p.maximum(q)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
