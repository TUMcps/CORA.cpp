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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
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

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Range square(const Range &a) {
    // 1. the squares of both ends
    const Tensor p = a.lo.multiply(a.lo), q = a.hi.multiply(a.hi);
    // 2. the distance of the range to 0, the root of the least square
    const Tensor dist = a.lo.maximum(0.0) + (a.hi * -1.0).maximum(0.0);
    // 3. the least and the greatest square
    return {dist.multiply(dist), p.maximum(q)};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
