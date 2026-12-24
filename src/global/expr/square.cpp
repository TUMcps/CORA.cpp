// square - the square of a range
//
// The least square is that of the distance of the range to 0, so a range that holds 0 squares to
// [0, ...], not to [-..., ...]; the greatest is the larger of the squares of the bounds.
//
// Syntax:
//           S = square(a);
//
// Inputs:
//           a - a range [lo, hi] (...) of tensors
//
// Outputs:
//           S - the range of the squares (...), the shape of a
//
// See also: pow, operators

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORA.cpp: coracpp/expr/range_arithmetic

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>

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
