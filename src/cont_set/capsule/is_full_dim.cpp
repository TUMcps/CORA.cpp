// is_full_dim - whether a capsule has a nonempty interior
//
// The interior is nonempty if r > 0. In one dimension a segment of positive length also has one.
// The empty capsule has none. Of a batch, every member must have one.
//
// Syntax:
//           res = C.is_full_dim();
//           res = C.is_full_dim(tol);
//
// Inputs:
//           C - a capsule of dimension n
//           tol - accepted as for every set, relaxes nothing: the test is exact
//
// Outputs:
//           res - true if r > 0, or if the dimension is 1 and g != 0
//
// See also: is_bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Capsule::is_full_dim_impl(Tol) const {
    // 1. a ball has positive radius
    const Tensor zero = rc().zeros_like(), present = 1.0 - priv_empty_mask(*this);
    // 2. the capsules with positive radius
    const Tensor ball = rc().greater(zero).multiply(present);
    // 3. in higher dimension the radius decides
    if (dim() != 1) {
        return priv_all(ball);
    }
    // 4. on the line a segment of positive length is an interval
    const Tensor segment = present.multiply(gc().abs().greater(zero));
    // 5. full-dimensional
    return priv_all(ball.maximum(segment));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
