// center - the center of an ellipsoid
//
// The center is the stored center q, a point of the ellipsoid. The empty ellipsoid has no center,
// the result is NaN.
//
// Syntax:
//           c = E.center();
//
// Inputs:
//           E - ellipsoid of dimension n
//
// Outputs:
//           c - the center (batch..., n)
//
// See also: interval, ContSet::center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/tensor/tensor.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::center_impl() const {
    // 1. empty: no center
    if (priv_is_empty(*this)) {
        return q_.full_like(q_.shape(), std::numeric_limits<double>::quiet_NaN());
    }
    // 2. the center
    return q_;
}


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
