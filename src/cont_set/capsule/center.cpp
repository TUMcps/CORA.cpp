// center - the center of a capsule, as CORA's capsule.center
//
// For the empty capsule NaN, as for the empty box (CORA's has no entries, (n, 0)). A batch gives
// the stored centers.
//
// Syntax:
//           c = C.center();
//
// Inputs:
//           -
//
// Outputs:
//           c - the stored center c (..., n), the middle of the axis
//
// See also: Capsule::c, ContSet::center

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Capsule::center_impl() const {
    // 1. a batch cannot hold members of different shapes
    if (c_.ndim() == 1 && is_empty()) {
        return c_.full_like(c_.shape(), std::numeric_limits<double>::quiet_NaN());
    }
    // 2. center
    return c_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
