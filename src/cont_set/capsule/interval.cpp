// interval - the smallest interval that contains a capsule
//
// The interval is c +- (|g| + r) elementwise. The empty capsule gives the empty interval; a batch
// with an empty member is refused.
//
// Syntax:
//           Interval I = C.interval();
//
// Inputs:
//           C - a capsule of dimension n
//
// Outputs:
//           I - the interval [c - (|g| + r), c + (|g| + r)] (..., n)
//
// See also: center, Zonotope::interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Capsule::interval_impl() const {
    // 1. an empty member gives the empty interval
    if (empty_.any()) {
        if (cc().ndim() != 2) {
            CORA_FAIL(Error::not_supported, "interval: the interval enclosure of a batch with an "
                                            "empty capsule is not supported");
        }
        return Interval::empty(dim());
    }
    // 2. the range of each coordinate: c_i +- (|g_i| + r)
    const Tensor reach = gc().abs().add(rc());
    // 3. interval
    return {cc().subtract(reach).squeeze(-1), cc().add(reach).squeeze(-1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
