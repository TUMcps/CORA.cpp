// interval - the smallest interval that contains an ellipsoid
//
// The interval is [q - r, q + r] with r_i = sqrt(Q_ii), the support function along the unit
// vectors. The empty ellipsoid gives the empty interval. An ellipsoid with Q within the machine
// epsilon of zero is not taken for a point with r = 0 (docs/cora-differences.md).
//
// Syntax:
//           I = E.interval();
//
// Inputs:
//           E - ellipsoid of dimension n
//
// Outputs:
//           I - the interval (batch..., n)
//
// See also: center, Zonotope::interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Ellipsoid::interval_impl() const {
    // 1. empty
    if (priv_is_empty(*this)) {
        return Interval::empty(dim());
    }
    // 2. the radii
    const Tensor radius = Q_.diagonal().sqrt().squeeze(-1);
    // 3. the interval
    return {q_ - radius, radius + q_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
