// interval - the smallest box that contains an ellipsoid, as CORA's ellipsoid.interval
//
// The empty ellipsoid gives the empty box. CORA takes an ellipsoid with Q within eps of zero for
// a point and gives r = 0 (docs/cora-differences.md).
//
// Syntax:
//           Interval I = E.interval();
//
// Inputs:
//           -
//
// Outputs:
//           I - [q - r, q + r] with r_i = sqrt(Q_ii), the support function along the unit vectors
//
// See also: center, Zonotope::interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Ellipsoid::interval_impl() const {
    // 1. empty
    if (priv_is_empty(*this)) {
        return Interval::empty(dim());
    }
    // 2. the radii
    const Tensor radius = Q_.diagonal().sqrt().squeeze(-1);
    // 3. the box
    return {q_ - radius, radius + q_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
