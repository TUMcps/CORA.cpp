// ball_radius - the radius of the ball around the center that holds an ellipsoid
//
// The largest semi-axis: the root of the largest eigenvalue of Q, as Interval::ball_radius and
// Zonotope::ball_radius are the radius of their enclosing ball (#163).
//
// this ball's.
//
// Syntax:
//           r = E.ball_radius();
//
// Inputs:
//           -
//
// Outputs:
//           r - the radius (...); 0 for the empty ellipsoid
//
// See also: semi_axes, Interval::ball_radius, Zonotope::ball_radius

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's ellipsoid.radius is the semi-axes (semi_axes); the other sets' radius is

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::ball_radius() const {
    // check inputs
    InputChecks checks;

    // 1. batch shape
    const Shape batch(std::vector<int64_t>(q_.shape().begin(), q_.shape().end() - 1));
    // 2. empty: zero
    if (priv_is_empty(*this)) {
        return q_.zeros_like(batch);
    }
    // 3. the eigenvalues ascend, (..., n, 1): the last is the largest
    const Tensor values = Q_.eigh().first;
    // 4. the eigenvalue axis
    const int axis = static_cast<int>(values.ndim()) - 2;
    // 5. the largest semi-axis
    return values.slice(axis, dim() - 1, dim()).maximum(0.0).sqrt().reshape(batch);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
