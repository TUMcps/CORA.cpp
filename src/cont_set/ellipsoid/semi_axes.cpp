// semi_axes - the semi-axes of an ellipsoid
//
// The lengths are the square roots of the i largest eigenvalues of the shape matrix Q, in
// descending order. The empty ellipsoid has none.
//
// Syntax:
//           r = E.semi_axes();
//           r = E.semi_axes(i);
//
// Inputs:
//           E - ellipsoid of dimension n
//           i - how many axes, from 1 to n; optional, default 1
//
// Outputs:
//           r - the lengths (batch..., i); (0) for the empty ellipsoid
//
// See also: ball_radius, volume, norm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::semi_axes are wrong.
void aux_check_inputs(const Ellipsoid &self, int64_t i) {
    if (!(i >= 1 && i <= self.dim())) {
        CORA_FAIL(Error::wrong_value, "semi_axes: i must be in 1.." + std::to_string(self.dim()) +
                                          ", got " + std::to_string(i));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::semi_axes(int64_t i) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, i);
    }

    // 1. empty: none
    if (priv_is_empty(*this)) {
        return q_.zeros_like({0});
    }
    // 2. the eigenvalues ascend: the last i, reversed (eigh gives them as a column (..., n, 1))
    const Tensor values = Q_.eigh().first;
    // 3. the eigenvalue axis
    const int axis = static_cast<int>(values.ndim()) - 2;
    // 4. the largest semi-axes
    return values.slice(axis, dim() - i, dim()).flip(axis).maximum(0.0).sqrt().squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
