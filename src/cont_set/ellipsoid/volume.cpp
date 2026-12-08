// volume - the volume of an ellipsoid
//
//                    vol = V_n sqrt(det Q)    with V_n the volume of the unit ball of n dimensions
//
// The empty ellipsoid has volume 0.
//
// Syntax:
//           vol = E.volume();
//
// Inputs:
//           E - ellipsoid of dimension n
//
// Outputs:
//           vol - the volume (batch...)
//
// See also: semi_axes, Capsule::volume
//
// References: none (the one entry of the MATLAB file cannot be confirmed)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::volume() const {
    // check inputs
    InputChecks checks;

    // 1. batch shape
    const Shape batch(std::vector<int64_t>(q_.shape().begin(), q_.shape().end() - 1));
    // 2. empty: zero
    if (priv_is_empty(*this)) {
        return q_.zeros_like(batch);
    }
    // 3. dimension
    const double n = static_cast<double>(dim());
    // 4. the unit ball volume
    const double unit = std::pow(std::numbers::pi, n / 2) / std::tgamma(n / 2 + 1);
    // 5. det Q is the product of the eigenvalues; rounding may leave a tiny negative one
    const Tensor det = Q_.eigh().first.maximum(0.0).prod(static_cast<int>(Q_.ndim()) - 2, true);
    // 6. the volume
    return (det.sqrt() * unit).reshape(batch);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
