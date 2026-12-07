// volume - the volume of a capsule
//
// The volume is that of a ball of radius r plus a cylinder of length 2 |g| over the (n-1)-ball of
// radius r. The empty capsule has volume 0.
//
// Syntax:
//           vol = C.volume();
//
// Inputs:
//           C - a capsule of dimension n
//
// Outputs:
//           vol - the volume (...)
//
// See also: ball_radius

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <numbers>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Capsule::volume() const {
    // check inputs
    InputChecks checks;

    // 1. dimension
    const double n = static_cast<double>(dim());
    // 2. volume of the unit ball of n dimensions
    const double unit = std::pow(std::numbers::pi, n / 2) / std::tgamma(n / 2 + 1);
    // 3. volume of the unit ball of n - 1 dimensions
    const double unit_less = std::pow(std::numbers::pi, (n - 1) / 2) / std::tgamma((n - 1) / 2 + 1);
    // 4. radius
    const Tensor r = rc();
    // 5. a ball at each end, and a cylinder between them
    const Tensor ball = r.pow(n) * unit,
                 cylinder = (r.pow(n - 1) * unit_less).multiply(priv_norm(gc()) * 2.0);
    // 6. the empty capsule has no volume
    return Tensor::where(priv_empty_mask(*this), r.zeros_like(), ball.add(cylinder))
        .squeeze(-1)
        .squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
