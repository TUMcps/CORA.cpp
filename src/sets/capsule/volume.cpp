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

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "sets/capsule/private/priv.h"

#include <cstdint>
#include <numbers>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The volume of the unit ball of n dimensions: 1 for n = 0 and 2 for n = 1, times 2 pi / k for
/// every second dimension k above.
double aux_unit_ball(int64_t n) {
    double volume = n % 2 == 0 ? 1.0 : 2.0;
    for (int64_t k = n % 2 + 2; k <= n; k += 2) {
        volume *= 2.0 * std::numbers::pi / static_cast<double>(k);
    }
    return volume;
}

/// r^k, one factor at a time.
Tensor aux_power(const Tensor &r, int64_t k) {
    Tensor power = r.ones_like();
    for (int64_t i = 0; i < k; ++i) {
        power = power.multiply(r);
    }
    return power;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Capsule::volume() const {
    // check inputs
    InputChecks checks;

    // 1. radius
    const Tensor r = rc();
    // 2. r^(n-1)
    const Tensor lower = aux_power(r, dim() - 1);
    // 3. a ball at each end, and a cylinder between them
    const Tensor ball = lower.multiply(r) * aux_unit_ball(dim()),
                 cylinder = (lower * aux_unit_ball(dim() - 1)).multiply(priv_norm(gc()) * 2.0);
    // 4. the empty capsule has no volume
    return Tensor::where(priv_empty_mask(*this), r.zeros_like(), ball.add(cylinder))
        .squeeze(-1)
        .squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
