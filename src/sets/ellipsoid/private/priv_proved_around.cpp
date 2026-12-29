// priv_proved_around - an ellipsoid that is proved to hold what it was computed around
//
// The programs and the scaling behind an outer ellipsoid round, so a set may stand out of it by a
// few units in the last place. While the programs are checked the shape matrix grows by 2^-40,
// 2^-30 or 2^-20 of itself, until the check, which is exact, holds.
//
// Syntax:
//           Ellipsoid R = priv_proved_around(E, holds);
//
// Inputs:
//           E - a single ellipsoid
//           holds - whether an ellipsoid with an interior is proved to hold the sets
//
// Outputs:
//           R - the ellipsoid
//
// See also: Ellipsoid::unite, Zonotope::ellipsoid

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA does not check the result

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <functional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_proved_around(const Ellipsoid &E,
                             const std::function<bool(const Ellipsoid &)> &holds) {
    // 1. only while the programs are checked, and with an interior
    if (!linprog_checked() || !priv_is_full_dim_tolerance(E, E.tol())) {
        return E;
    }
    // 2. as it is, or grown
    for (const double growth : {0.0, 0x1p-40, 0x1p-30, 0x1p-20}) {
        const Ellipsoid R = growth > 0 ? Ellipsoid(E.q(), E.Q() * (1.0 + growth), E.tol()) : E;
        if (holds(R)) {
            return R;
        }
    }
    // 3. no proof
    CORA_FAIL(Error::solver_issue, "the ellipsoid is not proved to hold the sets");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
