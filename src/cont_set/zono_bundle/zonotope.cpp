// zonotope - a zonotope that contains a zonotope bundle
//
// The member of least volume, the volume being the product over the rows of the sum of |G| along
// the row (the volume of the interval enclosure of the member). The first such member wins a tie.
//
// Syntax:
//           Z = bundle.zonotope();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//
// Outputs:
//           Z - a member of the bundle, so a superset of the intersection
//
// See also: interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@zonoBundle/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/settings.h"

#include <cstddef>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope ZonoBundle::zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_batch(Z_.front().center().expand_dims(-1), "zonotope");
    }

    // 1. the member of the least volume: its index is a host decision, the member is unchanged
    std::size_t best = 0;
    // 2. the least volume so far
    double least = 0.0;
    // 3. the volume of each member
    for (std::size_t i = 0; i < Z_.size(); ++i) {
        const double volume = Z_[i].generators().matrix_transpose().abs_sum().prod(-2, true).item();
        if (i == 0 || volume < least) {
            best = i;
            least = volume;
        }
    }
    // 4. the member of the least volume
    return Z_[best];
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
