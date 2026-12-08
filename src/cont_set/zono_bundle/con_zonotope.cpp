// con_zonotope - the constrained zonotope of a zonotope bundle, as CORA's zonoBundle.conZonotope
//
// Syntax:
//           ConZonotope cz = bundle.con_zonotope();
//
// Inputs:
//           -
//
// Outputs:
//           cz - the first member intersected exactly with the others in order
//             (ConZonotope::intersect)
//
// See also: ConZonotope::intersect, interval

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/settings.h"

#include <cstddef>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConZonotope ZonoBundle::con_zonotope() const {
    // check inputs
    InputChecks checks;

    // 1. start with the first member
    ConZonotope cz(Z_.front());
    // 2. intersect with each further member
    for (std::size_t i = 1; i < Z_.size(); ++i) {
        cz = cz.intersect(Z_[i]);
    }
    // 3. the intersection as a constrained zonotope
    return cz;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
