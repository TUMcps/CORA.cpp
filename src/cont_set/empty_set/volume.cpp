// volume - the volume of the empty set, as CORA's emptySet.volume_
//
// Syntax:
//           double v = E.volume();
//
// Inputs:
//           -
//
// Outputs:
//           v - 0, the Lebesgue measure of the empty set
//
// See also: radius, Fullspace::volume

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double EmptySet::volume() const {
    // check inputs
    InputChecks checks;

    // 1. zero
    return 0.0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
