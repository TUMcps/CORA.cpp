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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

double EmptySet::volume() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return 0.0;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
