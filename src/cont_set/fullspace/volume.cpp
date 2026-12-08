// volume - the volume of the whole space
//
// The Lebesgue measure of R^n is Inf; in R^0 the result is NaN.
//
// Syntax:
//           v = F.volume();
//
// Inputs:
//           F - the whole space of dimension n
//
// Outputs:
//           v - Inf, or NaN for n = 0
//
// See also: ball_radius, EmptySet::volume

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double Fullspace::volume() const {
    // check inputs
    InputChecks checks;

    // 1. infinite volume
    return n_ == 0 ? std::numeric_limits<double>::quiet_NaN()
                   : std::numeric_limits<double>::infinity();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
