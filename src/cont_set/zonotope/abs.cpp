// abs - the entrywise absolute value of the center and the generators
//
// The result is not the image of Z under abs, but it contains |x| for every x in Z.
//
// Syntax:
//           Zres = Z.abs();
//
// Inputs:
//           Z - a zonotope with center c (batch..., elem...) and generators G (batch..., h,
//             elem...)
//
// Outputs:
//           Zres - the zonotope with center |c| and generators |G| (batch..., h, elem...)
//
// See also: interval, interval

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/abs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::abs() const {
    // check inputs
    InputChecks checks;

    // 1. zonotope: entrywise absolute values
    return {c_.abs(), G_.abs(), elem_rank_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
