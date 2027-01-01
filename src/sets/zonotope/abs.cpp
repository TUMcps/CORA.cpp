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
// See also: box, interval

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/abs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::abs() const {
    // check inputs
    InputChecks checks;

    // 1. zonotope: entrywise absolute values
    return with_shape_of(priv_untied({elem_rank_, c_.abs(), G_.abs()}, has_ids()), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
