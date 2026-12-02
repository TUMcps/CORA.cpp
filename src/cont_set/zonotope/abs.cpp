// abs - the entrywise absolute value of center and generators, as CORA's zonotope.abs
//
// The result is not the image of Z under abs, but it bounds |x| for every x in Z.
//
// Syntax:
//           Zres = Z.abs();
//
// Inputs:
//           -
//
// Outputs:
//           Zres - the zonotope (|c|, |G|), which holds the corner |c| + sum_j |G_j|
//
// See also: box, interval

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/abs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::abs() const {
    // check inputs
    InputChecks checks;

    // 1. zonotope: entrywise absolute values
    return {c_.abs(), G_.abs(), elem_rank_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
