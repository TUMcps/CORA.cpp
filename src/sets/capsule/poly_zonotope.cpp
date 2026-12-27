// poly_zonotope - a polynomial zonotope that contains a capsule
//
// The polynomial zonotope of the capsule's interval enclosure, a box. It is coarser than a
// parametrization of the two half balls by Taylor models (docs/cora-differences.md).
//
// Syntax:
//           PolyZonotope pZ = C.poly_zonotope();
//
// Inputs:
//           C - a capsule, not a batch
//
// Outputs:
//           pZ - a polynomial zonotope that contains C
//
// Guarantee: outer
//
// See also: ContSet::interval, PolyZonotope

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyZonotope Capsule::poly_zonotope() const {
    // check inputs
    InputChecks checks;

    // 1. the box of the capsule, as a polynomial zonotope
    return PolyZonotope(interval());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
