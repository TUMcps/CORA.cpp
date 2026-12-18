// volume - the volume of a zonotope bundle
//
// The volume of the polytope of the bundle (the intersection of the members), Inf if it is
// unbounded, 0 if it is empty or flat.
//
// Syntax:
//           double v = zB.volume();
//
// Inputs:
//           zB - a zonotope bundle
//
// Outputs:
//           v - the volume
//
// Guarantee: exact
//
// See also: polytope, Polytope::volume

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double ZonoBundle::volume() const {
    // check inputs
    InputChecks checks;

    // 1. the polytope of the bundle, and its volume
    return polytope().volume();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
