// con_poly_zono - a zonotope bundle as a constrained polynomial zonotope
//
// The constrained polynomial zonotope of the constrained zonotope of the bundle (the members
// intersected in order); exact.
//
// Syntax:
//           ConPolyZono cPZ = zB.con_poly_zono();
//
// Inputs:
//           zB - a zonotope bundle
//
// Outputs:
//           cPZ - the same set
//
// Guarantee: exact
//
// See also: con_zonotope, ConPolyZono

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/settings.h"
#include "cora/sets/zono_bundle/zono_bundle.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConPolyZono ZonoBundle::con_poly_zono() const {
    // check inputs
    InputChecks checks;

    // 1. through the constrained zonotope
    return ConPolyZono(con_zonotope());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
