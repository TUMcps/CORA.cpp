// poly_zonotope - the polynomial zonotope of a constrained zonotope
//
// The polytope of the constrained zonotope (polytope), then the hull of its vertices
// (Polytope::poly_zonotope). The vertices are computed and carry their roundoff. Not a batch.
//
// Syntax:
//           PolyZonotope pZ = cz.poly_zonotope();
//
// Inputs:
//           cz - a constrained zonotope of dimension n, not a batch
//
// Outputs:
//           pZ - the same set, up to the roundoff of the vertices; an empty set is Error::empty_set
//
// Guarantee: exact
//
// See also: polytope, Polytope::poly_zonotope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyZonotope ConZonotope::poly_zonotope() const {
    // check inputs
    InputChecks checks;

    // 1. via the vertices of the polytope
    return polytope().poly_zonotope();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
