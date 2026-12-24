// con_poly_zono - the constrained polynomial zonotope of a bounded polytope
//
// The constrained zonotope of the polytope ("exact:supportFunc": the interval around the set and
// one slack factor per row), every generator on a factor of its own.
//
// Syntax:
//           ConPolyZono cPZ = P.con_poly_zono();
//
// Inputs:
//           P - a bounded polytope of dimension n, not a batch (a vertex form is turned into rows)
//
// Outputs:
//           cPZ - the same set; an unbounded polytope is Error::special_error
//
// Guarantee: exact
//
// See also: con_zonotope, ConZonotope::con_poly_zono

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polytope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConPolyZono Polytope::con_poly_zono() const {
    // check inputs
    InputChecks checks;

    // 1. via the constrained zonotope
    return con_zonotope().con_poly_zono();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
