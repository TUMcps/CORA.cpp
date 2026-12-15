// con_poly_zono - the constrained polynomial zonotope of a polynomial zonotope
//
// The set keeps its center, its generators, its exponents and its identifiers; the factors get no
// constraint, so the two sets are the same.
//
// Syntax:
//           ConPolyZono cPZ = pZ.con_poly_zono();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of pZ, without constraint rows
//
// Guarantee: exact
//
// See also: ConPolyZono::ConPolyZono, Zonotope::con_poly_zono

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConPolyZono PolyZonotope::con_poly_zono() const {
    // check inputs
    InputChecks checks;

    // 1. the set with no constraint on its factors
    return {*this, PolyLevelSet::none(c_, num_factors())};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
