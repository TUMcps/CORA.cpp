// zonotope - a zonotope that contains a constrained polynomial zonotope
//
// The center and the generators of both blocks, side by side: the exponents and the constraint
// are dropped, so the zonotope contains the set.
//
// Syntax:
//           Z = cPZ.zonotope();
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//
// Outputs:
//           Z - the zonotope with the center c and the generators [G; GI] (h + q, n)
//
// See also: interval

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/settings.h"

#include <cmath>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope ConPolyZono::zonotope() const {
    // check inputs
    InputChecks checks;

    // 1. the zonotope of both blocks of generators
    return {c(), Tensor::concat({generators(), independent_generators()}, 0)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
