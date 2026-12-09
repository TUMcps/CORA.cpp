// conversions - the constructors of a constrained polynomial zonotope from another set
//
// A zonotope, a constrained zonotope and an interval forward to the member that computes the set. A
// polynomial zonotope is the set without a constraint.
//
// Syntax:
//           ConPolyZono cPZ(Z);
//           ConPolyZono cPZ(poly);
//           ConPolyZono cPZ(cz);
//           ConPolyZono cPZ(I);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           poly - a polynomial zonotope of dimension n
//           cz - a constrained zonotope of dimension n, not a batch
//           I - an interval of dimension n, not empty and not an interval matrix
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of the set: its generators dependent on the
//             identity exponents for Z, cz and I, the rows A x = b of cz on the identity monomials,
//             no constraint for Z, poly and I
//
// See also: con_poly_zono, Zonotope::con_poly_zono, ConZonotope::con_poly_zono,
//           Interval::con_poly_zono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConPolyZono::ConPolyZono(const Zonotope &Z) : ConPolyZono(Z.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const PolyZonotope &poly)
    : ConPolyZono(poly, PolyLevelSet::none(poly.center(), poly.num_factors())) {}

ConPolyZono::ConPolyZono(const ConZonotope &cz) : ConPolyZono(cz.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const Interval &I) : ConPolyZono(I.con_poly_zono()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
