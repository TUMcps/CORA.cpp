// is_intersecting - whether a constrained polynomial zonotope may meet a polytope
//
// The constraint is dropped and the polynomial zonotope tested (PolyZonotope::is_intersecting): the
// answer false proves that the sets are disjoint, true says nothing. An interval is the polytope of
// its bounded sides. CORA answers 'exact' questions of this pair with an error.
//
// Syntax:
//           bool res = cPZ.is_intersecting(P);
//           bool res = cPZ.is_intersecting(P, tol);
//           bool res = cPZ.is_intersecting(I, tol);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           P - a polytope of dimension n
//           I - an interval of dimension n, not empty
//           tol - widens the equalities of P (optional, default: 0)
//
// Outputs:
//           res - false if the sets are proven disjoint, else true
//
// See also: PolyZonotope::is_intersecting

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::is_intersecting(const Polytope &P, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. without the constraint
    return poly_zonotope().is_intersecting(P, tol);
}

bool ConPolyZono::is_intersecting(const Interval &I, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. the interval as a polytope
    return is_intersecting(Polytope(I), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
