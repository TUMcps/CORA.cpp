// conversions - the constructors of a constrained polynomial zonotope from another set
//
// A zonotope, a polynomial zonotope, a constrained zonotope, an ellipsoid, an interval and a list
// of Taylor models forward to the member that computes the set.
//
// Syntax:
//           ConPolyZono cPZ(Z);
//           ConPolyZono cPZ(poly);
//           ConPolyZono cPZ(cz);
//           ConPolyZono cPZ(E);
//           ConPolyZono cPZ(I);
//           ConPolyZono cPZ(T);
//           ConPolyZono X(S);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           poly - a polynomial zonotope of dimension n
//           cz - a constrained zonotope of dimension n, not a batch
//           E - an ellipsoid of dimension n, not a batch
//           I - an interval of dimension n, not empty and not an interval matrix
//           T - the Taylor models of the n coordinates, a list (Error::wrong_value if empty)
//           S - a spectrahedral shadow of dimension n: the set of S.zonotope(), which holds it
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of the set: its generators dependent on the
//             identity exponents for Z, cz and I, the rows A x = b of cz on the identity monomials,
//             no constraint for Z, poly, I and T
//
// See also: con_poly_zono, PolyZonotope::con_poly_zono, Taylm::con_poly_zono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConPolyZono::ConPolyZono(const Zonotope &Z) : ConPolyZono(Z.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const PolyZonotope &poly) : ConPolyZono(poly.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const ConZonotope &cz) : ConPolyZono(cz.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const Polytope &P) : ConPolyZono(P.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const Capsule &C) : ConPolyZono(C.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const Ellipsoid &E) : ConPolyZono(E.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const Interval &I) : ConPolyZono(I.con_poly_zono()) {}

ConPolyZono::ConPolyZono(const std::vector<Taylm> &T) : ConPolyZono(Taylm::con_poly_zono(T)) {}

ConPolyZono::ConPolyZono(const SpectraShadow &S) : ConPolyZono(S.zonotope()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
