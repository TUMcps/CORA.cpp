// conversions - the constructors of a zonotope from another set
//
// Each forwards to the member of the other set that computes the zonotope.
//
// Syntax:
//           Zonotope Z(I);
//           Zonotope Z(C);
//           Zonotope Z(cZ);
//           Zonotope Z(cZ, method);
//           Zonotope Z(E);
//           Zonotope Z(E, method);
//           Zonotope Z(P);
//           Zonotope Z(P, method);
//           Zonotope Z(bundle);
//           Zonotope Z(poly);
//
// Inputs:
//           I - an interval of dimension n
//           C - a capsule of dimension n
//           cZ - a constrained zonotope of dimension n
//           E - an ellipsoid of dimension n
//           P - a polytope of dimension n
//           bundle - a zonotope bundle of dimension n
//           poly - a polynomial zonotope of dimension n
//           method - how the zonotope is found, by the set:
//             "nullSpace" (default)   cZ: through the null space of the constraints
//             "reduce"                cZ: with fewer generators, the constraints dropped
//             "outer:box" (default)   E: the interval enclosure of the ellipsoid
//             "inner:box"             E: the interval inside the ellipsoid
//             "outer" (default)       P: a zonotope that contains the polytope
//             "inner"                 P: Error::not_supported
//             "exact"                 P: Error::not_supported
//
// Outputs:
//           Z - the zonotope: exact for an interval, otherwise a zonotope that contains the set or,
//             for "inner:box", lies in it
//
// See also: zonotope, Interval::zonotope, Capsule::zonotope

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope::Zonotope(const Interval &I) : Zonotope(I.zonotope()) {}

Zonotope::Zonotope(const Capsule &C) : Zonotope(C.zonotope()) {}

Zonotope::Zonotope(const ConZonotope &cz, const std::string &method)
    : Zonotope(cz.zonotope(method)) {}

Zonotope::Zonotope(const Ellipsoid &E, const std::string &method) : Zonotope(E.zonotope(method)) {}

Zonotope::Zonotope(const Polytope &P, const std::string &method) : Zonotope(P.zonotope(method)) {}

Zonotope::Zonotope(const ZonoBundle &bundle) : Zonotope(bundle.zonotope()) {}

Zonotope::Zonotope(const PolyZonotope &poly) : Zonotope(poly.zonotope()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
