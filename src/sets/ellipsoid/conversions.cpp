// conversions - the constructors of an ellipsoid from another set
//
// Each forwards to the member of the other set that computes the ellipsoid.
//
// Syntax:
//           Ellipsoid E(I);
//           Ellipsoid E(I, method);
//           Ellipsoid E(Z);
//           Ellipsoid E(Z, method);
//           Ellipsoid E(P);
//           Ellipsoid E(P, method);
//           Ellipsoid E(C);
//           Ellipsoid E(C, method);
//           Ellipsoid E(poly);
//           Ellipsoid E(poly, method);
//
// Inputs:
//           I - an interval of dimension n
//           Z - a zonotope of dimension n, not a batch
//           P - a bounded polytope of dimension n, not a batch
//           C - a capsule of dimension n
//           poly - a polynomial zonotope of dimension n
//           method - which ellipsoid is returned, by the set:
//             "outer" (default)            I, P: contains the set; C: Error::not_supported
//             "inner"                      I, P, C: Error::not_supported
//             "outer:min-vol"              P: Error::not_supported
//             "outer:norm_bnd" (default)   Z: n G' G through the corners; more: Zonotope::ellipsoid
//             "exact" (default)            C: the ball, for a capsule without generator
//             "bernstein" (default)        poly: PolyZonotope::ellipsoid, which takes "bnb",
//                                          "bnbAdv", "interval" and "split" too
//
// Outputs:
//           E - the ellipsoid of the set
//
// See also: ellipsoid, Interval::ellipsoid, Zonotope::ellipsoid, Polytope::ellipsoid,
//           PolyZonotope::ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid::Ellipsoid(const Interval &I, const std::string &method)
    : Ellipsoid(I.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const Zonotope &Z, const std::string &method)
    : Ellipsoid(Z.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const PolyZonotope &poly, const std::string &method)
    : Ellipsoid(poly.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const Polytope &P, const std::string &method)
    : Ellipsoid(P.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const Capsule &C, const std::string &method)
    : Ellipsoid(C.ellipsoid(method)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
