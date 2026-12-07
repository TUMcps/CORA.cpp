// conversions - the constructors of an ellipsoid from another set
//
// Each forwards to the member of the other set that computes the ellipsoid, except that of a
// polynomial zonotope, which is refused (Error::not_supported): its radius needs a global
// optimization of the support function.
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
//
// Inputs:
//           I - a box of dimension n
//           Z - a zonotope of dimension n, not a batch
//           P - a bounded polytope of dimension n, not a batch
//           C - a capsule of dimension n
//           poly - a polynomial zonotope of dimension n
//           method - which ellipsoid is returned, by the set:
//             "outer" (default)            I, P: an ellipsoid that contains the set; C:
//                                          Error::not_supported
//             "inner"                      I, P, C: Error::not_supported
//             "outer:min-vol"              P: Error::not_supported
//             "outer:norm_bnd" (default)   Z: n G' G, the ellipsoid through the corners
//             "outer:exact"                Z: the same as "outer:norm_bnd"
//             "outer:norm"                 Z: the same as "outer:norm_bnd"
//             "inner:exact"                Z: G' G, the ellipsoid inside the zonotope
//             "inner:norm"                 Z: the same as "inner:exact"
//             "exact" (default)            C: the ball, for a capsule without generator
//
// Outputs:
//           E - the ellipsoid of the set
//
// See also: ellipsoid, Interval::ellipsoid, Zonotope::ellipsoid, Polytope::ellipsoid,
//   Capsule::ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid::Ellipsoid(const Interval &I, const std::string &method)
    : Ellipsoid(I.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const Zonotope &Z, const std::string &method)
    : Ellipsoid(Z.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const PolyZonotope &)
    : Ellipsoid(detail::refuse_conversion<Ellipsoid>(
          "Ellipsoid(PolyZonotope): CORA bounds the radius by a global optimization of the "
          "support function (contSet/@polyZonotope/ellipsoid.m)")) {}

Ellipsoid::Ellipsoid(const Polytope &P, const std::string &method)
    : Ellipsoid(P.ellipsoid(method)) {}

Ellipsoid::Ellipsoid(const Capsule &C, const std::string &method)
    : Ellipsoid(C.ellipsoid(method)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
