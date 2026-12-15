// conversions - the constructors of a polynomial zonotope from another set
//
// The zonotope, the interval and a list of Taylor models forward to the member that computes the
// polynomial zonotope, Z.poly_zonotope(), I.zonotope() and Taylm::poly_zonotope(T). The other sets
// are refused (Error::not_supported): their conversion needs the vertices of the set or a Taylor
// model.
//
// Syntax:
//           PolyZonotope pZ(Z);
//           PolyZonotope pZ(I);
//           PolyZonotope pZ(cz);
//           PolyZonotope pZ(C);
//           PolyZonotope pZ(ell);
//           PolyZonotope pZ(P);
//           PolyZonotope pZ(bundle);
//           PolyZonotope pZ(T);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n, not empty and not an interval matrix
//           cz - a constrained zonotope of dimension n: Error::not_supported
//           C - a capsule of dimension n: Error::not_supported
//           ell - an ellipsoid of dimension n: Error::not_supported
//           P - a polytope of dimension n: Error::not_supported
//           bundle - a zonotope bundle of dimension n: Error::not_supported
//           T - the Taylor models of the n coordinates, a list (Error::wrong_value if empty)
//
// Outputs:
//           pZ - the polynomial zonotope of Z or I, with dependent generators only: E = I and new
//             identifiers (fresh_ids); the one of T (Taylm::poly_zonotope)
//
// See also: poly_zonotope, Zonotope::poly_zonotope, Interval::zonotope, Taylm::poly_zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// the zonotope and the interval forward to the members that compute the set
PolyZonotope::PolyZonotope(const Zonotope &Z) : PolyZonotope(Z.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const Interval &I) : PolyZonotope(I.zonotope()) {}

PolyZonotope::PolyZonotope(const std::vector<Taylm> &T) : PolyZonotope(Taylm::poly_zonotope(T)) {}

// the other sets are refused: their conversion needs the vertices or a Taylor model
PolyZonotope::PolyZonotope(const ConZonotope &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "the conversion of a ConZonotope goes through the vertices of the polytope "
          "(contSet/@conZonotope/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const Capsule &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "the conversion of a Capsule parametrizes the capsule by "
          "Taylor models (contSet/@capsule/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const Ellipsoid &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "the conversion of an Ellipsoid parametrizes the ellipsoid by Taylor models "
          "(contSet/@ellipsoid/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const Polytope &)
    : PolyZonotope(
          detail::refuse_conversion<PolyZonotope>("the conversion of a Polytope goes through the "
                                                  "vertices (contSet/@polytope/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const ZonoBundle &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "the conversion of a ZonoBundle goes through the vertices of the polytope "
          "(contSet/@zonoBundle/polyZonotope.m)")) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
