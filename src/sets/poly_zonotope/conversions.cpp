// conversions - the constructors of a polynomial zonotope from another set
//
// Every constructor forwards to the member that computes the polynomial zonotope:
// Z.poly_zonotope(), I.zonotope(), cz.poly_zonotope(), E.poly_zonotope(), P.poly_zonotope(),
// bundle.poly_zonotope() and Taylm::poly_zonotope(T). A capsule is refused (Error::not_supported):
// its conversion needs a Taylor model.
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
//           cz - a constrained zonotope of dimension n, not a batch
//           C - a capsule of dimension n: Error::not_supported
//           ell - an ellipsoid of dimension n, not a batch
//           P - a bounded polytope of dimension n, not a batch
//           bundle - a zonotope bundle of dimension n, not a batch
//           T - the Taylor models of the n coordinates, a list (Error::wrong_value if empty)
//
// Outputs:
//           pZ - the polynomial zonotope of the set, with dependent generators only: E = I and new
//             identifiers (fresh_ids) for Z and I; else that of the member function named above
//
// See also: poly_zonotope, Zonotope::poly_zonotope, Interval::zonotope, Taylm::poly_zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   24-December-2026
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

PolyZonotope::PolyZonotope(const ConZonotope &cz) : PolyZonotope(cz.poly_zonotope()) {}

// a capsule is refused: its conversion needs a Taylor model
PolyZonotope::PolyZonotope(const Capsule &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "the conversion of a Capsule parametrizes the capsule by "
          "Taylor models (contSet/@capsule/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const Ellipsoid &E) : PolyZonotope(E.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const Polytope &P) : PolyZonotope(P.poly_zonotope()) {}

PolyZonotope::PolyZonotope(const ZonoBundle &bundle) : PolyZonotope(bundle.poly_zonotope()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
