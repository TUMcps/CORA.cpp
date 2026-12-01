// conversions - the constructors of Zonotope that only forward to another set class
//
// See also: zonotope

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Zonotope::Zonotope(const Interval &I) : Zonotope(I.zonotope()) {}

Zonotope::Zonotope(const Capsule &C) : Zonotope(C.zonotope()) {}

Zonotope::Zonotope(const ConZonotope &cz, const std::string &method)
    : Zonotope(cz.zonotope(method)) {}

Zonotope::Zonotope(const Ellipsoid &E, const std::string &method) : Zonotope(E.zonotope(method)) {}

Zonotope::Zonotope(const Polytope &P, const std::string &method) : Zonotope(P.zonotope(method)) {}

Zonotope::Zonotope(const ZonoBundle &bundle) : Zonotope(bundle.zonotope()) {}

Zonotope::Zonotope(const PolyZonotope &poly) : Zonotope(poly.zonotope()) {}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
