// conversions - the constructors of Polytope that only forward to another set class
//
// See also: polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cmath>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope::Polytope(const Zonotope &Z) : Polytope(Z.polytope()) {}

Polytope::Polytope(const ConZonotope &cz) : Polytope(cz.polytope()) {}

Polytope::Polytope(const ZonoBundle &bundle) : Polytope(bundle.polytope()) {}

Polytope::Polytope(const Capsule &C, const std::string &method) : Polytope(C.polytope(method)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
