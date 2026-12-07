// conversions - the constructors of ZonoBundle that only forward to another set class
//
// See also: zono_bundle

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ZonoBundle::ZonoBundle(const ConZonotope &cz) : ZonoBundle(cz.zono_bundle()) {}

ZonoBundle::ZonoBundle(const Polytope &P) : ZonoBundle(P.zono_bundle()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
