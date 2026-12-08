// conversions - the constructors of a zonotope bundle from another set
//
// Each forwards to the member of the other set that computes the bundle.
//
// Syntax:
//           ZonoBundle bundle(cz);
//           ZonoBundle bundle(P);
//
// Inputs:
//           cz - a constrained zonotope of dimension n
//           P - a bounded polytope of dimension n
//
// Outputs:
//           bundle - the zonotope bundle of the set, the same set
//
// See also: zono_bundle, ConZonotope::zono_bundle, Polytope::zono_bundle

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ZonoBundle::ZonoBundle(const ConZonotope &cz) : ZonoBundle(cz.zono_bundle()) {}

ZonoBundle::ZonoBundle(const Polytope &P) : ZonoBundle(P.zono_bundle()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
