// conversions - the constructors of ConZonotope that only forward to another set class
//
// See also: con_zonotope

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA.cpp only: the converting constructors only forward to the other set class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

ConZonotope::ConZonotope(const Interval &I) : ConZonotope(I.zonotope()) {}

ConZonotope::ConZonotope(const Polytope &P, const std::string &method,
                         const std::optional<Interval> &box)
    : ConZonotope(P.con_zonotope(method, box)) {}

ConZonotope::ConZonotope(const ZonoBundle &bundle) : ConZonotope(bundle.con_zonotope()) {}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
