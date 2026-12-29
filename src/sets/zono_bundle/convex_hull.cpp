// convex_hull - the convex hull of a zonotope bundle and a zonotope bundle
//
// The bundle of the convex hull of the two polytopes of the bundles; an empty bundle gives the
// other. The hull is exact as a set; the bundle of the polytope has the zonotopes of its facets
// directions, an exact representation (zonotope bundles are convex).
//
// Syntax:
//           ZonoBundle R = zB.convex_hull(S);
//
// Inputs:
//           zB - a zonotope bundle
//           S - a zonotope bundle of the same dimension
//
// Outputs:
//           R - the convex hull
//
// Guarantee: exact
//
// See also: enclose, polytope

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The bundles as sets that another one is to hold.
std::vector<HeldSet> aux_held(const ZonoBundle &B1, const ZonoBundle &B2) {
    return {{priv_host_con_zonotope(B1.con_zonotope()), B1.zonotopes()},
            {priv_host_con_zonotope(B2.con_zonotope()), B2.zonotopes()}};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::convex_hull are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S) {
    if (!(self.dim() == S.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the bundles have dimensions " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::convex_hull(const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. an empty bundle gives the other
    if (representsa("emptySet")) {
        return S;
    }
    // 2. likewise the other
    if (S.representsa("emptySet")) {
        return *this;
    }
    // 3. the hull of the polytopes, as a bundle
    const ZonoBundle B(polytope().convex_hull(S.polytope()));
    // 4. checked: each member is proved to hold both
    return linprog_checked() ? priv_proved_to_hold(B, aux_held(*this, S)) : B;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
