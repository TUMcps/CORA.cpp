// unite - an enclosure of the union of a zonotope bundle with a set
//
// The constrained zonotope of the bundle is united with the set (ConZonotope::unite) and the result
// is converted back to a bundle. Not a batch.
//
// Syntax:
//           R = bundle.unite(S);
//           R = bundle.unite(Z);
//           R = bundle.unite(I);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           S - a zonotope bundle of dimension n
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//
// Outputs:
//           R - a bundle that contains both sets; Error::dimension_mismatch if the dimensions
//             differ
//
// Guarantee: outer
//
// See also: con_zonotope, ConZonotope::unite, ConZonotope::zono_bundle

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::unite are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S) {
    // the union is taken on the constrained zonotopes and converted back
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of ZonoBundle::unite are wrong.
void aux_check_inputs(const ZonoBundle &self, const Zonotope &Z) {
    if (!(Z.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z.dim()));
    }
}

/// Raises if the inputs of ZonoBundle::unite are wrong.
void aux_check_inputs(const ZonoBundle &self, const Interval &I) {
    if (!(I.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I.dim()));
    }
}


/// The bundle of the union of B and the set S, whose members are those of a bundle: while the
/// programs are checked, a zonotope that is proved to hold the intersections of the members.
ZonoBundle aux_unite(const ZonoBundle &B, const ConZonotope &S,
                     const std::vector<Zonotope> &members) {
    const ConZonotope cz = B.con_zonotope(), R = cz.unite(S);
    if (!linprog_checked()) {
        return R.zono_bundle();
    }
    const std::vector<HeldSet> held{HeldSet{priv_host_con_zonotope(cz), B.zonotopes()},
                                    HeldSet{priv_host_con_zonotope(S), members}};
    return ZonoBundle::from(priv_proved_to_hold(Zonotope(R.c(), R.generators()), held));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::unite(const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the union of the intersections, as constrained zonotopes
    return aux_unite(*this, S.con_zonotope(), S.zonotopes());
}

ZonoBundle ZonoBundle::unite(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z);
    }

    // 1. a zonotope is its constrained zonotope without constraints
    return aux_unite(*this, ConZonotope(Z), {Z});
}

ZonoBundle ZonoBundle::unite(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. the interval is a zonotope as well
    return aux_unite(*this, ConZonotope(I), {I.zonotope()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
