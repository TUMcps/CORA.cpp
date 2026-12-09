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
// See also: con_zonotope, ConZonotope::unite, ConZonotope::zono_bundle

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::unite are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S) {
    // the union is taken on the constrained zonotopes and converted back
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "unite: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of ZonoBundle::unite are wrong.
void aux_check_inputs(const ZonoBundle &self, const Zonotope &Z) {
    if (!(Z.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "unite: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z.dim()));
    }
}

/// Raises if the inputs of ZonoBundle::unite are wrong.
void aux_check_inputs(const ZonoBundle &self, const Interval &I) {
    if (!(I.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "unite: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I.dim()));
    }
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
    return con_zonotope().unite(S.con_zonotope()).zono_bundle();
}

ZonoBundle ZonoBundle::unite(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z);
    }

    // 1. a zonotope is its constrained zonotope without constraints
    return con_zonotope().unite(Z).zono_bundle();
}

ZonoBundle ZonoBundle::unite(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. the interval is a zonotope as well
    return con_zonotope().unite(I).zono_bundle();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
