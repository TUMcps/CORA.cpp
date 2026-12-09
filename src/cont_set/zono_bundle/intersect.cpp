// intersect - the intersection of a zonotope bundle with a bundle, a zonotope or an interval
//
// Exact: the result lists the members of both, which is what a bundle denotes. An interval joins as
// its zonotope.
//
// Syntax:
//           R = bundle.intersect(S);
//           R = bundle.intersect(Z);
//           R = bundle.intersect(I);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           S - a zonotope bundle of dimension n
//           Z - a zonotope of dimension n
//           I - an interval of dimension n, not empty (Error::not_supported)
//
// Outputs:
//           R - the bundle of the members of bundle and of the other set; Error::dimension_mismatch
//             if the dimensions or batch shapes differ
//
// See also: con_zonotope, Zonotope::intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The members of bundle followed by the zonotopes `more`.
ZonoBundle aux_appended(const ZonoBundle &bundle, const std::vector<Zonotope> &more) {
    std::vector<Zonotope> members = bundle.zonotopes();
    members.insert(members.end(), more.begin(), more.end());
    return ZonoBundle(std::move(members));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::intersect are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S) {
    priv_check_operand(self, S.dim(), (S.zonotopes().front()).center().expand_dims(-1),
                       "intersect");
}

/// Raises if the inputs of ZonoBundle::intersect are wrong.
void aux_check_inputs(const ZonoBundle &self, const Interval &I) {
    priv_check_operand(self, I.dim(), I.inf().expand_dims(-1), "intersect");
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::not_supported,
                  std::string("intersect: the empty interval has no zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::intersect(const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the members of both bundles
    return aux_appended(*this, S.zonotopes());
}

// a zonotope or an interval joins the bundle as one more member
ZonoBundle ZonoBundle::intersect(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_operand(*this, Z.dim(), Z.center().expand_dims(-1), "intersect");
    }

    // 1. the zonotope joins the bundle
    return aux_appended(*this, {Z});
}

ZonoBundle ZonoBundle::intersect(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. the interval joins the bundle as a zonotope
    return aux_appended(*this, {I.zonotope()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
