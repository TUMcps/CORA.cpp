// intersect - the intersection of a zonotope bundle with a set, as CORA's zonoBundle.and_
//
// Exact: the result lists the members of both, which is what a bundle denotes.
//
// Syntax:
//           ZonoBundle R = bundle.intersect(S);
//
// Inputs:
//           S - a bundle, a zonotope or a nonempty box of the same dimension and batch shape
//
// Outputs:
//           R - the bundle of the members of bundle and of S (a box as its zonotope)
//
// See also: con_zonotope, Zonotope::intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The members of bundle followed by the zonotopes `more`.
ZonoBundle aux_appended(const ZonoBundle &bundle, const std::vector<Zonotope> &more) {
    std::vector<Zonotope> members = bundle.zonotopes();
    members.insert(members.end(), more.begin(), more.end());
    return ZonoBundle(std::move(members));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::intersect(const ZonoBundle &S) const {
    detail::InputChecks checks; // ---
    if (checks.on())
        priv_check_operand(*this, S.dim(), (S.zonotopes().front()).center().expand_dims(-1),
                           "intersect");
    // end of input checks ---

    return aux_appended(*this, S.zonotopes());
}

// a zonotope or a box joins the bundle as one more member
ZonoBundle ZonoBundle::intersect(const Zonotope &Z) const {
    detail::InputChecks checks; // ---
    if (checks.on()) priv_check_operand(*this, Z.dim(), Z.center().expand_dims(-1), "intersect");
    // end of input checks ---

    return aux_appended(*this, {Z});
}

ZonoBundle ZonoBundle::intersect(const Interval &I) const {
    detail::InputChecks checks; // ---
    if (checks.on()) priv_check_operand(*this, I.dim(), I.inf().expand_dims(-1), "intersect");
    CORA_CHECK(!I.is_empty(), Error::not_supported,
               [] { return std::string("intersect: the empty box has no zonotope"); });
    // end of input checks ---

    // the box joins the bundle as a zonotope
    return aux_appended(*this, {I.zonotope()});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
