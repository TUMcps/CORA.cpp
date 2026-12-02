// plus - the Minkowski sum of a zonotope bundle with a set or a point, as CORA's zonoBundle.plus
//
// A point or a zonotope is added to every member. A bundle S is added member by member: every pair
// (k1 k2 members, the first bundle's index varying slowest), the enclosure of Althoff and Krogh
// (CDC 2011, Prop. 2). CORA adds the box of S to every member, which is coarser
// (docs/cora-differences.md). A box is its zonotope; the empty box makes the sum empty.
//
// Syntax:
//           R = bundle.plus(v);
//           R = bundle.plus(Z);
//           R = bundle.plus(I);
//           R = bundle.plus(S);
//
// Inputs:
//           S - a bundle, a zonotope or a box of the dimension of the bundle
//           v - a point (..., n)
//           Z - a zonotope
//           I - a box (an interval)
//
// Outputs:
//           R - an enclosure of the sum: the intersection of the pairwise sums
//
// See also: linear_map, Zonotope::plus
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every member plus the zonotope Z.
ZonoBundle aux_plus_each(const std::vector<Zonotope> &members, const Zonotope &Z) {
    std::vector<Zonotope> sums;
    sums.reserve(members.size());
    for (const Zonotope &member : members) sums.push_back(member.plus(Z));
    return ZonoBundle(std::move(sums));
}

/// The refusal of the sum with a set of dimension n whose tensors are like `like`, if any.
void aux_check_inputs(const ZonoBundle &bundle, int64_t n, const Tensor &like) {
    priv_check_operand(bundle, n, like, "plus");
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::plus are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S) {
    aux_check_inputs(self, S.dim(), (S.zonotopes().front()).center().expand_dims(-1));
}

/// Raises if the inputs of ZonoBundle::plus are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tensor &v) {
    if (!(is_vector(v, self.dim())))
        CORA_FAIL(Error::dimension_mismatch,
                  "plus: the point must be a vector of " + std::to_string(self.dim()) +
                      " entries, got the shape " + shape_text(v.shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::plus(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, Z.dim(), Z.center().expand_dims(-1));

    return aux_plus_each(Z_, Z);
}

ZonoBundle ZonoBundle::plus(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, I.dim(), I.inf().expand_dims(-1));

    // the empty box has no points to add
    if (I.is_empty()) return empty(dim());
    return aux_plus_each(Z_, I.zonotope());
}

ZonoBundle ZonoBundle::plus(const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, S);

    std::vector<Zonotope> sums;
    sums.reserve(Z_.size() * S.zonotopes().size());
    // the pair (i, j) has the index i k2 + j, as the product of the two index sets
    for (const Zonotope &member : Z_)
        for (const Zonotope &other : S.zonotopes()) sums.push_back(member.plus(other));
    return ZonoBundle(std::move(sums));
}

ZonoBundle ZonoBundle::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, v);

    std::vector<Zonotope> moved;
    moved.reserve(Z_.size());
    for (const Zonotope &Z : Z_) moved.push_back(Z + v);
    return ZonoBundle(std::move(moved));
}

Set ZonoBundle::translate_impl(const Tensor &v) const { return plus(v); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
