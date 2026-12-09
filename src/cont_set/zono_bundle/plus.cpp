// plus - the Minkowski sum of a zonotope bundle with a set or a point
//
// A point or a zonotope is added to every member. A bundle S is added member by member: every pair
// of members, those of this bundle varying slowest, which gives k1 k2 members and an enclosure of
// the sum. An interval is added as its zonotope; the empty interval makes the sum empty. Adding the
// interval enclosure of S to every member instead is coarser (docs/cora-differences.md).
//
// Syntax:
//           R = bundle.plus(v);
//           R = bundle.plus(Z);
//           R = bundle.plus(I);
//           R = bundle.plus(S);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           v - a point (..., n)
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           S - a zonotope bundle of dimension n
//
// Outputs:
//           R - an enclosure of the sum: the intersection of the sums of the members; for a point
//             exactly; Error::dimension_mismatch if the dimensions or batch shapes differ
//
// See also: linear_map, Zonotope::plus
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every member plus the zonotope Z.
ZonoBundle aux_plus_each(const std::vector<Zonotope> &members, const Zonotope &Z) {
    std::vector<Zonotope> sums;
    sums.reserve(members.size());
    for (const Zonotope &member : members) {
        sums.push_back(member.plus(Z));
    }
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
    if (!(is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "plus: the point must be a vector of " + std::to_string(self.dim()) +
                      " entries, got the shape " + shape_text(v.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::plus(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z.dim(), Z.center().expand_dims(-1));
    }

    // 1. the sum with each member of the zonotope
    return aux_plus_each(Z_, Z);
}

ZonoBundle ZonoBundle::plus(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I.dim(), I.inf().expand_dims(-1));
    }

    // 1. the empty interval has no points to add
    if (I.is_empty()) {
        return empty(dim());
    }
    // 2. the sum of each member and the interval
    return aux_plus_each(Z_, I.zonotope());
}

ZonoBundle ZonoBundle::plus(const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the sums
    std::vector<Zonotope> sums;
    // 2. room for one result per member
    sums.reserve(Z_.size() * S.zonotopes().size());
    // 3. each pair of members, as the product of the two index sets
    for (const Zonotope &member : Z_) {
        for (const Zonotope &other : S.zonotopes()) {
            sums.push_back(member.plus(other));
        }
    }
    // 4. the bundle of the sums
    return ZonoBundle(std::move(sums));
}

ZonoBundle ZonoBundle::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. the moved members
    std::vector<Zonotope> moved;
    // 2. room for one result per member
    moved.reserve(Z_.size());
    // 3. each member moved
    for (const Zonotope &Z : Z_) {
        moved.push_back(Z + v);
    }
    // 4. the bundle
    return ZonoBundle(std::move(moved));
}

Set ZonoBundle::translate_impl(const Tensor &v) const { return plus(v); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
