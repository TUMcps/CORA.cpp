// cart_prod - the Cartesian product of a zonotope bundle with a set or a point
//
// The product is exact. With a bundle, every member of this bundle is multiplied with every member
// of the other, this bundle's index the outer one. With a zonotope, an interval or a point it is
// member by member: the second set goes behind every member, a point adds rows of zeros to the
// generators. The static form puts the point in front.
//
// Syntax:
//           R = bundle.cart_prod(S);
//           R = bundle.cart_prod(Z);
//           R = bundle.cart_prod(I);
//           R = bundle.cart_prod(p);
//           R = ZonoBundle::cart_prod(p, bundle);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           S - a zonotope bundle of dimension n2
//           Z - a zonotope of dimension n2
//           I - an interval of dimension n2, not empty (Error::not_supported)
//           p - a point (n2); (n1) in the static form
//
// Outputs:
//           R - the bundle of the products of the members, of dimension n + n2 (n1 + n in the
//             static form); Error::dimension_mismatch if the batch shapes differ
//
// See also: Zonotope::cart_prod, intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the point is refused: it has no coordinates.
void aux_check_point(const Tensor &p) {
    if (p.ndim() >= 1) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch,
              "cart_prod: the point must be a vector (n), got the shape " + shape_text(p.shape()));
}

/// The bundle of f(Z) for every member Z.
template <class F>
ZonoBundle aux_map(const ZonoBundle &bundle, F f) {
    std::vector<Zonotope> members;
    for (const Zonotope &Z : bundle.zonotopes()) {
        members.push_back(f(Z));
    }
    return ZonoBundle(std::move(members));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::cart_prod are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S) {
    priv_check_operand(self, S.dim(), (S.zonotopes().front()).center().expand_dims(-1), "cart_prod",
                       false);
}

/// Raises if the inputs of ZonoBundle::cart_prod are wrong.
void aux_check_inputs(const ZonoBundle &self, const Zonotope &Z) {
    priv_check_operand(self, Z.dim(), Z.center().expand_dims(-1), "cart_prod", false);
}

/// Raises if the inputs of ZonoBundle::cart_prod are wrong.
void aux_check_inputs(const ZonoBundle &self, const Interval &I) {
    priv_check_operand(self, I.dim(), I.inf().expand_dims(-1), "cart_prod", false);
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::not_supported,
                  std::string("cart_prod: the empty interval has no zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::cart_prod(const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the products
    std::vector<Zonotope> pairs;
    // 2. every member with every member of the other bundle
    for (const Zonotope &A : Z_) {
        for (const Zonotope &B : S.zonotopes()) {
            pairs.push_back(A.cart_prod(B));
        }
    }
    // 3. the bundle of the products
    return ZonoBundle(std::move(pairs));
}

ZonoBundle ZonoBundle::cart_prod(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z);
    }

    // 1. the zonotope goes behind every member
    return aux_map(*this, [&](const Zonotope &A) { return A.cart_prod(Z); });
}

ZonoBundle ZonoBundle::cart_prod(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. so does the interval, as its zonotope
    return aux_map(*this, [&](const Zonotope &A) { return A.cart_prod(I); });
}

ZonoBundle ZonoBundle::cart_prod(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_point(p);
    }

    // 1. a point adds rows of zeros to the generators of every member
    return aux_map(*this, [&](const Zonotope &A) { return A.cart_prod(p); });
}

ZonoBundle ZonoBundle::cart_prod(const Tensor &p, const ZonoBundle &bundle) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_point(p);
    }

    // 1. the point goes in front of every member
    return aux_map(bundle, [&](const Zonotope &A) { return Zonotope::cart_prod(p, A); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
