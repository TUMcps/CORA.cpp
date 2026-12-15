// enclose - a zonotope bundle that encloses a bundle and a second set
//
// Member by member (Zonotope::enclose): member i of the result encloses member i of this bundle and
// member i of the second set. With a matrix M the second set is the image M bundle + S: member i of
// it is M Z_i + S for a zonotope S, and M Z_i + the zonotope of the interval enclosure of S for a
// bundle S.
//
// Syntax:
//           R = bundle.enclose(S);
//           R = bundle.enclose(Z);
//           R = bundle.enclose(M, S);
//           R = bundle.enclose(M, Zplus);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           S - a zonotope bundle of dimension n, with as many members as bundle without a matrix
//             (Error::wrong_value otherwise), any number with M
//           Z - a zonotope of dimension n
//           M - a matrix (..., n, n)
//           Zplus - a zonotope of dimension n
//
// Outputs:
//           R - a bundle that contains the convex hull of the union; Error::dimension_mismatch if
//             the dimensions or batch shapes differ
//
// Guarantee: outer
//
// See also: Zonotope::enclose, intersect
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_noops.h"
#include "sets/zono_bundle/private/priv.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if M is refused: it is not (..., n, n) of the dimension of the bundle.
void aux_check_matrix(const ZonoBundle &bundle, const Tensor &M) {
    if (M.ndim() >= 2 && M.size(-2) == bundle.dim() && M.size(-1) == bundle.dim()) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch,
              "M must be square of the dimension " + std::to_string(bundle.dim()) +
                  " of the bundle, got the shape " + shape_text(M.shape()));
}

/// Why a bundle S with as many members is required, if it is not given.
void aux_check_count(const ZonoBundle &bundle, const ZonoBundle &S) {
    if (S.parallel_sets() == bundle.parallel_sets()) {
        return;
    }
    CORA_FAIL(Error::wrong_value, "the bundles must have the same number of zonotopes, got " +
                                      std::to_string(bundle.parallel_sets()) + " and " +
                                      std::to_string(S.parallel_sets()));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::enclose are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S) {
    priv_check_operand(self, S.dim(), (S.zonotopes().front()).center().expand_dims(-1), "enclose");
    aux_check_count(self, S);
}

/// Raises if the inputs of ZonoBundle::enclose are wrong.
void aux_check_inputs(const ZonoBundle &self, const Zonotope &Zplus, const Tensor &M) {
    priv_check_operand(self, Zplus.dim(), Zplus.center().expand_dims(-1), "enclose");
    aux_check_matrix(self, M);
}

/// Raises if the inputs of ZonoBundle::enclose are wrong.
void aux_check_inputs(const ZonoBundle &self, const ZonoBundle &S, const Tensor &M) {
    priv_check_operand(self, S.dim(), (S.zonotopes().front()).center().expand_dims(-1), "enclose");
    aux_check_matrix(self, M);
}

/// The zonotope of the interval enclosure of the bundle S, which stands for the bundle; an empty
/// interval fails, checks or not, as the algorithm cannot go on.
Zonotope aux_box_zonotope(const ZonoBundle &S) {
    const Interval box = S.interval();
    if (!(!box.is_empty())) {
        CORA_FAIL(Error::not_supported, std::string("the second bundle is empty"));
    }
    return box.zonotope();
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Bundles and zonotopes ---------------------------------------------------------------------------

ZonoBundle ZonoBundle::enclose(const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. member i of the result encloses member i of both bundles
    std::vector<Zonotope> hulls;
    // 2. room for one hull per member
    hulls.reserve(Z_.size());
    // 3. the hull of each pair of members
    for (std::size_t i = 0; i < Z_.size(); ++i) {
        hulls.push_back(Z_[i].enclose(S.zonotopes()[i]));
    }
    // 4. the bundle of the hulls
    return ZonoBundle(std::move(hulls));
}

ZonoBundle ZonoBundle::enclose(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_operand(*this, Z.dim(), Z.center().expand_dims(-1), "enclose");
    }

    // 1. the zonotope is enclosed with every member
    std::vector<Zonotope> hulls;
    // 2. room for one result per member
    hulls.reserve(Z_.size());
    // 3. the hull of each member with the zonotope
    for (const Zonotope &A : Z_) {
        hulls.push_back(A.enclose(Z));
    }
    // 4. the bundle of the hulls
    return ZonoBundle(std::move(hulls));
}


// With a map and a shift --------------------------------------------------------------------------

ZonoBundle ZonoBundle::enclose(const Tensor &M, const Zonotope &Zplus) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Zplus, M);
    }

    // 1. member i of the second set is M Z_i + Zplus
    std::vector<Zonotope> hulls;
    // 2. room for one result per member
    hulls.reserve(Z_.size());
    // 3. the hull of each member and its image
    for (const Zonotope &A : Z_) {
        hulls.push_back(A.enclose(M, Zplus));
    }
    // 4. the bundle of the hulls
    return ZonoBundle(std::move(hulls));
}

ZonoBundle ZonoBundle::enclose(const Tensor &M, const ZonoBundle &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, M);
    }

    // 1. the second bundle is replaced by the zonotope of its interval enclosure
    const Zonotope around = aux_box_zonotope(S);
    // 2. then it is a zonotope shift
    std::vector<Zonotope> hulls;
    // 3. room for one result per member
    hulls.reserve(Z_.size());
    // 4. the hull of each member and its image
    for (const Zonotope &A : Z_) {
        hulls.push_back(A.enclose(M, around));
    }
    // 5. the bundle of the hulls
    return ZonoBundle(std::move(hulls));
}

Set ZonoBundle::enclose_impl(const ContSet &S2) const {
    // 1. a bundle: the members must pair up, checks on or off
    if (S2.class_id() == ClassId::zono_bundle) {
        const ZonoBundle &S = static_cast<const ZonoBundle &>(S2);
        priv_check_operand(*this, S.dim(), (S.zonotopes().front()).center().expand_dims(-1),
                           "enclose");
        aux_check_count(*this, S);
        return enclose(S);
    }
    // 2. a zonotope: the dimension is checked
    if (S2.class_id() == ClassId::zonotope) {
        const Zonotope &Z = static_cast<const Zonotope &>(S2);
        priv_check_operand(*this, Z.dim(), Z.center().expand_dims(-1), "enclose");
        return enclose(Z);
    }
    // 3. no other set is supported
    priv_noops("enclose", *this, &S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
