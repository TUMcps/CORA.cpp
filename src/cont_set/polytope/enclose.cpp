// enclose - a polytope that contains a polytope and a second set
//
// The first form is the convex hull of the two polytopes, which is exact because the hull is
// convex. The second form, for the second set M P + Pplus, needs the image and the Minkowski sum of
// polytopes, which are not available: Error::not_supported.
//
// Syntax:
//           Pres = P.enclose(P2);
//           Pres = P.enclose(M, Pplus);
//
// Inputs:
//           P - polytope of dimension n
//           P2 - polytope of dimension n
//           M - matrix of the map (n2, n)
//           Pplus - polytope of dimension n2; the second set is M P + Pplus
//
// Outputs:
//           Pres - the convex hull of P and P2
//
// See also: convex_hull, Zonotope::enclose

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Viktor Kotsev
// CORA: contSet/@polytope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::enclose are wrong.
void aux_check_inputs(const Polytope &self, const Polytope &P2) {
    if (!(P2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "enclose: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(P2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::enclose(const Polytope &P2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P2);
    }

    // 1. the convex hull
    return convex_hull(P2);
}

Polytope Polytope::enclose(const Tensor &, const Polytope &) const {
    // check inputs
    InputChecks checks;

    // 1. not supported
    CORA_FAIL(Error::not_supported, "enclose: the form enclose(M, Pplus) needs the image M P and "
                                    "the sum with Pplus of polytopes, which are not ported yet");
}

Set Polytope::enclose_impl(const ContSet &S2) const {
    // 1. a polytope
    if (S2.class_id() == ClassId::polytope) {
        return enclose(static_cast<const Polytope &>(S2));
    }
    // 2. no other set
    priv_noops("enclose", *this, &S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
