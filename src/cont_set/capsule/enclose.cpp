// enclose - a capsule that contains a capsule and a second one
//
// For one capsule this is the convex hull. The form with a map and a second capsule, an enclosure
// of C and M * C + Cplus, is not supported yet: it needs the sum of capsules to be exact.
//
// Syntax:
//           Cres = C.enclose(S);
//           Cres = C.enclose(M, Cplus);
//
// Inputs:
//           C - a capsule of dimension n
//           S - a capsule of dimension n
//           M - matrix (..., n, k), the map of Cplus into the space of C
//           Cplus - a capsule of dimension k
//
// Outputs:
//           Cres - the capsule of convex_hull(S); the second form raises Error::not_supported
//
// See also: convex_hull, plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::enclose are wrong.
void aux_check_inputs(const Capsule &self, const Capsule &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "enclose: the capsules differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of Capsule::enclose are wrong.
void aux_check_inputs(const Capsule &self, const Tensor &M, const Capsule &Cplus) {
    // M maps the space of Cplus into that of C
    if (!(M.defined() && M.ndim() >= 2 && M.size(-2) == self.dim() && M.size(-1) == Cplus.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "enclose: M must be (" + std::to_string(self.dim()) +
                                                 ", " + std::to_string(Cplus.dim()) +
                                                 "), the dimensions of C and Cplus");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Capsule::enclose(const Capsule &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. convex hull
    return convex_hull(S);
}

Capsule Capsule::enclose(const Tensor &M, const Capsule &Cplus) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M, Cplus);
    }

    // 1. not supported
    CORA_FAIL(Error::not_supported,
              "enclose(M, Cplus) is not supported: the hull of C and M * Cplus would not enclose "
              "M * C + Cplus, and the sum of capsules is only enclosed");
}

Set Capsule::enclose_impl(const ContSet &S2) const {
    // 1. other classes are not handled
    if (S2.class_id() != ClassId::capsule) {
        priv_noops("enclose", *this, &S2);
    }
    // 2. enclose the capsule
    return enclose(static_cast<const Capsule &>(S2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
