// enclose - a capsule that encloses a capsule and a second one, as CORA's capsule.enclose
//
// CORA computes the hull of C and M * Cplus and never adds Cplus, so it misses the documented M *
// C + Cplus (CORALean's enclose_cora_counterexample); the sum waits for capsule plus.
//
// Syntax:
//           Cres = C.enclose(S);
//           Cres = C.enclose(M, Cplus);
//
// Inputs:
//           S - capsule of the dimension of C
//           M, Cplus - a matrix and a capsule for the second form
//
// Outputs:
//           Cres - the convex hull of C and S; the second form is refused
//
// See also: convex_hull

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/capsule/capsule.h"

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
              "enclose(M, Cplus) is not supported: CORA returns the hull of C and M * Cplus, which "
              "does not enclose the documented M * C + Cplus, and the sum of capsules is not "
              "ported yet");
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
