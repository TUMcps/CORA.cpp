// enclose - an interval that contains two intervals
//
// The same as the convex hull of the two. Through the generic ContSet::enclose, the other set must
// be an interval, else Error::noops.
//
// Syntax:
//           R = I.enclose(I2);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I (Error::dimension_mismatch otherwise)
//
// Outputs:
//           R - the smallest interval that contains I and I2, as convex_hull
//
// Guarantee: outer
//
// See also: convex_hull

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Maximilian Perschl
// CORA: contSet/@interval/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "sets/cont_set/private/priv_noops.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::enclose are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::enclose(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. the hull
    return convex_hull(I2);
}

Set Interval::enclose_impl(const ContSet &S2) const {
    // 1. only intervals
    if (S2.class_id() != ClassId::interval) {
        priv_noops("enclose", *this, &S2);
    }
    // 2. the hull
    return enclose(static_cast<const Interval &>(S2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
