// convex_hull - the convex hull of two intervals
//
// The smallest interval that contains both: [min(inf, inf2), max(sup, sup2)]. An empty operand
// returns the other. The operands must have the same dimension (Error::dimension_mismatch).
//
// Syntax:
//           R = I.convex_hull(I2);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I
//
// Outputs:
//           R - the hull with bounds (batch..., elem...); a member is empty only if both are
//
// See also: enclose, intersect

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::convex_hull are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "convex_hull: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::convex_hull(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. empty: the other
    if (is_empty()) {
        return I2;
    }
    // 2. the other is empty
    if (I2.is_empty()) {
        return *this;
    }
    // 3. the hull
    return {inf_.minimum(I2.inf()), sup_.maximum(I2.sup()), elem_rank_, empty_.both(I2.empty_)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
