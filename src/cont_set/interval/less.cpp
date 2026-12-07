// less - whether a box lies strictly in another, as CORA's interval.lt
//
// For a batch, true if all members do.
//
// Syntax:
//           bool b = I.less(I2);
//           bool b = I < I2;
//
// Inputs:
//           I2 - interval of the dimension of I
//
// Outputs:
//           b - true if inf2 < inf and sup < sup2 in every coordinate (I lies strictly inside I2)
//
// See also: less_equal, isequal, contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/lt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::less are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "less: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Interval::less(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. an empty set is below everything
    if (is_empty() || inf_.numel() == 0) {
        return true;
    }
    // 2. every bound is below
    return !I2.is_empty() && I2.inf().less(inf_).minimum(sup_.less(I2.sup())).min().item() != 0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
