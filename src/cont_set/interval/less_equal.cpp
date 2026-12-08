// less_equal - whether an interval lies inside another
//
// True if inf2 <= inf and sup <= sup2 in every coordinate. An empty interval lies in every
// interval. For a batch every member must. The operands must have the same dimension
// (Error::dimension_mismatch).
//
// Syntax:
//           b = I.less_equal(I2);
//           b = I <= I2;
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I
//
// Outputs:
//           b - whether I is a subset of I2
//
// See also: less, isequal, contains

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/le.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::less_equal are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "less_equal: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Interval::less_equal(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. an empty set is below everything
    if (is_empty() || inf_.numel() == 0) {
        return true;
    }
    // 2. every bound is below or equal
    return !I2.is_empty() &&
           I2.inf().less_equal(inf_).minimum(sup_.less_equal(I2.sup())).min().item() != 0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
