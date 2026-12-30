// plus - the Minkowski sum of two intervals
//
// The bounds add: [inf + inf2, sup + sup2]. An empty operand gives an empty member.
//
// Syntax:
//           R = I.plus(I2);
//           R = I + I2;
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I (Error::dimension_mismatch otherwise)
//
// Outputs:
//           R - the interval with bounds (batch..., elem...)
//
// See also: linear_map, Zonotope::plus

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/plus.m
// CORA: matrixSet/@intervalMatrix/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "sets/interval/private/priv_times.h"

#include <algorithm>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::plus are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::plus(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. the sum
    const auto [lo, hi] = priv_real_ends(inf_ + I2.inf(), sup_ + I2.sup());
    return {lo, hi, std::max(elem_rank_, I2.elem_rank_), empty_.either(I2.empty_)};
}

Set Interval::translate_impl(const Tensor &v) const { return with(inf_ + v, sup_ + v); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
