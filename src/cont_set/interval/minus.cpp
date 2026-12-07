// minus - the difference of a box and a box or a point, as CORA's interval.minus
//
// Syntax:
//           Interval R = I.minus(I2);
//           Interval R = I.minus(v);
//           Interval R = Interval::minus(v, I);
//           I - I2;
//           I - v;
//           v - I;
//
// Inputs:
//           I2 - interval of the shape of I
//           v - a number, or an array of the shape of the bounds
//
// Outputs:
//           R - [inf - sup2, sup - inf2]; [inf - v, sup - v]; [v - sup, v - inf]
//
// See also: plus, mink_diff

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_broadcastable.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

#include <algorithm>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether v is a number or has the shape of the elements of I (batches broadcast).
bool aux_fits(const Tensor &v, const Interval &I) {
    return v.numel() == 1 || priv_fits_elements(v, I);
}

/// What the check of v says.
std::string aux_message(const Tensor &v) {
    return "minus: the subtrahend must be a number or of the shape of the elements, got " +
           shape_text(v.shape());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::minus are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "minus: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

/// Raises if the inputs of Interval::minus are wrong.
void aux_check_inputs(const Interval &self, const Tensor &v) {
    if (!(aux_fits(v, self))) {
        CORA_FAIL(Error::dimension_mismatch, aux_message(v));
    }
}

/// Raises if the inputs of Interval::minus are wrong.
void aux_check_inputs(const Tensor &v, const Interval &I) {
    if (!(aux_fits(v, I))) {
        CORA_FAIL(Error::dimension_mismatch, aux_message(v));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::minus(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. the difference
    return {inf_ - I2.sup(), sup_ - I2.inf(), std::max(elem_rank_, I2.elem_rank_),
            empty_.either(I2.empty_)};
}

Interval Interval::minus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. shifted
    return with(inf_ - v, sup_ - v);
}

Interval Interval::minus(const Tensor &v, const Interval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(v, I);
    }

    // 1. reversed
    return I.with(v - I.sup(), v - I.inf());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
