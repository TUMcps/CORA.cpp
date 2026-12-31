// minus - the difference of an interval and an interval or a point
//
// [inf - sup2, sup - inf2] for an interval, [inf - v, sup - v] for a point v, and [v - sup, v -
// inf] for a point minus an interval. An empty operand gives an empty member.
//
// Syntax:
//           R = I.minus(I2);
//           R = I.minus(v);
//           R = Interval::minus(v, I);
//           R = I - I2;
//           R = I - v;
//           R = v - I;
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I (Error::dimension_mismatch otherwise)
//           v - a number, or an array of the shape of the elements (n) or (r, c); another shape is
//             Error::dimension_mismatch
//
// Outputs:
//           R - the interval with bounds (batch..., elem...)
//
// See also: plus, mink_diff

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"
#include "sets/interval/private/priv_broadcastable.h"
#include "sets/interval/private/priv_times.h"

#include <algorithm>
#include <optional>
#include <string>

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
    // two shapes of tensors are for broadcast_shape to check
    if (I2.dim() != self.dim() && !(self.tensor_elements() && I2.tensor_elements())) {
        CORA_FAIL(Error::dimension_mismatch, "the intervals differ in dimension, " +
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

    // 1. tensors of two shapes: the bounds broadcast (the interval around the difference)
    if (const std::optional<Shape> full = broadcast_shape(I2)) {
        return broadcast_to_elements(*full).minus(I2.broadcast_to_elements(*full));
    }

    // 2. the difference
    const auto [lo, hi] = priv_real_ends(inf_ - I2.sup(), sup_ - I2.inf());
    // 3. with the empty members and the shape of both
    return of_both(I2, lo, hi);
}

Interval Interval::minus(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(p));
    }

    // 1. a point with the axes of the elements
    const Tensor v = broadcast_operand(p);

    // 2. shifted
    return with(inf_ - v, sup_ - v);
}

Interval Interval::minus(const Tensor &p, const Interval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I.broadcast_operand(p), I);
    }

    // 1. a point with the axes of the elements
    const Tensor v = I.broadcast_operand(p);

    // 2. reversed
    return I.with(v - I.sup(), v - I.inf());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
