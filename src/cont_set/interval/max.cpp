// max - the elementwise larger of two boxes, as CORA's interval.max
//
// Without Y, the upper bound sup. MATLAB's dim and nanflag options are not offered.
//
// Syntax:
//           Interval R = I.max(Y);   Tensor ub = I.max();
//
// Inputs:
//           Y - a set (its interval hull is used) or a number or array of the shape of the bounds
//
// Outputs:
//           R - [max(inf, inf_Y), max(sup, sup_Y)]: exactly the entrywise maxima of members
//
// See also: min, unite

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/max.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_broadcastable.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::max are wrong.
void aux_check_inputs(const Interval &self, const ContSet &Y) {
    if (!(Y.dim() == self.dim()))
        CORA_FAIL(Error::dimension_mismatch, "max: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Y.dim()));
}

/// Raises if the inputs of Interval::max are wrong.
void aux_check_inputs(const Interval &self, const Tensor &Y) {
    if (!(Y.numel() == 1 || priv_fits_elements(Y, self)))
        CORA_FAIL(Error::dimension_mismatch,
                  "max: the array must be a number or a point of the shape " +
                      shape_text(self.elem_shape()) + " of the interval, got the shape " +
                      shape_text(Y.shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::max(const ContSet &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, Y);

    const Interval box = Y.interval();
    return with(inf_.maximum(box.inf()), sup_.maximum(box.sup()));
}

Interval Interval::max(const Tensor &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, Y);

    return with(inf_.maximum(Y), sup_.maximum(Y));
}

Tensor Interval::max() const {
    // check inputs
    InputChecks checks;

    // the largest value of the box in each entry is its supremum
    return sup_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
