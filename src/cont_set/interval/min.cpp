// min - the elementwise smaller of two boxes, as CORA's interval.min
//
// Without Y, the lower bound inf. MATLAB's dim and nanflag options are not offered.
//
// Syntax:
//           Interval R = I.min(Y);   Tensor lb = I.min();
//
// Inputs:
//           Y - a set (its interval hull is used) or a number or array of the shape of the bounds
//
// Outputs:
//           R - [min(inf, inf_Y), min(sup, sup_Y)]: exactly the entrywise minima of members
//
// See also: max, unite

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/min.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_broadcastable.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::min are wrong.
void aux_check_inputs(const Interval &self, const ContSet &Y) {
    if (!(Y.dim() == self.dim()))
        CORA_FAIL(Error::dimension_mismatch, "min: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Y.dim()));
}

/// Raises if the inputs of Interval::min are wrong.
void aux_check_inputs(const Interval &self, const Tensor &Y) {
    if (!(Y.numel() == 1 || priv_fits_elements(Y, self)))
        CORA_FAIL(Error::dimension_mismatch,
                  "min: the array must be a number or a point of the shape " +
                      shape_text(self.elem_shape()) + " of the interval, got the shape " +
                      shape_text(Y.shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::min(const ContSet &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, Y);

    const Interval box = Y.interval();
    return with(inf_.minimum(box.inf()), sup_.minimum(box.sup()));
}

Interval Interval::min(const Tensor &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, Y);

    return with(inf_.minimum(Y), sup_.minimum(Y));
}

Tensor Interval::min() const {
    // check inputs
    InputChecks checks;

    // the smallest value of the box in each entry is its infimum
    return inf_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
