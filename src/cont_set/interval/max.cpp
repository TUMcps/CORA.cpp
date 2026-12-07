// max - the elementwise larger of two boxes, as CORA's interval.max
//
// Without Y, the upper bound sup. MATLAB's dim and nanflag options are not offered.
//
// Syntax:
//           Interval R = I.max(Y);
//           Interval R = I.max(Y_tensor);
//           Tensor ub = I.max();
//
// Inputs:
//           Y - a set (its interval hull is used) or a number or array of the shape of the bounds
//           Y_tensor - a tensor
//
// Outputs:
//           R - [max(inf, inf_Y), max(sup, sup_Y)]: exactly the entrywise maxima of members
//
// See also: min, unite

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/max.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_extremum.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::max(const ContSet &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, Y, "max");
    }

    // 1. the box
    const Interval box = Y.interval();
    // 2. the maxima
    return with(inf_.maximum(box.inf()), sup_.maximum(box.sup()));
}

Interval Interval::max(const Tensor &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, Y, "max");
    }

    // 1. the maxima
    return with(inf_.maximum(Y), sup_.maximum(Y));
}

Tensor Interval::max() const {
    // check inputs
    InputChecks checks;

    // 1. the largest value of the box in each entry is its supremum
    return sup_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
