// min - the elementwise smaller of two boxes, as CORA's interval.min
//
// Without Y, the lower bound inf. MATLAB's dim and nanflag options are not offered.
//
// Syntax:
//           Interval R = I.min(Y);
//           Interval R = I.min(Y_tensor);
//           Tensor lb = I.min();
//
// Inputs:
//           Y - a set (its interval hull is used) or a number or array of the shape of the bounds
//           Y_tensor - a tensor
//
// Outputs:
//           R - [min(inf, inf_Y), min(sup, sup_Y)]: exactly the entrywise minima of members
//
// See also: max, unite

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/min.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_extremum.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::min(const ContSet &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, Y, "min");
    }

    // 1. the box
    const Interval box = Y.interval();
    // 2. the minima
    return with(inf_.minimum(box.inf()), sup_.minimum(box.sup()));
}

Interval Interval::min(const Tensor &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, Y, "min");
    }

    // 1. the minima
    return with(inf_.minimum(Y), sup_.minimum(Y));
}

Tensor Interval::min() const {
    // check inputs
    InputChecks checks;

    // 1. the smallest value of the box in each entry is its infimum
    return inf_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
