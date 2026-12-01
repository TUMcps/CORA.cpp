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


// ===========================================  MAIN  =========================================== //

Interval Interval::min(const ContSet &Y) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(Y.dim() == dim(), Error::dimension_mismatch, [&] {
        return "min: the sets differ in dimension, " + std::to_string(dim()) + " and " +
               std::to_string(Y.dim());
    });
    // end of input checks ---

    const Interval box = Y.interval();
    return with(inf_.minimum(box.inf()), sup_.minimum(box.sup()));
}

Interval Interval::min(const Tensor &Y) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(Y.numel() == 1 || priv_fits_elements(Y, *this), Error::dimension_mismatch, [&] {
        return "min: the array must be a number or a point of the shape " +
               shape_text(elem_shape()) + " of the interval, got the shape " +
               shape_text(Y.shape());
    });
    // end of input checks ---

    return with(inf_.minimum(Y), sup_.minimum(Y));
}

Tensor Interval::min() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    // the smallest value of the box in each entry is its infimum
    return inf_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
