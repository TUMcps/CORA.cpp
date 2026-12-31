// max - the elementwise larger of an interval and a set or a point, or the upper bound
//
// For an interval Y the result is [max(inf, inf_Y), max(sup, sup_Y)], the entrywise maxima of the
// members. A set is replaced by its interval hull. Without an argument the function returns the
// largest value in each entry, the upper bound sup. The options dim and nanflag of MATLAB are not
// offered.
//
// Syntax:
//           R = I.max(S);
//           R = I.max(Y);
//           ub = I.max();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//           S - a set of the dimension of I (Error::dimension_mismatch otherwise)
//           Y - a number, or a point with the shape of the elements, (n) for an interval and (r, c)
//             for an interval matrix (Error::dimension_mismatch otherwise)
//
// Outputs:
//           R - the interval with bounds (batch..., elem...)
//           ub - the upper bound sup (batch..., elem...)
//
// See also: min, unite

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/max.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_check_extremum.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::max(const ContSet &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, Y);
    }

    // 1. the interval
    const Interval box = Y.interval();
    // 2. the maxima
    return with(inf_.maximum(box.inf()), sup_.maximum(box.sup()));
}

Interval Interval::max(const Tensor &y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, broadcast_operand(y));
    }

    // 1. a point with the axes of the elements
    const Tensor Y = broadcast_operand(y);

    // 2. the maxima
    return with(inf_.maximum(Y), sup_.maximum(Y));
}

Tensor Interval::max() const {
    // check inputs
    InputChecks checks;

    // 1. the largest value of the interval in each entry is its supremum
    return sup_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
