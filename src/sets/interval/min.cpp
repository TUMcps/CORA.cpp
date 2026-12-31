// min - the elementwise smaller of an interval and a set or a point, or the lower bound
//
// For an interval Y the result is [min(inf, inf_Y), min(sup, sup_Y)], the entrywise minima of the
// members. A set is replaced by its interval hull. Without an argument the function returns the
// smallest value in each entry, the lower bound inf. The options dim and nanflag of MATLAB are not
// offered.
//
// Syntax:
//           R = I.min(S);
//           R = I.min(Y);
//           lb = I.min();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//           S - a set of the dimension of I (Error::dimension_mismatch otherwise)
//           Y - a number, or a point with the shape of the elements, (n) for an interval and (r, c)
//             for an interval matrix (Error::dimension_mismatch otherwise)
//
// Outputs:
//           R - the interval with bounds (batch..., elem...)
//           lb - the lower bound inf (batch..., elem...)
//
// See also: max, unite

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/min.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_check_extremum.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::min(const ContSet &Y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, Y);
    }

    // 1. the interval
    const Interval box = Y.interval();
    // 2. the minima
    return with(inf_.minimum(box.inf()), sup_.minimum(box.sup()));
}

Interval Interval::min(const Tensor &y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_extremum(*this, broadcast_operand(y));
    }

    // 1. a point with the axes of the elements
    const Tensor Y = broadcast_operand(y);

    // 2. the minima
    return with(inf_.minimum(Y), sup_.minimum(Y));
}

Tensor Interval::min() const {
    // check inputs
    InputChecks checks;

    // 1. the smallest value of the interval in each entry is its infimum
    return inf_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
