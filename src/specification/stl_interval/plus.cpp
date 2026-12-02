// plus - the sum of a time interval and another interval, an Interval or a number
//
// Syntax:
//           K = I.plus(J);
//           K = I.plus(c);
//           K = I.plus(Interval);
//
// Inputs:
//           other - an interval, an Interval or a number
//
// Outputs:
//           K - the sum
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include <algorithm>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::plus are wrong.
void aux_check_inputs(double lower, double c) {
    // a negative lower bound is CORA's constructor error (the checks of nested calls are off)
    if (!(lower + c >= 0))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("plus: the lower bound must stay non-negative"));
}

/// Raises if the inputs of StlInterval::plus are wrong.
void aux_check_inputs(const Interval &J) {
    if (!(J.inf().numel() == 1))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("plus: the Interval must be one-dimensional"));
}

/// Raises if the inputs of StlInterval::plus are wrong.
void aux_check_late(double lower, double inf) {
    if (!(lower + inf >= 0))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("plus: the lower bound must stay non-negative"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The lower bound of a sum of intervals stays at least zero (CORALean: max(0, lb1 + lb2)).
StlInterval StlInterval::plus(const StlInterval &other) const {
    // check inputs
    InputChecks checks;

    if (empty_ || other.empty_) return {};
    return {std::max(0.0, lower_ + other.lower_), upper_ + other.upper_, lc_ && other.lc_,
            rc_ && other.rc_};
}

StlInterval StlInterval::plus(double c) const {
    // check inputs
    InputChecks checks;

    if (empty_) return {};

    if (checks.on()) aux_check_inputs(lower_, c);

    return {lower_ + c, upper_ + c, lc_, rc_};
}

StlInterval StlInterval::plus(const Interval &J) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(J);

    const double inf = J.inf().item(), sup = J.sup().item();
    if (empty_ || sup < inf) return {};

    if (checks.on()) aux_check_late(lower_, inf);

    return {lower_ + inf, upper_ + sup, lc_, rc_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
