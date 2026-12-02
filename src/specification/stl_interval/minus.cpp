// minus - the difference of a time interval and another interval, an Interval or a number
//
// Syntax:
//           K = I.minus(J);
//           K = I.minus(c);
//           K = I.minus(Interval);
//
// Inputs:
//           other - an interval, an Interval or a number
//
// Outputs:
//           K - the difference, lower bound at least 0
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [lb, ub] with the lower bound raised to 0 (closed there) if it is negative.
StlInterval aux_clamped(double lb, double ub, bool lc, bool rc) {
    if (lb < 0) return {0, ub, true, rc};
    return {lb, ub, lc, rc};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::minus are wrong.
void aux_check_inputs(const Interval &J) {
    if (!(J.inf().numel() == 1))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("minus: the Interval must be one-dimensional"));
}

} // namespace


// ===========================================  MAIN  =========================================== //


StlInterval StlInterval::minus(const StlInterval &other) const {
    // check inputs
    InputChecks checks;

    if (empty_ || other.empty_) return {};
    // lower - upper' (inf if upper' is) to upper - lower'
    return aux_clamped(lower_ - other.upper_, upper_ - other.lower_, lc_ && other.rc_,
                       rc_ && other.lc_);
}

StlInterval StlInterval::minus(double c) const {
    // check inputs
    InputChecks checks;

    if (empty_) return {};
    return aux_clamped(lower_ - c, upper_ - c, lc_, rc_);
}

StlInterval StlInterval::minus(const Interval &J) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(J);

    const double inf = J.inf().item(), sup = J.sup().item();
    if (empty_ || sup < inf) return {};
    return aux_clamped(lower_ - sup, upper_ - inf, lc_, rc_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
