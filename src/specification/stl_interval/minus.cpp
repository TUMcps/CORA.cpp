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
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <string>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval [lb, ub] with the lower bound raised to 0 (closed there) if it is negative.
StlInterval aux_clamped(double lb, double ub, bool lc, bool rc) {
    if (lb < 0) {
        return {0, ub, true, rc};
    }
    return {lb, ub, lc, rc};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::minus are wrong.
void aux_check_inputs(const Interval &J) {
    if (!(J.inf().numel() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("minus: the Interval must be one-dimensional"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //


StlInterval StlInterval::minus(const StlInterval &other) const {
    // check inputs
    InputChecks checks;

    // 1. empty operand: empty
    if (empty_ || other.empty_) {
        return {};
    }
    // 2. lower - upper' to upper - lower', clamped at zero
    return aux_clamped(lower_ - other.upper_, upper_ - other.lower_, lc_ && other.rc_,
                       rc_ && other.lc_);
}

StlInterval StlInterval::minus(double c) const {
    // check inputs
    InputChecks checks;

    // 1. empty: empty
    if (empty_) {
        return {};
    }
    // 2. shifted by the number
    return aux_clamped(lower_ - c, upper_ - c, lc_, rc_);
}

StlInterval StlInterval::minus(const Interval &J) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(J);
    }

    // 1. the bounds of the Interval
    const double inf = J.inf().item(), sup = J.sup().item();
    // 2. empty: empty
    if (empty_ || sup < inf) {
        return {};
    }
    // 3. shifted by the Interval
    return aux_clamped(lower_ - sup, upper_ - inf, lc_, rc_);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
