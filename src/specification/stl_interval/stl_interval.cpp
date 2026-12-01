// stl_interval - the constructor of a time interval, as CORA's stlInterval(lb, ub, lc, rc)
//
// Syntax:
//           StlInterval I(lb, ub, lc, rc);
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/stlInterval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::StlInterval are wrong.
void aux_check_inputs(double lb, double ub) {
    if (!(!std::isnan(lb) && !std::isnan(ub)))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("StlInterval: the bounds must not be NaN"));
    if (!(lb >= 0))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("StlInterval: the lower bound must be non-negative"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlInterval::StlInterval(double lb, double ub, bool lc, bool rc) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(lb, ub);

    // an infinite bound is open; an infinite lower bound leaves no time (CORALean: finite lb)
    if (std::isinf(lb) || lb > ub || (lb == ub && !(lc && rc))) return; // the empty interval
    lower_ = lb;
    upper_ = ub;
    lc_ = lc;
    rc_ = std::isinf(ub) ? false : rc;
    empty_ = false;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
