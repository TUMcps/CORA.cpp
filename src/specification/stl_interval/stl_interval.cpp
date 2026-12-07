// stl_interval - the constructor of a time interval, as CORA's stlInterval(lb, ub, lc, rc)
//
// Syntax:
//           StlInterval I(lb, ub, lc, rc);
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/stlInterval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::StlInterval are wrong.
void aux_check_inputs(double lb, double ub) {
    if (!(!std::isnan(lb) && !std::isnan(ub))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("StlInterval: the bounds must not be NaN"));
    }
    if (!(lb >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("StlInterval: the lower bound must be non-negative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlInterval::StlInterval(double lb, double ub, bool lc, bool rc) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(lb, ub);
    }

    // 1. an infinite lower bound or no points leave the empty interval
    if (std::isinf(lb) || lb > ub || (lb == ub && !(lc && rc))) {
        return;
    }
    // 2. lower bound
    lower_ = lb;
    // 3. upper bound
    upper_ = ub;
    // 4. closed at the lower end
    lc_ = lc;
    // 5. closed at the upper end unless infinite
    rc_ = std::isinf(ub) ? false : rc;
    // 6. not empty
    empty_ = false;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
