// to_left - the times from 0 up to the start of a time interval
//
// The result ends where I begins and leaves out that bound if I includes it: [0, lb) for I = [lb,
// ub]; the bound is part of the result if I excludes it. It is empty where nothing lies before I.
// Error::empty_set for the empty interval.
//
//           K = {t >= 0 | t < s for every s in I}
//
// Syntax:
//           K = I.to_left();
//
// Inputs:
//           I - a time interval
//
// Outputs:
//           K - the times before I
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/toLeft.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::to_left are wrong.
void aux_check_inputs(bool empty) {
    if (!(!empty)) {
        CORA_FAIL(Error::empty_set, std::string("to_left: the interval is empty"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::to_left() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(empty_);
    }

    // 1. the times before: from zero up to the lower bound
    return {0, lower_, true, !lc_};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
