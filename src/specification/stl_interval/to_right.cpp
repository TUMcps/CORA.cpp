// to_right - the times after the end of the interval
//
// Syntax:
//           K = I.to_right();
//
// Inputs:
//           (none)
//
// Outputs:
//           K - the times after the interval
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/toRight.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <limits>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::to_right are wrong.
void aux_check_inputs(bool empty) {
    if (!(!empty)) {
        CORA_FAIL(Error::empty_set, std::string("to_right: the interval is empty"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::to_right() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(empty_);
    }

    // 1. the times after: from the upper bound on
    return {upper_, std::numeric_limits<double>::infinity(), !rc_, false};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
