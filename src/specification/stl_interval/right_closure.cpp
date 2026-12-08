// right_closure - the time interval with its upper end closed
//
// The lower end stays as it is. The empty interval and an unbounded interval, whose upper end is
// open, are returned as they are.
//
// Syntax:
//           K = I.right_closure();
//
// Inputs:
//           I - a time interval
//
// Outputs:
//           K - the interval with a closed upper end
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/rightClosure.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <cmath>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::right_closure() const {
    // check inputs
    InputChecks checks;

    // 1. empty or unbounded: nothing to close
    if (empty_ || std::isinf(upper_)) {
        return *this;
    }
    // 2. the upper end closed
    return {lower_, upper_, lc_, true};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
