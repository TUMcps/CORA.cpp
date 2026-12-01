// right_closure - the time interval with its upper end closed
//
// Syntax:
//           K = I.right_closure();
//
// Inputs:
//           (none)
//
// Outputs:
//           K - the interval, upper end closed
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/rightClosure.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include <cmath>

namespace cora {


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::right_closure() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    if (empty_ || std::isinf(upper_)) return *this;
    return {lower_, upper_, lc_, true};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
