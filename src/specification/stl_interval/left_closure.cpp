// left_closure - the time interval with its lower end closed
//
// Syntax:
//           K = I.left_closure();
//
// Inputs:
//           (none)
//
// Outputs:
//           K - the interval, lower end closed
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/leftClosure.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::left_closure() const {
    // check inputs
    InputChecks checks;

    if (empty_) return *this;
    return {lower_, upper_, true, rc_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
