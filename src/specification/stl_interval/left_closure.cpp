// left_closure - the time interval with its lower end closed
//
// The upper end stays as it is. The empty interval is returned as it is.
//
// Syntax:
//           K = I.left_closure();
//
// Inputs:
//           I - a time interval
//
// Outputs:
//           K - the interval with a closed lower end
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)
//                08-December-2026 (Tobias Ladner)

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/leftClosure.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::left_closure() const {
    // check inputs
    InputChecks checks;

    // 1. the empty interval stays empty
    if (empty_) {
        return *this;
    }
    // 2. the lower end closed
    return {lower_, upper_, true, rc_};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
