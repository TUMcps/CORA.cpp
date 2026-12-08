// supremum - the upper bound of the interval and whether it belongs to it
//
// Syntax:
//           StlEndpoint e = I.supremum();
//
// Inputs:
//           (none)
//
// Outputs:
//           e - the bound and whether it is attained
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/supremum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <cmath>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlEndpoint StlInterval::supremum() const {
    // check inputs
    InputChecks checks;

    // 1. the empty interval has no supremum
    if (empty_) {
        return {std::nan(""), true};
    }
    // 2. the upper bound and whether it is attained
    return {upper_, rc_};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
