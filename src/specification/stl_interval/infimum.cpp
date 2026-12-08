// infimum - the lower bound of a time interval and whether it belongs to it
//
// The pair of the lower bound and whether the lower end is closed. The empty interval gives (NaN,
// true).
//
// Syntax:
//           e = I.infimum();
//
// Inputs:
//           I - a time interval
//
// Outputs:
//           e - the lower bound and whether it is attained (StlEndpoint)
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/infimum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <cmath>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlEndpoint StlInterval::infimum() const {
    // check inputs
    InputChecks checks;

    // 1. the empty interval has no infimum
    if (empty_) {
        return {std::nan(""), true};
    }
    // 2. the lower bound and whether it is attained
    return {lower_, lc_};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
