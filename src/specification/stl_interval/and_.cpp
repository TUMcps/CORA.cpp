// and_ - the intersection of two time intervals
//
// Syntax:
//           StlInterval K = I.and_(J);
//
// Inputs:
//           other - the other interval
//
// Outputs:
//           K - the intersection
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <algorithm>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::and_(const StlInterval &other) const {
    // check inputs
    InputChecks checks;

    // 1. an empty operand gives the empty interval
    if (empty_ || other.empty_) {
        return {};
    }
    // 2. the larger lower bound
    const double lb = std::max(lower_, other.lower_);
    // 3. the smaller upper bound
    const double ub = std::min(upper_, other.upper_);
    // 4. the lower end is closed where the deciding end is
    const bool lc = other.lower_ < lower_   ? lc_
                    : lower_ < other.lower_ ? other.lc_
                                            : (lc_ && other.lc_);
    // 5. the upper end is closed where the deciding end is
    const bool rc = upper_ < other.upper_   ? rc_
                    : other.upper_ < upper_ ? other.rc_
                                            : (rc_ && other.rc_);
    // 6. the intersection
    return {lb, ub, lc, rc};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
