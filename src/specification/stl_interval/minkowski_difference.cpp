// minkowski_difference - the Minkowski difference of two time intervals
//
// Syntax:
//           K = I.minkowski_difference(sub);
//           K = I.minkowski_difference(sub, "inner");
//
// Inputs:
//           sub - an interval; type - "exact" or "inner"
//
// Outputs:
//           K - the Minkowski difference
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <cmath>
#include <limits>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::minkowski_difference are wrong.
void aux_check_inputs(const std::string &type) {
    if (!(type == "exact" || type == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  std::string("minkowski_difference: type is 'exact' or 'inner'"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Unbounded minus unbounded stays unbounded, where CORA gets NaN (docs/cora-differences.md).
StlInterval StlInterval::minkowski_difference(const StlInterval &sub,
                                              const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type);
    }

    // 1. subtracting nothing: all times from zero on
    if (sub.empty_) {
        return {0, std::numeric_limits<double>::infinity(), true, false};
    }
    // 2. nothing is left
    if (empty_ || (!std::isinf(upper_) && std::isinf(sub.upper_))) {
        return {};
    }
    // 3. lower bound
    const double lb = lower_ - sub.lower_;
    // 4. upper bound
    const double ub = std::isinf(upper_) ? upper_ : upper_ - sub.upper_;
    // 5. closures
    const bool lc = lc_ || !sub.lc_, rc = rc_ || !sub.rc_;
    // 6. clamped at zero
    if (lb < 0) {
        return {0, ub, true, rc};
    }
    // 7. the difference
    return {lb, ub, lc, rc};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
