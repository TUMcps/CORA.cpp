// isnan - whether an interval has a NaN bound
//
// Syntax:
//           bool res = I.isnan();
//
// Inputs:
//           I - an interval or an interval matrix
//
// Outputs:
//           res - true if a bound of any member of a batch is NaN
//
// See also: is_bounded

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/isnan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Interval::isnan() const {
    // check inputs
    InputChecks checks;

    // 1. a NaN in either bound
    const std::vector<double> lower = inf_.data(), upper = sup_.data();
    const auto is_nan = [](double x) { return std::isnan(x); };
    return std::any_of(lower.begin(), lower.end(), is_nan) ||
           std::any_of(upper.begin(), upper.end(), is_nan);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
