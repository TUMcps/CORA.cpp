// priv_suggest_expm - an approximate matrix exponential on the host, for suggestions only
//
// See also: priv_suggest_expm.cpp

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <functional>
#include <vector>

namespace cora::dynamics {

/// e^M of the row-major (n, n) matrix M by scaling and squaring of the Taylor series, in floating
/// point without a bound: only for what other code checks.
std::vector<double> priv_suggest_expm(const std::vector<double> &M, int64_t n);

/// Replaces priv_suggest_expm (none: restores it) in the test that a wrong one changes no verdict.
void priv_suggest_expm_set(
    std::function<std::vector<double>(const std::vector<double> &, int64_t)> expm);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
