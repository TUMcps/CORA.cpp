// priv_chi2_quantile - the quantile of the chi-squared distribution
//
// See priv_chi2_quantile.cpp for the method.
//
// Syntax:
//           double q = priv_chi2_quantile(p, k);
//
// Inputs:
//           p - a probability in (0, 1)
//           k - the degrees of freedom, at least 1
//
// Outputs:
//           q - the quantile, a number
//
// See also: ContSet::rand_point_gaussian

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's chi2inv, which the gaussian sampling calls

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include <cstdint>

namespace cora::sets {

/// The quantile of the chi-squared distribution with k degrees of freedom at probability p.
double priv_chi2_quantile(double p, int64_t k);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
