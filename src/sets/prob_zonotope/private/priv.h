// priv - the private helpers of the probabilistic zonotope operations
//
// Not for callers of the class: the operations of the probabilistic zonotope use them.
//
// Syntax:
//           priv_check_m(m);
//           bool ok = priv_finite(t);
//           double f = priv_density_peak(Sigma);
//
// See also: prob_zonotope.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

namespace cora::sets {

/// Raises Error::wrong_value unless the m of an m-sigma bound is finite and nonnegative.
void priv_check_m(double m);

/// Whether every entry of t is finite (true for a tensor without entries).
bool priv_finite(const Tensor &t);

/// The peak 1 / sqrt((2 pi)^n det(Sigma)) of the Gaussian density of the covariance Sigma (n, n),
/// det(Sigma) the product of its eigenvalues; inf for a singular covariance.
double priv_density_peak(const Tensor &Sigma);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
