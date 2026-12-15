// max_density - the density of the laws of a probabilistic zonotope on their m-sigma bound
//
//           f_m = exp(-m^2 / 2) / sqrt((2 pi)^n det(Sigma))
//
// The laws of a probabilistic zonotope are the Gaussians N(mu, Sigma) of one covariance, a mean mu
// for every point of the zonotope [1, Def. 4]. f_m is the value of each of their densities on its
// m-sigma ellipsoid (x - mu)' Sigma^-1 (x - mu) = m^2, the same for every mean; outside the
// ellipsoid the density is at most f_m. A singular covariance has no density: the value is inf.
//
// Syntax:
//           f = P.max_density(m);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           m - the m of the m-sigma bound, finite and nonnegative
//
// Outputs:
//           f - the density on the m-sigma bound; inf for a singular covariance
//
// See also: pyramid, enclosing_probability
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/max.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "sets/prob_zonotope/private/priv.h"

#include <cmath>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double ProbZonotope::max_density(double m) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_m(m);
    }

    // 1. result: the peak of the density times exp(-m^2 / 2)
    return priv_density_peak(Sigma_) * std::exp(-0.5 * m * m);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
