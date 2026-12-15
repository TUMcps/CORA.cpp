// zonotope - the m-sigma confidence set of a probabilistic zonotope
//
//           eta(P, m) = Z + m G [-1, 1]^n
//
// The zonotope of the means plus m times the n probabilistic generators G (generators()): the
// confidence set of a Gaussian of uncertain mean at m [1, Sec. V]. For an invertible covariance
// each law N(mu, Sigma) puts erf(m / sqrt(2))^n of its mass on m G [-1, 1]^n around mu [1, Prop.
// 2], so on this set at least that, whatever the mean mu in Z; a singular one puts more. m defaults
// to gamma.
//
// Syntax:
//           Z = P.zonotope();
//           Z = P.zonotope(m);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           m - the m of the m-sigma bound, finite and nonnegative; optional, default gamma
//
// Outputs:
//           Z - the zonotope with the center of the means, their generators and then the n
//             probabilistic generators times m
//
// See also: generators, interval, mean
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "sets/prob_zonotope/private/priv.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope ProbZonotope::zonotope(std::optional<double> m) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_m(m.value_or(gamma_));
    }

    // 1. the generators of the means, then m times the probabilistic ones
    const Tensor G = Tensor::concat({Z_.generators(), generators() * m.value_or(gamma_)}, 0);
    // 2. result: around the center of the means
    return {Z_.center(), G};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
