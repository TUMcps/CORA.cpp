// interval - the interval hull of the m-sigma confidence set of a probabilistic zonotope
//
// The interval enclosure of zonotope(m): the center of the means plus and minus the sums of the
// absolute generators of the means and of m times the probabilistic generators. It contains the
// confidence set, so each law of P puts at least erf(m / sqrt(2))^n of its mass on it. CORA boxes
// only the probabilistic generators, at m = 1, and leaves out the generators of the means
// (docs/cora-differences.md). m defaults to gamma.
//
// Syntax:
//           I = P.interval();
//           I = P.interval(m);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           m - the m of the m-sigma bound, finite and nonnegative; optional, default gamma
//
// Outputs:
//           I - the interval enclosure of the confidence set at m
//
// Guarantee: outer
//
// See also: zonotope, sup_norm

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "sets/prob_zonotope/private/priv.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval ProbZonotope::interval(std::optional<double> m) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_m(m.value_or(gamma_));
    }

    // 1. result: the interval enclosure of the confidence set
    return zonotope(m).interval();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
