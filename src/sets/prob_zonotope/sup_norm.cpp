// sup_norm - the largest sup-norm of a point of the confidence set of a probabilistic zonotope
//
// max(|inf I|_inf, |sup I|_inf) of the interval I = interval(m): the interval hull of a zonotope
// attains its bounds, so this is the supremum of |x|_inf over the confidence set zonotope(m), not
// only a bound of it. CORA reads the bounds of its own interval, which leaves out the generators of
// the means (docs/cora-differences.md). m defaults to gamma.
//
// Syntax:
//           s = P.sup_norm();
//           s = P.sup_norm(m);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           m - the m of the m-sigma bound, finite and nonnegative; optional, default gamma
//
// Outputs:
//           s - the largest |x|_inf over the confidence set at m
//
// See also: interval, zonotope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/sup.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "sets/prob_zonotope/private/priv.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double ProbZonotope::sup_norm(std::optional<double> m) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_m(m.value_or(gamma_));
    }

    // 1. the interval hull of the confidence set
    const Interval I = interval(m);
    // 2. result: the largest magnitude of its bounds
    return I.inf().abs().maximum(I.sup().abs()).max().item();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
