// abs - the absolute values of the zonotope of the means of a probabilistic zonotope
//
// The center and the generators of the means in absolute value, entrywise, and the covariance
// kept. It is neither the law of |X| nor an enclosure of the input: a new
// probabilistic zonotope.
//
// Syntax:
//           R = P.abs();
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//
// Outputs:
//           R - the probabilistic zonotope of the means |c|, |G| and the covariance of P
//
// See also: Zonotope::abs

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/abs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ProbZonotope ProbZonotope::abs() const {
    // check inputs
    InputChecks checks;

    // 1. result: the means in absolute value, the covariance kept
    return {Unchecked{}, Z_.abs(), Sigma_, gamma_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
