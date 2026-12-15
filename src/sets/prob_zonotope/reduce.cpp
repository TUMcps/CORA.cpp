// reduce - fewer generators for the means of a probabilistic zonotope
//
// The zonotope of the means is reduced by Girard's method (Zonotope::reduce) to at most order * n
// generators and contains the means before; the covariance is kept. CORA also names the method
// 'althoff', which its zonotope reduce does not have; only Girard's is ported.
//
// Syntax:
//           R = P.reduce();
//           R = P.reduce(order);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           order - the largest number of generators of the means per dimension, at least 1;
//             optional, default 1
//
// Outputs:
//           R - the probabilistic zonotope with the reduced means and the covariance of P
//
// Guarantee: outer
//
// See also: Zonotope::reduce

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the order is at least 1.
void aux_check_inputs(int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value, "the order must be at least 1, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbZonotope ProbZonotope::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order);
    }

    // 1. result: the means reduced, the covariance kept
    return {Unchecked{}, Z_.reduce(order), Sigma_, gamma_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
