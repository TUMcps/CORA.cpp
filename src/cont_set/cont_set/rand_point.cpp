// rand_point - random points of a set, checked, as CORA's contSet.randPoint
//
// Syntax:
//           x = S.rand_point(N, rng);
//
// Inputs:
//           N - number of points, nonnegative
//           rng - the random numbers
//
// Outputs:
//           x - N points of S as columns (..., n, N)
//
// See also: Zonotope::rand_point, Interval::rand_point_impl

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@contSet/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::rand_point are wrong.
void aux_check_inputs(int64_t N) {
    if (!(N >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "rand_point: the number of points must be nonnegative, got " + std::to_string(N));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::rand_point(int64_t N, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(N);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return rand_point_impl(N, rng);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
