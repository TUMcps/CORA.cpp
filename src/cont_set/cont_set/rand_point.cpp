// rand_point - random points of a set
//
// The class draws the points with the generator: an interval uniformly per coordinate, a zonotope
// and a polynomial zonotope by random factors, a polytope and a constrained zonotope by random
// convex weights of their vertices, an ellipsoid as the image of a point of a ball, a polygon
// uniformly by area, the whole space from the standard normal distribution; the empty set gives no
// point. The class also decides what a batch does. Error::wrong_value for a negative N.
//
// Syntax:
//           P = S.rand_point(N, rng);
//
// Inputs:
//           S - a set of dimension n
//           N - the number of points, nonnegative
//           rng - the random number generator; its seed makes the points repeatable
//
// Outputs:
//           P - the points as rows (..., N, n)
//
// See also: Zonotope::rand_point, Interval::rand_point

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
