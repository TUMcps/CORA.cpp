// rand_point - random points of a set
//
// The class draws the points with the generator: an interval uniformly per coordinate, a zonotope
// and a polynomial zonotope by random factors, a polytope and a constrained zonotope by random
// convex weights of their vertices, an ellipsoid as the image of a point of a ball, a polygon
// uniformly by area, the whole space from the standard normal distribution; the empty set gives no
// point. The class also decides what a batch does. Error::wrong_value for a negative num_samples.
//
// Syntax:
//           P = S.rand_point();
//           P = S.rand_point(num_samples);
//           P = S.rand_point(num_samples, rng);
//
// Inputs:
//           S - a set of dimension n
//           num_samples - the number of points, nonnegative, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//
// Outputs:
//           P - the points as rows (..., N, n), N = num_samples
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
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const ContSet &S, int64_t num_samples) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::rand_point are wrong.
void aux_check_inputs(int64_t num_samples) {
    if (!(num_samples >= 0)) {
        CORA_FAIL(Error::wrong_value, "rand_point: the number of points must be nonnegative, got " +
                                          std::to_string(num_samples));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::rand_point(int64_t num_samples, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return rand_point_impl(num_samples, rng);
}

Tensor ContSet::rand_point(int64_t num_samples) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
