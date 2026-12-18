// generate_random - a random polygon
//
// The convex hull of random points: they are drawn uniform in a square of a random half-width up to
// 10 about a random center in [-10, 10]^2; the hull is the polygon of Polygon::enclose_points.
//
// Syntax:
//           Polygon pgon = Polygon::generate_random(rng);
//           Polygon pgon = Polygon::generate_random(rng, nr_points);
//
// Inputs:
//           rng - the random number generator
//           nr_points - the number of random points, at least 3; optional, default 100
//
// Outputs:
//           pgon - a convex polygon of one piece
//
// Guarantee: exact
//
// See also: enclose_points, Polytope::generate_random

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Points ------------------------------------------------------------------------------------------

/// The N points (N, 2): c + w u with u uniform in [-1, 1]^2, w in [0, 10], c in [-10, 10]^2.
CORA_FROM_NUMBERS Tensor aux_points(Rng &rng, int64_t N) {
    std::vector<double> w(1), c(2), u(2 * std::size_t(N));
    rng.uniform(w.data(), w.size(), 0.0, 10.0);
    rng.uniform(c.data(), c.size(), -10.0, 10.0);
    rng.uniform(u.data(), u.size(), -1.0, 1.0);
    for (std::size_t i = 0; i < u.size(); ++i) {
        u[i] = w[0] * u[i] + c[i % 2];
    }
    return Tensor::from_data(u, {N, 2});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::generate_random are wrong.
void aux_check_inputs(int64_t nr_points) {
    if (!(nr_points >= 3)) {
        CORA_FAIL(Error::wrong_value,
                  "nr_points must be at least 3, got " + std::to_string(nr_points));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Polygon Polygon::generate_random(Rng &rng, int64_t nr_points) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(nr_points);
    }

    // 1. random points
    const Tensor points = aux_points(rng, nr_points);
    // 2. their hull
    return enclose_points(points);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
