// generate_random - a random probabilistic zonotope
//
// As CORA: the means are one point, the center, and the probabilistic generators are the
// generators of a random zonotope with the same arguments (Zonotope::generate_random: uniformly
// random directions, lengths from the distribution), which also checks them.
//
// Syntax:
//           P = ProbZonotope::generate_random(rng);
//           P = ProbZonotope::generate_random(rng, dimension);
//           P = ProbZonotope::generate_random(rng, dimension, center);
//           P = ProbZonotope::generate_random(rng, dimension, center, nr_generators);
//           P = ProbZonotope::generate_random(rng, dimension, center, nr_generators, distribution);
//
// Inputs:
//           rng - the generator of the random numbers
//           dimension - the dimension n; optional, default: that of center, else uniform in 1..10
//           center - the mean (n); optional, default: 10 N(0, 1) per entry
//           nr_generators - the number of probabilistic generators; optional, default: 2 dimension
//           distribution - the distribution of the generator lengths (optional):
//             "uniform" (default)   U[0, 1]
//             "exp"                 exponential with rate 1
//             "gamma"               gamma with shape 2 and scale 1
//
// Outputs:
//           P - a probabilistic zonotope of dimension n with a certain mean and the covariance of
//             nr_generators probabilistic generators
//
// See also: Zonotope::generate_random

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@probZonotope/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ProbZonotope ProbZonotope::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                           const std::optional<Tensor> &center,
                                           std::optional<int64_t> nr_generators,
                                           const std::string &distribution) {
    // check inputs
    InputChecks checks;

    // 1. the zonotope checks the arguments and draws the center and the generators
    checks.hand_over();
    const Zonotope Z =
        Zonotope::generate_random(rng, dimension, center, nr_generators, distribution);
    // 2. the means: the center alone, a zonotope without generators
    const Zonotope mean(Z.center(), Z.generators().slice(0, 0, 0));
    // 3. result: the generators of the zonotope as the probabilistic ones
    return {mean, Z.generators()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
