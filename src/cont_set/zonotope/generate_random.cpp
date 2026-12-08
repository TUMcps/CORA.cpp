// generate_random - a random zonotope
//
// The generators have uniformly random directions and lengths from the distribution.
//
// Syntax:
//           Zonotope Z = Zonotope::generate_random(rng);
//           Zonotope Z = Zonotope::generate_random(rng, dimension);
//           Zonotope Z = Zonotope::generate_random(rng, dimension, center);
//           Zonotope Z = Zonotope::generate_random(rng, dimension, center, nr_generators);
//           Zonotope Z = Zonotope::generate_random(rng, dimension, center, nr_generators,
//             distribution);
//
// Inputs:
//           rng - the generator of the random numbers
//           dimension - the dimension n; optional, default: that of center, else uniform in 1..10
//           center - the center (n); optional, default: 10 N(0, 1) per entry
//           nr_generators - the number of generators; optional, default: 2 dimension
//           distribution - the distribution of the generator lengths (optional):
//             "uniform" (default)   U[0, 1]
//             "exp"                 exponential with rate 1
//             "gamma"               gamma with shape 2 and scale 1
//
// Outputs:
//           Z - a zonotope of dimension n with nr_generators generators
//
// See also: Interval::generate_random

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@zonotope/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/rng.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// n x m generators (row-major): Gaussian columns scaled to a length from the distribution.
std::vector<double> aux_generators(int64_t n, int64_t m, const std::string &distribution,
                                   Rng &rng) {
    std::vector<double> G(n * m), length(m), more(m);
    rng.normal(G.data(), G.size(), 1.0);
    rng.uniform(length.data(), length.size(), 0.0, 1.0);
    if (distribution != "uniform") {
        // exponential(1) by inversion; gamma(2, 1) is the sum of two of them
        for (double &l : length) {
            l = -std::log1p(-l);
        }
        if (distribution == "gamma") {
            rng.uniform(more.data(), more.size(), 0.0, 1.0);
            for (int64_t j = 0; j < m; ++j) {
                length[j] -= std::log1p(-more[j]);
            }
        }
    }
    for (int64_t j = 0; j < m; ++j) {
        double norm = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            norm += G[i * m + j] * G[i * m + j];
        }
        norm = std::sqrt(norm);
        for (int64_t i = 0; i < n; ++i) {
            G[i * m + j] *= length[j] / norm;
        }
    }
    return G;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<int64_t> &nr_generators,
                      const std::optional<Tensor> &center, const std::string &distribution) {
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    }
    if (!(!nr_generators || *nr_generators >= 0)) {
        CORA_FAIL(Error::wrong_value, "generate_random: nr_generators must be nonnegative, got " +
                                          std::to_string(*nr_generators));
    }
    if (!(distribution == "uniform" || distribution == "exp" || distribution == "gamma")) {
        CORA_FAIL(Error::wrong_value,
                  "generate_random: the distribution must be 'uniform', 'exp' or "
                  "'gamma', got '" +
                      distribution + "'");
    }
    if (!(!center || center->shape() == Shape{dimension ? *dimension : center->size(-1)})) {
        CORA_FAIL(Error::wrong_value,
                  "generate_random: the center must be a vector of the dimension " +
                      std::to_string(dimension ? *dimension : center->size(-1)));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Zonotope Zonotope::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                                     const std::optional<Tensor> &center,
                                                     std::optional<int64_t> nr_generators,
                                                     const std::string &distribution) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, nr_generators, center, distribution);
    }

    // 1. dimension: given, of the center, or randomly drawn
    const int64_t n = dimension ? *dimension
                      : center  ? center->size(-1)
                                : priv_random_dimension(rng);
    // 2. number of generators: given or twice the dimension
    const int64_t m = nr_generators ? *nr_generators : 2 * n;
    // 3. center: given or randomly drawn
    std::vector<double> c(n);
    // 4. the random center
    if (!center) {
        rng.normal(c.data(), c.size(), 10.0);
    }
    // 5. generators: drawn as columns (n, m), kept as rows, on the backend of the center
    const std::vector<double> G = aux_generators(n, m, distribution, rng);
    // 6. zonotope around the given center
    if (center) {
        return {*center, Tensor::like(*center, G, {n, m}).matrix_transpose()};
    }
    // 7. zonotope around the random center
    return {Tensor::from_data(c, {n}), Tensor::from_data(G, {n, m}).matrix_transpose()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
