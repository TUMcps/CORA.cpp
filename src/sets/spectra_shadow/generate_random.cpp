// generate_random - a random spectrahedral shadow
//
// The image G (E + P) + c of the sum of a random ellipsoid and a random polytope, plus G times a
// random segment for an odd number of generators.
//
// Syntax:
//           SpectraShadow S = SpectraShadow::generate_random(rng);
//           SpectraShadow S = SpectraShadow::generate_random(rng, n);
//           SpectraShadow S = SpectraShadow::generate_random(rng, n, center);
//           SpectraShadow S = SpectraShadow::generate_random(rng, n, center, nr_generators);
//           SpectraShadow S = SpectraShadow::generate_random(rng, n, center, nr_generators,
//             distribution);
//           SpectraShadow S = SpectraShadow::generate_random(rng, n, center, nr_generators,
//             distribution, is_bounded);
//           SpectraShadow S = SpectraShadow::generate_random(rng, n, center, nr_generators,
//             distribution, is_bounded, is_degenerate);
//
// Inputs:
//           rng - the random number generator
//           n - the dimension; optional, default: that of the center, else random from 1 to 10
//           center - the vector c (n); optional, default: normal with the deviation 10
//           nr_generators - the number of generators, at least 2; optional, default: 2 n
//           distribution - of the lengths of the generators; optional:
//             "uniform" (default)   between 0 and 1
//             "exp"                 exponential
//             "gamma"               gamma with the shape 2
//           is_bounded - whether the set is bounded; optional, default: true
//           is_degenerate - whether it has no volume, for a bounded one; optional, default: false
//
// Outputs:
//           S - the set
//
// See also: Ellipsoid::generate_random, Polytope::generate_random

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: generateRandom.m without its sets that are unbounded and degenerate

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random length of the distribution: uniform, exponential or gamma with the shape 2.
double aux_length(Rng &rng, const std::string &distribution) {
    if (distribution == "uniform") {
        return rng.uniform(1, 0.0, 1.0)[0];
    }
    if (distribution == "exp") {
        return -std::log(rng.uniform(1, 0.0, 1.0)[0]);
    }
    if (distribution == "gamma") {
        // the sum of two exponential lengths
        return -std::log(rng.uniform(1, 0.0, 1.0)[0] * rng.uniform(1, 0.0, 1.0)[0]);
    }
    CORA_FAIL(Error::wrong_value,
              "distribution is 'uniform', 'exp' or 'gamma', got '" + distribution + "'");
}

/// The matrix (n, m) of random columns; a degenerate one is projected along a random direction.
CORA_FROM_NUMBERS Tensor aux_matrix(Rng &rng, int64_t n, int64_t m, const std::string &distribution,
                                    bool is_degenerate) {
    std::vector<Tensor> columns;
    for (int64_t j = 0; j < m; ++j) {
        const Tensor g = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {n, 1});
        columns.push_back(g * (aux_length(rng, distribution) / std::sqrt(g.square().sum().item())));
    }
    const Tensor G = Tensor::concat(columns, 1);
    if (!is_degenerate) {
        return G;
    }
    const Tensor d = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {n, 1});
    const Tensor along = d.matrix_transpose().matmul(G) * (1 / d.square().sum().item());
    return G - d.matmul(along);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SpectraShadow::generate_random are wrong.
void aux_check_inputs(std::optional<int64_t> dimension, const std::optional<Tensor> &center,
                      std::optional<int64_t> nr_generators, bool is_bounded, bool is_degenerate) {
    if ((dimension && *dimension < 1) || (nr_generators && *nr_generators < 2) ||
        (dimension && center && center->size(0) != *dimension)) {
        CORA_FAIL(Error::wrong_value, std::string("needs a dimension of at least 1, that of the "
                                                  "center if both are given, and 2 generators"));
    }
    if (is_degenerate && !is_bounded) {
        CORA_FAIL(Error::not_supported,
                  std::string("a set that is unbounded and degenerate is found by testing "
                              "is_bounded, which needs a semidefinite program"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS SpectraShadow SpectraShadow::generate_random(
    Rng &rng, std::optional<int64_t> dimension, const std::optional<Tensor> &center,
    std::optional<int64_t> nr_generators, const std::string &distribution, bool is_bounded,
    bool is_degenerate) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, center, nr_generators, is_bounded, is_degenerate);
    }

    // 1. the sizes and the center
    const int64_t n = dimension ? *dimension
                      : center  ? center->size(0)
                                : 1 + std::min<int64_t>(9, int64_t(rng.uniform(1, 0.0, 10.0)[0]));
    const int64_t count = nr_generators.value_or(std::max<int64_t>(2, 2 * n)), m = count / 2;
    const Tensor c = center ? *center : Tensor::from_data(rng.normal(std::size_t(n), 10.0), {n});
    // 2. the matrix, columns of random directions and lengths
    const Tensor G = aux_matrix(rng, n, m, distribution, is_degenerate);
    // 3. the image of an ellipsoid plus a polytope
    const SpectraShadow E(Ellipsoid::generate_random(rng, m));
    const SpectraShadow P(
        Polytope::generate_random(rng, m, std::nullopt, std::nullopt, is_bounded));
    const SpectraShadow S = E.plus(P).linear_map(G).plus(c);
    // 4. a segment for an odd number of generators
    const Tensor g = Tensor::from_data(rng.normal(std::size_t(m), 1.0), {1, m});
    return count % 2 == 0
               ? S
               : S.plus(SpectraShadow(Zonotope(c.zeros_like(), g.matmul(G.matrix_transpose()))));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
