// generate_random - a random spectrahedral shadow
//
// The image G (E + P) + c of the sum of a random ellipsoid and a random polytope, plus G times a
// random segment for an odd number of generators. A degenerate set loses singular directions of G:
// some of the smallest ones if bounded, else one for which the image stays unbounded.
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
//           is_degenerate - whether it has no volume; optional, default: false
//
// Outputs:
//           S - the set
//
// See also: Ellipsoid::generate_random, Polytope::generate_random

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/generateRandom.m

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
#include <utility>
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

/// The matrix (n, m) of random columns.
CORA_FROM_NUMBERS Tensor aux_matrix(Rng &rng, int64_t n, int64_t m,
                                    const std::string &distribution) {
    std::vector<Tensor> columns;
    for (int64_t j = 0; j < m; ++j) {
        const Tensor g = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {n, 1});
        columns.push_back(g * (aux_length(rng, distribution) / std::sqrt(g.square().sum().item())));
    }
    return Tensor::concat(columns, 1);
}

/// G without its part along the left singular directions first to last - 1.
Tensor aux_without(const Tensor &G, int64_t first, int64_t last) {
    const Tensor U = G.svd()[0].slice(1, first, last);
    return G - U.matmul(U.matrix_transpose().matmul(G));
}

/// The image of S, a bounded set plus P, under G without a singular direction, the smallest first,
/// which stays unbounded: as the image of P does.
std::optional<SpectraShadow> aux_unbounded(const SpectraShadow &S, const SpectraShadow &P,
                                           const Tensor &G, const Tensor &c) {
    for (int64_t i = std::min(G.size(0), G.size(1)) - 1; i >= 0; --i) {
        const Tensor flat = aux_without(G, i, i + 1);
        if (!P.linear_map(flat).is_bounded()) {
            return S.linear_map(flat).plus(c);
        }
    }
    return std::nullopt;
}


// Steps -------------------------------------------------------------------------------------------

/// The dimension, random from 1 to 10 without one or a center, and the number of generators.
std::pair<int64_t, int64_t> aux_sizes(Rng &rng, std::optional<int64_t> dimension,
                                      const std::optional<Tensor> &center,
                                      std::optional<int64_t> nr_generators) {
    const int64_t n = dimension ? *dimension
                      : center  ? center->size(0)
                                : 1 + std::min<int64_t>(9, int64_t(rng.uniform(1, 0.0, 10.0)[0]));
    return {n, nr_generators.value_or(std::max<int64_t>(2, 2 * n))};
}

/// The random matrix; a bounded degenerate set loses some of its smallest singular directions.
Tensor aux_generators(Rng &rng, int64_t n, int64_t m, const std::string &distribution, bool loses) {
    const Tensor G = aux_matrix(rng, n, m, distribution);
    if (!loses) {
        return G;
    }
    const int64_t rank = std::min(n, m);
    const auto drop = 1 + std::min<int64_t>(rank - 1, int64_t(rng.uniform(0.0, double(rank))));
    return aux_without(G, rank - drop, rank);
}

/// The image G (E + P) + c of a random ellipsoid and polytope; for an unbounded degenerate set
/// they are drawn until a singular direction of G can be left out.
SpectraShadow aux_image(Rng &rng, const Tensor &G, const Tensor &c, bool is_bounded,
                        bool is_degenerate) {
    const int64_t m = G.size(1);
    for (int tries = 0; tries < 10; ++tries) {
        const SpectraShadow E(Ellipsoid::generate_random(rng, m));
        const SpectraShadow P(
            Polytope::generate_random(rng, m, std::nullopt, std::nullopt, is_bounded));
        const SpectraShadow sum = E.plus(P);
        if (is_bounded || !is_degenerate) {
            return sum.linear_map(G).plus(c);
        }
        if (const std::optional<SpectraShadow> flat = aux_unbounded(sum, P, G, c)) {
            return *flat;
        }
    }
    CORA_FAIL(Error::not_supported,
              std::string("found no set that is unbounded and degenerate; a line has none"));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SpectraShadow::generate_random are wrong.
void aux_check_inputs(std::optional<int64_t> dimension, const std::optional<Tensor> &center,
                      std::optional<int64_t> nr_generators) {
    if ((dimension && *dimension < 1) || (nr_generators && *nr_generators < 2) ||
        (dimension && center && center->size(0) != *dimension)) {
        CORA_FAIL(Error::wrong_value, std::string("needs a dimension of at least 1, that of the "
                                                  "center if both are given, and 2 generators"));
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
        aux_check_inputs(dimension, center, nr_generators);
    }

    // 1. the sizes and the center
    const auto [n, count] = aux_sizes(rng, dimension, center, nr_generators);
    const int64_t m = count / 2;
    const Tensor c = center ? *center : Tensor::from_data(rng.normal(std::size_t(n), 10.0), {n});
    // 2. the matrix, columns of random directions and lengths
    const Tensor G = aux_generators(rng, n, m, distribution, is_bounded && is_degenerate);
    // 3. the image of an ellipsoid plus a polytope
    const SpectraShadow S = aux_image(rng, G, c, is_bounded, is_degenerate);
    // 4. a segment for an odd number of generators
    if (count % 2 == 0) {
        return S;
    }
    // 5. from random numbers
    const Tensor g = Tensor::from_data(rng.normal(std::size_t(m), 1.0), {1, m});
    return S.plus(SpectraShadow(Zonotope(c.zeros_like(), g.matmul(G.matrix_transpose()))));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
