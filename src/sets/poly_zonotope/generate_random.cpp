// generate_random - a random polynomial zonotope
//
// The center (if not given) and the entries of the dependent and the independent generators are
// uniform in [-2, 2]. Every dependent generator gets k factors, k uniform in 1..nr_factors, at
// random positions, each with the exponent round(1 + 3 (x - 1)^2) of a uniform x in (0, 1] (small
// exponents are the likely ones); a factor that no generator uses gets such an exponent in a
// random generator. The constructor merges the generators of equal exponents, and the factors
// get new identifiers (fresh_ids), so random sets do not share them.
//
// Syntax:
//           pZ = PolyZonotope::generate_random(rng);
//           pZ = PolyZonotope::generate_random(rng, dimension);
//           pZ = PolyZonotope::generate_random(rng, dimension, center);
//           pZ = PolyZonotope::generate_random(rng, dimension, center, nr_generators);
//           pZ = PolyZonotope::generate_random(rng, dimension, center, nr_generators, nr_factors);
//           pZ = PolyZonotope::generate_random(rng, dimension, center, nr_generators, nr_factors,
//             nr_ind_generators);
//
// Inputs:
//           rng - the random number generator
//           dimension - dimension n >= 1; optional, default: that of center, else uniform in 1..10
//           center - center (n); optional, default: uniform in [-2, 2]^n
//           nr_generators - number of dependent generators, at least 1; optional, default
//             uniform in 3..10
//           nr_factors - number of factors, 1..nr_generators + 1; optional, default uniform in
//             2..5, at most nr_generators + 1
//           nr_ind_generators - number of independent generators, nonnegative; optional, default
//             uniform in 2..5
//
// Outputs:
//           pZ - the random polynomial zonotope
//
// See also: Zonotope::generate_random, ConPolyZono::generate_random

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/cont_set/private/priv_random_dimension.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// A uniform integer in lo..hi (MATLAB's randi([lo, hi])).
int64_t aux_randi(Rng &rng, int64_t lo, int64_t hi) {
    return lo - 1 + priv_random_dimension(rng, hi - lo + 1);
}

/// An exponent round(1 + 3 (x - 1)^2) of a uniform x: 1 is the most likely, 4 the rarest.
int aux_exponent(Rng &rng) {
    const double x = rng.uniform(0.0, 1.0);
    return int(std::lround(1.0 + 3.0 * (x - 1.0) * (x - 1.0)));
}

/// The number of factors: given, else uniform in 2..5 and at most nr_generators + 1.
int64_t aux_nr_factors(Rng &rng, const std::optional<int64_t> &given, int64_t h) {
    if (given) {
        return *given;
    }
    int64_t p = aux_randi(rng, 2, 5);
    while (p > h + 1) {
        p = aux_randi(rng, 2, 5);
    }
    return p;
}

/// The exponents: k random factors per generator with random exponents, then every unused factor
/// in a random generator.
Exponents aux_exponents(Rng &rng, int64_t h, int64_t p) {
    Exponents E(std::size_t(h), std::vector<int>(std::size_t(p), 0));
    for (std::vector<int> &e : E) {
        // k distinct factors, the first k of a random order
        std::vector<double> key = rng.uniform(std::size_t(p), 0.0, 1.0);
        std::vector<std::size_t> order(static_cast<std::size_t>(p));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](std::size_t a, std::size_t b) { return key[a] < key[b]; });
        const int64_t k = aux_randi(rng, 1, p);
        for (int64_t m = 0; m < k; ++m) {
            e[order[std::size_t(m)]] = aux_exponent(rng);
        }
    }
    for (std::size_t r = 0; r < std::size_t(p); ++r) {
        if (std::all_of(E.begin(), E.end(), [r](const std::vector<int> &e) { return e[r] == 0; })) {
            E[std::size_t(aux_randi(rng, 1, h) - 1)][r] = aux_exponent(rng);
        }
    }
    return E;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a count of PolyZonotope::generate_random is out of range.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<int64_t> &nr_generators,
                      const std::optional<int64_t> &nr_factors,
                      const std::optional<int64_t> &nr_ind_generators) {
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "the dimension must be at least 1");
    }
    if (!(!nr_generators || *nr_generators >= 1)) {
        CORA_FAIL(Error::wrong_value, "the number of generators must be at least 1");
    }
    if (!(!nr_factors ||
          (*nr_factors >= 1 && (!nr_generators || *nr_factors <= *nr_generators + 1)))) {
        CORA_FAIL(Error::wrong_value, "the number of factors must be in 1..nr_generators + 1");
    }
    if (!(!nr_ind_generators || *nr_ind_generators >= 0)) {
        CORA_FAIL(Error::wrong_value, "the number of independent generators must be nonnegative");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS PolyZonotope PolyZonotope::generate_random(
    Rng &rng, std::optional<int64_t> dimension, const std::optional<Tensor> &center,
    std::optional<int64_t> nr_generators, std::optional<int64_t> nr_factors,
    std::optional<int64_t> nr_ind_generators) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, nr_generators, nr_factors, nr_ind_generators);
    }

    // 1. dimension: given, from the center, or drawn
    const int64_t n =
        dimension ? *dimension : (center ? center->size(-1) : priv_random_dimension(rng));
    // 2. the numbers of dependent generators, factors and independent generators
    const int64_t h = nr_generators ? *nr_generators : aux_randi(rng, 3, 10);
    const int64_t p = aux_nr_factors(rng, nr_factors, h);
    const int64_t q = nr_ind_generators ? *nr_ind_generators : aux_randi(rng, 2, 5);
    // 3. the generators and the center, uniform in [-2, 2]
    const std::vector<double> G = rng.uniform(std::size_t(h * n), -2.0, 2.0);
    const Tensor c =
        center ? *center : Tensor::from_data(rng.uniform(std::size_t(n), -2.0, 2.0), {n});
    // 4. the exponents of the generators
    const Exponents E = aux_exponents(rng, h, p);
    // 5. the independent generators
    const std::vector<double> GI = rng.uniform(std::size_t(q * n), -2.0, 2.0);
    // 6. the set on new factors; equal exponents merge
    return {c, Tensor::like(c, G, {h, n}), Tensor::like(c, GI, {q, n}), E, fresh_ids(p)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
