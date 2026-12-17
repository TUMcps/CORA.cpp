// generate_random - a random constrained polynomial zonotope that is not empty
//
// A random polynomial zonotope for the states and random polynomial constraints on its factors.
// The offsets b of the constraints are those of a random point of the factor box [-1, 1]^p, so
// the set contains a point. The constraint block has as many monomials as there are constraints
// (at most the number of factors minus one), over the factors of the states.
//
// Syntax:
//           S = ConPolyZono::generate_random(rng);
//           S = ConPolyZono::generate_random(rng, n);
//           S = ConPolyZono::generate_random(rng, n, nr_generators);
//           S = ConPolyZono::generate_random(rng, n, nr_generators, nr_constraints);
//           S = ConPolyZono::generate_random(rng, n, nr_generators, nr_constraints, nr_factors);
//           S = ConPolyZono::generate_random(rng, n, nr_generators, nr_constraints, nr_factors,
//                                            nr_ind_generators);
//
// Inputs:
//           rng - the random number generator
//           n - the dimension, optional (default random)
//           nr_generators - the number of dependent generators, optional (default random)
//           nr_constraints - the number of constraint monomials, optional (default random)
//           nr_factors - the number of factors, optional (default random)
//           nr_ind_generators - the number of independent generators, optional (default random)
//
// Outputs:
//           S - a random constrained polynomial zonotope; Error::wrong_value if a count is out of
//             range
//
// See also: PolyZonotope::generate_random

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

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

/// The constraint block on p factors: m monomials with random coefficients, exponents on random
/// factors, and the offsets that a random point of [-1, 1]^p satisfies.
PolyLevelSet aux_constraints(Rng &rng, int64_t m, int64_t p) {
    // the exponents and coefficients of a random polynomial zonotope on min(p, m + 1) factors
    const PolyZonotope Q =
        PolyZonotope::generate_random(rng, std::nullopt, std::nullopt, m, std::min(p, m + 1), 0);
    const std::size_t pq = Q.ids().size();
    // the exponents padded to the p factors of the states
    Exponents R = Q.exponents();
    for (std::vector<int> &col : R) {
        col.resize(std::size_t(p), 0);
    }
    // a point of the factor box and the offsets b = sum_k A_k a^R_k
    const std::vector<double> a = rng.uniform(std::size_t(p), -1.0, 1.0);
    const std::vector<double> g = Q.generators().data();
    const int64_t cols = Q.generators().shape()[0], rows = Q.generators().shape()[1];
    std::vector<double> at(g.size()), b(std::size_t(rows), 0.0);
    for (int64_t k = 0; k < cols; ++k) {
        double monomial = 1.0;
        for (std::size_t j = 0; j < pq; ++j) {
            monomial *= std::pow(a[j], R[std::size_t(k)][j]);
        }
        for (int64_t r = 0; r < rows; ++r) {
            at[std::size_t(r * cols + k)] = g[std::size_t(k * rows + r)];
            b[std::size_t(r)] += g[std::size_t(k * rows + r)] * monomial;
        }
    }
    const Tensor A = Tensor::like(Q.center(), at, {rows, cols});
    return {A, Tensor::like(A, b, {rows}), R, p};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a count of ConPolyZono::generate_random is out of range.
void aux_check_inputs(const std::optional<int64_t> &nr_constraints) {
    if (!(!nr_constraints || *nr_constraints >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the number of constraints must be nonnegative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConPolyZono ConPolyZono::generate_random(
    Rng &rng, std::optional<int64_t> dimension, std::optional<int64_t> nr_generators,
    std::optional<int64_t> nr_constraints, std::optional<int64_t> nr_factors,
    std::optional<int64_t> nr_ind_generators) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(nr_constraints);
    }

    // 1. the polynomial zonotope of the states
    const PolyZonotope P = PolyZonotope::generate_random(
        rng, dimension, std::nullopt, nr_generators, nr_factors, nr_ind_generators);
    // 2. the number of constraints: given or random, at most the number of factors minus one
    const int64_t p = P.num_factors();
    const int64_t m = nr_constraints ? std::max<int64_t>(0, std::min(*nr_constraints, p - 1))
                                     : int64_t(rng.uniform(0.0, double(p)));
    // 3. without constraints the set is the polynomial zonotope
    if (m == 0) {
        return {P, PolyLevelSet(P.center().zeros_like({0, 0}), P.center().zeros_like({0}), {}, p)};
    }
    // 4. the random constraints
    return {P, aux_constraints(rng, m, p)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
