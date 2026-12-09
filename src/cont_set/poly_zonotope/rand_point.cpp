// rand_point - random points of a polynomial zonotope
//
// Every factor of every point is drawn uniformly from [-1, 1], independent factors likewise. The
// point is
//
//           c + sum_j (prod_i a_i^E[j][i]) g_j + sum_k b_k gi_k
//
// Syntax:
//           p = pZ.rand_point();
//           p = pZ.rand_point(num_samples);
//           p = pZ.rand_point(num_samples, rng);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//
// Outputs:
//           p - the points, one per row (N, n), N = num_samples
//
// See also: zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// `count` numbers drawn uniformly from [-1, 1].
std::vector<double> aux_uniform(Rng &rng, int64_t count) {
    std::vector<double> x(static_cast<std::size_t>(count));
    rng.uniform(x.data(), x.size(), -1.0, 1.0);
    return x;
}

/// The monomial of every dependent generator (rows) at the num_samples points whose factors are a
/// (p, num_samples).
std::vector<double> aux_monomials(const Exponents &E, const std::vector<double> &a, int64_t p,
                                  int64_t num_samples) {
    const auto h = int64_t(E.size());
    std::vector<double> mono(std::size_t(h * num_samples), 1.0);
    for (int64_t j = 0; j < h; ++j) {
        for (int64_t i = 0; i < p; ++i) {
            for (int64_t k = 0; k < num_samples; ++k) {
                mono[std::size_t(j * num_samples + k)] *= std::pow(
                    a[std::size_t(i * num_samples + k)], E[std::size_t(j)][std::size_t(i)]);
            }
        }
    }
    return mono;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. the factors of every point
    const std::vector<double> a = aux_uniform(rng, num_factors() * num_samples);
    // 2. the independent factors of every point
    const std::vector<double> b = aux_uniform(rng, GI_.shape()[0] * num_samples);
    // 3. the monomial of every dependent generator
    const std::vector<double> mono = aux_monomials(E_, a, num_factors(), num_samples);
    // 4. the center as a column
    const Tensor c = c_.expand_dims(-1);
    // 5. the points c + G mono + GI b on columns (n, num_samples), as rows (num_samples, n)
    return (c +
            G_.matrix_transpose().matmul(Tensor::like(c, mono, {num_dependent(), num_samples})) +
            GI_.matrix_transpose().matmul(Tensor::like(c, b, {GI_.shape()[0], num_samples})))
        .matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
