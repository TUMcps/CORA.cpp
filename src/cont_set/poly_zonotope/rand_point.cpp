// rand_point - random points of a polynomial zonotope
//
// Every factor of every point is drawn uniformly from [-1, 1], independent factors likewise. The
// point is
//
//           c + sum_j (prod_i a_i^E[j][i]) g_j + sum_k b_k gi_k
//
// Syntax:
//           p = pZ.rand_point(N, rng);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           N - the number of points
//           rng - the random number generator
//
// Outputs:
//           p - the points, one per row (N, n)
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

/// The monomial of every dependent generator (rows) at the N points whose factors are a (p, N).
std::vector<double> aux_monomials(const Exponents &E, const std::vector<double> &a, int64_t p,
                                  int64_t N) {
    const auto h = int64_t(E.size());
    std::vector<double> mono(std::size_t(h * N), 1.0);
    for (int64_t j = 0; j < h; ++j) {
        for (int64_t i = 0; i < p; ++i) {
            for (int64_t k = 0; k < N; ++k) {
                mono[std::size_t(j * N + k)] *=
                    std::pow(a[std::size_t(i * N + k)], E[std::size_t(j)][std::size_t(i)]);
            }
        }
    }
    return mono;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. the factors of every point
    const std::vector<double> a = aux_uniform(rng, num_factors() * N);
    // 2. the independent factors of every point
    const std::vector<double> b = aux_uniform(rng, GI_.shape()[0] * N);
    // 3. the monomial of every dependent generator
    const std::vector<double> mono = aux_monomials(E_, a, num_factors(), N);
    // 4. the center as a column
    const Tensor c = c_.expand_dims(-1);
    // 5. the points c + G mono + GI b on columns (n, N), as rows (N, n)
    return (c + G_.matrix_transpose().matmul(Tensor::like(c, mono, {num_dependent(), N})) +
            GI_.matrix_transpose().matmul(Tensor::like(c, b, {GI_.shape()[0], N})))
        .matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
