// rand_point - random points of a polynomial zonotope
//
// Every factor of every point is drawn uniformly from [-1, 1], independent factors likewise. The
// point is
//
//           c + sum_j (prod_i a_i^E[j][i]) g_j + sum_k b_k gi_k
//
// The type "extreme" draws the factors from the extreme points of their interval [-1, 1]^(p + q),
// and "all" takes every corner of it: images of the corners need not be vertices of the set, nor on
// its boundary.
//
// Syntax:
//           p = pZ.rand_point();
//           p = pZ.rand_point(num_samples);
//           p = pZ.rand_point(num_samples, rng);
//           p = pZ.rand_point(num_samples, type, rng);
//           p = pZ.rand_point("all");
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - "standard" (default) or "extreme"
//
// Outputs:
//           p - the points, one per row (N, n), N = num_samples
//
// See also: zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       11-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <cstddef>
#include <cstdint>
#include <string>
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
                // repeated products, not std::pow: the same numbers on every machine
                double power = 1.0;
                for (int e = 0; e < E[std::size_t(j)][std::size_t(i)]; ++e) {
                    power *= a[std::size_t(i * num_samples + k)];
                }
                mono[std::size_t(j * num_samples + k)] *= power;
            }
        }
    }
    return mono;
}

/// The points of the set as rows (N, n) at the factors a (p, N) and the independent ones b (q, N).
Tensor aux_points(const PolyZonotope &S, const std::vector<double> &a, const std::vector<double> &b,
                  int64_t N) {
    // the monomial of every dependent generator
    const std::vector<double> mono = aux_monomials(S.exponents(), a, S.num_factors(), N);
    // the points c + G mono + GI b on columns (n, N)
    const Tensor c = S.center().expand_dims(-1);
    const Tensor &G = S.generators(), &GI = S.independent_generators();
    return (c + G.matrix_transpose().matmul(Tensor::like(c, mono, {G.shape()[0], N})) +
            GI.matrix_transpose().matmul(Tensor::like(c, b, {GI.shape()[0], N})))
        .matrix_transpose();
}

/// The points of the set at the points F (N, p + q) of the interval of all factors.
Tensor aux_at_factors(const PolyZonotope &S, const Tensor &F) {
    const std::vector<double> flat = F.matrix_transpose().data();
    const int64_t N = F.shape()[0];
    const auto split = flat.begin() + std::ptrdiff_t(S.num_factors() * N);
    return aux_points(S, {flat.begin(), split}, {split, flat.end()}, N);
}

/// The interval [-1, 1]^(p + q) of the dependent and the independent factors.
Interval aux_factor_interval(const PolyZonotope &S) {
    const int64_t m = S.num_factors() + S.independent_generators().shape()[0];
    return Interval(S.center().full_like({m}, -1.0), S.center().full_like({m}, 1.0));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. the factors of every point
    const std::vector<double> a = aux_uniform(rng, num_factors() * num_samples);
    // 2. the independent factors of every point
    const std::vector<double> b = aux_uniform(rng, GI_.shape()[0] * num_samples);
    // 3. the points
    return aux_points(*this, a, b, num_samples);
}

Tensor PolyZonotope::rand_point_type_impl(int64_t num_samples, const std::string &type,
                                          Rng &rng) const {
    // 1. "extreme" is the only other type
    if (type != "extreme") {
        return ContSet::rand_point_type_impl(num_samples, type, rng);
    }
    // 2. the images of extreme points of the interval of the factors
    return aux_at_factors(*this, aux_factor_interval(*this).rand_point(num_samples, type, rng));
}

Tensor PolyZonotope::rand_point_all_impl() const {
    // 1. the images of the corners of the interval of the factors
    return aux_at_factors(*this, aux_factor_interval(*this).vertices());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
