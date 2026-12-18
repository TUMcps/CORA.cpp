// priv_gaussian_points - normal draws inside a set, fitted to its enclosing ellipsoid
//
// The ellipsoid E = {x | (x - c)' Q^-1 (x - c) <= 1} encloses the set (an Ellipsoid is its own, a
// Zonotope or an Interval its outer ellipsoid); the draws are N(c, Q / q) with q the p_conf
// quantile of the chi-squared distribution of n degrees of freedom, so a draw lies in E with
// probability p_conf [1]. Draws outside the set are drawn again, at most 1000 rounds. A set of
// one point repeats it.
//
// Syntax:
//           Tensor P = priv_gaussian_points(S, N, p_conf, rng);
//
// Inputs:
//           S - a Zonotope, Interval or Ellipsoid
//           N - the number of draws, at least 1
//           p_conf - the probability of a draw inside the ellipsoid, in (0, 1)
//           rng - the random generator
//
// Outputs:
//           P - the draws as rows (N, n)
//
// See also: priv_random_gaussian, priv_chi2_quantile
//
// References:
//    [1] M. Siotani. "Tolerance regions for a multivariate normal population", Annals of the
//        Institute of Statistical Mathematics 16(1), 1964, pp. 135-153.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: randPoint(S, N, 'gaussian', pr) of contSet, as the gaussian sampling calls it

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/dynamics/private/priv_simulate_random.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics::priv {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The enclosing ellipsoid of the set.
sets::Ellipsoid aux_ellipsoid(const sets::Set &S) {
    if (S.is<sets::Ellipsoid>()) {
        return S.as<sets::Ellipsoid>();
    }
    if (S.is<sets::Zonotope>()) {
        return S.as<sets::Zonotope>().ellipsoid();
    }
    if (S.is<sets::Interval>()) {
        return sets::Zonotope(S.as<sets::Interval>()).ellipsoid();
    }
    CORA_FAIL(Error::not_supported,
              "normal draws inside a " + S.class_name() +
                  " are not supported; use a Zonotope, Interval or Ellipsoid");
}

/// N draws of N(c, Sigma) as rows (N * n, row-major), through the eigendecomposition of Sigma.
std::vector<double> aux_normal(const std::vector<double> &c, const Tensor &Sigma, int64_t N,
                               Rng &rng) {
    const auto n = std::size_t(c.size());
    const auto [values, vectors] = Sigma.eigh();
    const std::vector<double> lambda = values.data(), V = vectors.data();
    std::vector<double> out(std::size_t(N) * n);
    for (std::size_t r = 0; r < std::size_t(N); ++r) {
        // one draw: c + V sqrt(Lambda) z
        const std::vector<double> z = rng.normal(n, 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            double x = c[i];
            for (std::size_t j = 0; j < n; ++j) {
                x += V[i * n + j] * std::sqrt(std::max(lambda[j], 0.0)) * z[j];
            }
            out[r * n + i] = x;
        }
    }
    return out;
}

/// N draws of N(c, Sigma) inside the set, drawn again while outside, at most 1000 rounds.
Tensor aux_inside(const sets::Set &S, const Tensor &c, const Tensor &Sigma, int64_t N, Rng &rng) {
    const int64_t n = c.numel();
    std::vector<double> kept;
    for (int round = 0; int64_t(kept.size()) < N * n; ++round) {
        if (round == 1000) {
            CORA_FAIL(Error::special_error,
                      "no normal draw inside the set after 1000 rounds; is it degenerate?");
        }
        // the missing draws, those inside kept
        const int64_t missing = N - int64_t(kept.size()) / n;
        const std::vector<double> drawn = aux_normal(c.data(), Sigma, missing, rng);
        const std::vector<double> inside =
            S->contains(Tensor::like(c, drawn, {missing, n})).tensor().data();
        for (int64_t r = 0; r < missing; ++r) {
            if (inside[std::size_t(r)] != 0) {
                kept.insert(kept.end(), drawn.begin() + r * n, drawn.begin() + (r + 1) * n);
            }
        }
    }
    return Tensor::like(c, kept, {N, n});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_gaussian_points(const sets::Set &S, int64_t N, double p_conf, Rng &rng) {
    // 1. the enclosing ellipsoid
    const sets::Ellipsoid E = aux_ellipsoid(S);
    const Tensor &c = E.q();
    // 2. a point repeats itself
    if (E.Q().abs().max().item() == 0) {
        return c.expand_dims(0).tile({N, 1});
    }
    // 3. the covariance whose ellipsoid holds a draw with probability p_conf
    const Tensor Sigma = E.Q() * (1 / priv_chi2_quantile(p_conf, c.numel()));
    // 4. the draws, those outside the set drawn again
    return aux_inside(S, c, Sigma, N, rng);
}

} // namespace cora::dynamics::priv

// ---------------------------------------  END OF CODE  ---------------------------------------- //
