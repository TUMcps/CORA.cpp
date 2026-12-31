// rand_point_gaussian - normally distributed random points inside a set
//
// The ellipsoid E = {x | (x - c)' Q^-1 (x - c) <= 1} holds the set (an Ellipsoid is its own, the
// others their outer ellipsoid); the draws are N(c, Q / q) with q the quantile of the chi-squared
// distribution of n degrees of freedom, so a draw lies in E with the given probability [1]. Draws
// outside the set are drawn again, at most 1000 rounds: a set without an interior has none
// (Error::special_error). A set of one point repeats it.
//
// Syntax:
//           P = S.rand_point_gaussian(num_samples);
//           P = S.rand_point_gaussian(num_samples, probability);
//           P = S.rand_point_gaussian(num_samples, probability, rng);
//
// Inputs:
//           S - a set of dimension n, not a batch: an interval, zonotope, ellipsoid or polytope
//           num_samples - the number of points, nonnegative
//           probability - of a draw inside the ellipsoid, in (0, 1); optional, default 0.7
//           rng - the random number generator, optional (default: a fresh Rng(kSeed))
//
// Outputs:
//           P - the points as rows (N, n), N = num_samples
//
// See also: rand_point
//
// References:
//    [1] M. Siotani. "Tolerance regions for a multivariate normal population", Annals of the
//        Institute of Statistical Mathematics 16(1), 1964, pp. 135-153.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Maximilian Perschl
// CORA: contSet/@contSet/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_chi2_quantile.h"
#include "sets/cont_set/private/priv_matrix_set.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The ellipsoid c + G b, |b|_2 <= sqrt(m), around a zonotope: as Zonotope::ellipsoid, which needs
/// n independent generators.
Ellipsoid aux_around(const Zonotope &Z) {
    const Tensor G = Z.generators().matrix_transpose();
    const int64_t m = Z.nr_generators();
    if (m == 0 || (m == Z.dim() && G.matrix_rank(numerics::kDegenerateZonotope) == m)) {
        return Z.ellipsoid();
    }
    return {Z.center(), G.matmul(Z.generators()) * double(m)};
}

/// The enclosing ellipsoid of the set.
Ellipsoid aux_ellipsoid(const ContSet &S) {
    if (S.class_id() == ClassId::ellipsoid) {
        return static_cast<const Ellipsoid &>(S);
    }
    if (S.class_id() == ClassId::zonotope) {
        return aux_around(static_cast<const Zonotope &>(S));
    }
    if (S.class_id() == ClassId::interval) {
        return Zonotope(static_cast<const Interval &>(S)).ellipsoid();
    }
    if (S.class_id() == ClassId::polytope) {
        return static_cast<const Polytope &>(S).ellipsoid();
    }
    CORA_FAIL(Error::not_supported,
              "normal draws inside a " + S.class_name() +
                  " are not supported; use a Zonotope, Interval, Ellipsoid or Polytope");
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
Tensor aux_inside(const ContSet &S, const Tensor &c, const Tensor &Sigma, int64_t N, Rng &rng) {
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
            S.contains(Tensor::like(c, drawn, {missing, n})).tensor().data();
        for (int64_t r = 0; r < missing; ++r) {
            if (inside[std::size_t(r)] != 0) {
                kept.insert(kept.end(), drawn.begin() + r * n, drawn.begin() + (r + 1) * n);
            }
        }
    }
    return Tensor::like(c, kept, {N, n});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::rand_point_gaussian are wrong.
void aux_check_inputs(const ContSet &self, int64_t num_samples, double probability) {
    if (priv_is_matrix_set(self)) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix set"));
    }
    if (num_samples < 0) {
        CORA_FAIL(Error::wrong_value,
                  "the number of points must be nonnegative, got " + std::to_string(num_samples));
    }
    if (!(probability > 0 && probability < 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the probability must lie in (0, 1), got " + std::to_string(probability));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::rand_point_gaussian(int64_t num_samples, double probability, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, num_samples, probability);
    }

    // 1. the enclosing ellipsoid
    const Ellipsoid E = aux_ellipsoid(*this);
    const Tensor &c = E.q();
    // 2. a point repeats itself
    if (E.Q().abs().max().item() == 0) {
        return c.expand_dims(0).tile({num_samples, 1});
    }
    // 3. the covariance whose ellipsoid holds a draw with this probability
    const Tensor Sigma = E.Q() * (1 / priv_chi2_quantile(probability, c.numel()));
    // 4. the draws, those outside the set drawn again
    return aux_inside(*this, c, Sigma, num_samples, rng);
}

Tensor ContSet::rand_point_gaussian(int64_t num_samples, double probability) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, num_samples, probability);
    }

    // 1. the points of a fresh generator Rng(kSeed): the same at each call
    Rng rng(kSeed);
    return rand_point_gaussian(num_samples, probability, rng);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
