// rand_point - random points of a probabilistic zonotope
//
// Each point is a mean drawn from the zonotope of the means (Zonotope::rand_point of the type) plus
// a sample of N(0, Sigma): xi G for a standard normal xi (n) and the probabilistic generators G
// (generators(), G' G = Sigma). The points are realizations of the law N(mu, Sigma) of a random
// mean mu, not points of a set: they are unbounded.
//
// Syntax:
//           p = P.rand_point();
//           p = P.rand_point(num_samples);
//           p = P.rand_point(num_samples, type);
//           p = P.rand_point(num_samples, type, rng);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           num_samples - the number of points, nonnegative; optional, default 1
//           type - how the means are drawn from their zonotope, optional:
//             "standard" (default)  uniform factors in [-1, 1]
//             "extreme"             factors at -1 or 1, a corner of the zonotope
//           rng - the random number generator; optional, default a fresh Rng(kSeed)
//
// Outputs:
//           p - the points (N, n), N = num_samples, one per row
//
// See also: Zonotope::rand_point, generators

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "sets/cont_set/private/priv_rand_point.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Standard normal draws (num_samples, n), like the tensor `like`.
Tensor aux_normal(const Tensor &like, int64_t num_samples, int64_t n, Rng &rng) {
    std::vector<double> xi(static_cast<std::size_t>(num_samples * n));
    rng.normal(xi.data(), xi.size(), 1.0);
    return Tensor::like(like, xi, {num_samples, n});
}

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const ProbZonotope &P, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return P.rand_point(num_samples, type, rng);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ProbZonotope::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(num_samples, type);
    }

    // 1. the means, drawn from their zonotope
    const Tensor mu = Z_.rand_point(num_samples, type, rng);
    // 2. result: each mean plus a sample xi G of N(0, Sigma)
    return mu + aux_normal(mu, num_samples, dim(), rng).matmul(generators());
}

Tensor ProbZonotope::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
