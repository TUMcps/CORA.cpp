// rand_point - random points of a constrained zonotope
//
// Without constraints the points are those of the zonotope. With constraints "standard" mixes the
// candidate vertices with random convex weights and "extreme" takes the support point of a random
// direction. Not a batch if there are constraints. An empty set gives no points.
//
// Syntax:
//           P = cz.rand_point(N, rng);
//           P = cz.rand_point(N, rng, type);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           N - number of points
//           rng - the generator of the random numbers
//           type - which points are drawn:
//             "standard" (default)   a random convex combination of the candidate vertices
//             "extreme"              the support point in a random direction
//
// Outputs:
//           P - the points as rows (N, n); (0, n) for an empty set
//
// See also: support_function, vertices
//
// References:
//    [1] R. L. Smith. "Efficient Monte Carlo procedures for generating points uniformly
//        distributed over bounded regions", Operations Research, 1984.
//    [2] B. T. Polyak, E. N. Gryazina. "Billiard walk - a new sampling algorithm for control and
//        optimization", IFAC Proceedings Volumes, 2014.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Severin Prenitzer, Adrian Kulmburg
// CORA: contSet/@conZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/cont_set/private/priv_rand_point.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random convex combination of the columns of V (n, K) for each of N points.
Tensor aux_mixed(const Tensor &V, int64_t N, Rng &rng) {
    const int64_t K = V.shape().back();
    std::vector<double> weights(static_cast<std::size_t>(K * N));
    rng.uniform(weights.data(), weights.size(), 0.0, 1.0);
    for (int64_t j = 0; j < N; ++j) {
        double total = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            total += weights[std::size_t(k * N + j)];
        }
        for (int64_t k = 0; k < K; ++k) {
            weights[std::size_t(k * N + j)] /= total;
        }
    }
    return V.matmul(Tensor::like(V, weights, {K, N}));
}

/// The support points of N random directions, as columns.
Tensor aux_extreme(const ConZonotope &cz, int64_t N, Rng &rng) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    std::vector<double> points;
    points.reserve(std::size_t(H.n * N));
    for (int64_t j = 0; j < N; ++j) {
        std::vector<double> d(static_cast<std::size_t>(H.n));
        rng.uniform(d.data(), d.size(), -0.5, 0.5);
        double norm = 0.0;
        for (const double v : d) {
            norm += v * v;
        }
        for (double &v : d) {
            v /= std::sqrt(norm);
        }
        const std::optional<PrivSupport> best = priv_support(H, d);
        if (!best) {
            return cz.c().expand_dims(-1).zeros_like({H.n, 0});
        }
        points.insert(points.end(), best->point.begin(), best->point.end());
    }
    // the points were listed one after the other: transpose to columns
    std::vector<double> columns(points.size());
    for (int64_t j = 0; j < N; ++j) {
        for (int64_t i = 0; i < H.n; ++i) {
            columns[std::size_t(i * N + j)] = points[std::size_t(j * H.n + i)];
        }
    }
    return Tensor::like(cz.c().expand_dims(-1), columns, {H.n, N});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConZonotope::rand_point(int64_t N, Rng &rng, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(N, type);
    }

    // 1. the points
    return rand_point_impl(N, rng, type);
}

Tensor ConZonotope::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(N, rng, "standard");
}

// an unknown type was refused by priv_check_rand_point (CORA_FAIL) in the entry
Tensor ConZonotope::rand_point_impl(int64_t N, Rng &rng, const std::string &type) const {
    // 1. no constraint: the zonotope
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_).rand_point(N, rng, type);
    }
    // 2. the sampling runs on columns (n, N); the points are their rows
    if (type == "extreme") {
        return aux_extreme(*this, N, rng).matrix_transpose();
    }
    // 3. the candidates are points of the set, and so are their convex combinations
    const Tensor V = priv_vertex_candidates(*this);
    // 4. nothing to mix
    if (V.shape().back() == 0) {
        return V.matrix_transpose();
    }
    // 5. mixed points
    return aux_mixed(V, N, rng).matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
