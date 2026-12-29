// rand_point - random points of a constrained zonotope
//
// Without constraints the points are those of the zonotope. With constraints "standard" mixes the
// candidate vertices with random convex weights and "extreme" takes the support point of a random
// direction. The "uniform" types are walks from a "standard" point (priv_uniform_walk). Not a batch
// if there are constraints. An empty set gives no points. While the programs are checked
// (linprog_checked), the points of a set with constraints are proved to lie in it up to rounding
// (priv_points_proved).
//
// Syntax:
//           P = cz.rand_point();
//           P = cz.rand_point(num_samples);
//           P = cz.rand_point(num_samples, rng);
//           P = cz.rand_point(num_samples, type);
//           P = cz.rand_point(num_samples, type, rng);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - which points are drawn:
//             "standard" (default)     a random convex combination of the candidate vertices
//             "extreme"                the support point in a random direction
//             "uniform"                a hit-and-run walk
//             "uniform:hitAndRun"      uniform on chords of random directions
//             "uniform:billiardWalk"   paths that the boundary reflects
//             "uniform:ballWalk"       small random steps
//
// Outputs:
//           P - the points as rows (N, n); (0, n) for an empty set, N = num_samples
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

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_rand_point.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const ConZonotope &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}

/// A random convex combination of the columns of V (n, K) for each of num_samples points.
Tensor aux_mixed(const Tensor &V, int64_t num_samples, Rng &rng) {
    const int64_t K = V.shape().back();
    std::vector<double> weights(static_cast<std::size_t>(K * num_samples));
    rng.uniform(weights.data(), weights.size(), 0.0, 1.0);
    for (int64_t j = 0; j < num_samples; ++j) {
        double total = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            total += weights[std::size_t(k * num_samples + j)];
        }
        for (int64_t k = 0; k < K; ++k) {
            weights[std::size_t(k * num_samples + j)] /= total;
        }
    }
    return V.matmul(Tensor::like(V, weights, {K, num_samples}));
}

/// The support points of num_samples random directions, as columns.
Tensor aux_extreme(const ConZonotope &cz, int64_t num_samples, Rng &rng) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    std::vector<double> points;
    points.reserve(std::size_t(H.n * num_samples));
    for (int64_t j = 0; j < num_samples; ++j) {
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
    for (int64_t j = 0; j < num_samples; ++j) {
        for (int64_t i = 0; i < H.n; ++i) {
            columns[std::size_t(i * num_samples + j)] = points[std::size_t(j * H.n + i)];
        }
    }
    return Tensor::like(cz.c().expand_dims(-1), columns, {H.n, num_samples});
}

/// num_samples points (num_samples, n) of the walk from a mixed point of the columns of V.
Tensor aux_walk(const ConZonotope &cz, const Tensor &V, int64_t num_samples,
                const std::string &type, Rng &rng) {
    const Tensor start = aux_mixed(V, 1, rng).squeeze(-1);
    return priv_walk_points(cz, start, type == "uniform" ? "uniform:hitAndRun" : type, num_samples,
                            rng);
}

/// num_samples points (num_samples, n) of a set with constraints, of that type.
Tensor aux_points(const ConZonotope &cz, int64_t num_samples, Rng &rng, const std::string &type) {
    // the sampling runs on columns (n, num_samples); the points are their rows
    if (type == "extreme") {
        return aux_extreme(cz, num_samples, rng).matrix_transpose();
    }
    // the candidates are points of the set, and so are their convex combinations
    const Tensor V = priv_vertex_candidates(cz);
    // nothing to mix
    if (V.shape().back() == 0) {
        return V.matrix_transpose();
    }
    // mixed points, or a walk from one
    return type == "standard" ? aux_mixed(V, num_samples, rng).matrix_transpose()
                              : aux_walk(cz, V, num_samples, type, rng);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConZonotope::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(
            num_samples, type,
            {"uniform", "uniform:hitAndRun", "uniform:billiardWalk", "uniform:ballWalk"});
    }

    // 1. the points
    return rand_point_impl(num_samples, rng, type);
}

Tensor ConZonotope::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

Tensor ConZonotope::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(num_samples, rng, "standard");
}

// an unknown type was refused by priv_check_rand_point (CORA_FAIL) in the entry
Tensor ConZonotope::rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const {
    // 1. no constraint: the zonotope
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_).rand_point(num_samples, type, rng);
    }
    // 2. the points
    Tensor points = aux_points(*this, num_samples, rng, type);
    // 3. checked: they lie in the set
    priv_require_proved([&] { return priv_points_proved(priv_host_con_zonotope(*this), points); });
    return points;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
