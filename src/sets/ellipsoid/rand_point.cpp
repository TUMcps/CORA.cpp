// rand_point - random points of an ellipsoid
//
// On the range of Q the points are q + G u for the factor G (n, r) with G G' = Q and u uniform in
// the r-ball ("standard", "uniform") or on its sphere ("extreme"). A point ellipsoid repeats its
// center. The empty ellipsoid is Error::empty_set. Not a batch. While the programs are checked
// (linprog_checked), the points are proved to lie in the ellipsoid up to rounding
// (priv_points_proved).
//
// Syntax:
//           p = E.rand_point();
//           p = E.rand_point(num_samples);
//           p = E.rand_point(num_samples, rng);
//           p = E.rand_point(num_samples, type);
//           p = E.rand_point(num_samples, type, rng);
//
// Inputs:
//           E - ellipsoid of dimension n, not a batch
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - which points are drawn:
//             "standard" (default)   uniform in the volume of the ellipsoid
//             "uniform"              the same as "standard"
//             "extreme"              on the boundary
//             "gaussian"             normally distributed (rand_point_gaussian)
//
// Outputs:
//           p - the points (N, n), N = num_samples
//
// See also: Zonotope::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const Ellipsoid &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::rand_point are wrong.
void aux_check_inputs(int64_t num_samples, const std::string &type) {
    // the count and the type are checked here, the sampling is rand_point_impl
    if (!(num_samples >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the number of points must be nonnegative, got " + std::to_string(num_samples));
    }
    if (!(type == "standard" || type == "uniform" || type == "extreme" || type == "gaussian")) {
        CORA_FAIL(Error::no_specific_alg,
                  "unknown type '" + type +
                      "'; use \"standard\", \"uniform\", \"extreme\" or \"gaussian\"");
    }
}


// Sampling ----------------------------------------------------------------------------------------

/// Fails for a set without points: empty (the rank decides the dimension of the ball), or a batch.
void aux_require_single(const Ellipsoid &E) {
    if (priv_is_empty(E)) {
        CORA_FAIL(Error::empty_set, "the ellipsoid is empty");
    }
    if (E.Q().ndim() != 2) {
        CORA_FAIL(Error::not_supported, "it supports a single ellipsoid, not a batch");
    }
}

/// num_samples points (num_samples, n) of the ellipsoid with the center q (n, 1) and the range
/// factor G (n, rank): Gaussian directions of unit length, scaled to uniform radii in the volume
/// (not for "extreme").
Tensor aux_ball_points(const Tensor &q, const Tensor &G, int64_t num_samples, Rng &rng,
                       const std::string &type) {
    const int64_t rank = G.shape().back();
    std::vector<double> x(static_cast<std::size_t>(rank * num_samples));
    rng.normal(x.data(), x.size(), 1.0);
    Tensor u = Tensor::like(q, x, {rank, num_samples});
    u = u.divide(u.square().sum(0, true).sqrt());
    if (type != "extreme") {
        // radii r^(1/rank) for r uniform: uniform in the volume of the ball
        std::vector<double> radius(static_cast<std::size_t>(num_samples));
        rng.uniform(radius.data(), radius.size(), 0.0, 1.0);
        u = u.multiply(
            Tensor::like(q, radius, {1, num_samples}).pow(1.0 / static_cast<double>(rank)));
    }
    return q.add(G.matmul(u)).matrix_transpose();
}

/// The points (N, n), while the programs are checked proved to lie in the ellipsoid. Where Q is
/// nearly singular its factor misses it by more than the tolerance; the points q + Q w next to the
/// drawn ones are taken there.
Tensor aux_checked(const Ellipsoid &E, Tensor points) {
    if (!linprog_checked()) {
        return points;
    }
    const std::vector<std::vector<double>> W = priv_point_solutions(E, points);
    if (priv_points_proved(E, points, W)) {
        return points;
    }
    std::vector<double> all;
    for (const std::vector<double> &w : W) {
        all.insert(all.end(), w.begin(), w.end());
    }
    const Tensor near = E.q() + Tensor::like(points, all, points.shape()).matmul(E.Q());
    priv_require_proved([&] { return priv_points_proved(E, near, W); });
    return near;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples, type);
    }

    // 1. normal draws
    if (type == "gaussian") {
        return rand_point_gaussian(num_samples, 0.7, rng);
    }
    // 2. the other types
    return rand_point_impl(num_samples, rng, type);
}

Tensor Ellipsoid::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

Tensor Ellipsoid::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(num_samples, rng, "standard");
}

Tensor Ellipsoid::rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const {
    // 1. only a single, nonempty ellipsoid has points
    aux_require_single(*this);
    // 2. columns (n, num_samples), as rows (num_samples, n)
    const Tensor q = q_.expand_dims(-1);
    // 3. a point
    if (priv_is_point(*this)) {
        return q.tile({1, num_samples}).matrix_transpose();
    }
    // 4. the range factor
    const Tensor G = priv_range_factor(*this);
    // 5. no extent
    if (G.shape().back() == 0) {
        return q.tile({1, num_samples}).matrix_transpose();
    }
    // 6. the points, checked to lie in the set
    return aux_checked(*this, aux_ball_points(q, G, num_samples, rng, type));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
