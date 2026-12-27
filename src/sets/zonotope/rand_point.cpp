// rand_point - random points of a zonotope
//
// Syntax:
//           P = Z.rand_point();
//           P = Z.rand_point(num_samples);
//           P = Z.rand_point(num_samples, rng);
//           P = Z.rand_point(num_samples, type);
//           P = Z.rand_point(num_samples, type, rng);
//
// Inputs:
//           Z - a zonotope with center c (..., n) and m generators G
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - which points are drawn:
//             "standard" (default)   c + G b with b ~ U[-1, 1]^m
//             "extreme"              c + G b with b in {-1, 1}^m
//
// Outputs:
//           P - the points as rows (..., N, n), N = num_samples; of a matrix zonotope the matrices
//             (..., N, r, c)
//
// See also: Interval::rand_point, LinearSys::simulate_random
//
// References:
//    [1] R. L. Smith. "Efficient Monte Carlo procedures for generating points uniformly
//        distributed over bounded regions", Operations Research, 1984.
//    [2] B. T. Polyak, E. N. Gryazina. "Billiard walk - a new sampling algorithm for control and
//        optimization", IFAC Proceedings Volumes, 2014.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Adrian Kulmburg, Severin Prenitzer
// CORA: contSet/@zonotope/randPoint_.m
// CORA: matrixSet/@matZonotope/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_rand_point.h"
#include "sets/zonotope/private/priv_stacking.h"

#include "cora/global/rng.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const Zonotope &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}

/// The factors b, one column per point, (..., m, num_samples); the batch dimensions are those of G.
Tensor aux_factors(const Tensor &like, const Tensor &G, int64_t num_samples, Rng &rng,
                   bool extreme) {
    std::vector<int64_t> shape = G.shape();
    shape[shape.size() - 2] = shape.back();
    shape.back() = num_samples;
    int64_t count = 1;
    for (const int64_t d : shape) {
        count *= d;
    }

    std::vector<double> b(count);
    rng.uniform(b.data(), b.size(), -1.0, 1.0);
    if (extreme) {
        for (double &v : b) {
            v = v < 0.0 ? -1.0 : 1.0; // snap to the corners
        }
    }
    return Tensor::like(like, b, shape);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(num_samples, type);
    }

    // 1. random points
    return rand_point_impl(num_samples, rng, type);
}

Tensor Zonotope::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

Tensor Zonotope::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(num_samples, rng, "standard");
}

Tensor Zonotope::rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const {
    // 1. a matrix zonotope: points of the stacked set, read back as matrices
    if (elem_rank_ == 2) {
        const Tensor points = stacked().rand_point_impl(num_samples, rng, type);
        return priv_unstack_columns(points, c_.size(-2));
    }
    // 2. columns: center and generators, drawn in this order
    const Tensor c = c_.expand_dims(-1), G = G_.matrix_transpose();
    // 3. standard: c + G b with factors in [-1, 1], as rows (..., num_samples, n)
    if (type == "standard") {
        return (c + G.matmul(aux_factors(c, G, num_samples, rng, false))).matrix_transpose();
    }
    // 4. extreme: c + G b with factors at the ends, as rows (..., num_samples, n)
    if (type == "extreme") {
        return (c + G.matmul(aux_factors(c, G, num_samples, rng, true))).matrix_transpose();
    }
    // 5. other types are not known
    CORA_FAIL(Error::wrong_value, "unknown type '" + type + "'; use \"standard\" or \"extreme\"");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
