// rand_point - random points of a capsule
//
// Syntax:
//           p = C.rand_point();
//           p = C.rand_point(num_samples);
//           p = C.rand_point(num_samples, rng);
//           p = C.rand_point(num_samples, type);
//           p = C.rand_point(num_samples, type, rng);
//
// Inputs:
//           C - a capsule of dimension n, not empty
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - which points are drawn:
//             "standard" (default)   a point of the segment plus a point of the ball (not uniform
//               in volume)
//             "extreme"              the boundary point in a random direction d: c + g sign(d'g) +
//               r d / |d|
//
// Outputs:
//           p - the points (..., N, n), N = num_samples
//
// See also: Zonotope::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const Capsule &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::rand_point are wrong.
void aux_check_inputs(int64_t num_samples, const std::string &type) {
    // the count and the type are checked here, the sampling is rand_point_impl
    if (!(num_samples >= 0)) {
        CORA_FAIL(Error::wrong_value, "rand_point: the number of points must be nonnegative, got " +
                                          std::to_string(num_samples));
    }
    if (!(type == "standard" || type == "extreme")) {
        CORA_FAIL(Error::no_specific_alg,
                  "rand_point: unknown type '" + type + "'; use \"standard\" or \"extreme\"");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// Random numbers in the shape (..., rows, num_samples), uniform in [low, 1), drawn on the host and
/// moved to the tensor's backend.
Tensor aux_draw(const Capsule &C, Rng &rng, int64_t num_samples, int64_t rows, double low) {
    Shape shape = C.c().expand_dims(-1).shape();
    shape[shape.size() - 2] = rows;
    shape.back() = num_samples;
    std::vector<double> values(static_cast<std::size_t>(shape.numel()));
    rng.uniform(values.data(), values.size(), low, 1.0);
    return Tensor::like(C.c().expand_dims(-1), values, shape);
}

/// A random direction in the unit cube, normalized: num_samples columns (..., n, num_samples).
Tensor aux_random_direction(const Capsule &C, Rng &rng, int64_t num_samples) {
    const Tensor d = aux_draw(C, rng, num_samples, C.dim(), -1.0);
    return d.divide(priv_norm(d));
}

/// num_samples points inside the capsule, the rows (..., num_samples, n): a point of the axis plus
/// a vector of the ball along the direction.
Tensor aux_standard_points(const Capsule &C, Rng &rng, int64_t num_samples,
                           const Tensor &direction) {
    const Tensor axis =
                     C.generator().expand_dims(-1).multiply(aux_draw(C, rng, num_samples, 1, -1.0)),
                 ball = C.r().expand_dims(-1).expand_dims(-1).multiply(
                     aux_draw(C, rng, num_samples, 1, 0.0));
    return C.c().expand_dims(-1).add(axis).add(direction.multiply(ball)).matrix_transpose();
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Capsule::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples, type);
    }

    // 1. random points
    return rand_point_impl(num_samples, rng, type);
}

Tensor Capsule::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

Tensor Capsule::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(num_samples, rng, "standard");
}

Tensor Capsule::rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const {
    // 1. the empty capsule has no points
    if (is_empty()) {
        CORA_FAIL(Error::empty_set, "rand_point: the capsule is empty");
    }
    // 2. a random direction
    const Tensor direction = aux_random_direction(*this, rng, num_samples);
    // 3. standard: points inside the capsule
    if (type == "standard") {
        return aux_standard_points(*this, rng, num_samples, direction);
    }
    // 4. extreme: points on the boundary, at the end of the axis the direction points to
    if (type == "extreme") {
        return cc()
            .add(gc().multiply(gc().matrix_transpose().matmul(direction).sign()))
            .add(direction.multiply(rc()))
            .matrix_transpose();
    }
    // 5. other types are not known
    CORA_FAIL(Error::no_specific_alg, "rand_point: unknown type '" + type + "'");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
