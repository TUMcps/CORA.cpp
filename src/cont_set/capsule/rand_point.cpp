// rand_point - random points of a capsule
//
// Syntax:
//           p = C.rand_point(N, rng);
//           p = C.rand_point(N, rng, type);
//
// Inputs:
//           C - a capsule of dimension n, not empty
//           N - the number of points
//           rng - the generator of the random numbers
//           type - which points are drawn:
//             "standard" (default)   a point of the segment plus a point of the ball (not uniform
//               in volume)
//             "extreme"              the boundary point in a random direction d: c + g sign(d'g) +
//               r d / |d|
//
// Outputs:
//           p - the points (..., N, n)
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
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::rand_point are wrong.
void aux_check_inputs(int64_t N, const std::string &type) {
    // the count and the type are checked here, the sampling is rand_point_impl
    if (!(N >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "rand_point: the number of points must be nonnegative, got " + std::to_string(N));
    }
    if (!(type == "standard" || type == "extreme")) {
        CORA_FAIL(Error::no_specific_alg,
                  "rand_point: unknown type '" + type + "'; use \"standard\" or \"extreme\"");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// Random numbers in the shape (..., rows, N), uniform in [low, 1), drawn on the host and moved to
/// the tensor's backend.
Tensor aux_draw(const Capsule &C, Rng &rng, int64_t N, int64_t rows, double low) {
    Shape shape = C.c().expand_dims(-1).shape();
    shape[shape.size() - 2] = rows;
    shape.back() = N;
    std::vector<double> values(static_cast<std::size_t>(shape.numel()));
    rng.uniform(values.data(), values.size(), low, 1.0);
    return Tensor::like(C.c().expand_dims(-1), values, shape);
}

/// A random direction in the unit cube, normalized: N columns (..., n, N).
Tensor aux_random_direction(const Capsule &C, Rng &rng, int64_t N) {
    const Tensor d = aux_draw(C, rng, N, C.dim(), -1.0);
    return d.divide(priv_norm(d));
}

/// N points inside the capsule, the rows (..., N, n): a point of the axis plus a vector of the ball
/// along the direction.
Tensor aux_standard_points(const Capsule &C, Rng &rng, int64_t N, const Tensor &direction) {
    const Tensor axis = C.generator().expand_dims(-1).multiply(aux_draw(C, rng, N, 1, -1.0)),
                 ball = C.r().expand_dims(-1).expand_dims(-1).multiply(aux_draw(C, rng, N, 1, 0.0));
    return C.c().expand_dims(-1).add(axis).add(direction.multiply(ball)).matrix_transpose();
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Capsule::rand_point(int64_t N, Rng &rng, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(N, type);
    }

    // 1. random points
    return rand_point_impl(N, rng, type);
}

Tensor Capsule::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(N, rng, "standard");
}

Tensor Capsule::rand_point_impl(int64_t N, Rng &rng, const std::string &type) const {
    // 1. the empty capsule has no points
    if (is_empty()) {
        CORA_FAIL(Error::empty_set, "rand_point: the capsule is empty");
    }
    // 2. a random direction
    const Tensor direction = aux_random_direction(*this, rng, N);
    // 3. standard: points inside the capsule
    if (type == "standard") {
        return aux_standard_points(*this, rng, N, direction);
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
