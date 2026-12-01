// rand_point - random points of a capsule, as CORA's capsule.randPoint_
//
// "standard": a point of the axis plus a point of the ball (not uniform in volume). "extreme": the
// boundary point in a random direction d, c + g sign(d'g) + r d / |d|.
//
// Syntax:
//           p = C.rand_point(N, rng);   p = C.rand_point(N, rng, type);
//
// Inputs:
//           N - the number of points
//           rng - the generator of the random numbers
//           type - "standard" (default) or "extreme"
//
// Outputs:
//           p - the points as rows (..., N, n)
//
// See also: Zonotope::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/rng.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::rand_point are wrong.
void aux_check_inputs(int64_t N, const std::string &type) {
    // the count and the type are checked here, the sampling is rand_point_impl
    if (!(N >= 0))
        CORA_FAIL(Error::wrong_value,
                  "rand_point: the number of points must be nonnegative, got " + std::to_string(N));
    if (!(type == "standard" || type == "extreme"))
        CORA_FAIL(Error::no_specific_alg,
                  "rand_point: unknown type '" + type + "'; use \"standard\" or \"extreme\"");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Capsule::rand_point(int64_t N, Rng &rng, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(N, type);

    return rand_point_impl(N, rng, type);
}

Tensor Capsule::rand_point_impl(int64_t N, Rng &rng) const {
    return rand_point_impl(N, rng, "standard");
}

Tensor Capsule::rand_point_impl(int64_t N, Rng &rng, const std::string &type) const {
    if (is_empty()) CORA_FAIL(Error::empty_set, "rand_point: the capsule is empty");
    // random numbers in the shape (..., k, N), drawn on the host and moved to the tensor's backend
    const auto draw = [&](int64_t rows, double low) {
        Shape shape = cc().shape();
        shape[shape.size() - 2] = rows;
        shape.back() = N;
        std::vector<double> values(static_cast<std::size_t>(shape.numel()));
        rng.uniform(values.data(), values.size(), low, 1.0);
        return Tensor::like(cc(), values, shape);
    };
    // a random direction in the unit cube, normalized
    const Tensor d = draw(dim(), -1.0);
    const Tensor direction = d.divide(priv_norm(d));
    if (type == "standard") {
        const Tensor axis = gc().multiply(draw(1, -1.0)), ball = rc().multiply(draw(1, 0.0));
        return cc().add(axis).add(direction.multiply(ball)).matrix_transpose();
    }
    if (type == "extreme") {
        const Tensor along = gc().matrix_transpose().matmul(direction).sign();
        return cc().add(gc().multiply(along)).add(direction.multiply(rc())).matrix_transpose();
    }
    CORA_FAIL(Error::no_specific_alg, "rand_point: unknown type '" + type + "'");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
