// rand_point - random points of an ellipsoid, as CORA's ellipsoid.randPoint_
//
// On the range of Q: q + G u for the factor G (n, r) and u uniform in the r-ball ("standard",
// "uniform") or on its sphere ("extreme"). A point repeats its center. Not a batch.
//
// Syntax:
//           p = E.rand_point(N, rng);
//           p = E.rand_point(N, rng, type);
//
// Inputs:
//           N - the number of points
//           rng - the generator of the random numbers
//           type - "standard" (default), "uniform" or "extreme"
//
// Outputs:
//           p - the points as rows (N, n)
//
// See also: Zonotope::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/rng.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::rand_point are wrong.
void aux_check_inputs(int64_t N, const std::string &type) {
    // the count and the type are checked here, the sampling is rand_point_impl
    if (!(N >= 0))
        CORA_FAIL(Error::wrong_value,
                  "rand_point: the number of points must be nonnegative, got " + std::to_string(N));
    if (!(type == "standard" || type == "uniform" || type == "extreme"))
        CORA_FAIL(Error::no_specific_alg, "rand_point: unknown type '" + type +
                                              "'; use \"standard\", \"uniform\" or \"extreme\"");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::rand_point(int64_t N, Rng &rng, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(N, type);

    // 1. the points
    return rand_point_impl(N, rng, type);
}

Tensor Ellipsoid::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(N, rng, "standard");
}

Tensor Ellipsoid::rand_point_impl(int64_t N, Rng &rng, const std::string &type) const {
    // 1. the empty set has no points; the rank decides the dimension of the ball
    if (priv_is_empty(*this)) CORA_FAIL(Error::empty_set, "rand_point: the ellipsoid is empty");
    // 2. a single ellipsoid
    if (Q_.ndim() != 2)
        CORA_FAIL(Error::not_supported, "rand_point: it supports a single ellipsoid, not a batch");
    // 3. CORA's columns (n, N), as rows (N, n)
    const Tensor q = q_.expand_dims(-1);
    // 4. a point
    if (priv_is_point(*this)) return q.tile({1, N}).matrix_transpose();
    // 5. the range factor
    const Tensor G = priv_range_factor(*this);
    // 6. its rank
    const int64_t rank = G.shape().back();
    // 7. no extent
    if (rank == 0) return q.tile({1, N}).matrix_transpose();
    // 8. directions: Gaussian columns of unit length
    std::vector<double> x(static_cast<std::size_t>(rank * N));
    // 9. Gaussian
    rng.normal(x.data(), x.size(), 1.0);
    // 10. the columns
    Tensor u = Tensor::like(q_, x, {rank, N});
    // 11. unit length
    u = u.divide(u.square().sum(0, true).sqrt());
    // 12. the radii
    if (type != "extreme") {
        // radii r^(1/rank) for r uniform: uniform in the volume of the ball
        std::vector<double> radius(static_cast<std::size_t>(N));
        rng.uniform(radius.data(), radius.size(), 0.0, 1.0);
        u = u.multiply(Tensor::like(q_, radius, {1, N}).pow(1.0 / static_cast<double>(rank)));
    }
    // 13. the points
    return q.add(G.matmul(u)).matrix_transpose();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
