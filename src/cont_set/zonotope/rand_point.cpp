// rand_point - random points of a zonotope
//
// Syntax:
//           P = Z.rand_point(N, rng);
//           P = Z.rand_point(N, rng, type);
//
// Inputs:
//           Z - a zonotope with center c (..., n) and m generators G
//           N - the number of points
//           rng - the generator of the random numbers (a seed makes them repeatable)
//           type - which points are drawn:
//             "standard" (default)   c + G b with b ~ U[-1, 1]^m
//             "extreme"              c + G b with b in {-1, 1}^m
//
// Outputs:
//           P - the points as rows (..., N, n)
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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_rand_point.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/rng.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The factors b, one column per point, (..., m, N); the batch dimensions are those of G.
Tensor aux_factors(const Tensor &like, const Tensor &G, int64_t N, Rng &rng, bool extreme) {
    std::vector<int64_t> shape = G.shape();
    shape[shape.size() - 2] = shape.back();
    shape.back() = N;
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

Tensor Zonotope::rand_point(int64_t N, Rng &rng, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(N, type);
    }

    // 1. random points
    return rand_point_impl(N, rng, type);
}

Tensor Zonotope::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(N, rng, "standard");
}

Tensor Zonotope::rand_point_impl(int64_t N, Rng &rng, const std::string &type) const {
    // 1. columns: center and generators, drawn in this order
    const Tensor c = c_.expand_dims(-1), G = G_.matrix_transpose();
    // 2. standard: c + G b with factors in [-1, 1], as rows (..., N, n)
    if (type == "standard") {
        return (c + G.matmul(aux_factors(c, G, N, rng, false))).matrix_transpose();
    }
    // 3. extreme: c + G b with factors at the ends, as rows (..., N, n)
    if (type == "extreme") {
        return (c + G.matmul(aux_factors(c, G, N, rng, true))).matrix_transpose();
    }
    // 4. other types are not known
    CORA_FAIL(Error::wrong_value,
              "rand_point: unknown type '" + type + "'; use \"standard\" or \"extreme\"");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
