// rand_point - random points of a zonotope bundle
//
// Random points of the constrained zonotope of the bundle. Not a batch. While the programs are
// checked (linprog_checked), they are proved to lie in every member up to rounding.
//
// Syntax:
//           P = bundle.rand_point();
//           P = bundle.rand_point(num_samples);
//           P = bundle.rand_point(num_samples, rng);
//           P = bundle.rand_point(num_samples, type);
//           P = bundle.rand_point(num_samples, type, rng);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           num_samples - the number of points, nonnegative, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - how the points are drawn:
//             "standard" (default)   a mixture of vertices of the set
//             "extreme"              support points of random directions
//             "uniform", "uniform:hitAndRun", "uniform:billiardWalk", "uniform:ballWalk"
//                                    a walk of ConZonotope::rand_point
//
// Outputs:
//           P - the points, one per row (N, n), N = num_samples
//
// See also: con_zonotope, ConZonotope::rand_point

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/cont_set/private/priv_rand_point.h"
#include "sets/zono_bundle/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const ZonoBundle &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}

/// The points, checked to lie in the bundle.
Tensor aux_checked(const ZonoBundle &S, Tensor points) {
    priv_require_in_bundle(S, points);
    return points;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ZonoBundle::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(
            num_samples, type,
            {"uniform", "uniform:hitAndRun", "uniform:billiardWalk", "uniform:ballWalk"});
    }

    // 1. the points of the intersection of the members
    return aux_checked(*this, con_zonotope().rand_point(num_samples, type, rng));
}

Tensor ZonoBundle::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

Tensor ZonoBundle::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. the points of the intersection of the members
    return aux_checked(*this, con_zonotope().rand_point(num_samples, rng));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
