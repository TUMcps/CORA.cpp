// rand_point - random points of a zonotope bundle
//
// Random points of the constrained zonotope of the bundle. Not a batch.
//
// Syntax:
//           P = bundle.rand_point(N, rng);
//           P = bundle.rand_point(N, rng, type);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           N - the number of points, nonnegative (Error::wrong_value otherwise)
//           rng - the random number generator
//           type - how the points are drawn:
//             "standard" (default)   a mixture of vertices of the set
//             "extreme"              support points of random directions
//
// Outputs:
//           P - the points, one per row (N, n)
//
// See also: con_zonotope, ConZonotope::rand_point

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_rand_point.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ZonoBundle::rand_point(int64_t N, Rng &rng, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(N, type);
    }

    // 1. the points of the intersection of the members
    return con_zonotope().rand_point(N, rng, type);
}

Tensor ZonoBundle::rand_point_impl(int64_t N, Rng &rng) const {
    // 1. the points of the intersection of the members
    return con_zonotope().rand_point(N, rng);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
