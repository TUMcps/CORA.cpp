// support_vector - the point of a zonotope bundle that is farthest in a direction
//
// The point of the constrained zonotope of the bundle, the solution of a linear program over the
// factors of all members: up to the tolerance of the solver it lies in the set. Not a batch.
//
// Syntax:
//           auto [rho, x, factors] = bundle.support_vector(d);
//           auto [rho, x, factors] = bundle.support_vector(d, type);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           d - the direction (n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value ()
//           x - the point (n) of the bundle with d'x = rho, up to the tolerance of the solver
//           factors - none
//
// See also: support_function, con_zonotope

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@zonoBundle/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"

#include <optional>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SupportVector ZonoBundle::support_vector_impl(const Tensor &d) const {
    // 1. the point of the intersection of the members
    const SupportVector best = con_zonotope().support_vector(d);
    // 2. its factors are those of the constrained zonotope, not of the bundle
    return {best.value, best.x, std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
