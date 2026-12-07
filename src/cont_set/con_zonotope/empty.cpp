// empty - the empty constrained zonotope of n dimensions
//
// The set has the center 0, no generators, and the constraint 0 = 1, which no factor satisfies, so
// every operation on it stays an enclosure. The MATLAB implementation has a center without columns,
// which the intersection and the Cartesian product turn into a nonempty set
// (docs/cora-differences.md).
//
// Syntax:
//           ConZonotope cz = ConZonotope::empty(n);
//
// Inputs:
//           n - dimension, n >= 0
//
// Outputs:
//           cz - the empty set of dimension n
//
// See also: ConZonotope::ConZonotope, EmptySet::empty

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "empty: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConZonotope ConZonotope::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the factor polytope {x in R^0 | 0 = 1}
    return {Tensor::zeros({n}), Tensor::zeros({0, n}),
            Polytope::equalities(Tensor::ones({1, 0}), Tensor::ones({1}))};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
