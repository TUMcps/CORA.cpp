// empty - the empty zonotope bundle of n dimensions
//
// A bundle has no member without a center of n entries, so the empty set is two members that share
// no point: the zonotope {0} and the zonotope {e_1}, without generators.
//
// Syntax:
//           bundle = ZonoBundle::empty(n);
//
// Inputs:
//           n - the dimension, n >= 1 (Error::wrong_value otherwise)
//
// Outputs:
//           bundle - the two zonotopes {0} and {e_1}, which have no point in common
//
// See also: ZonoBundle::ZonoBundle, ConZonotope::empty

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonoBundle/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/error.h"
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

/// Raises if the inputs of ZonoBundle::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(
            Error::wrong_value,
            "empty: the dimension must be at least 1 (two disjoint points need a coordinate), "
            "got " +
                std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ZonoBundle ZonoBundle::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the first axis
    std::vector<double> axis(std::size_t(n), 0.0);
    // 2. its first entry is 1
    axis[0] = 1.0;
    // 3. no generators
    const Tensor no_generators = Tensor::zeros({n, 0});
    // 4. two points that differ: their intersection is empty
    return ZonoBundle(
        {Zonotope(Tensor::zeros({n, 1}).squeeze(-1), no_generators.matrix_transpose()),
         Zonotope(Tensor::from_data(axis, {n, 1}).squeeze(-1), no_generators.matrix_transpose())});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
