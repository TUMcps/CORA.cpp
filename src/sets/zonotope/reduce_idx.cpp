// reduce_idx - fewer generators for a zonotope: the generators with the given indices are boxed
//
// The listed generators are replaced by the box that encloses them (one axis generator per
// dimension, the sum of the absolute entries), the others stay in their order, the box comes last.
// An empty list returns the zonotope. The result contains the zonotope. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_idx(idx);
//
// Inputs:
//           Z - a zonotope of dimension n
//           idx - the 0-based indices of the generators to box, each below the number of generators
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_combastel

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/private/priv_reduceIdx.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_idx are wrong.
void aux_check_inputs(const Tensor &G, const std::vector<int64_t> &idx) {
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
    for (const int64_t j : idx) {
        if (!(j >= 0 && j < G.shape()[0])) {
            CORA_FAIL(Error::wrong_value, "the index " + std::to_string(j) +
                                              " is not a generator of " +
                                              std::to_string(G.shape()[0]) + " generators");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_idx(const std::vector<int64_t> &idx) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, idx);
    }

    // 1. nothing to box
    if (idx.empty()) {
        return *this;
    }
    // 2. the box around the listed generators
    const Tensor box = G_.take(idx, -2).abs_sum_rows().diag();
    // 3. the other generators stay in their order, then the box
    const Tensor kept = G_.take(priv_complement(G_.shape()[0], idx), -2);
    return with_shape_of(priv_copied_ids({c_, priv_stack_rows(kept, box)}, *this, kept.shape()[0]),
                         *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
