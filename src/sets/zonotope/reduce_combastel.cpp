// reduce_combastel - fewer generators for a zonotope, by Combastel's method
//
// The generators of smallest Euclidean length are replaced by the box that encloses them; the
// longest n (order - 1) stay. With at most n * order nonzero generators the zonotope is returned
// as it is. The result contains the zonotope and has at most order * n generators. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_combastel();
//           Zred = Z.reduce_combastel(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_adaptive
//
// References:
//    [1] C. Combastel. "A state bounding observer based on zonotopes", ECC 2003.
//    [2] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceCombastel.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_combastel are wrong.
void aux_check_inputs(const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_combastel(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order);
    }

    // 1. the nonzero generators, and how many there are
    const Tensor G = priv_nonzero_generators(G_);
    const int64_t count = G.shape()[0], n = dim();
    // 2. few enough: nothing to reduce
    if (count <= n * order) {
        return *this;
    }
    // 3. the shortest generators are reduced, the others stay
    const std::vector<int64_t> picked = priv_smallest(
        G.detach().vector_norm(Tensor::Norm::two, -1).data(), count - n * (order - 1));
    // 4. the box around the picked ones, one axis generator per dimension
    const Tensor box = G.take(picked, -2).abs_sum_rows().diag();
    // 5. the generators that stay, then the box
    return priv_copied_ids({c_, priv_stack_rows(G.take(priv_complement(count, picked), -2), box)},
                           *this, count - int64_t(picked.size()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
