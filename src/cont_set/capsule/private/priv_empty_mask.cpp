// priv_empty_mask - which capsules of a batch are empty
//
// Syntax:
//           Tensor empty = priv_empty_mask(C);
//
// Inputs:
//           C - capsule of the batch shape (...)
//
// Outputs:
//           empty - 1 for the members flagged in C.empty_mask(), else 0, as (..., 1, 1)
//
// See also: Capsule::empty, Capsule::is_empty

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB marks the empty capsule by a center without columns; here it is the mask

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_empty_mask(const Capsule &C) {
    // 1. the radii, which carry the batch shape
    const Tensor &r = C.r();
    // 2. no member is empty: all zeros
    if (!C.empty_mask().any()) {
        return r.zeros_like().expand_dims(-1).expand_dims(-1);
    }
    // 3. the flag of every member
    const std::vector<uint8_t> flags = C.empty_mask().flags(r.shape());
    // 4. the flags as a tensor (..., 1, 1)
    return Tensor::like(r, std::vector<double>(flags.begin(), flags.end()), r.shape())
        .expand_dims(-1)
        .expand_dims(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
