// priv_empty - the empty interval of the shape of another
//
// See also: priv_empty.h

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper for the empty interval.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/interval/private/priv_empty.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/empty_mask.h"
#include "cora/sets/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval priv_empty(const Interval &like) {
    // 1. the shape stays, the bounds are zero
    const Tensor zero = like.inf().zeros_like();
    // 2. every member is flagged empty
    return {zero, zero, like.elem_rank_, EmptyMask::all_members()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
