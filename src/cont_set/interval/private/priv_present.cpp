// priv_present - which members of a batch of intervals are not empty
//
// See also: priv_present.h

// Authors:       Claude Opus 5.5
// Written:       22-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the empty mask of a batch is CORA.cpp's.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_present(const Interval &I) {
    // 1. the batch shape
    const Shape batch = I.batch_shape();
    // 2. the empty flag of every member
    const std::vector<uint8_t> empty = I.empty_mask().flags(batch);
    // 3. the flags, set below
    std::vector<double> present(empty.size());
    // 4. 0 for an empty member, else 1
    for (std::size_t i = 0; i < empty.size(); ++i) {
        present[i] = empty[i] ? 0.0 : 1.0;
    }
    // 5. the flags as a tensor of the batch shape
    return Tensor::like(I.inf(), present, batch);
}

Tensor priv_all_entries(const Tensor &t, const Interval &I) {
    // 1. the batch shape, filled with the axes of t before the element axes
    Shape batch;
    // 2. the axes of t before the element axes
    for (int64_t a = 0; a < t.ndim() - I.elem_rank(); ++a) {
        batch.push_back(t.shape()[a]);
    }
    // 3. a member without entries has every entry
    if (t.numel() == 0) {
        return t.full_like(batch, 1.0);
    }
    // 4. the flags of t
    Tensor flags = t;
    // 5. reduced over every element axis in turn
    for (int64_t r = 0; r < I.elem_rank(); ++r) {
        flags = flags.all(-1);
    }
    // 6. whether every entry of a member is flagged
    return flags;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
