// priv_per_channel - parameters of one entry or one per channel, spread over the values
//
// See also: priv_per_channel.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the shared step of two layers' constructors

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/layer/private/priv_per_channel.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

bool priv_fits(const Tensor &p, int64_t groups) {
    // 1. one entry, or one per group
    return p.defined() && (p.numel() == 1 || p.numel() == groups);
}

Tensor priv_expand(const Tensor &p, int64_t groups, int64_t per) {
    // 1. each entry repeated over the values of its group
    const Tensor column = p.reshape({p.numel(), 1}) + p.zeros_like({groups, per});
    // 2. one entry per value
    return column.reshape({groups * per});
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
