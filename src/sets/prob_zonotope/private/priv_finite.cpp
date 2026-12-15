// priv_finite - whether every entry of a tensor is finite
//
// Syntax:
//           bool ok = priv_finite(t);
//
// Inputs:
//           t - a tensor (..., n, ...) of any shape
//
// Outputs:
//           ok - true if no entry is inf or NaN, also for a tensor without entries
//
// See also: prob_zonotope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's inputArgsCheck tests 'finite' in each constructor

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "sets/prob_zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_finite(const Tensor &t) {
    // 1. result: no entries, or the least of the finiteness flags is 1
    return t.numel() == 0 || t.detach().isfinite().min().item() == 1.0;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
