// priv_finite - a helper of the functions of ConZonotope that several files share
//
// Syntax:
//           bool ok = priv_finite(t);
//
// Inputs:
//           t - a tensor (batch..., n)
//
// Outputs:
//           ok - whether every entry of t is finite, also for a tensor without entries
//
// See also: priv_finite.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv_finite.h"
#include "cora/global/tensor/tensor.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// Whether every entry of t is finite.
bool priv_finite(const Tensor &t) {
    // 1. a tensor without entries is finite
    if (t.numel() == 0) {
        return true;
    }
    // 2. all entries are finite: the finite ones add up to the number of entries
    return t.detach().isfinite().sum().item() == double(t.numel());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
