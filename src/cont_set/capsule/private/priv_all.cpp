// priv_all - whether every entry of a 0/1 mask is 1
//
// Syntax:
//           bool all = priv_all(mask);
//
// Inputs:
//           mask - flags 0 or 1 as the comparisons of Tensor return (batch..., n)
//
// Outputs:
//           all - true if no entry is 0, also for a mask without entries
//
// See also: priv_at_most

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's predicates return one number per set; the batch answers all of them

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_all(const Tensor &mask) { return mask.numel() == 0 || mask.detach().min().item() == 1.0; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
