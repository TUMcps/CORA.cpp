// priv_check_finite_step - refuses a step whose sets have NaN or infinite entries
//
// See priv_check_finite_step.h.

// Authors:       ---
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean returns such sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_check_finite_step.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_entries_finite.h"

#include <span>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

void priv_check_finite_entries(std::span<const Tensor> tensors) {
    // 1. every entry is finite
    if (priv_entries_finite(tensors)) {
        return;
    }
    // 2. else the reasons, and what helps
    CORA_FAIL(Error::reach_set_explosion,
              "a set of the step has NaN or infinite entries: ||A|| dt is too large for the "
              "enclosure of a step (take a smaller time_step), or the state overflows (take a "
              "smaller t_final)");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
