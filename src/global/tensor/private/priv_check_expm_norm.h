// priv_check_expm_norm - the refusal of a matrix whose exponential has no accurate value
//
// See also: priv_check_expm_norm.cpp

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

namespace cora {

/// Raises for a matrix, not diagonal, of a 1-norm beyond 2^32.
void priv_check_expm_norm(const Tensor &A);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
