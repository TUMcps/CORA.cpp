// priv_is_matrix - a helper of the functions of NonlinDASys that several files share
//
// See also: priv_is_matrix.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>


namespace cora::dynamics {

/// Whether x is a matrix (rows, ...) of `columns` columns (any if negative).
bool priv_is_matrix(const Tensor &x, int64_t rows, int64_t columns);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
