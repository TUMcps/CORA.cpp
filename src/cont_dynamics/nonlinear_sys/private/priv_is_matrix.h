// priv_is_matrix - a helper of the functions of NonlinearSys that several files share
//
// See also: priv_is_matrix.cpp

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>


namespace cora::dynamics {

/// Whether x is a matrix (n, ...) whose number of columns is `columns` (any if negative).
bool priv_is_matrix(const Tensor &x, int64_t n, int64_t columns);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
