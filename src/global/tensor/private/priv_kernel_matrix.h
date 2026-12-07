// priv_kernel_matrix - a helper of the functions of Tensor that several files share
//
// See also: priv_kernel_matrix.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {

/// The kernel (O, C / groups, kh, kw) as the matrix (O, C kh kw) of the patches' entries
/// (channel-major), zero between the groups.
Tensor priv_kernel_matrix(const Tensor &kernel, int64_t C, int64_t groups);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
