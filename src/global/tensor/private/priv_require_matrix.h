// priv_require_matrix - a helper of the functions of Tensor that several files share
//
// See also: priv_require_matrix.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {

void priv_require_matrix(const Tensor &t, const char *op);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
