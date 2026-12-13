// priv_require_matrix - the refusal of a tensor that is no matrix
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
#include <source_location>

namespace cora {

void priv_require_matrix(const Tensor &t,
                         const std::source_location &where = std::source_location::current());

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
