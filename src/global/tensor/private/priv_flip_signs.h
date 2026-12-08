// priv_flip_signs - a helper of the functions of Tensor that several files share
//
// See also: priv_flip_signs.cpp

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

/// 1 where x < 0, else -1 times that plus one: the signs -1 and 1 that make x nonnegative.
Tensor priv_flip_signs(const Tensor &x);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
