// priv_text - a helper of the functions of Tensor that several files share
//
// See also: priv_text.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>
#include <string>

namespace cora {

std::string priv_text(const Shape &s);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
