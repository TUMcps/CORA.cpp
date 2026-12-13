// priv_check_conv - the check of the operands of a convolution
//
// See also: priv_check_conv.cpp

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

/// The shapes of a convolution's operands, checked: the input's channels and the kernel's.
void priv_check_conv(const Tensor &x, const Tensor &kernel, const Tensor::ConvSpec &spec,
                     bool transposed,
                     const std::source_location &where = std::source_location::current());

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
