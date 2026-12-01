// priv_check_conv - a helper of the functions of Tensor that several files share
//
// See also: priv_check_conv.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

namespace cora {

/// The shapes of a convolution's operands, checked: the input's channels and the kernel's.
void priv_check_conv(const Tensor &x, const Tensor &kernel, const Tensor::ConvSpec &spec,
                     bool transposed);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
