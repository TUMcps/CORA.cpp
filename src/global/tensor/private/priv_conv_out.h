// priv_conv_out - a helper of the functions of Tensor that several files share
//
// See also: priv_conv_out.cpp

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

/// A convolution's outputs along an axis (0: height, 1: width) of `in` inputs and `k` offsets.
int64_t priv_conv_out(int64_t in, int64_t k, const Tensor::ConvSpec &spec, std::size_t axis);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
