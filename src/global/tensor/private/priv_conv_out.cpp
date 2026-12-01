// priv_conv_out - a helper of the functions of Tensor that several files share
//
// See also: priv_conv_out.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_conv_out.h"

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


// ===========================================  MAIN  =========================================== //

/// A convolution's outputs along an axis (0: height, 1: width) of `in` inputs and `k` offsets.
int64_t priv_conv_out(int64_t in, int64_t k, const Tensor::ConvSpec &spec, std::size_t axis) {
    const int64_t padded = in + spec.pads[axis] + spec.pads[axis + 2];
    return (padded - spec.dilation[axis] * (k - 1) - 1) / spec.stride[axis] + 1;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
