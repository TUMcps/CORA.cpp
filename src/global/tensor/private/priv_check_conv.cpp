// priv_check_conv - a helper of the functions of Tensor that several files share
//
// See also: priv_check_conv.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_check_conv.h"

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

/// The shapes of a convolution's operands, checked: the input's channels and the kernel's.
void priv_check_conv(const Tensor &x, const Tensor &kernel, const Tensor::ConvSpec &spec,
                     bool transposed) {
    const char *op = transposed ? "conv_transpose2d" : "conv2d";
    detail::check_pair(x, kernel, op);
    const bool positive = spec.groups >= 1 && spec.stride[0] >= 1 && spec.stride[1] >= 1 &&
                          spec.dilation[0] >= 1 && spec.dilation[1] >= 1 && spec.pads[0] >= 0 &&
                          spec.pads[1] >= 0 && spec.pads[2] >= 0 && spec.pads[3] >= 0;
    if (x.ndim() != 4 || kernel.ndim() != 4 || !positive || kernel.size(0) % spec.groups != 0 ||
        x.size(1) != (transposed ? kernel.size(0) : kernel.size(1) * spec.groups)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("CoraTensor::") + op +
                      ": needs (N, C, H, W), a kernel (O, C / groups, kh, kw) whose channels fit, "
                      "strides, dilations and groups of at least 1 and padding of at least 0");
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
