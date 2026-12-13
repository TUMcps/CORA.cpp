// priv_check_conv - the check of the operands of a convolution
//
// Syntax:
//           priv_check_conv(x, kernel, spec, transposed);
//           priv_check_conv(x, kernel, spec, transposed, where);
//
// Inputs:
//           x - the input (N, C, H, W)
//           kernel - the kernel (O, C / groups, kh, kw), for conv_transpose2d (C, O / groups, ..)
//           spec - the strides, dilations, padding and groups
//           transposed - true for conv_transpose2d, false for conv2d
//           where - the place of the call, whose function the message names; optional (default:
//             the call)
//
// Outputs:
//           -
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

#include <cmath>
#include <cstdlib>
#include <source_location>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// The shapes of a convolution's operands, checked: the input's channels and the kernel's.
void priv_check_conv(const Tensor &x, const Tensor &kernel, const Tensor::ConvSpec &spec,
                     bool transposed, const std::source_location &where) {
    // 1. both operands on one backend and of one dtype
    detail::check_pair(x, kernel, where);
    // 2. strides, dilations and groups of at least 1, padding of at least 0
    const bool positive = spec.groups >= 1 && spec.stride[0] >= 1 && spec.stride[1] >= 1 &&
                          spec.dilation[0] >= 1 && spec.dilation[1] >= 1 && spec.pads[0] >= 0 &&
                          spec.pads[1] >= 0 && spec.pads[2] >= 0 && spec.pads[3] >= 0;
    // 3. no convolution where the ranks, the groups or the channels do not fit
    if (x.ndim() != 4 || kernel.ndim() != 4 || !positive || kernel.size(0) % spec.groups != 0 ||
        x.size(1) != (transposed ? kernel.size(0) : kernel.size(1) * spec.groups)) {
        CORA_FAIL_AT(Error::dimension_mismatch,
                     "needs (N, C, H, W), a kernel (O, C / groups, kh, kw) whose channels fit, "
                     "strides, dilations and groups of at least 1 and padding of at least 0",
                     where);
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
