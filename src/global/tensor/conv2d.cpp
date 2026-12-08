// conv2d - the 2-D convolution of a batch of images with a kernel
//
// The cross-correlation as ONNX's Conv, with zero padding: for the output pixel (oh, ow) of image n
// and output channel o, the sum over the group's channels c and the kernel offsets (a, b) of the
// input at (oh stride_h - top + a dilation_h, ow stride_w - left + b dilation_w), times the kernel
// entry. The output has Ho = (H + top + bottom - dilation_h (kh - 1) - 1) / stride_h + 1 rows
// (rounded down), and Wo columns likewise. A wrong shape, a stride, dilation or group below 1, a
// negative padding or an output without a pixel raises Error::dimension_mismatch. The operands must
// share backend, device and dtype. libtorch calls its own convolution; eigen and lean gather the
// patches and multiply.
//
// Syntax:
//           Y = X.conv2d(kernel);
//           Y = X.conv2d(kernel, spec);
//
// Inputs:
//           X - images (N, C, H, W)
//           kernel - the convolution kernel (O, C / groups, kh, kw)
//           spec - the strides and the dilations as (height, width), the padding as (top, left,
//             bottom, right) and the groups; optional, default: strides and dilations 1, no
//             padding, one group
//
// Outputs:
//           Y - the convolved images (N, O, Ho, Wo)
//
// See also: conv_transpose2d, matmul

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_check_conv.h"
#include "global/tensor/private/priv_conv_out.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::conv2d(const Tensor &kernel, const ConvSpec &spec) const {
    // 1. input, kernel and spec fit together
    priv_check_conv(*this, kernel, spec, false);
    // 2. the output height
    const int64_t Ho = priv_conv_out(size(2), kernel.size(2), spec, 0);
    // 3. the output width
    const int64_t Wo = priv_conv_out(size(3), kernel.size(3), spec, 1);
    // 4. the output has at least one pixel
    if (Ho < 1 || Wo < 1) {
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::conv2d: the output has no pixel");
    }
    // 5. the backend convolves
    return Tensor(impl_->conv2d(*kernel.impl_, spec));
}

// the convolutions by their patches
Tensor::Ptr Tensor::Impl::conv2d(const Impl &kernel, const ConvSpec &spec) const {
    // 1. the convolution by gathering patches
    return derived::conv2d(Tensor(self()), Tensor(kernel.self()), spec).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
