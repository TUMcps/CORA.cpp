// conv_transpose2d - the transpose of conv2d, the adjoint of the convolution
//
// Maps rows of a convolution's outputs back to its input: it is the matrix transpose of the linear
// map that conv2d applies to an input of H x W pixels, so each input pixel sums the kernel entries
// of all output pixels that read it. The rows must be a convolution's outputs for that input size:
// the Ho and Wo that conv2d would give, else Error::dimension_mismatch (also for the shapes and
// spec values that conv2d rejects). The operands must share backend, device and dtype. libtorch
// calls its own transposed convolution; eigen and lean scatter the patches and sum them.
//
// Syntax:
//           X = Y.conv_transpose2d(kernel, size);
//           X = Y.conv_transpose2d(kernel, size, spec);
//
// Inputs:
//           Y - the rows of the convolution's outputs (N, O, Ho, Wo)
//           kernel - the convolution kernel (O, C / groups, kh, kw)
//           size - the height and the width (H, W) of the convolution's input
//           spec - the strides and the dilations as (height, width), the padding as (top, left,
//             bottom, right) and the groups; optional, default: strides and dilations 1, no
//             padding, one group
//
// Outputs:
//           X - the images (N, C, H, W), C = kernel channels times groups
//
// See also: conv2d, matmul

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

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::conv_transpose2d(const Tensor &kernel, const std::array<int64_t, 2> &size_,
                                const ConvSpec &spec) const {
    // 1. input, kernel and spec fit together
    priv_check_conv(*this, kernel, spec, true);
    // 2. the height that a convolution of the given size would output
    const int64_t Ho = priv_conv_out(size_[0], kernel.size(2), spec, 0);
    // 3. the width that a convolution of the given size would output
    const int64_t Wo = priv_conv_out(size_[1], kernel.size(3), spec, 1);
    // 4. the input is the convolution's output of the given size
    if (size_[0] < 1 || size_[1] < 1 || Ho != size(2) || Wo != size(3)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "CoraTensor::conv_transpose2d: the rows are not the convolution's outputs of "
                  "an input of the given size");
    }
    // 5. the backend transposes the convolution
    return Tensor(impl_->conv_transpose2d(*kernel.impl_, size_, spec));
}

Tensor::Ptr Tensor::Impl::conv_transpose2d(const Impl &kernel, const std::array<int64_t, 2> &size,
                                           const ConvSpec &spec) const {
    // 1. the transposed convolution by scattering patches
    return derived::conv_transpose2d(Tensor(self()), Tensor(kernel.self()), size, spec).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
