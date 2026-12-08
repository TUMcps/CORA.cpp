// derived_conv_transpose2d - the portable transposed convolution: the kernel's transpose, scattered
//
// The default of Tensor::conv_transpose2d for eigen and lean (libtorch has its own). The transposed
// kernel matrix (C kh kw, O) times the rows gives the entry of every patch; each input pixel then
// sums the entries of the patches that read it, in the order of conv_lists. The shapes are checked
// by Tensor::conv_transpose2d.
//
// Syntax:
//           X = derived::conv_transpose2d(Y, kernel, size, spec);
//
// Inputs:
//           Y - the rows of the convolution's outputs (N, O, Ho, Wo)
//           kernel - the convolution kernel (O, C / groups, kh, kw)
//           size - the height and the width (H, W) of the convolution's input
//           spec - the strides and the dilations as (height, width), the padding as (top, left,
//             bottom, right) and the groups
//
// Outputs:
//           X - the images (N, C, H, W), C = kernel channels times groups
//
// See also: conv_transpose2d, derived_conv_lists, derived_conv2d

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_kernel_matrix.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The kernel's transpose times the outputs gives the patches' values, folded onto the pixels.
Tensor derived::conv_transpose2d(const Tensor &y, const Tensor &kernel,
                                 const std::array<int64_t, 2> &size, const Tensor::ConvSpec &spec) {
    // 1. the sizes of output and input
    const int64_t N = y.size(0), O = y.size(1), H = size[0], W = size[1];
    // 2. the sizes of the kernel
    const int64_t kh = kernel.size(2), kw = kernel.size(3), KK = kh * kw;
    // 3. the channels of the result
    const int64_t C = kernel.size(1) * spec.groups;
    // 4. the input pixel of each output pixel and offset
    const ConvLists lists = conv_lists(H, W, kh, kw, spec);
    // 5. the number of output pixels
    const int64_t P = lists.Ho * lists.Wo;
    // 6. the patch entries: the transposed kernel matrix applied to the input
    const Tensor cols = priv_kernel_matrix(kernel, C, spec.groups)
                            .matrix_transpose()
                            .matmul(y.reshape({N, O, P}))
                            .reshape({N, C, KK * P});
    // 7. each input pixel sums its patch entries (and a zero for none)
    const Tensor padded = Tensor::concat({cols, cols.zeros_like({N, C, 1})}, 2);
    // 8. the sums, as the image
    return padded.take(lists.col2im, 2)
        .reshape({N, C, H * W, lists.fold})
        .sum(-1)
        .reshape({N, C, H, W});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
