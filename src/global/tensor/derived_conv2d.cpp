// derived_conv2d - the portable 2-D convolution: patches times the kernel matrix
//
// The default of Tensor::conv2d for eigen and lean (libtorch has its own). The input and a zero for
// the padding are gathered into the patches of every output pixel (N, C kh kw, Ho Wo), and the
// kernel as a matrix (O, C kh kw), zero between the groups, multiplies them. The sums are those of
// matmul. The shapes are checked by Tensor::conv2d.
//
// Syntax:
//           Y = derived::conv2d(X, kernel, spec);
//
// Inputs:
//           X - images (N, C, H, W)
//           kernel - the convolution kernel (O, C / groups, kh, kw)
//           spec - the strides and the dilations as (height, width), the padding as (top, left,
//             bottom, right) and the groups
//
// Outputs:
//           Y - the convolved images (N, O, Ho, Wo)
//
// See also: conv2d, derived_conv_lists, derived_conv_transpose2d

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_kernel_matrix.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The patches of every output pixel (im2col) times the kernel as a matrix.
Tensor derived::conv2d(const Tensor &x, const Tensor &kernel, const Tensor::ConvSpec &spec) {
    // 1. the sizes of input and kernel
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    // 2. the sizes of the kernel
    const int64_t O = kernel.size(0), kh = kernel.size(2), kw = kernel.size(3), KK = kh * kw;
    // 3. the input pixel of each output pixel and offset
    const ConvLists lists = conv_lists(H, W, kh, kw, spec);
    // 4. the number of output pixels
    const int64_t P = lists.Ho * lists.Wo;
    // 5. the pixels and a zero (the padding), gathered as (N, C, KK, P)
    const Tensor padded = Tensor::concat({x.reshape({N, C, H * W}), x.zeros_like({N, C, 1})}, 2);
    // 6. the patches of every output pixel
    const Tensor patches = padded.take(lists.patch, 2).reshape({N, C * KK, P});
    // 7. the kernel matrix applied to the patches
    return priv_kernel_matrix(kernel, C, spec.groups)
        .matmul(patches)
        .reshape({N, O, lists.Ho, lists.Wo});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
