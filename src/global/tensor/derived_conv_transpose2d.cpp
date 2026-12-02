// derived_conv_transpose2d - the conv_transpose2d of derived
//
// Syntax:
//           res = T.derived_conv_transpose2d(y, kernel, size, spec);
//
// Inputs:
//           y - a Tensor
//           kernel - a Tensor
//           size - a std::array<int64_t, 2>
//           spec - a Tensor::ConvSpec
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_kernel_matrix.h"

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
