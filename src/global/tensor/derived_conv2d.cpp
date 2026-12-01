// derived_conv2d - the conv2d of derived
//
// Syntax:
//           res = T.derived_conv2d(x, kernel, spec);
//
// Inputs:
//           x - a Tensor
//           kernel - a Tensor
//           spec - a Tensor::ConvSpec
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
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

// The patches of every output pixel (im2col) times the kernel as a matrix.
Tensor derived::conv2d(const Tensor &x, const Tensor &kernel, const Tensor::ConvSpec &spec) {
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t O = kernel.size(0), kh = kernel.size(2), kw = kernel.size(3), KK = kh * kw;
    const ConvLists lists = conv_lists(H, W, kh, kw, spec);
    const int64_t P = lists.Ho * lists.Wo;
    // the pixels and a zero (the padding), gathered as (N, C, KK, P)
    const Tensor padded = Tensor::concat({x.reshape({N, C, H * W}), x.zeros_like({N, C, 1})}, 2);
    const Tensor patches = padded.take(lists.patch, 2).reshape({N, C * KK, P});
    return priv_kernel_matrix(kernel, C, spec.groups)
        .matmul(patches)
        .reshape({N, O, lists.Ho, lists.Wo});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
