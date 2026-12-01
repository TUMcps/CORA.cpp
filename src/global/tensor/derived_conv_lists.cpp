// derived_conv_lists - the conv_lists of derived
//
// Syntax:
//           res = T.derived_conv_lists(H, W, kh, kw, spec);
//
// Inputs:
//           H - a int64_t
//           W - a int64_t
//           kh - a int64_t
//           kw - a int64_t
//           spec - a Tensor::ConvSpec
//
// Outputs:
//           res - a derived::ConvLists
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

// Each output pixel's patch of the input and each input pixel's entries of the patches.
derived::ConvLists derived::conv_lists(int64_t H, int64_t W, int64_t kh, int64_t kw,
                                       const Tensor::ConvSpec &spec) {
    const auto [sh, sw] = spec.stride;
    const auto [dh, dw] = spec.dilation;
    ConvLists lists;
    lists.Ho = (H + spec.pads[0] + spec.pads[2] - dh * (kh - 1) - 1) / sh + 1;
    lists.Wo = (W + spec.pads[1] + spec.pads[3] - dw * (kw - 1) - 1) / sw + 1;
    if (lists.Ho < 1 || lists.Wo < 1) return lists;
    const int64_t P = lists.Ho * lists.Wo, KK = kh * kw, HW = H * W;
    // the input pixel of each output pixel and offset, and the patch entries of each input pixel
    lists.patch.assign(std::size_t(P * KK), HW);
    std::vector<std::vector<int64_t>> entries(static_cast<std::size_t>(HW));
    for (int64_t oh = 0; oh < lists.Ho; ++oh)
        for (int64_t ow = 0; ow < lists.Wo; ++ow)
            for (int64_t a = 0; a < kh; ++a)
                for (int64_t c = 0; c < kw; ++c) {
                    const int64_t ih = oh * sh - spec.pads[0] + a * dh;
                    const int64_t iw = ow * sw - spec.pads[1] + c * dw;
                    if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                    // the patch entry of (offset, output pixel), offset-major
                    const int64_t o = oh * lists.Wo + ow, i = ih * W + iw, kk = a * kw + c;
                    lists.patch[std::size_t(kk * P + o)] = i;
                    entries[std::size_t(i)].push_back(kk * P + o);
                }
    // the transpose folds the patches back: each input pixel sums its entries (P KK: none)
    for (const std::vector<int64_t> &e : entries)
        lists.fold = std::max(lists.fold, int64_t(e.size()));
    lists.col2im.assign(std::size_t(HW * lists.fold), P * KK);
    for (std::size_t i = 0; i < entries.size(); ++i)
        for (std::size_t t = 0; t < entries[i].size(); ++t)
            lists.col2im[i * std::size_t(lists.fold) + t] = entries[i][t];
    return lists;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
