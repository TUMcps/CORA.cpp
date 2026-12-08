// derived_conv_lists - the index lists of a convolution of H x W pixels with a kh x kw kernel
//
// For every kernel offset and output pixel, the input pixel it reads (or the padding), and for
// every input pixel the entries of the patches that read it. Both are in the row-major numbering of
// the pixels (row * W + column); the padding and an unused entry take the index one past the last.
// The lists are those of conv2d and conv_transpose2d; an output without a pixel gives empty lists.
//
// Syntax:
//           lists = derived::conv_lists(H, W, kh, kw, spec);
//
// Inputs:
//           H - the height of the input, in pixels
//           W - the width of the input, in pixels
//           kh - the height of the kernel
//           kw - the width of the kernel
//           spec - the strides and the dilations as (height, width), the padding as (top, left,
//             bottom, right) and the groups
//
// Outputs:
//           lists - the struct ConvLists with Ho - the height of the output Wo - the width of the
//             output patch - per offset (row-major in kh, kw), then per output pixel, the input
//             pixel or H W col2im - per input pixel, `fold` patch entries (offset * Ho Wo + output
//             pixel), padded with Ho Wo kh kw fold - the largest number of patch entries of one
//             input pixel, at least 1
//
// See also: derived_conv2d, derived_conv_transpose2d

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace cora {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The size of the output along one axis: how often the dilated kernel fits into the padded input.
int64_t aux_output_extent(int64_t size, int64_t kernel, int64_t pad_before, int64_t pad_after,
                          int64_t stride, int64_t dilation) {
    return (size + pad_before + pad_after - dilation * (kernel - 1) - 1) / stride + 1;
}

/// Fills the input pixel of each output pixel and offset in lists.patch (H W: none), and returns
/// the patch entries of each input pixel.
std::vector<std::vector<int64_t>> aux_patches(int64_t H, int64_t W, int64_t kh, int64_t kw,
                                              const Tensor::ConvSpec &spec,
                                              derived::ConvLists &lists) {
    const auto [sh, sw] = spec.stride;
    const auto [dh, dw] = spec.dilation;
    const int64_t P = lists.Ho * lists.Wo, KK = kh * kw, HW = H * W;
    lists.patch.assign(std::size_t(P * KK), HW);
    std::vector<std::vector<int64_t>> entries(static_cast<std::size_t>(HW));
    for (int64_t oh = 0; oh < lists.Ho; ++oh) {
        for (int64_t ow = 0; ow < lists.Wo; ++ow) {
            for (int64_t a = 0; a < kh; ++a) {
                for (int64_t c = 0; c < kw; ++c) {
                    const int64_t ih = oh * sh - spec.pads[0] + a * dh;
                    const int64_t iw = ow * sw - spec.pads[1] + c * dw;
                    if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                        continue;
                    }
                    // the patch entry of (offset, output pixel), offset-major
                    const int64_t o = oh * lists.Wo + ow, i = ih * W + iw, kk = a * kw + c;
                    lists.patch[std::size_t(kk * P + o)] = i;
                    entries[std::size_t(i)].push_back(kk * P + o);
                }
            }
        }
    }
    return entries;
}

/// The most entries of one input pixel (at least 1): the transpose folds the patches back by
/// summing them.
int64_t aux_fold_size(const std::vector<std::vector<int64_t>> &entries) {
    int64_t fold = 1;
    for (const std::vector<int64_t> &e : entries) {
        fold = std::max(fold, int64_t(e.size()));
    }
    return fold;
}

// The entries of each input pixel as rows of fold (P KK: none).
std::vector<int64_t> aux_col2im(const std::vector<std::vector<int64_t>> &entries, int64_t fold,
                                int64_t none) {
    std::vector<int64_t> col2im(entries.size() * std::size_t(fold), none);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        for (std::size_t t = 0; t < entries[i].size(); ++t) {
            col2im[i * std::size_t(fold) + t] = entries[i][t];
        }
    }
    return col2im;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Each output pixel's patch of the input and each input pixel's entries of the patches.
derived::ConvLists derived::conv_lists(int64_t H, int64_t W, int64_t kh, int64_t kw,
                                       const Tensor::ConvSpec &spec) {
    // 1. the lists
    ConvLists lists;
    // 2. the height of the output
    lists.Ho =
        aux_output_extent(H, kh, spec.pads[0], spec.pads[2], spec.stride[0], spec.dilation[0]);
    // 3. the width of the output
    lists.Wo =
        aux_output_extent(W, kw, spec.pads[1], spec.pads[3], spec.stride[1], spec.dilation[1]);
    // 4. an empty output has empty lists
    if (lists.Ho < 1 || lists.Wo < 1) {
        return lists;
    }
    // 5. the input pixel of each output pixel and offset, and the patch entries of each input pixel
    const std::vector<std::vector<int64_t>> entries = aux_patches(H, W, kh, kw, spec, lists);
    // 6. the transpose folds the patches back: each input pixel sums its entries
    lists.fold = aux_fold_size(entries);
    // 7. the entries of each input pixel (none: the zero entry)
    lists.col2im = aux_col2im(entries, lists.fold, lists.Ho * lists.Wo * kh * kw);
    // 8. result
    return lists;
}

} // namespace cora


// ---------------------------------------  END OF CODE  ---------------------------------------- //
