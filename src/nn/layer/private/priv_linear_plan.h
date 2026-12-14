// priv_linear_plan - the plan of a convolution or a gather layer: index lists and kernel matrices
//
// A Layer that is a convolution or a gather holds no matrix but this plan (Layer::plan): the
// patches of a convolution's input (im2col) with its kernel as matrices, the folds of its transpose
// (col2im), a gather's index lists and factors, and the windows of priv_windows.h.
//
// See also: cora/nn/layer/layer.h, linear_map.cpp, priv_windows.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA multiplies a convolution's matrix; this port never builds it

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstdint>
#include <vector>

namespace cora::nn {

/// What a convolution or a gather needs per product: the index lists and the kernel as matrices.
struct LinearPlan {
    bool conv = false, transposed = false; ///< transposed: ConvTranspose, the convolution's W^T
    int64_t in = 0, out = 0;
    // a convolution: channels, pixels and kernel offsets; the patch and transposed index lists
    int64_t cin = 0, cout = 0, pixels_in = 0, pixels_out = 0, offsets = 0;
    // (col2im: the fold positions of each input pixel, into P offsets, fold of them)
    std::vector<int64_t> patch, col2im;
    int64_t fold = 1;
    Tensor K, abs_k, KT, abs_kt; ///< (cin offsets, cout) and its transpose (cout, cin offsets)
    // a gather: the input of each output, the fan outputs of each input (out: none)
    std::vector<int64_t> index, inverse;
    int64_t fan = 1;
    Tensor scale, abs_scale; ///< the factor of each output (1, out) and |factor|; undefined: 1
    /// A convolution's kernel (cout, cin / groups, kh, kw), its absolute values, its input and
    /// output sizes and its spec, for the tensors' own convolution (`native`: use it).
    Tensor kernel, abs_kernel;
    std::array<int64_t, 2> size{0, 0}, size_out{0, 0};
    Tensor::ConvSpec spec;
    bool native = false;
    /// The largest sum of |kernel| over the entries of one output (`mass_out`) and of one input
    /// channel (`mass_in`): the scale of the rounding of the native products of radii.
    double mass_out = 0, mass_in = 0;
    /// Windows side by side (priv_conv_windows, priv_gather_windows): the lists index all of them,
    /// the rows' first axis counts them, and `in`, `out` are one window's (0: none).
    int64_t windows = 0;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
