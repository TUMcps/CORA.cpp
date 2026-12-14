// priv_windows - a convolution or a gather on windows side by side, a step of verify
//
// The input splitting of verify (priv_zono_bounds.cpp) bounds the neurons of small windows of an
// image at once: the convolution maps the input pixels of each window to its output pixels, and a
// gather picks the inputs of each window. Both are layers whose rows have the windows as their
// first axis; their plans take over the lists of the convolution (priv_linear_plan.h). The caller
// gives a convolution and windows that fill their lists (private: no checks).
//
// Syntax:
//           W = priv_conv_windows(conv, out_pixels, m_out, in_pixels, m_in);
//           G = priv_gather_windows(index, m, inputs, like);
//
// Inputs:
//           conv - a convolution
//           out_pixels - the output pixels of each window, m_out each (-1: none)
//           m_out - the output pixels per window
//           in_pixels - the sorted input pixels of each window, m_in each (-1: none)
//           m_in - the input pixels per window
//           index - the input each output of a window reads (m per window); negative: 0
//           m - the outputs per window
//           inputs - the inputs per window
//           like - a tensor whose backend and dtype the zeros of the bias take
//
// Outputs:
//           W - the convolution of the windows side by side: rows (windows, ..., cin m_in) to
//             (windows, ..., cout m_out), channel-major, no bias
//           G - the gather of the windows side by side: rows (windows, ..., inputs) to (windows,
//             ..., m), no bias
//
// See also: priv_windows.cpp, priv_linear_plan.h, cora/nn/layer/layer.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the windows of this port's input splitting in verify

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"

#include <cstdint>
#include <vector>

namespace cora::nn {

/// A convolution on windows side by side: window w maps its `m_in` input pixels
/// `in_pixels[w m_in + t]` (sorted, then -1: none) to its `m_out` output pixels.
Layer priv_conv_windows(const Layer &conv, const std::vector<int64_t> &out_pixels, int64_t m_out,
                        const std::vector<int64_t> &in_pixels, int64_t m_in);

/// A gather per window: output s of window w is its input `index[w m + s]` (-1: 0) of `inputs`.
Layer priv_gather_windows(const std::vector<int64_t> &index, int64_t m, int64_t inputs,
                          const Tensor &like);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
