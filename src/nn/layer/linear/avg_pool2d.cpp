// avg_pool2d - an average pooling layer of a neural network
//
//           y[c, p] = (1 / (kh kw)) sum_(k in window(p)) x[c, k]
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The mean of each pool window per channel, as a depthwise convolution of a
// kernel of ones; a stride of 0 is the pool size. Raises Error::wrong_input_in_constructor if the
// pool size is below 1 or the input is not (channels, height, width).
//
// Syntax:
//           L = AvgPool2d(pool, input);
//           L = AvgPool2d(pool, input, stride);
//           L = AvgPool2d(pool, input, stride, pads);
//
// Inputs:
//           pool - the window (height, width)
//           input - the shape (channels, height, width) of the input in C order
//           stride - the stride of the window; optional, default: the pool size ({0, 0})
//           pads - the padding (top, left, bottom, right) of the input; optional, default: none
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (CORA's paper is on the set evaluation, not the pooling)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnAvgPool2DLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/avg_pool2d.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "global/format.h"

#include <array>
#include <cstdint>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of AvgPool2d are wrong.
void aux_check_inputs(const std::vector<int64_t> &input, const std::array<int64_t, 2> &pool) {
    if (!(input.size() == 3 && pool[0] >= 1 && pool[1] >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the pool size is positive and the input (channels, "
                  "height, width), got " +
                      shape_text(input));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS AvgPool2d::AvgPool2d(const std::array<int64_t, 2> &pool,
                                       const std::vector<int64_t> &input,
                                       const std::array<int64_t, 2> &stride,
                                       const std::array<int64_t, 4> &pads) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(input, pool);
    }

    // 1. the pooling as a depthwise convolution: the stride (the window if none), the padding
    const Conv2dOptions options{stride[0] > 0 ? stride : pool, {1, 1}, pads, input[0]};
    // 2. a depthwise kernel of ones over the window, scaled by its size
    const Tensor kernel = Tensor::ones({input[0], 1, pool[0], pool[1]}) / double(pool[0] * pool[1]);
    // 3. the layer for the output size
    const Layer probe = aux_conv2d_layer(kernel, Tensor::zeros({1}), input, options, false);
    // 4. the layer
    static_cast<Layer &>(*this) =
        aux_conv2d_layer(kernel, Tensor::zeros({probe.outputs()}), input, options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
