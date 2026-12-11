// priv_activation_box - the image of an interval under an activation, neuron by neuron
//
// Syntax:
//           auto [lo, hi] = priv_activation_box(a, l, u);
//
// Inputs:
//           a - the activation
//           l - lower ends of the neurons' intervals (batch..., n)
//           u - upper ends of the neurons' intervals (batch..., n)
//
// Outputs:
//           lo - lower ends of the image (batch..., n)
//           hi - upper ends of the image (batch..., n)
//
// See also: priv_layers.h, evaluate_interval_batch.cpp, backprop.cpp
//
// References: none (interval arithmetic of the activations)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the interval propagation of CORA's train, differentiable in the weights

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/activation.h"
#include "nn/neural_network/private/priv_layers.h"

#include <utility>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

/// The image of the interval [l, u] under the activation (an interval function of each neuron).
std::pair<Tensor, Tensor> priv_activation_box(Activation a, const Tensor &l, const Tensor &u) {
    // 1. the image by the monotonicity of the activation
    switch (a) {
    case Activation::identity:
        return {l, u};
    case Activation::reciprocal:
        // 1 / max(x, 1) falls
        return {priv_apply(a, u), priv_apply(a, l)};
    case Activation::square: {
        // the least square is 0 where the interval crosses it
        const Tensor lo = l.square().minimum(u.square()), hi = l.square().maximum(u.square());
        const Tensor crosses =
            l.less_equal(l.zeros_like()).multiply(u.greater_equal(u.zeros_like()));
        return {Tensor::where(crosses, lo.zeros_like(), lo), hi};
    }
    case Activation::product:
        CORA_FAIL(Error::not_supported,
                  "NeuralNetwork: a product layer has no interval image here");
    case Activation::group_sort:
        CORA_FAIL(Error::not_supported, "NeuralNetwork: a group sort has no gradient bounds; CORA "
                                        "takes its derivative as 1 (unsound), backprop at points");
    default:
        // relu, sigmoid, tanh, exp, sign, floor, softplus, root and inv_sqrt_root rise
        return {priv_apply(a, l), priv_apply(a, u)};
    }
}


} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
