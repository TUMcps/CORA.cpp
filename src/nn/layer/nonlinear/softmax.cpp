// softmax - the softmax, a layer of several steps of a neural network
//
//           y_i = e^(x_i - max x) / sum_j e^(x_j - max x) = 1 / sum_j e^(x_j - x_i)
//
// A layer of several steps of a network's list (layer.h): it expands into its pairs (linear map,
// activation), which read the layer before; its size is that of the layer before, at the start of a
// network its argument. It has no neuron by neuron activation: it is lowered, as the ONNX front end
// does, to the differences x_j - x_i with the exp activation (a gather and its residual), then
// their sums over j with the reciprocal 1 / max(s, 1) (a 1 x 1 convolution), which a set
// propagation encloses neuron by neuron. The two pairs are the same function as the softmax.
//
// Syntax:
//           L = Softmax();
//           L = Softmax(size);
//
// Inputs:
//           size - the number of inputs; optional, default: those of the layer before (-1)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (the paper CORA cites is on the set evaluation, evaluate.cpp)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnSoftmaxLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/softmax.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pairs (t, q) of n x n, t major: the t and the q of each.
std::pair<std::vector<int64_t>, std::vector<int64_t>> aux_pairs(int64_t n) {
    std::vector<int64_t> it, iq;
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t q = 0; q < n; ++q) {
            it.push_back(t);
            iq.push_back(q);
        }
    }
    return {it, iq};
}

/// The two pairs of the softmax on n values after the layer `previous`.
CORA_FROM_NUMBERS Block aux_steps(int64_t n, int64_t previous) {
    // exp(x_t - x_q) for every pair (t, q) at output t * n + q, without a bias
    const auto [it, iq] = aux_pairs(n);
    const Tensor zero = Tensor::zeros({n * n});
    // the gather of x_t reading the previous layer, and x_q times -1 as a residual
    Layer differences = Gather(it, n, zero);
    differences.source = previous;
    differences.residuals.push_back(
        {previous, std::make_shared<Layer>(Gather(iq, n, zero, Tensor::ones({n * n}).negative()))});
    // the sums over t by a 1 x 1 convolution (t the channels)
    const Layer sums = Conv2d(Tensor::ones({1, n, 1, 1}), Tensor::zeros({n}), {n, n, 1});
    return {{differences, sums}, {Activation::exp, Activation::reciprocal}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Softmax::Softmax(int64_t size) : AnyLayer(Activation::identity, "softmax", size, aux_steps) {}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
