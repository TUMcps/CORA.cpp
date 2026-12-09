// evaluate_interval_batch - the outputs of a network over intervals, by interval arithmetic
//
// Gowal et al.'s interval bound propagation: the interval of
// each layer's pre-activation is its image under the layer (the midpoint through W and b, the
// radius through |W|), and an activation maps the interval neuron by neuron (priv_activation_box).
// The result is differentiable on the torch backend, in the weights too (d|W| = sign(W)), which is
// what the interval-bound training (gowal, sabr) back-propagates. Raises Error::dimension_mismatch
// unless the intervals are rows (B, in) of the network's input size, and Error::not_supported if
// the layers are no chain (residuals or skips).
//
// Syntax:
//           [yl, yu] = nn.evaluate_interval_batch(l, u);
//
// Inputs:
//           nn - the network
//           l - the lower ends of the intervals (B, in)
//           u - the upper ends of the intervals (B, in)
//
// Outputs:
//           yl - the lower ends of the output intervals (B, out)
//           yu - the upper ends of the output intervals (B, out)
//
// See also: cora/nn/neural_network/neural_network.h, backprop.cpp
//
// References:
//    [1] S. Gowal, K. Dvijotham, R. Stanforth, R. Bunel, C. Qin, J. Uesato, R. Arandjelovic,
//        T. Mann, P. Kohli. "On the effectiveness of interval bound propagation for training
//        verifiably robust models", arXiv:1810.12715, 2018.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the interval propagation of CORA's train, differentiable in the weights

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cstddef>
#include <string>
#include <tuple>
#include <utility>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::evaluate_interval_batch are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Tensor &l, const Tensor &u) {
    if (!(l.shape() == u.shape() && l.ndim() == 2 && l.shape()[1] == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "evaluate_interval_batch: the interval is rows (B, " +
                                                 std::to_string(self.input_dim()) + "), got " +
                                                 shape_text(l.shape()) + " and " +
                                                 shape_text(u.shape()));
    }
    if (!(self.is_chain())) {
        CORA_FAIL(
            Error::not_supported,
            std::string(
                "evaluate_interval_batch: the layers must be a chain (no residuals or skips)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> NeuralNetwork::evaluate_interval_batch(const Tensor &l,
                                                                 const Tensor &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, l, u);
    }

    // 1. the bounds at the input
    Tensor lo = l, hi = u;
    // 2. the layers in turn
    for (std::size_t k = 0; k < layers_.size(); ++k) {
        // the layer's interval: the midpoint through W and b, the radius through |W|
        const Tensor mid = (lo + hi) * 0.5, rad = (hi - lo) * 0.5;
        const Tensor c = layers_[k].rows(mid) + layers_[k].b, r = layers_[k].abs_rows(rad);
        std::tie(lo, hi) = priv_activation_box(activations_[k], c - r, c + r);
    }
    // 3. the bounds at the output
    return {lo, hi};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
