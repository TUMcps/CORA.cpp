// evaluate_interval_batch - the outputs of a network over a batch of boxes, by interval arithmetic
//
// Gowal et al.'s interval bound propagation (CORA's evaluate on an interval batch): the box of
// each layer's pre-activation is its image under the layer (the midpoint through W and b, the
// radius through |W|), and an activation maps the box neuron by neuron (priv_activation_box). The
// result is differentiable on the torch backend, in the weights too (d|W| = sign(W)), which is
// what the interval-bound training of CORA (gowal, sabr) back-propagates by hand.
//
// Syntax:
//           evaluate_interval_batch() - the member of NeuralNetwork, e.g.
//           auto [yl, yu] = nn.evaluate_interval_batch(l, u);
//
// Inputs:
//           l, u - the boxes' bounds (B, in)
//
// Outputs:
//           yl, yu - the output bounds (B, out)
//
// See also: cora/nn/neural_network/neural_network.h, backprop.cpp
//
// References:
//    [1] S. Gowal, K. Dvijotham, R. Stanforth, R. Bunel, C. Qin, J. Uesato, R. Arandjelovic,
//        T. Mann, P. Kohli. "On the effectiveness of interval bound propagation for training
//        verifiably robust models", arXiv:1810.12715, 2018.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the interval propagation of CORA's train, differentiable in the weights

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/nn/neural_network/neural_network.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_layers.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> NeuralNetwork::evaluate_interval_batch(const Tensor &l,
                                                                 const Tensor &u) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(l.shape() == u.shape() && l.ndim() == 2 && l.shape()[1] == input_dim(),
               Error::dimension_mismatch, [&] {
                   return "evaluate_interval_batch: the box is rows (B, " +
                          std::to_string(input_dim()) + "), got " + shape_text(l.shape()) +
                          " and " + shape_text(u.shape());
               });
    CORA_CHECK(is_chain(), Error::not_supported, [] {
        return std::string(
            "evaluate_interval_batch: the layers must be a chain (no residuals or skips)");
    });
    // end of input checks ---

    Tensor lo = l, hi = u;
    for (std::size_t k = 0; k < layers_.size(); ++k) {
        // the layer's box: the midpoint through W and b, the radius through |W|
        const Tensor mid = (lo + hi) * 0.5, rad = (hi - lo) * 0.5;
        const Tensor c = layers_[k].rows(mid) + layers_[k].b, r = layers_[k].abs_rows(rad);
        std::tie(lo, hi) = priv_activation_box(activations_[k], c - r, c + r);
    }
    return {lo, hi};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
