// backprop_zonotope_batch - the gradient of a loss on a batch of output zonotopes at the input's
//
// The gradients (grad_c, grad_gen) of a loss at the output set of a batch (the center, every
// generator and the radius of the interval center) go back through the layers to the gradients at
// the input's center and generators. Each linear layer maps them by W^T, each activation layer by
// the line of its neuron: with the lines held (not exact) the slope scales the gradients and the
// error generators' gradients stop; exact, the gradients also flow through the line's dependence on
// the neuron's bounds (slope, offset and error), as through the bounds' center and generators. The
// batch goes forward again (evaluate_zonotope_batch's propagation) and the weights are not updated
// (the network is immutable). An error without a generator (in the interval center) is the chain
// rule here, which differs from the manual pass of MATLAB, which is not the gradient of its loss
// there (docs/cora-differences.md). Raises Error::dimension_mismatch if the input sets or the
// output gradients do not have these shapes, and Error::not_supported if the gradients in the
// weights are asked for and the layers are no dense chain.
//
// Syntax:
//           g = nn.backprop_zonotope_batch(c, G, grad_c, grad_gen);
//           g = nn.backprop_zonotope_batch(c, G, grad_c, grad_gen, grad_dr);
//           g = nn.backprop_zonotope_batch(c, G, grad_c, grad_gen, grad_dr, options);
//           g = nn.backprop_zonotope_batch(c, G, grad_c, grad_gen, grad_dr, options, exact);
//           g = nn.backprop_zonotope_batch(c, G, grad_c, grad_gen, grad_dr, options, exact,
//             weights);
//
// Inputs:
//           nn - the network
//           c - the centers of the input sets (B, n)
//           G - the generators of the input sets (B, q, n)
//           grad_c - the gradient at the output's centers (B, m)
//           grad_gen - the gradient at the output's generators (B, q + errors, m)
//           grad_dr - the gradient at the interval center's radius (B, m), if any; optional
//           options - ZonotopeBatchOptions of the forward pass; optional
//           exact - through the lines' bounds too; optional, default false
//           weights - receives the gradients of the weights and biases of a dense chain
//
// Outputs:
//           g - the gradients at the input: the gradient at c (B, n) and at G (B, q, n)
//
// See also: cora/nn/neural_network/neural_network.h, evaluate_batch.cpp, priv_zono_batch.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
// CORA: nn/@neuralNetwork/backpropZonotopeBatch_.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/backpropZonotopeBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <string>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_backprop_zono are wrong.
void aux_check_inputs(WeightGradients *weights, const NeuralNetwork &nn, const Tensor &c,
                      const Tensor &G) {
    if (weights) {
        if (!(nn.is_dense() && nn.is_chain())) {
            CORA_FAIL(
                Error::not_supported,
                std::string(
                    "backprop_zonotope_batch with weights: the layers must be a dense chain"));
        }
    }
    if (!(c.ndim() == 2 && G.ndim() == 3 && c.shape()[1] == nn.input_dim() &&
          G.shape()[2] == nn.input_dim() && G.shape()[0] == c.shape()[0])) {
        CORA_FAIL(Error::dimension_mismatch,
                  "backprop_zonotope_batch: the input sets are (B, n) and (B, q, n) with n = " +
                      std::to_string(nn.input_dim()) + ", not " + shape_text(c.shape()) + " and " +
                      shape_text(G.shape()));
    }
}

/// Raises if the inputs of aux_backprop_zono are wrong.
void aux_check_gradients(const Tensor &grad_c, const ZonoPropagation &out, const Tensor &grad_gen,
                         const Tensor &grad_dr) {
    // the gradients are those of the output's center, generators and radius
    if (!(grad_c.shape() == out.c.shape() && grad_gen.shape() == out.G.shape() &&
          (!grad_dr.defined() || (out.dr.defined() && grad_dr.shape() == out.dr.shape())))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "backprop_zonotope_batch: the output's gradients are " +
                      shape_text(out.c.shape()) + " and " + shape_text(out.G.shape()) +
                      " (and the radius's, if an error has no generator), got " +
                      shape_text(grad_c.shape()) + " and " + shape_text(grad_gen.shape()));
    }
}

/// The backward pass of both overloads: with the weights' gradients when `weights` is given.
ZonotopeBatch aux_backprop_zono(const NeuralNetwork &nn, const Tensor &c, const Tensor &G,
                                const Tensor &grad_c, const Tensor &grad_gen, const Tensor &grad_dr,
                                const ZonotopeBatchOptions &options, bool exact,
                                WeightGradients *weights) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(weights, nn, c, G);
    }

    // the forward pass, recorded (with the inputs of the layers when the weights ask for them)
    ZonoNet zono = priv_batch_net(nn, G.shape()[1], options);
    zono.record_inputs = weights != nullptr;
    const ZonoPropagation out = zono.forward(c, Tensor(), G, Tensor(), nullptr, true);

    aux_check_gradients(grad_c, out, grad_gen, grad_dr);

    // a radius without a gradient has gradient 0
    const Tensor g_dr =
        out.dr.defined() ? (grad_dr.defined() ? grad_dr : out.dr.zeros_like()) : Tensor();
    return priv_backprop_set(out, zono, grad_c, grad_gen, g_dr, exact, weights);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The gradients of the sets ----------------------------------------------------------------------

ZonotopeBatch NeuralNetwork::backprop_zonotope_batch(const Tensor &c, const Tensor &G,
                                                     const Tensor &grad_c, const Tensor &grad_gen,
                                                     const Tensor &grad_dr,
                                                     const ZonotopeBatchOptions &options,
                                                     bool exact) const {
    // 1. the gradients through the zonotope batch
    return aux_backprop_zono(*this, c, G, grad_c, grad_gen, grad_dr, options, exact, nullptr);
}


// The gradients of the sets and of the weights ---------------------------------------------------

ZonotopeBatch NeuralNetwork::backprop_zonotope_batch(const Tensor &c, const Tensor &G,
                                                     const Tensor &grad_c, const Tensor &grad_gen,
                                                     const Tensor &grad_dr,
                                                     const ZonotopeBatchOptions &options,
                                                     bool exact, WeightGradients &weights) const {
    // 1. the gradients through the zonotope batch and the weights
    return aux_backprop_zono(*this, c, G, grad_c, grad_gen, grad_dr, options, exact, &weights);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
