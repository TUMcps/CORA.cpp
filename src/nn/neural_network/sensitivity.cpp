// sensitivity - the Jacobian of a network at a point
//
// The chain rule through the layers in reverse: a forward pass computes z_k = W_k h_{k-1} + b_k,
// then J = I (out) becomes J diag(a_k'(z_k)) W_k for k = K, ..., 1, a backward pass. A ReLU has
// the derivative 1 where its input is positive and 0 elsewhere, sigmoid and tanh the derivative
// from the value, f (1 - f) and 1 - f^2. verify weighs the radius of each input dimension by the
// mean absolute entry of a column of this matrix.
//
// Syntax:
//           J = nn.sensitivity(x);
//
// Inputs:
//           x - the point (in)
//
// Outputs:
//           J - the Jacobian (out, in)
//
// See also: cora/nn/neural_network/neural_network.h, evaluate.cpp
//
// References:
//    [1] J. M. Zurada, A. Malinowski, I. Cloete. "Sensitivity analysis for minimization of input
//        data dimension for feedforward neural network", ISCAS 1994, vol. 6, pp. 447-450.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/calcSensitivity.m
// CORALean: NN/Operations/IntervalChainSensitivityFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The forward pass at the point: each layer's slope, the derivative of its activation at its
/// pre-activation z_k = W_k h + b_k, transposed to a row.
std::vector<Tensor> aux_slopes(const std::vector<Layer> &layers,
                               const std::vector<Activation> &activations, const Tensor &x) {
    std::vector<Tensor> slopes;
    slopes.reserve(layers.size());
    Tensor h = x.expand_dims(-1);
    for (std::size_t k = 0; k < layers.size(); ++k) {
        const Tensor z = layers[k].W.matmul(h) + layers[k].b.expand_dims(-1);
        const PrivDerivative d = priv_activation_derivative(activations[k], z);
        h = d.value;
        slopes.push_back(d.derivative.matrix_transpose());
    }
    return slopes;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::sensitivity are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Tensor &x) {
    if (!(x.shape() == std::vector<int64_t>({self.input_dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, "the point must be a vector (" +
                                                 std::to_string(self.input_dim()) +
                                                 "), got the shape " + shape_text(x.shape()));
    }
    if (!(self.is_dense() && self.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  std::string("the layers must be a chain of matrices (Layer::dense)"));
    }
}

/// The norm per neuron of the Jacobian to its input.
std::vector<std::vector<double>> aux_neuron_norms(const std::vector<Layer> &layers,
                                                  const std::vector<Activation> &activations,
                                                  const Tensor &x) {
    // from the output back: the Jacobian to the input of each activation, then through its weight
    const std::vector<Tensor> slopes = aux_slopes(layers, activations, x);
    std::vector<std::vector<double>> norms(layers.size());
    Tensor J = x.eye_like(layers.back().outputs());
    for (std::size_t k = layers.size(); k-- > 0;) {
        J = J.multiply(slopes[k]);
        norms[k] = J.square().sum(-2).sqrt().data();
        J = J.matmul(layers[k].W);
    }
    return norms;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<double>> priv_neuron_sensitivity(const std::vector<Layer> &layers,
                                                         const std::vector<Activation> &activations,
                                                         const Tensor &x) {
    // check inputs
    InputChecks checks;

    // 1. the norm per neuron of the Jacobian to its input
    return aux_neuron_norms(layers, activations, x);
}


// The Jacobian ------------------------------------------------------------------------------------

Tensor NeuralNetwork::sensitivity(const Tensor &x) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x);
    }

    // 1. the forward pass: the derivative of each layer's activation
    const std::vector<Tensor> slopes = aux_slopes(pairs_.layers, pairs_.activations, x);
    // 2. from the output back, J diag(a_k'(z_k)) W_k
    Tensor J = x.eye_like(output_dim());
    // 3. the layers in reverse
    for (std::size_t k = pairs_.layers.size(); k-- > 0;) {
        J = J.multiply(slopes[k]).matmul(pairs_.layers[k].W);
    }
    // 4. the Jacobian
    return J;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
