// sensitivity - the Jacobian of a network at a point
//
// The chain rule through the layers in reverse: a forward pass computes z_k = W_k h_{k-1} + b_k,
// then J = I (out) becomes J diag(a_k'(z_k)) W_k for k = K, ..., 1, the order of CORA's
// calcSensitivity (a backward pass) and of CORALean's IntervalChain.sensitivity. A ReLU has the
// derivative 1 where its input is positive and 0 elsewhere (CORA's getDf(1) of
// nnLeakyReLULayer), sigmoid and tanh the derivative from the value, f (1 - f) and 1 - f^2. verify
// weighs the radius of each input dimension by the mean absolute entry of a column of this matrix
// (CORA's mean(abs(calcSensitivity(x)), 1)).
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/calcSensitivity.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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
std::vector<Tensor> aux_slopes(const std::vector<NeuralNetwork::Layer> &layers,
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
        CORA_FAIL(Error::dimension_mismatch, "sensitivity: the point must be a vector (" +
                                                 std::to_string(self.input_dim()) +
                                                 "), got the shape " + shape_text(x.shape()));
    }
    if (!(self.is_dense() && self.is_chain())) {
        CORA_FAIL(
            Error::not_supported,
            std::string("sensitivity: the layers must be a chain of matrices (Layer::dense)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The Jacobian ------------------------------------------------------------------------------------

Tensor NeuralNetwork::sensitivity(const Tensor &x) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x);
    }

    // 1. the forward pass: the derivative of each layer's activation
    const std::vector<Tensor> slopes = aux_slopes(layers_, activations_, x);
    // 2. from the output back, J diag(a_k'(z_k)) W_k (CORALean's IntervalChain.sensitivity)
    Tensor J = x.eye_like(output_dim());
    // 3. the layers in reverse
    for (std::size_t k = layers_.size(); k-- > 0;) {
        J = J.multiply(slopes[k]).matmul(layers_[k].W);
    }
    // 4. the Jacobian
    return J;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
