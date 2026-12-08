// linear_layers - the linear layers of a NeuralNetwork: matrix, scaling, batch norm, pooling
//
// A linear layer maps rows h (..., in) to W h + b (..., out), so a zonotope, a polynomial zonotope
// or a Taylor model passes through it exactly. linear is the matrix layer, identity the gather of
// every input to its own output, elementwise_affine the factors and offsets of n values (one entry
// for all values, or one each), batch_norm the inference form (x - mean) / sqrt(var + epsilon) .*
// scale + offset per channel of a (channels, height, width) input, avg_pool2d the mean of each pool
// window per channel, and lip_constr_linear the map N (W x + b) with N = diag(1 / max(1, |W| 1 /
// lambda)). num_neurons and num_params count the neurons and the parameters. Raises
// Error::wrong_input_in_constructor for scale, offset or batch norm parameters of the wrong size,
// an input that is not (channels, height, width), a pool size below 1, a negative epsilon or a
// lambda that is not positive, and Error::not_supported if num_params is asked of a non-dense
// network.
//
// Syntax:
//           linear_layers() - the factories of Layer, e.g.
//           L = NeuralNetwork::Layer::linear(W, b);
//           L = NeuralNetwork::Layer::identity(n);
//           L = NeuralNetwork::Layer::elementwise_affine(scale, offset, n);
//           L = NeuralNetwork::Layer::batch_norm(scale, offset, mean, var, input);
//           L = NeuralNetwork::Layer::batch_norm(scale, offset, mean, var, input, epsilon);
//           L = NeuralNetwork::Layer::avg_pool2d(pool, input);
//           L = NeuralNetwork::Layer::avg_pool2d(pool, input, stride);
//           L = NeuralNetwork::Layer::avg_pool2d(pool, input, stride, pads);
//           L = NeuralNetwork::Layer::lip_constr_linear(W, b);
//           L = NeuralNetwork::Layer::lip_constr_linear(W, b, lambda);
//           counts = nn.num_neurons();
//           p = nn.num_params();
//
// Inputs:
//           nn - a network
//           W - weights (out, in)
//           b - bias (out)
//           n - the number of values of the layer
//           scale - factors, one entry or one per value (n), for batch_norm one per channel
//           offset - offsets, one entry or one per value (n), for batch_norm one per channel
//           mean - the means of a batch norm, one entry or one per channel
//           var - the variances of a batch norm, one entry or one per channel
//           input - the shape (channels, height, width) of the input in C order
//           epsilon - the offset of the variance (default numerics::kBatchNormEpsilon)
//           pool - the window (height, width) of the average pooling
//           stride - the stride of the window; default: the pool size
//           pads - the padding (top, left, bottom, right) of the input, default none
//           lambda - the Lipschitz bound, positive (default 1)
//
// Outputs:
//           L - the layer: a matrix, or a gather with factors, or a convolution
//           counts - the number of neurons in front of each layer and after the last (layers + 1)
//           p - the number of entries of all W and b
//
// See also: cora/nn/neural_network/neural_network.h, conv2d.cpp
//
// References: none (the layers of a network, no paper's algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nnLayer.m
// CORA: nn/layers/linear/nnLinearLayer.m
// CORA: nn/layers/linear/nnIdentityLayer.m
// CORA: nn/layers/linear/nnElementwiseAffineLayer.m
// CORA: nn/layers/linear/nnBatchNormLayer.m
// CORA: nn/layers/linear/nnAvgPool2DLayer.m
// CORA: nn/layers/linear/nnLipConstrLinearLayer.m
// CORA: nn/@neuralNetwork/getNumNeurons.m
// CORA: nn/@neuralNetwork/getNumParams.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "global/format.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether p has one entry or one per group.
bool aux_fits(const Tensor &p, int64_t groups) {
    return p.defined() && (p.numel() == 1 || p.numel() == groups);
}

/// The values p (one entry or one per group of `per` consecutive values) as one entry per value.
Tensor aux_expand(const Tensor &p, int64_t groups, int64_t per) {
    const Tensor column = p.reshape({p.numel(), 1}) + p.zeros_like({groups, per});
    return column.reshape({groups * per});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Layer::elementwise_affine are wrong.
void aux_check_inputs(const Tensor &scale, int64_t n, const Tensor &offset) {
    // CORA: scale and offset are scalars or vectors of the size of the input
    if (!(aux_fits(scale, n) && aux_fits(offset, n))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer::elementwise_affine: scale and offset need one entry or " +
                      std::to_string(n) + " entries, got " + shape_text(scale.shape()) + " and " +
                      shape_text(offset.shape()));
    }
}

/// Raises if the inputs of Layer::batch_norm are wrong.
void aux_check_inputs(const Tensor &scale, const Tensor &offset, const Tensor &mean,
                      const Tensor &var, const std::vector<int64_t> &input, double epsilon) {
    if (!(input.size() == 3 && epsilon >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer::batch_norm: the input is (channels, height, width), got " +
                      shape_text(input));
    }
    const int64_t C = input[0];
    if (!(aux_fits(scale, C) && aux_fits(offset, C) && aux_fits(mean, C) && aux_fits(var, C))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer::batch_norm: scale, offset, mean and variance need one entry or " +
                      std::to_string(C) + " entries (one per channel)");
    }
}

/// Raises if the inputs of Layer::avg_pool2d are wrong.
void aux_check_inputs(const std::vector<int64_t> &input, const std::array<int64_t, 2> &pool) {
    if (!(input.size() == 3 && pool[0] >= 1 && pool[1] >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer::avg_pool2d: the pool size is positive and the input (channels, "
                  "height, width), got " +
                      shape_text(input));
    }
}

/// Raises if the inputs of Layer::lip_constr_linear are wrong.
void aux_check_inputs(double lambda) {
    if (!(lambda > 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Layer::lip_constr_linear: lambda must be positive"));
    }
}

/// Raises if the inputs of NeuralNetwork::num_params are wrong.
void aux_check_inputs(const NeuralNetwork &self) {
    if (!(self.is_dense())) {
        CORA_FAIL(
            Error::not_supported,
            std::string("NeuralNetwork::num_params: only dense layers keep their parameters"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The layers --------------------------------------------------------------------------------------

NeuralNetwork::Layer NeuralNetwork::Layer::linear(const Tensor &W, const Tensor &b) {
    // check inputs
    InputChecks checks;

    // 1. the layer
    return Layer{W, b};
}

CORA_FROM_NUMBERS NeuralNetwork::Layer NeuralNetwork::Layer::identity(int64_t n) {
    // check inputs
    InputChecks checks;

    // 1. the gather of every input to its own output, without a bias
    std::vector<int64_t> index(static_cast<std::size_t>(n));
    // 2. the identity of the indices
    std::iota(index.begin(), index.end(), int64_t(0));
    // 3. the gather
    return gather(index, n, Tensor::zeros({n}));
}

NeuralNetwork::Layer NeuralNetwork::Layer::elementwise_affine(const Tensor &scale,
                                                              const Tensor &offset, int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(scale, n, offset);
    }

    // 1. a gather of every input to its own output with the factors
    std::vector<int64_t> index(static_cast<std::size_t>(n));
    // 2. the identity of the indices
    std::iota(index.begin(), index.end(), int64_t(0));
    // 3. the gather with the factors
    return gather(index, n, aux_expand(offset, n, 1), aux_expand(scale, n, 1));
}

NeuralNetwork::Layer NeuralNetwork::Layer::batch_norm(const Tensor &scale, const Tensor &offset,
                                                      const Tensor &mean, const Tensor &var,
                                                      const std::vector<int64_t> &input,
                                                      double epsilon) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(scale, offset, mean, var, input, epsilon);
    }

    // 1. the dimensions of the input
    const int64_t C = input[0], pixels = input[1] * input[2];

    // 2. the folded map per channel: factor = scale / sqrt(var + epsilon)
    const Tensor spread = (aux_expand(var, C, 1) + epsilon).sqrt();
    // 3. the factor per channel
    const Tensor factor = aux_expand(scale, C, 1).divide(spread);
    // 4. the shift per channel
    const Tensor shift = aux_expand(mean, C, 1).multiply(factor);
    // 5. the bias per channel
    const Tensor bias = aux_expand(offset, C, 1).subtract(shift);
    // 6. each channel's values over its pixels, as a gather with the factors
    return elementwise_affine(aux_expand(factor, C, pixels), aux_expand(bias, C, pixels),
                              C * pixels);
}

CORA_FROM_NUMBERS NeuralNetwork::Layer NeuralNetwork::Layer::avg_pool2d(
    const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
    const std::array<int64_t, 2> &stride, const std::array<int64_t, 4> &pads) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(input, pool);
    }

    // 1. the pooling as a depthwise convolution
    Conv2d spec;
    // 2. the stride, the window if none
    spec.stride = stride[0] > 0 ? stride : pool;
    // 3. the padding
    spec.pads = pads;
    // 4. one group per channel
    spec.groups = input[0];
    // 5. a depthwise kernel of ones over the window, scaled by its size
    const Tensor kernel = Tensor::ones({input[0], 1, pool[0], pool[1]}) / double(pool[0] * pool[1]);
    // 6. the layer for the output size
    const Layer probe = conv2d(kernel, Tensor::zeros({1}), input, spec, false);
    // 7. the layer
    return conv2d(kernel, Tensor::zeros({probe.outputs()}), input, spec);
}

NeuralNetwork::Layer NeuralNetwork::Layer::lip_constr_linear(const Tensor &W, const Tensor &b,
                                                             double lambda) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(lambda);
    }

    // 1. N = diag(1 / max(1, |W| 1 / lambda)) scales the rows of W and b
    const Tensor norm = (W.abs().sum(1) / lambda).maximum(1.0);
    // 2. the normalized layer
    return Layer{W.divide(norm.reshape({norm.numel(), 1})), b.divide(norm)};
}


// The counts --------------------------------------------------------------------------------------

std::vector<int64_t> NeuralNetwork::num_neurons() const {
    // check inputs
    InputChecks checks;

    // 1. the inputs of every layer, then the outputs of the last
    std::vector<int64_t> n;
    // 2. room for the sizes
    n.reserve(layers_.size() + 1);
    // 3. the inputs of the layers
    for (const Layer &layer : layers_) {
        n.push_back(layer.inputs());
    }
    // 4. the outputs of the last
    n.push_back(layers_.back().outputs());
    // 5. the sizes
    return n;
}

int64_t NeuralNetwork::num_params() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the count
    int64_t count = 0;
    // 2. the weights and biases counted
    for (const Layer &layer : layers_) {
        count += layer.W.numel() + layer.b.numel();
    }
    // 3. the count
    return count;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
