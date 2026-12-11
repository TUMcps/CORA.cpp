// nonlinear_layers - the exp, softmax, max pooling, softplus, root and group sort layers
//
// A layer of this toolbox is an affine map and an activation. Exp is the identity map with the exp
// activation, softplus (sharpness k) k x, the softplus activation, then 1 / k, root and
// inv_sqrt_root the identity map with the root and inverse square root activations, group sort the
// identity map with the group sort activation (points and backpropagation only, no set version).
// Softmax and max pooling have no neuron by neuron activation: they are lowered, as the ONNX front
// end does, to affine layers with the activations exp, reciprocal and relu, which the set
// propagation encloses neuron by neuron (a softmax is 1 / sum_j exp(x_j - x_i), a maximum is max(a,
// b) = b + relu(a - b)). The layers of a block are numbered from the one after the layer
// `previous`, so that the residuals of the max pool name their sources. Raises
// Error::wrong_input_in_constructor if a softmax has no input value, a softplus has no n >= 1 or a
// finite sharpness above 0, a group sort has no n >= 1 or group size >= 1, or the pool of a max
// pooling does not fit into the input (channels, height, width).
//
// Syntax:
//           nonlinear_layers() - the factories of the blocks, e.g.
//           B = NeuralNetwork::exp_layer(n);
//           B = NeuralNetwork::exp_layer(n, previous);
//           B = NeuralNetwork::softmax_layer(n);
//           B = NeuralNetwork::softmax_layer(n, previous);
//           B = NeuralNetwork::max_pool2d_layer(pool, input);
//           B = NeuralNetwork::max_pool2d_layer(pool, input, stride);
//           B = NeuralNetwork::max_pool2d_layer(pool, input, stride, previous);
//           B = NeuralNetwork::softplus_layer(n);
//           B = NeuralNetwork::softplus_layer(n, sharpness);
//           B = NeuralNetwork::softplus_layer(n, sharpness, previous);
//           B = NeuralNetwork::root_layer(n);
//           B = NeuralNetwork::root_layer(n, previous);
//           B = NeuralNetwork::inv_sqrt_root_layer(n);
//           B = NeuralNetwork::inv_sqrt_root_layer(n, previous);
//           B = NeuralNetwork::group_sort_layer(n);
//           B = NeuralNetwork::group_sort_layer(n, group_size);
//           B = NeuralNetwork::group_sort_layer(n, group_size, previous);
//           NeuralNetwork nn(NeuralNetwork::softmax_layer(10));
//
// Inputs:
//           n - the number of values
//           pool - the window (height, width) of the max pooling
//           input - the shape (channels, height, width) of the input in C order
//           stride - the stride of the window; default: the pool size
//           sharpness - the sharpness k of the softplus, finite and positive (default 1)
//           group_size - the number of consecutive neurons sorted together (default 2)
//           previous - the layer that the block reads; -1: the network's input (default)
//
// Outputs:
//           B - the layers and their activations
//
// See also: cora/nn/neural_network/neural_network.h, conv2d.cpp
//
// References: none (the layers of a network, no paper's algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnExpLayer.m
// CORA: nn/layers/nonlinear/nnSoftmaxLayer.m
// CORA: nn/layers/nonlinear/nnMaxPool2DLayer.m
// CORA: nn/layers/nonlinear/nnSoftPlusLayer.m
// CORA: nn/layers/nonlinear/nnRootLayer.m
// CORA: nn/layers/nonlinear/nnInvSqrtRootLayer.m
// CORA: nn/layers/nonlinear/nnGroupSortLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "global/format.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Layer = NeuralNetwork::Layer;


// The helpers -------------------------------------------------------------------------------------

/// The zeros of n values.
CORA_FROM_NUMBERS Tensor aux_zeros(int64_t n) { return Tensor::zeros({n}); }

/// The tensor of the values with the shape.
CORA_FROM_NUMBERS Tensor aux_tensor(const std::vector<double> &values,
                                    const std::vector<int64_t> &shape) {
    return Tensor::from_data(values, shape);
}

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

/// A grouped convolution of one max-pool round: row j of `rows` (m, items) per channel, over the
/// window (first round) or one item per channel and pixel (the others).
CORA_FROM_NUMBERS Layer aux_round_conv(const std::vector<std::vector<double>> &rows,
                                       int64_t channels, int64_t items,
                                       const std::vector<int64_t> &from,
                                       const NeuralNetwork::Conv2d &spec,
                                       const std::array<int64_t, 2> &pool, bool first,
                                       int64_t pixels) {
    const int64_t m = int64_t(rows.size());
    // channel ch's kernels are the rows (the kernel tiled over the channels)
    std::vector<double> data;
    for (int64_t ch = 0; ch < channels; ++ch) {
        for (const std::vector<double> &row : rows) {
            data.insert(data.end(), row.begin(), row.end());
        }
    }
    const std::vector<int64_t> shape = first
                                           ? std::vector<int64_t>{channels * m, 1, pool[0], pool[1]}
                                           : std::vector<int64_t>{channels * m, items, 1, 1};
    return Layer::conv2d(aux_tensor(data, shape), Tensor::zeros({channels * m * pixels}), from,
                         spec);
}


// The max pooling rounds --------------------------------------------------------------------------

/// The geometry of a max pooling: the windows of the stride over the input (channels, height,
/// width).
struct Pooling {
    std::array<int64_t, 2> pool, stride;
    std::vector<int64_t> input;
    int64_t channels, ho, wo, pixels;
};

/// Where a round stands: the index of the layer it reads, the items of each window, and whether it
/// is the first (it reads the image).
struct PoolRound {
    int64_t src, items;
    bool first;
};

/// The geometry: the stride is the pool where none is given.
Pooling aux_pooling(const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
                    const std::array<int64_t, 2> &stride_) {
    const std::array<int64_t, 2> stride = stride_[0] > 0 ? stride_ : pool;
    const int64_t ho = (input[1] - pool[0]) / stride[0] + 1,
                  wo = (input[2] - pool[1]) / stride[1] + 1;
    return {pool, stride, input, input[0], ho, wo, ho * wo};
}

/// The kernels of a round: the differences a - b of each pair, and the second items of the pairs
/// (an odd last item goes on as it is).
struct RoundRows {
    std::vector<std::vector<double>> diff, pick;
};

/// The rows of the kernels of a round of the given items.
RoundRows aux_round_rows(int64_t items) {
    const int64_t pairs = items / 2, left = items % 2;
    RoundRows r{
        std::vector<std::vector<double>>(size_t(pairs), std::vector<double>(size_t(items), 0.0)),
        std::vector<std::vector<double>>(size_t(pairs + left),
                                         std::vector<double>(size_t(items), 0.0))};
    for (int64_t j = 0; j < pairs; ++j) {
        r.diff[size_t(j)][size_t(2 * j)] = 1.0;
        r.diff[size_t(j)][size_t(2 * j + 1)] = -1.0;
        r.pick[size_t(j)][size_t(2 * j + 1)] = 1.0;
    }
    if (left) {
        r.pick[size_t(pairs)][size_t(items - 1)] = 1.0;
    }
    return r;
}

/// One round: the ReLU of the differences, then the join b + relu(a - b); a 1 x 1 window is only
/// a selection.
CORA_FROM_NUMBERS void aux_pool_round(NeuralNetwork::Block &block, const Pooling &P,
                                      int64_t previous, PoolRound &round) {
    const int64_t channels = P.channels, items = round.items, src = round.src;
    const int64_t pairs = items / 2, left = items % 2;
    NeuralNetwork::Conv2d spec;
    spec.groups = channels;
    if (round.first) {
        spec.stride = P.stride;
    }
    // the input of the round: the image, then one item per channel and pixel
    const std::vector<int64_t> from =
        round.first ? P.input : std::vector<int64_t>{channels * items, P.ho, P.wo};
    // a 1 x 1 window: the selection only
    if (pairs == 0) {
        Layer pick =
            aux_round_conv({{1.0}}, channels, items, from, spec, P.pool, round.first, P.pixels);
        pick.source = src;
        block.layers.push_back(pick);
        block.activations.push_back(Activation::identity);
        round.items = 1;
        round.first = false;
        return;
    }
    const RoundRows rows = aux_round_rows(items);
    // the ReLU layer of the differences
    Layer relu =
        aux_round_conv(rows.diff, channels, items, from, spec, P.pool, round.first, P.pixels);
    relu.source = src;
    block.layers.push_back(relu);
    block.activations.push_back(Activation::relu);
    const int64_t relu_index = previous + int64_t(block.layers.size());
    // the ReLU of pair j at item j of each channel, 0 at an odd last item
    std::vector<int64_t> index;
    for (int64_t ch = 0; ch < channels; ++ch) {
        for (int64_t j = 0; j < pairs + left; ++j) {
            for (int64_t p = 0; p < P.pixels; ++p) {
                index.push_back(j < pairs ? (ch * pairs + j) * P.pixels + p : -1);
            }
        }
    }
    const int64_t size = channels * (pairs + left) * P.pixels;
    Layer join = Layer::gather(index, channels * pairs * P.pixels, aux_zeros(size));
    join.source = relu_index;
    // b + relu(a - b): the second items are the residual, read from where the round began
    join.residuals.push_back(
        {src, std::make_shared<Layer>(aux_round_conv(rows.pick, channels, items, from, spec, P.pool,
                                                     round.first, P.pixels))});
    block.layers.push_back(join);
    block.activations.push_back(Activation::identity);
    round.src = previous + int64_t(block.layers.size());
    round.items = pairs + left;
    round.first = false;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::softmax_layer are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Layer softmax_layer: the input needs a value"));
    }
}

/// Raises if the inputs of NeuralNetwork::softplus_layer are wrong.
void aux_check_inputs(int64_t n, double sharpness) {
    // n values and a positive sharpness
    if (!(n >= 1 && sharpness > 0 && std::isfinite(sharpness))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer softplus_layer: n >= 1 and a finite sharpness > 0, got n = " +
                      std::to_string(n) + " and k = " + std::to_string(sharpness));
    }
}

/// Raises if the inputs of NeuralNetwork::group_sort_layer are wrong.
void aux_check_inputs(int64_t n, int64_t group_size) {
    if (!(n >= 1 && group_size >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer group_sort_layer: n >= 1 and a group size >= 1, got " + std::to_string(n) +
                      " and " + std::to_string(group_size));
    }
}

/// Raises if the inputs of NeuralNetwork::max_pool2d_layer are wrong.
void aux_check_inputs(const std::vector<int64_t> &input, const std::array<int64_t, 2> &pool) {
    if (!(input.size() == 3 && pool[0] >= 1 && pool[1] >= 1 && input[1] >= pool[0] &&
          input[2] >= pool[1])) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer max_pool2d_layer: the pool fits into the input (channels, "
                  "height, width), got " +
                      shape_text(input));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Exp and softmax ---------------------------------------------------------------------------------

CORA_FROM_NUMBERS NeuralNetwork::Block NeuralNetwork::exp_layer(int64_t n, int64_t previous) {
    // check inputs
    InputChecks checks;

    // 1. the identity map
    Layer layer = Layer::identity(n);
    // 2. read from the previous layer
    layer.source = previous;
    // 3. the layers and activations
    return {{layer}, {Activation::exp}};
}

CORA_FROM_NUMBERS NeuralNetwork::Block NeuralNetwork::softmax_layer(int64_t n, int64_t previous) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. exp(x_t - x_q) for every pair (t, q) at output t * n + q
    const auto [it, iq] = aux_pairs(n);
    // 2. no bias
    const Tensor zero = Tensor::zeros({n * n});
    // 3. the gather of x_t
    Layer differences = Layer::gather(it, n, zero);
    // 4. reading the previous layer
    differences.source = previous;
    // 5. and x_q times -1 as a residual
    differences.residuals.push_back(
        {previous,
         std::make_shared<Layer>(Layer::gather(iq, n, zero, Tensor::ones({n * n}).negative()))});
    // 6. the sums over t by a 1 x 1 convolution (t the channels)
    const Layer sums = Layer::conv2d(Tensor::ones({1, n, 1, 1}), Tensor::zeros({n}), {n, n, 1}, {});
    // 7. the two layers
    return {{differences, sums}, {Activation::exp, Activation::reciprocal}};
}

// Softplus, root, inverse square root and group sort ----------------------------------------------

CORA_FROM_NUMBERS NeuralNetwork::Block NeuralNetwork::softplus_layer(int64_t n, double sharpness,
                                                                     int64_t previous) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n, sharpness);
    }

    // 1. sharpness 1 is the activation itself; else (1 / k) log(1 + e^(k x))
    if (sharpness == 1.0) {
        Layer layer = Layer::identity(n);
        layer.source = previous;
        return {{layer}, {Activation::softplus}};
    }
    // 2. k x, then softplus, then 1 / k: the layers around the activation
    const Tensor zero = Tensor::zeros({1});
    // 3. the scaling layer
    Layer scale = Layer::elementwise_affine(aux_tensor({sharpness}, {1}), zero, n);
    // 4. read from the previous layer
    scale.source = previous;
    // 5. the layer that scales back by 1 / k
    const Layer unscale = Layer::elementwise_affine(aux_tensor({1.0 / sharpness}, {1}), zero, n);
    // 6. the layers and activations
    return {{scale, unscale}, {Activation::softplus, Activation::identity}};
}

CORA_FROM_NUMBERS NeuralNetwork::Block NeuralNetwork::root_layer(int64_t n, int64_t previous) {
    // check inputs
    InputChecks checks;

    // 1. the identity map with the root activation
    Layer layer = Layer::identity(n);
    // 2. read from the previous layer
    layer.source = previous;
    // 3. the layers and activations
    return {{layer}, {Activation::root}};
}

CORA_FROM_NUMBERS NeuralNetwork::Block NeuralNetwork::inv_sqrt_root_layer(int64_t n,
                                                                          int64_t previous) {
    // check inputs
    InputChecks checks;

    // 1. the identity map with the inverse square root activation
    Layer layer = Layer::identity(n);
    // 2. read from the previous layer
    layer.source = previous;
    // 3. the layers and activations
    return {{layer}, {Activation::inv_sqrt_root}};
}

CORA_FROM_NUMBERS NeuralNetwork::Block
NeuralNetwork::group_sort_layer(int64_t n, int64_t group_size, int64_t previous) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n, group_size);
    }

    // 1. the identity map with the group sort activation of the group size
    Layer layer = Layer::identity(n);
    // 2. read from the previous layer
    layer.source = previous;
    // 3. the group size
    layer.group_size = group_size;
    // 4. the layers and activations
    return {{layer}, {Activation::group_sort}};
}


// Max pooling -------------------------------------------------------------------------------------

CORA_FROM_NUMBERS NeuralNetwork::Block
NeuralNetwork::max_pool2d_layer(const std::array<int64_t, 2> &pool,
                                const std::vector<int64_t> &input,
                                const std::array<int64_t, 2> &stride_, int64_t previous) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(input, pool);
    }

    // 1. the geometry: the stride (the pool if none), the windows per channel
    const Pooling P = aux_pooling(pool, input, stride_);

    // 2. rounds of pairwise maxima b + relu(a - b), until one item per window is left
    Block block;
    // 3. the state of the pooling rounds
    PoolRound round{previous, pool[0] * pool[1], true};
    // 4. the rounds
    while (round.items > 1 || round.first) {
        aux_pool_round(block, P, previous, round);
    }
    // 5. the block
    return block;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
