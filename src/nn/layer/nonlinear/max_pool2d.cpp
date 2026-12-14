// max_pool2d - the max pooling, a layer of several steps of a neural network
//
//           y[c, p] = max_(k in window(p)) x[c, k],  max(a, b) = b + relu(a - b)
//
// A layer of several steps of a network's list (layer.h): it expands into its pairs (linear map,
// activation), which read the layer before; its size is that of the layer before, at the start of a
// network its argument. The input is (channels, height, width) in C order; a stride of 0 is the
// pool size. It has no neuron by neuron activation: it is lowered, as the ONNX front end does, to
// rounds of pairwise maxima b + relu(a - b) over the items of each window (grouped convolutions
// with the ReLU, then a gather with the second items as a residual), until one item per window is
// left. Raises Error::wrong_input_in_constructor if the pool does not fit into the input.
//
// Syntax:
//           L = MaxPool2d(pool, input);
//           L = MaxPool2d(pool, input, stride);
//
// Inputs:
//           pool - the window (height, width)
//           input - the shape (channels, height, width) of the input in C order
//           stride - the stride of the window; optional, default: the pool size ({0, 0})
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
// CORA: nn/layers/nonlinear/nnMaxPool2DLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/neural_network/options/activation.h"
#include "global/format.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zeros of n values.
CORA_FROM_NUMBERS Tensor aux_zeros(int64_t n) { return Tensor::zeros({n}); }

/// The tensor of the values with the shape.
CORA_FROM_NUMBERS Tensor aux_tensor(const std::vector<double> &values,
                                    const std::vector<int64_t> &shape) {
    return Tensor::from_data(values, shape);
}

/// A grouped convolution of one max-pool round: row j of `rows` (m, items) per channel, over the
/// window (first round) or one item per channel and pixel (the others).
CORA_FROM_NUMBERS Layer aux_round_conv(const std::vector<std::vector<double>> &rows,
                                       int64_t channels, int64_t items,
                                       const std::vector<int64_t> &from, const Conv2dOptions &spec,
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
    return Conv2d(aux_tensor(data, shape), Tensor::zeros({channels * m * pixels}), from, spec);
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
CORA_FROM_NUMBERS void aux_pool_round(Block &block, const Pooling &P, int64_t previous,
                                      PoolRound &round) {
    const int64_t channels = P.channels, items = round.items, src = round.src;
    const int64_t pairs = items / 2, left = items % 2;
    Conv2dOptions spec;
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
    Layer join = Gather(index, channels * pairs * P.pixels, aux_zeros(size));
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

/// The pairs of the max pooling after the layer `previous`: rounds of pairwise maxima b + relu(a -
/// b), until one item per window is left.
Block aux_steps(const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
                const std::array<int64_t, 2> &stride, int64_t previous) {
    const Pooling P = aux_pooling(pool, input, stride);
    Block block;
    PoolRound round{previous, pool[0] * pool[1], true};
    while (round.items > 1 || round.first) {
        aux_pool_round(block, P, previous, round);
    }
    return block;
}

/// The number of values of the input shape.
int64_t aux_count(const std::vector<int64_t> &input) {
    int64_t n = 1;
    for (const int64_t d : input) {
        n *= d;
    }
    return n;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the pool does not fit into the input (channels, height, width).
void aux_check_inputs(const std::vector<int64_t> &input, const std::array<int64_t, 2> &pool) {
    if (!(input.size() == 3 && pool[0] >= 1 && pool[1] >= 1 && input[1] >= pool[0] &&
          input[2] >= pool[1])) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the pool of a max pooling fits into the input (channels, height, width), got " +
                      shape_text(input));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

MaxPool2d::MaxPool2d(const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
                     const std::array<int64_t, 2> &stride)
    : AnyLayer(Activation::identity, "max_pool2d", aux_count(input)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(input, pool);
    }

    // 1. the rounds of pairwise maxima
    steps_ = [pool, input, stride](int64_t, int64_t previous) {
        return aux_steps(pool, input, stride, previous);
    };
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
