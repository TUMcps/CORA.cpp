// network_forms - the order of a network's inputs and its normal form
//
// input_neuron_order lists the inputs (the pixels of an image, row after row) in the order in which
// they are given a generator: as they come, along a snake (the first row, then the rest turned
// by a quarter, so that neighbouring pixels stay neighbours), or by the mean absolute Jacobian of
// the network, the least sensitive first. normal_form merges the linear layers in front of every
// activation, so that the network alternates a linear layer and an activation.
//
// Syntax:
//           network_forms() - the members of NeuralNetwork, e.g.
//           std::vector<int64_t> order = nn.input_neuron_order("snake", x, {1, 28, 28});
//           NeuralNetwork normal = nn.normal_form();
//
// Inputs:
//           method - "in-order", "snake" or "sensitivity"
//           x - a point (in)
//           input_size - (C, H, W)
//
// Outputs:
//           order - the inputs, 0-based (a pixel is y * W + x)
//           normal - the network
//
// See also: cora/nn/neural_network/neural_network.h, sensitivity.cpp
//
// References: none (CORA's helpers of a network, no paper's algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/getInputNeuronOrder.m
// CORA: nn/@neuralNetwork/getNormalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "global/format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pixels of an h x w image along the snake: the first row, then the rest turned (MATLAB's
/// A = fliplr(A(2:end, :))') until nothing is left; a pixel is y * w + x.
std::vector<int64_t> aux_snake(int64_t h, int64_t w) {
    std::vector<std::vector<int64_t>> A(static_cast<std::size_t>(h),
                                        std::vector<int64_t>(static_cast<std::size_t>(w)));
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            A[size_t(y)][size_t(x)] = y * w + x;
        }
    }
    std::vector<int64_t> order;
    while (!A.empty() && !A.front().empty()) {
        order.insert(order.end(), A.front().begin(), A.front().end());
        // the rest, columns reversed, transposed: row j is the rest's column (width - 1 - j)
        const std::size_t rows = A.size() - 1, cols = A.front().size();
        std::vector<std::vector<int64_t>> turned(cols, std::vector<int64_t>(rows));
        for (std::size_t j = 0; j < cols; ++j) {
            for (std::size_t i = 0; i < rows; ++i) {
                turned[j][i] = A[i + 1][cols - 1 - j];
            }
        }
        A = rows == 0 ? std::vector<std::vector<int64_t>>{} : turned;
    }
    return order;
}

/// The matrix of a layer (the unit vectors through a convolution or a gather).
Tensor aux_matrix(const NeuralNetwork::Layer &layer) {
    return layer.plan ? layer.dense() : layer.W;
}


/// The pixels sorted by the mean absolute Jacobian per input (sens, one row per point), over the
/// channels of a pixel, the least first; ties by the index (MATLAB's sort is stable).
std::vector<int64_t> aux_sort_by_sensitivity(const Tensor &sens, std::vector<int64_t> order,
                                             const std::vector<int64_t> &input_size,
                                             int64_t pixels) {
    Tensor S = sens.abs().mean(0);
    if (!input_size.empty()) {
        S = S.reshape(input_size).mean(0).reshape({pixels});
    }
    const std::vector<double> s = S.data();
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return s[size_t(a)] < s[size_t(b)] || (s[size_t(a)] == s[size_t(b)] && a < b);
    });
    return order;
}

/// Merges the layer into the pending linear layers, W_k (W h + b) + b_k; a layer with an activation
/// closes them, a linear one stays pending.
void aux_merge_layer(const NeuralNetwork::Layer &layer, Activation activation,
                     std::optional<NeuralNetwork::Layer> &pending,
                     std::vector<NeuralNetwork::Layer> &layers,
                     std::vector<Activation> &activations) {
    NeuralNetwork::Layer merged = layer;
    // a chain again, whatever the layer's place was
    merged.source = NeuralNetwork::kPrevious;
    if (pending) {
        const Tensor next = aux_matrix(layer);
        const Tensor W = next.matmul(aux_matrix(*pending));
        const Tensor b = next.matmul(pending->b.expand_dims(-1)).squeeze(-1) + layer.b;
        merged = NeuralNetwork::Layer{W, b};
    }
    if (activation == Activation::identity) {
        pending = merged;
        return;
    }
    layers.push_back(merged);
    activations.push_back(activation);
    pending.reset();
}

/// The linear layers after the last activation, as a layer with the identity.
void aux_flush_pending(const std::optional<NeuralNetwork::Layer> &pending,
                       std::vector<NeuralNetwork::Layer> &layers,
                       std::vector<Activation> &activations) {
    if (!pending) {
        return;
    }
    layers.push_back(*pending);
    activations.push_back(Activation::identity);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::input_neuron_order are wrong.
void aux_check_inputs(const NeuralNetwork &self, const std::string &method,
                      const std::vector<int64_t> &input_size) {
    // the method and the sizes
    if (!(method == "in-order" || method == "snake" || method == "sensitivity")) {
        CORA_FAIL(Error::wrong_value, "input_neuron_order: the method is 'in-order', 'snake' or "
                                      "'sensitivity', got '" +
                                          method + "'");
    }
    if (!(input_size.empty() ||
          (input_size.size() == 3 &&
           input_size[0] * input_size[1] * input_size[2] == self.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "input_neuron_order: the input size (C, H, W) " + shape_text(input_size) +
                      " must have the network's " + std::to_string(self.input_dim()) + " inputs");
    }
    if (!(method != "snake" || !input_size.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("input_neuron_order: a snake needs the input size"));
    }
}

/// Raises if the inputs of NeuralNetwork::normal_form are wrong.
void aux_check_inputs(const NeuralNetwork &self) {
    if (!(self.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  std::string("normal_form: the layers must be a chain (no residuals or skips)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The order of the inputs -------------------------------------------------------------------------

std::vector<int64_t>
NeuralNetwork::input_neuron_order(const std::string &method, const Tensor &x,
                                  const std::vector<int64_t> &input_size) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, input_size);
    }

    // 1. the number of pixels of the order
    const int64_t pixels = input_size.empty() ? input_dim() : input_size[1] * input_size[2];
    // 2. the snake's order
    if (method == "snake") {
        return aux_snake(input_size[1], input_size[2]);
    }
    // 3. the pixels in order
    std::vector<int64_t> order(static_cast<std::size_t>(pixels));
    // 4. their indices
    std::iota(order.begin(), order.end(), int64_t(0));
    // 5. the order as it is
    if (method == "in-order") {
        return order;
    }
    // 6. the pixels by their sensitivity
    return aux_sort_by_sensitivity(sensitivity(x), order, input_size, pixels);
}


// The normal form ---------------------------------------------------------------------------------

NeuralNetwork NeuralNetwork::normal_form() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the layers of the normal form
    std::vector<Layer> layers;
    // 2. their activations
    std::vector<Activation> activations;
    // 3. the linear layers merged so far (none: the next layer starts a new one)
    std::optional<Layer> pending;
    // 4. each layer merged into the pending ones until an activation closes them
    for (std::size_t k = 0; k < layers_.size(); ++k) {
        aux_merge_layer(layers_[k], activations_[k], pending, layers, activations);
    }
    // 5. linear layers after the last activation
    aux_flush_pending(pending, layers, activations);
    // 6. the network of the merged layers
    return NeuralNetwork(layers, activations);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
