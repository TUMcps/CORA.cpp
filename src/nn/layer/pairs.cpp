// pairs - the pairs (linear map, activation) of a network's list of layers
//
// A network stores a layer k as the pair (W_k, a_k): h_k = a_k(W_k h_(k-1) + b_k). The list of the
// layers, as the user writes it, becomes these pairs layer by layer: a linear layer opens a pair
// whose activation is the identity until an activation right after it closes it with its own; two
// linear layers in a row thus keep the identity between them, and an activation without a linear
// layer before it (at the start, or after another activation) gets the identity map (Identity) of
// its size. A layer of several steps (Softmax, MaxPool2d, a Softplus of sharpness k != 1,
// Composite) expands into its own pairs, read from the layer before; if its last pair ends in the
// identity, an activation after it closes that pair. An activation takes the size of the layer
// before; at the start it needs its own. Raises Error::wrong_input_in_constructor if there is no
// layer, the size is neither -1 nor at least 1, or an activation's size differs from that of the
// layer before or is unknown.
//
// Syntax:
//           B = AnyLayer::pairs(layers);
//           B = AnyLayer::pairs(layers, size);
//
// Inputs:
//           layers - the layers of a network, first to last
//           size - the number of inputs; optional, default: from the first layer (-1)
//
// Outputs:
//           B - the pairs (linear map, activation), numbered from 0 (-1: the input)
//
// See also: layer.h, cora/nn/neural_network/neural_network.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA stores the layers as written; this port stores the pairs (#484)
// CORA.cpp: coracpp/neuralNetwork/layer_pairs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/identity.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pairs so far, the number of values the next layer reads (-1: unknown), and whether the last
/// pair waits for an activation (its linear map has none yet).
struct Pairing {
    Block block;
    int64_t n;
    bool open;
};


// The steps ---------------------------------------------------------------------------------------

/// The size of an activation or a layer of several steps: that of the layer before, which a given
/// size must match; at the start its own.
int64_t aux_size(const Pairing &state, int64_t size, const std::string &name) {
    if (state.n < 0 && size < 0) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  name + " at the start of a network needs its size, e.g. ReLU(n)");
    }
    if (state.n >= 0 && size >= 0 && size != state.n) {
        CORA_FAIL(Error::wrong_input_in_constructor, name + " takes " + std::to_string(size) +
                                                         " values, the layer before gives " +
                                                         std::to_string(state.n));
    }
    return state.n >= 0 ? state.n : size;
}

/// A linear layer opens a pair whose activation is the identity until one closes it.
void aux_add_linear(Pairing &state, const Layer &map) {
    state.block.layers.push_back(map);
    state.block.activations.push_back(Activation::identity);
    state.open = true;
    state.n = map.outputs();
}

/// An activation closes the open pair, or forms one with the identity map of its size.
void aux_add_activation(Pairing &state, Activation activation, int64_t size, int64_t group_size,
                        const std::string &name) {
    state.n = aux_size(state, size, name);
    if (!state.open) {
        state.block.layers.push_back(Identity(state.n));
        state.block.activations.push_back(Activation::identity);
    }
    // the activation of the last pair (a group sort's group goes with its map)
    state.block.activations.back() = activation;
    if (activation == Activation::group_sort) {
        state.block.layers.back().group_size = group_size;
    }
    state.open = false;
}

/// A layer of several steps adds its pairs, read from the last pair (-1: the input).
void aux_add_steps(Pairing &state, const LayerSteps &steps, int64_t size, const std::string &name) {
    state.n = aux_size(state, size, name);
    const Block block = steps(state.n, int64_t(state.block.layers.size()) - 1);
    state.block.layers.insert(state.block.layers.end(), block.layers.begin(), block.layers.end());
    state.block.activations.insert(state.block.activations.end(), block.activations.begin(),
                                   block.activations.end());
    // a last pair with the identity waits for an activation, as a linear layer's
    state.open = block.activations.back() == Activation::identity;
    state.n = block.layers.back().outputs();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if there is no layer or the size is neither -1 nor at least 1.
void aux_check_inputs(const std::vector<AnyLayer> &layers, int64_t size) {
    if (layers.empty()) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("give at least one layer"));
    }
    if (!(size == -1 || size >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the size is at least 1, or -1 for that of the first layer, got " +
                      std::to_string(size));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Block AnyLayer::pairs(const std::vector<AnyLayer> &layers, int64_t size) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(layers, size);
    }

    // 1. no pairs yet; the size of the input, if given
    Pairing state{Block{}, size, false};
    // 2. each layer joins the last pair or adds its own
    for (const AnyLayer &layer : layers) {
        if (layer.steps_) {
            aux_add_steps(state, layer.steps_, layer.size_, layer.name_);
        } else if (layer.linear_) {
            aux_add_linear(state, layer.map_);
        } else {
            aux_add_activation(state, layer.activation_, layer.size_, layer.group_size_,
                               layer.name_);
        }
    }
    // 3. the pairs
    return state.block;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
