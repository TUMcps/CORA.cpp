// random_network - random and re-initialized networks, and a network in another dtype or device
//
// random: a dense network of a number of layers, each a random affine map with entries in (-1, 1]
// followed by an activation layer (default Sigmoid(), its size from the map); a size not given is
// drawn at random (the inputs and outputs from 1 to 5, the layers from 1 to 5, the hidden neurons
// from 2 to 20). init_weights draws the weights of the dense layers again: 'glorot' uniform in (-1
// / sqrt(n_in), 1 / sqrt(n_in)], 'shi' normal with the standard deviation sqrt(2 pi) / n_in, the
// biases 0. `to`: every weight in another dtype or on another device, the list as given (a layer of
// several steps keeps its own); the copy of a network is the copy constructor, as a network is a
// value. A convolution, a gather and the other layers of a plan keep their weights in init_weights
// (docs/cora-differences.md). Raises Error::wrong_value if a size of random is negative, the
// activation is a linear layer, the method of init_weights is neither "glorot" nor "shi", or a
// layer to draw again does not exist.
//
// Syntax:
//           random_network() - the members of NeuralNetwork, e.g.
//           nn = NeuralNetwork::random(options);
//           nn = NeuralNetwork::random({.inputs = 3, .layers = 2});
//           fresh = nn.init_weights();
//           fresh = nn.init_weights(method);
//           fresh = nn.init_weights(method, seed);
//           fresh = nn.init_weights(method, seed, which);
//           single = nn.to(dtype);
//           single = nn.to(dtype, device);
//
// Inputs:
//           options - inputs, outputs, layers, hidden (0: drawn at random), activation, seed
//           method - how the weights are drawn:
//             "glorot" (default)   uniform in +-1 / sqrt(inputs)
//             "shi"                normal with the standard deviation sqrt(2 pi) / inputs
//           seed - the seed of the draws (default 1)
//           which - the pairs to draw again (empty: all), indices into pairs()
//           dtype - the dtype of the weights
//           device - the device of the weights; empty: where they are
//
// Outputs:
//           nn - the network
//
// See also: cora/nn/neural_network/neural_network.h, cora/global/rng.h
//
// References: none (utilities of a network, no paper's algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/generateRandom.m
// CORA: nn/@neuralNetwork/initWeights.m
// CORA: nn/@neuralNetwork/castWeights.m
// CORA: nn/@neuralNetwork/copyNeuralNetwork.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/random_options.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kPi = 3.14159265358979323846;

/// An integer drawn uniformly from lo to hi.
int64_t aux_randi(Rng &rng, int64_t lo, int64_t hi) {
    double u = 0.0;
    rng.uniform(&u, 1, 0.0, 1.0);
    return std::min(hi, lo + int64_t(std::floor(u * double(hi - lo + 1))));
}

/// A tensor of the shape with entries uniform in (lo, hi], or normal with the scale hi.
CORA_FROM_NUMBERS Tensor aux_draw(Rng &rng, const std::vector<int64_t> &shape, bool normal,
                                  double lo, double hi) {
    int64_t n = 1;
    for (const int64_t s : shape) {
        n *= s;
    }
    std::vector<double> v(static_cast<std::size_t>(n));
    if (normal) {
        // standard normals times the scale afterwards
        rng.normal(v.data(), v.size(), 1.0);
        for (double &x : v) {
            x *= hi;
        }
    } else {
        rng.uniform(v.data(), v.size(), lo, hi);
    }
    return Tensor::from_data(v, shape);
}


// The steps ---------------------------------------------------------------------------------------

/// The sizes (inputs, outputs, layers, hidden neurons), those not given drawn in that order.
std::array<int64_t, 4> aux_draw_sizes(Rng &rng, const RandomOptions &options) {
    const int64_t inputs = options.inputs ? options.inputs : aux_randi(rng, 1, 5);
    const int64_t outputs = options.outputs ? options.outputs : aux_randi(rng, 1, 5);
    const int64_t depth = options.layers ? options.layers : aux_randi(rng, 1, 5);
    const int64_t hidden = options.hidden ? options.hidden : aux_randi(rng, 2, 20);
    return {inputs, outputs, depth, hidden};
}

/// The neurons per layer boundary: the inputs, the hidden ones, the outputs.
std::vector<int64_t> aux_neurons(int64_t inputs, int64_t outputs, int64_t depth, int64_t hidden) {
    std::vector<int64_t> neurons(std::size_t(depth) + 1, hidden);
    neurons.front() = inputs;
    neurons.back() = outputs;
    return neurons;
}

/// A random affine map between each two neighbouring sizes.
std::vector<Layer> aux_random_layers(Rng &rng, const std::vector<int64_t> &neurons) {
    std::vector<Layer> layers;
    for (std::size_t i = 0; i + 1 < neurons.size(); ++i) {
        const Tensor W = aux_draw(rng, {neurons[i + 1], neurons[i]}, false, -1.0, 1.0);
        layers.push_back({W, aux_draw(rng, {neurons[i + 1]}, false, -1.0, 1.0)});
    }
    return layers;
}

/// Which layers to draw again: all if none are named.
std::vector<bool> aux_redraw_flags(std::size_t num_layers, const std::vector<int64_t> &which) {
    std::vector<bool> redraw(num_layers, which.empty());
    for (const int64_t k : which) {
        redraw[std::size_t(k)] = true;
    }
    return redraw;
}

/// The layers with the weights of a dense layer drawn again by the method, its biases 0.
std::vector<Layer> aux_redrawn_layers(std::vector<Layer> layers, const std::vector<bool> &redraw,
                                      const std::string &method, Rng &rng) {
    for (std::size_t k = 0; k < layers.size(); ++k) {
        Layer &layer = layers[k];
        if (!redraw[k] || layer.plan || !layer.W.defined()) {
            continue;
        }
        const double n_in = double(layer.inputs());
        layer.W = method == "glorot"
                      ? aux_draw(rng, layer.W.shape(), false, -1.0 / std::sqrt(n_in),
                                 1.0 / std::sqrt(n_in))
                      : aux_draw(rng, layer.W.shape(), true, 0.0, std::sqrt(2.0 * kPi) / n_in);
        layer.b = layer.b.zeros_like();
    }
    return layers;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::random are wrong.
void aux_check_inputs(const RandomOptions &options) {
    if (!(options.inputs >= 0 && options.outputs >= 0 && options.layers >= 0 &&
          options.hidden >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the sizes are positive, or 0 to draw"));
    }
    if (!(!options.activation.is_linear())) {
        CORA_FAIL(Error::wrong_value, "the activation is an activation layer (Sigmoid(), ReLU(), "
                                      "...), got " +
                                          options.activation.name());
    }
}

/// Raises if the method is unknown, or a layer to draw again is no layer of the network.
void aux_check_inputs(const std::string &method, const std::vector<int64_t> &which,
                      int64_t num_layers) {
    if (!(method == "glorot" || method == "shi")) {
        CORA_FAIL(Error::wrong_value, "the method is 'glorot' or 'shi', got '" + method + "'");
    }
    for (const int64_t k : which) {
        if (!(k >= 0 && k < num_layers)) {
            CORA_FAIL(Error::wrong_value, "the layer " + std::to_string(k) + " of " +
                                              std::to_string(num_layers) + " layers");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Random ------------------------------------------------------------------------------------------

NeuralNetwork NeuralNetwork::random(const RandomOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(options);
    }

    // 1. the random stream
    Rng rng(options.seed);
    // 2. the sizes not given, drawn at random
    const auto [inputs, outputs, depth, hidden] = aux_draw_sizes(rng, options);
    // 3. the neurons per layer
    const std::vector<int64_t> neurons = aux_neurons(inputs, outputs, depth, hidden);
    // 4. the list of the layers, none yet
    std::vector<AnyLayer> layers;
    // 5. a random affine map for each layer, each followed by the activation
    for (const Layer &map : aux_random_layers(rng, neurons)) {
        layers.emplace_back(Linear(map.W, map.b));
        layers.push_back(options.activation);
    }
    // 6. the network of the list
    return NeuralNetwork(layers);
}


// InitWeights -------------------------------------------------------------------------------------

NeuralNetwork NeuralNetwork::init_weights(const std::string &method, uint64_t seed,
                                          const std::vector<int64_t> &which) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, which, int64_t(pairs_.layers.size()));
    }

    // 1. the layers to draw again
    const std::vector<bool> redraw = aux_redraw_flags(pairs_.layers.size(), which);
    // 2. the random stream
    Rng rng(seed);
    // 3. a dense layer's weights by the method, its biases 0
    std::vector<Layer> layers = aux_redrawn_layers(pairs_.layers, redraw, method, rng);
    // 4. the network
    return NeuralNetwork(detail::Pairs{}, std::move(layers), pairs_.activations);
}


// CastWeights -------------------------------------------------------------------------------------

NeuralNetwork NeuralNetwork::to(DType dtype, const std::string &device) const {
    // check inputs
    InputChecks checks;

    // 1. every map's weights, the activations stay
    std::vector<Layer> layers;
    // 2. room for the maps
    layers.reserve(pairs_.layers.size());
    // 3. the maps cast
    for (const Layer &layer : pairs_.layers) {
        layers.push_back(layer.to(dtype, device));
    }
    // 4. the cast network
    NeuralNetwork out(detail::Pairs{}, std::move(layers), pairs_.activations);
    // 5. its list as given, none yet
    out.layers_.clear();
    // 6. the linear layers cast (a layer of several steps is kept as given)
    for (const AnyLayer &layer : layers_) {
        out.layers_.push_back(
            layer.is_linear() ? AnyLayer(layer.map().to(dtype, device), layer.name()) : layer);
    }
    // 7. the cast network with its list
    return out;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
