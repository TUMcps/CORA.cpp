// random_options - the sizes of a random neural network
//
// The sizes of NeuralNetwork::random: the number of inputs, outputs, layers and hidden neurons, the
// activation of every layer and the seed of the weights. A size of 0 is drawn at random. Choose it
// for tests and benchmarks of the propagation, not for a trained network.
//
// Syntax:
//           NeuralNetwork nn = NeuralNetwork::random(RandomOptions{.inputs = 3, .seed = 7});
//
// Options:
//           inputs, outputs, layers, hidden - the sizes; >= 0, 0: drawn at random; default: 0
//           activation - the activation layer after every linear layer, its size from that layer;
//             default: Sigmoid()
//           seed - the seed of the random weights; default: 1
//
// See also: neural_network.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA draws the sizes in neuralNetwork.generateRandom, here they are options

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"

#include <cstdint>

namespace cora::nn {
/// The sizes of NeuralNetwork::random (0: drawn at random), the activation of every layer and the
/// seed.
struct RandomOptions {
    /// The number of inputs.
    int64_t inputs = 0;
    /// The number of outputs.
    int64_t outputs = 0;
    /// The number of layers.
    int64_t layers = 0;
    /// The number of hidden neurons per layer.
    int64_t hidden = 0;
    /// The activation layer after every linear layer.
    AnyLayer activation = Sigmoid();
    /// The seed of the random weights.
    uint64_t seed = 1;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
