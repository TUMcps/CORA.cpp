// refine_options - how refine raises the orders of the neurons
//
// The options of NeuralNetwork::refine, which raises the polynomial order of neurons of a network
// on a polynomial zonotope [1]. RefineType says what is raised (all neurons, the layer of the
// largest heuristic, or the neurons of that layer close to the largest), RefineHeuristic how the
// heuristic is scored. Choose layer with approx_error to refine where the approximation error is
// largest.
//
// Syntax:
//           RefineOptions options{.max_order = 4, .type = RefineType::neuron};
//           orders = nn.refine(orders, errors, options);
//
// Options:
//           max_order - the largest order of a neuron; >= 1; default: 5
//           type - what is raised: all, layer or neuron; default: layer
//           heuristic - the score: approx_error, layer_bias or all; default: approx_error
//           gamma - the neurons whose score exceeds gamma times the largest are raised; default:
//             0.1
//
// See also: neural_network.h, nn_options.h
//
// References:
//    [1] T. Ladner, M. Althoff. "Automatic abstraction refinement in neural network verification
//        using sensitivity analysis", HSCC 2023.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: nn/@neuralNetwork/refine.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::nn {
/// What refine raises: all neurons, the layer of the largest heuristic, or the neurons of
/// the layer of the neuron of the largest heuristic whose heuristic is above gamma times it.
enum class RefineType {
    /// Refine all layers.
    all,
    /// Refine one layer.
    layer,
    /// Refine one neuron.
    neuron,
};

/// The heuristic of refine: the approximation errors, those divided by the (1-based) index of the
/// refinable layer, or none (every neuron counts, with type all).
enum class RefineHeuristic {
    /// Pick by the approximation error.
    approx_error,
    /// Pick by the bias of the layer.
    layer_bias,
    /// Pick all.
    all,
};

/// How refine raises the orders.
struct RefineOptions {
    /// The maximal order of the polynomial.
    int max_order = 5;
    /// What the refinement refines.
    RefineType type = RefineType::layer;
    /// How the refinement picks what to refine.
    RefineHeuristic heuristic = RefineHeuristic::approx_error;
    /// The factor gamma of the refinement.
    double gamma = 0.1;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
