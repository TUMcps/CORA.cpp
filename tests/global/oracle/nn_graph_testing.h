// nn_graph_testing - a graph network of CORA.cpp as the oracle's graph layers
//
// Syntax:
//           lean::Zonotope Y = lean::evaluate_graph(aux_graph(nn, none), X);
//
// Inputs:
//           nn - the network
//           none - per layer: its errors stay in the error interval
//
// See also: test_lean_nn_graph.cpp, test_lean_nn_lean_root.cpp, test_lean_nn_points.cpp

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/// The oracle's name of an activation of a graph layer.
std::string aux_activation(cora::nn::Activation a) {
    switch (a) {
    // the activations with a line of their own
    case cora::nn::Activation::identity:
        return "identity";
    case cora::nn::Activation::relu:
        return "relu";
    case cora::nn::Activation::sign:
        return "sign";
    case cora::nn::Activation::floor:
        return "floor";
    case cora::nn::Activation::square:
        return "square";
    case cora::nn::Activation::product:
        return "product";
    case cora::nn::Activation::sigmoid:
        return "sigmoid";
    case cora::nn::Activation::tanh:
        return "tanh";
    // the elementary functions
    case cora::nn::Activation::exp:
        return "exp";
    case cora::nn::Activation::sin:
        return "sin";
    case cora::nn::Activation::cos:
        return "cos";
    case cora::nn::Activation::reciprocal:
        return "reciprocal";
    case cora::nn::Activation::cube:
        return "cube";
    default:
        throw std::invalid_argument("aux_activation: the oracle has no layer of this kind");
    }
}

/// The network as the oracle's graph layers; the layers marked in none keep their errors in the
/// error interval.
[[maybe_unused]] std::vector<cora::lean::NnGraphLayer> aux_graph(const cora::nn::NeuralNetwork &nn,
                                                                 const std::vector<bool> &none) {
    std::vector<cora::lean::NnGraphLayer> graph;
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        const cora::nn::Layer &layer = nn.pairs().layers[k];
        cora::lean::NnGraphLayer g{layer.dense(), layer.b, nn.source(k)};
        // each residual through its map's matrix, the identity without one
        for (const cora::nn::Residual &r : layer.residuals) {
            g.residuals.push_back({r.source, r.map ? r.map->dense() : cora::Tensor()});
        }
        g.activation = aux_activation(nn.pairs().activations[k]);
        g.slots = none[k] ? "none" : "all";
        graph.push_back(g);
    }
    return graph;
}

} // namespace

// ---------------------------------------  END OF CODE  ---------------------------------------- //
