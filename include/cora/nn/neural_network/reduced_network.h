// reduced_network - the result of NeuralNetwork::compute_reduced_network
//
// The network whose neurons with an output range within a bucket's tolerance are merged away: the
// reduced network, each layer's error interval d = center +- radius (added after its affine map),
// the neurons merged per layer, the rate of neurons that stay, and the set through the reduced
// network.
//
// Syntax:
//           ReducedNetwork R = nn.compute_reduced_network(X);
//
// Inputs:
//           nn - a chain of ReLU, sigmoid or tanh layers
//           X - the input set, a zonotope
//
// Outputs:
//           R - the reduced network with its errors and the output set
//
// See also: neural_network.h, reduce_options.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the result struct of compute_reduced_network, moved out of the network's header

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::nn {
/// The result of compute_reduced_network: the merged layers, each layer's error interval
/// d = center +- radius (added after its affine map), the neurons
/// merged per layer (1), the rate of neurons that stay, and the set X through the reduced network.
struct ReducedNetwork {
    /// The network.
    NeuralNetwork net;
    /// The centers of the offsets of the layers.
    std::vector<Tensor> offset_center;
    /// The radii of the offsets of the layers.
    std::vector<Tensor> offset_radius;
    /// The merged layers.
    std::vector<Tensor> merged;
    /// The rate of the reduction of the generators.
    std::vector<double> reduction_rate;
    /// The output set.
    sets::Zonotope output;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
