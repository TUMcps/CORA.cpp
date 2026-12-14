// display - the layers of a neural network as a table
//
// The block names the numbers of layers, inputs and outputs, then lists the layers as a table: per
// layer its kind (dense, conv2d, structured), its inputs and outputs, the layer it reads (residual
// connections counted) and its activation. The JSON object adds each dense layer's W and b. A
// network has no code: its layers are built by the ONNX front end or by training.
//
// Syntax:
//           std::string text = nn.display();
//           std::cout << nn;
//           Record r = nn.record();
//
// Inputs:
//           nn - a neural network
//
// Outputs:
//           text - the block "NeuralNetwork (3 layers, 2 inputs, 1 output):" and the table
//           r - the class, the summary, the layers and the number of parameters
//
// See also: cora/global/display.h, cora/global/table.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: nn/@neuralNetwork/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/settings.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The name of an activation, as the Python API and the ONNX front end write it.
std::string aux_activation(Activation a) {
    static const std::array<const char *, 18> names = {
        "identity", "relu",       "sigmoid",  "tanh",  "square",        "sign",
        "exp",      "reciprocal", "product",  "floor", "cube",          "inverse",
        "sin",      "cos",        "softplus", "root",  "inv_sqrt_root", "group_sort"};
    return names.at(static_cast<std::size_t>(a));
}

/// The row of layer k: its kind, sizes, source and activation; W and b of a dense layer for JSON.
Record aux_layer(const NeuralNetwork &nn, std::size_t k) {
    const Layer &layer = nn.layers()[k];
    const bool dense = layer.plan == nullptr;
    const std::string kind = dense                           ? "dense"
                             : layer.conv_channels(true) > 0 ? "conv2d"
                                                             : "structured";
    // the layer it reads, "input" for the network's input, and its residuals
    const int64_t source = nn.source(k);
    std::string reads = source < 0 ? "input" : std::to_string(source + 1);
    for (const Residual &r : layer.residuals) {
        reads += " + " + (r.source < 0 ? std::string("input") : std::to_string(r.source + 1));
    }
    return Record{
        .type = "Layer",
        .summary = kind,
        .fields = {{"layer", int64_t(k + 1)},
                   {"kind", kind},
                   {"inputs", layer.inputs()},
                   {"outputs", layer.outputs()},
                   {"reads", reads},
                   {"activation", aux_activation(nn.activations()[k])},
                   {"W", dense ? RecordValue(layer.W) : RecordValue(), RecordField::hidden},
                   {"b", dense ? RecordValue(layer.b) : RecordValue(), RecordField::hidden}},
        .printable = false};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NeuralNetwork::record() const {
    // check inputs
    InputChecks checks;

    // 1. the layers, none yet
    std::vector<Record> layers;
    layers.reserve(layers_.size());
    // 2. one row per layer
    for (std::size_t k = 0; k < layers_.size(); ++k) {
        layers.push_back(aux_layer(*this, k));
    }

    // 3. result: the sizes, the layers and the number of parameters of a dense network
    return Record{
        .type = "NeuralNetwork",
        .summary = counted(num_layers(), "layer") + ", " + counted(input_dim(), "input") + ", " +
                   counted(output_dim(), "output"),
        .fields = {{"layers", std::move(layers)},
                   {"parameters", is_dense() ? RecordValue(num_params()) : RecordValue()}},
        .printable = false};
}


std::string NeuralNetwork::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record
    return cora::display(*this);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
