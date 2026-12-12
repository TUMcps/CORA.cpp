// neural_network - the constructors of NeuralNetwork, checked
//
//           N(x) = h_K  with  h_0 = x,  h_k = a_k(W_k h_(k-1) + b_k)  for k = 1, ..., K
//
// The layers are resolved (a source of the layer before becomes its index, the biases of residual
// maps move into the layer's bias) and checked. Without activations every layer but the last is
// followed by a ReLU. Raises Error::wrong_input_in_constructor if there is no layer, the
// activations are not one per layer, a layer has no weights or bias or the wrong shape of them, a
// product layer has an odd number of outputs, a source is no earlier layer, sizes differ, or no
// later layer reads the output of a layer other than the last.
//
// Syntax:
//           NeuralNetwork nn(layers);
//           NeuralNetwork nn(layers, activations);
//           NeuralNetwork nn(block);
//
// Inputs:
//           layers - the layers, first to last: each a matrix W (out, in) with a bias b (out), a
//             convolution or a gather, with its source (-1: the network's input) and its residuals
//           activations - the activation of every layer, the last one included (one per layer)
//           block - layers with their activations, as the layers of Block build them
//
// Outputs:
//           nn - the network with these layers and activations
//
// See also: neural_network.h, evaluate

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)
//                08-December-2026 (Tobias Ladner)

// CORA.cpp only: the class's construction and checks (the header names the CORA file).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/neural_network/options/activation.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The old rule: a ReLU after every layer but the last.
std::vector<Activation> aux_relu_rule(std::size_t num_layers) {
    std::vector<Activation> relus(num_layers, Activation::relu);
    if (!relus.empty()) {
        relus.back() = Activation::identity;
    }
    return relus;
}

/// The sources resolved (`previous` is the layer before), the residuals' biases moved into the
/// layer's b.
void aux_resolve_layers(std::vector<NeuralNetwork::Layer> &layers, int64_t previous) {
    for (std::size_t k = 0; k < layers.size(); ++k) {
        NeuralNetwork::Layer &layer = layers[k];
        if (layer.source == previous) {
            layer.source = int64_t(k) - 1;
        }
        for (NeuralNetwork::Residual &r : layer.residuals) {
            if (r.map && r.map->b.defined()) {
                layer.b = layer.b + r.map->b;
                auto map = std::make_shared<NeuralNetwork::Layer>(*r.map);
                map->b = Tensor();
                r.map = map;
            }
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the output of a layer but the last is read by no later layer (a source of `previous`
/// is the layer before).
void aux_check_read(const std::vector<NeuralNetwork::Layer> &layers, int64_t previous) {
    std::vector<bool> read(layers.size(), false);
    for (std::size_t k = 0; k < layers.size(); ++k) {
        const NeuralNetwork::Layer &layer = layers[k];
        const int64_t source = layer.source == previous ? int64_t(k) - 1 : layer.source;
        if (source >= 0) {
            read[std::size_t(source)] = true;
        }
        for (const NeuralNetwork::Residual &r : layer.residuals) {
            if (r.source >= 0) {
                read[std::size_t(r.source)] = true;
            }
        }
    }
    for (std::size_t k = 0; k + 1 < layers.size(); ++k) {
        if (!(read[k])) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "NeuralNetwork: no later layer reads the output of layer " +
                          std::to_string(k));
        }
    }
}

/// Raises if there is no layer, an activation is missing, or the layers do not fit: a source that
/// is no earlier layer, sizes that differ, a residual that does not map to the layer, weights or a
/// bias of the wrong shape, an odd product layer.
void aux_check_inputs(const std::vector<NeuralNetwork::Layer> &layers,
                      const std::vector<Activation> &activations, int64_t previous) {
    // at least one layer, one activation each, and matching sizes
    if (!(!layers.empty())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("NeuralNetwork: give at least one layer"));
    }
    if (!(activations.size() == layers.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NeuralNetwork: give one activation per layer, got " +
                      std::to_string(activations.size()) + " for " + std::to_string(layers.size()) +
                      " layers");
    }

    for (std::size_t k = 0; k < layers.size(); ++k) {
        // the weights a matrix (out, in), the bias a vector (out)
        const Tensor &bias = layers[k].b;
        if (!(bias.defined())) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "NeuralNetwork: layer " + std::to_string(k) + " needs a bias");
        }

        // a convolution or a gather checked its own sizes
        if (!layers[k].plan) {
            if (!(layers[k].W.defined())) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "NeuralNetwork: layer " + std::to_string(k) + " needs weights");
            }
            const std::vector<int64_t> w = layers[k].W.shape(), b = bias.shape();
            if (!(w.size() == 2)) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "NeuralNetwork: the weights of layer " + std::to_string(k) +
                              " must be a matrix (out, in), got the shape " + shape_text(w));
            }
            if (!(b == std::vector<int64_t>({w[0]}))) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "NeuralNetwork: the bias of layer " + std::to_string(k) +
                              " must be a vector (" + std::to_string(w[0]) +
                              "), one entry per output, got " + shape_text(b));
            }
        }

        // a product pairs the halves of its outputs
        if (!(activations[k] != Activation::product || layers[k].outputs() % 2 == 0)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "NeuralNetwork: the product layer " + std::to_string(k) +
                          " needs an even number of outputs, got " +
                          std::to_string(layers[k].outputs()));
        }

        // its source and residuals: a source before the layer, -1 the network's input
        const NeuralNetwork::Layer &layer = layers[k];
        const std::string name = "NeuralNetwork: layer " + std::to_string(k);
        const auto width = [&](int64_t j) {
            if (!(j >= -1 && j < int64_t(k))) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          name + " reads " + std::to_string(j) +
                              ", not an earlier layer or the input (-1)");
            }
            return j < 0 ? layers.front().inputs() : layers[std::size_t(j)].outputs();
        };
        const int64_t source = layer.source == previous ? int64_t(k) - 1 : layer.source;
        if (!(k > 0 || source == -1)) {
            CORA_FAIL(Error::wrong_input_in_constructor, name + " must read the network's input");
        }
        const int64_t given = k == 0 ? layer.inputs() : width(source);
        if (!(layer.inputs() == given)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      name + " takes " + std::to_string(layer.inputs()) +
                          " inputs, its source gives " + std::to_string(given));
        }

        // the residuals' maps fit their sources and the layer
        for (const NeuralNetwork::Residual &r : layer.residuals) {
            if (!(!r.map || r.map->W.defined() || r.map->plan)) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          name + ": a residual's map needs weights or a plan");
            }
            const int64_t in = width(r.source), out = r.map ? r.map->outputs() : in;
            if (!((!r.map || r.map->inputs() == in) && out == layer.outputs())) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          name + ": a residual of layer " + std::to_string(r.source) + " maps " +
                              std::to_string(in) + " values to " + std::to_string(out) +
                              ", the layer has " + std::to_string(layer.outputs()));
            }
        }
    }
    // every output but the last is read
    aux_check_read(layers, previous);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

NeuralNetwork::NeuralNetwork(const std::vector<Layer> &layers)
    : NeuralNetwork(layers, aux_relu_rule(layers.size())) {}


// With an activation per layer --------------------------------------------------------------------

NeuralNetwork::NeuralNetwork(std::vector<Layer> layers, std::vector<Activation> activations)
    : layers_(std::move(layers)), activations_(std::move(activations)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(layers_, activations_, kPrevious);
    }

    // 1. the sources resolved, the residuals' biases moved into the layer's b
    aux_resolve_layers(layers_, kPrevious);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
