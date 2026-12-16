// neural_network - the constructors of NeuralNetwork, checked
//
//           N(x) = h_K  with  h_0 = x,  h_k = a_k(W_k h_(k-1) + b_k)  for k = 1, ..., K
//
// The network keeps the list of the layers as given and evaluates its pairs (linear map,
// activation) of AnyLayer::pairs; the pairs are resolved (a source of the layer before becomes its
// index, the biases of residual maps move into the layer's bias) and checked. A network built from
// its pairs lists each map, then its activation's class unless it is the identity. There is no
// hidden activation: two linear layers in a row are the composition of their affine maps. Raises
// Error::wrong_input_in_constructor if there is no layer, the activations are not one per layer, a
// layer has no weights or bias or the wrong shape of them, a product layer has an odd number of
// outputs, a source is no earlier layer, sizes differ, or no later layer reads the output of a
// layer other than the last.
//
// Syntax:
//           NeuralNetwork nn(layers);
//           NeuralNetwork nn(detail::Pairs{}, maps, activations);
//
// Inputs:
//           layers - the layers, first to last: linear layers, activations and layers of several
//             steps (layer.h)
//           maps - the linear maps of the pairs, each with its source (-1: the network's input) and
//             its residuals
//           activations - the activation of every pair, the last one included (one per map)
//
// Outputs:
//           nn - the network of the layers, or of the pairs
//
// See also: neural_network.h, cora/nn/layer/layer.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)
//                08-December-2026 (Tobias Ladner)

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/neuralNetwork.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/cos.h"
#include "cora/nn/layer/nonlinear/cube.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/floor.h"
#include "cora/nn/layer/nonlinear/group_sort.h"
#include "cora/nn/layer/nonlinear/inv_sqrt_root.h"
#include "cora/nn/layer/nonlinear/inverse.h"
#include "cora/nn/layer/nonlinear/product.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/root.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/sign.h"
#include "cora/nn/layer/nonlinear/sin.h"
#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/nn/layer/nonlinear/square.h"
#include "cora/nn/layer/nonlinear/tanh.h"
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

/// The sources resolved (`previous` is the layer before), the residuals' biases moved into the
/// layer's b.
void aux_resolve_layers(std::vector<Layer> &layers, int64_t previous) {
    for (std::size_t k = 0; k < layers.size(); ++k) {
        Layer &layer = layers[k];
        if (layer.source == previous) {
            layer.source = int64_t(k) - 1;
        }
        for (Residual &r : layer.residuals) {
            if (r.map && r.map->b.defined()) {
                layer.b = layer.b + r.map->b;
                auto map = std::make_shared<Layer>(*r.map);
                map->b = Tensor();
                r.map = map;
            }
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the output of a layer but the last is read by no later layer (a source of `previous`
/// is the layer before).
void aux_check_read(const std::vector<Layer> &layers, int64_t previous) {
    std::vector<bool> read(layers.size(), false);
    for (std::size_t k = 0; k < layers.size(); ++k) {
        const Layer &layer = layers[k];
        const int64_t source = layer.source == previous ? int64_t(k) - 1 : layer.source;
        if (source >= 0) {
            read[std::size_t(source)] = true;
        }
        for (const Residual &r : layer.residuals) {
            if (r.source >= 0) {
                read[std::size_t(r.source)] = true;
            }
        }
    }
    for (std::size_t k = 0; k + 1 < layers.size(); ++k) {
        if (!(read[k])) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "no later layer reads the output of layer " + std::to_string(k));
        }
    }
}

/// Raises if there is no layer, an activation is missing, or the layers do not fit: a source that
/// is no earlier layer, sizes that differ, a residual that does not map to the layer, weights or a
/// bias of the wrong shape, an odd product layer.
void aux_check_inputs(const std::vector<Layer> &layers, const std::vector<Activation> &activations,
                      int64_t previous) {
    // at least one layer, one activation each, and matching sizes
    if (!(!layers.empty())) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("give at least one layer"));
    }
    if (!(activations.size() == layers.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "give one activation per layer, got " + std::to_string(activations.size()) +
                      " for " + std::to_string(layers.size()) + " layers");
    }

    for (std::size_t k = 0; k < layers.size(); ++k) {
        // the weights a matrix (out, in), the bias a vector (out)
        const Tensor &bias = layers[k].b;
        if (!(bias.defined())) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "layer " + std::to_string(k) + " needs a bias");
        }

        // a convolution or a gather checked its own sizes
        if (!layers[k].plan) {
            if (!(layers[k].W.defined())) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "layer " + std::to_string(k) + " needs weights");
            }
            const std::vector<int64_t> w = layers[k].W.shape(), b = bias.shape();
            if (!(w.size() == 2)) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "the weights of layer " + std::to_string(k) +
                              " must be a matrix (out, in), got the shape " + shape_text(w));
            }
            if (!(b == std::vector<int64_t>({w[0]}))) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "the bias of layer " + std::to_string(k) + " must be a vector (" +
                              std::to_string(w[0]) + "), one entry per output, got " +
                              shape_text(b));
            }
        }

        // a product pairs the halves of its outputs
        if (!(activations[k] != Activation::product || layers[k].outputs() % 2 == 0)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "the product layer " + std::to_string(k) +
                          " needs an even number of outputs, got " +
                          std::to_string(layers[k].outputs()));
        }

        // its source and residuals: a source before the layer, -1 the network's input
        const Layer &layer = layers[k];
        const std::string name = "layer " + std::to_string(k);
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
        for (const Residual &r : layer.residuals) {
            if (!(!r.map || r.map->W.defined() || r.map->plan)) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "a residual's map of " + name + " needs weights or a plan");
            }
            const int64_t in = width(r.source), out = r.map ? r.map->outputs() : in;
            if (!((!r.map || r.map->inputs() == in) && out == layer.outputs())) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "a residual of layer " + std::to_string(r.source) + " to " + name +
                              " maps " + std::to_string(in) + " values to " + std::to_string(out) +
                              ", the layer has " + std::to_string(layer.outputs()));
            }
        }
    }
    // every output but the last is read
    aux_check_read(layers, previous);
}


// The network -------------------------------------------------------------------------------------

/// The network of the pairs of a list.
NeuralNetwork aux_network(Block pairs) {
    return {detail::Pairs{}, std::move(pairs.layers), std::move(pairs.activations)};
}

/// The class of a pair's activation: ReLU(), Sigmoid(), ..., GroupSort(group_size); none for the
/// identity.
std::vector<AnyLayer> aux_activation_layer(Activation a, int64_t group_size) {
    switch (a) {
    // the identity has no layer of its own
    case Activation::identity:
        return {};
    // the activations of the classic networks
    case Activation::relu:
        return {ReLU()};
    case Activation::sigmoid:
        return {Sigmoid()};
    case Activation::tanh:
        return {Tanh()};
    // the activations of VNN-COMP's networks
    case Activation::square:
        return {Square()};
    case Activation::sign:
        return {Sign()};
    case Activation::exp:
        return {Exp()};
    case Activation::reciprocal:
        return {Reciprocal()};
    case Activation::product:
        return {Product()};
    case Activation::floor:
        return {Floor()};
    case Activation::cube:
        return {Cube()};
    case Activation::inverse:
        return {Inverse()};
    case Activation::sin:
        return {Sin()};
    case Activation::cos:
        return {Cos()};
    // the activations of this port beyond VNN-COMP's
    case Activation::softplus:
        return {Softplus()};
    case Activation::root:
        return {Root()};
    case Activation::inv_sqrt_root:
        return {InvSqrtRoot()};
    case Activation::group_sort:
        return {GroupSort(group_size)};
    }
    return {};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

NeuralNetwork::NeuralNetwork(const std::vector<AnyLayer> &layers)
    : NeuralNetwork(aux_network(AnyLayer::pairs(layers))) {
    // 1. the list as given, not the one of the pairs
    layers_ = layers;
}


// From the pairs ----------------------------------------------------------------------------------

NeuralNetwork::NeuralNetwork(detail::Pairs /*pairs*/, std::vector<Layer> layers,
                             std::vector<Activation> activations)
    : pairs_{std::move(layers), std::move(activations)} {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(pairs_.layers, pairs_.activations, kPrevious);
    }

    // 1. the sources resolved, the residuals' biases moved into the layer's b
    aux_resolve_layers(pairs_.layers, kPrevious);
    // 2. the list: each map (a dense one of the chain is a Linear), then its activation's class
    for (std::size_t k = 0; k < pairs_.layers.size(); ++k) {
        const Layer &map = pairs_.layers[k];
        const bool dense = !map.plan && map.residuals.empty() && map.source == int64_t(k) - 1;
        layers_.push_back(AnyLayer(map, dense ? Linear::kName : Layer::kName));
        for (const AnyLayer &a : aux_activation_layer(pairs_.activations[k], map.group_size)) {
            layers_.push_back(a);
        }
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
