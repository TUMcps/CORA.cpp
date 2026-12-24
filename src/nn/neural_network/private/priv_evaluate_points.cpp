// priv_evaluate_points - the outputs of a network at points
//
// Plain floating point: each layer is its linear map (the residuals' maps of a graph added), then
// the values of its activation. No enclosure: the results carry rounding errors, and no bound of
// them is computed.
//
// Syntax:
//           y = priv_evaluate_points(layers, activations, chain, x);
//           y = priv_apply(activation, x, axis);
//
// Inputs:
//           layers - the layers of the network
//           activations - one per layer
//           chain - whether each layer reads the one before
//           x - points, one per row (N, in)
//
// Outputs:
//           y - the outputs, one per row (N, out)
//
// See also: priv_layers.h, evaluate.cpp, priv_slopes.cpp, priv_elementary_activations.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/neuralNetwork/evaluate_points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cstddef>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A layer's map on the columns h (a convolution's on the rows).
Tensor aux_map_columns(const Layer &L, const Tensor &h) {
    return L.plan ? L.rows(h.matrix_transpose()).matrix_transpose() : L.W.matmul(h);
}

/// The output (columns) of layer k at the columns h of its input, a graph's input standing at
/// outs[source + 1]: the map, the residuals', the bias, then the activation. A graph records the
/// output in outs[k + 1].
Tensor aux_layer_forward(const std::vector<Layer> &layers,
                         const std::vector<Activation> &activations, std::size_t k, const Tensor &h,
                         std::vector<Tensor> &outs) {
    const Layer &L = layers[k];
    // the bias before the residuals, as CORALean
    Tensor z = aux_map_columns(L, outs.empty() ? h : outs[std::size_t(L.source + 1)]) +
               L.b.expand_dims(-1);
    for (const Residual &r : L.residuals) {
        const Tensor &hr = outs[std::size_t(r.source + 1)];
        z = z + (r.map ? aux_map_columns(*r.map, hr) : hr);
    }
    const Tensor pre = z;
    // a group sort permutes the neurons within groups of its layer
    const Tensor out =
        activations[k] == Activation::group_sort
            ? priv_group_sort(pre.matrix_transpose(), L.group_size).matrix_transpose()
            : priv_apply(activations[k], pre, 0);
    if (!outs.empty()) {
        outs[k + 1] = out;
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The values of the activations -------------------------------------------------------------------

Tensor priv_apply(Activation activation, const Tensor &x, int axis) {
    // 1. the values neuron by neuron, a product's [a o b; 0]
    switch (activation) {
    case Activation::product: {
        const auto [a, b] = priv_halves(x, axis);
        const Tensor ab = a.multiply(b);
        return Tensor::concat({ab, ab.zeros_like()}, axis);
    }
    case Activation::identity:
        return x;
    case Activation::relu:
        return x.maximum(0.0);
    case Activation::square:
        return x.square();
    case Activation::sign:
        return x.sign();
    case Activation::floor:
        return x.floor();
    // the values without a proof
    default:
        return priv_elementary_value(activation, x);
    }
}


// Points ------------------------------------------------------------------------------------------

Tensor priv_evaluate_points(const std::vector<Layer> &layers,
                            const std::vector<Activation> &activations, bool chain,
                            const Tensor &x) {
    // 1. the outputs of a graph's layers (outs[j + 1] is layer j's, outs[0] the input)
    std::vector<Tensor> outs;
    // 2. a chain keeps only the last
    if (!chain) {
        outs.resize(layers.size() + 1);
    }
    // 3. the points as columns
    Tensor h = x.matrix_transpose();
    // 4. the input of the graph
    if (!outs.empty()) {
        outs[0] = h;
    }
    // 5. the layers in turn: the map, then the activation
    for (std::size_t k = 0; k < layers.size(); ++k) {
        h = aux_layer_forward(layers, activations, k, h, outs);
    }
    // 6. the outputs as rows
    return h.matrix_transpose();
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
