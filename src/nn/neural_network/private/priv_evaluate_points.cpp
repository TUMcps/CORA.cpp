// priv_evaluate_points - the outputs of a network at points, and the derivatives of the activations
//
// Plain floating point: each layer is its linear map (the residuals' maps of a graph added), then
// the values of its activation. The values and derivatives of the activations are also those of
// backpropagation and of the attacks of verify. No enclosure: the results carry rounding errors.
//
// Syntax:
//           y = priv_evaluate_points(layers, activations, chain, x);
//           y = priv_apply(activation, x, axis);
//           d = priv_derivative(activation, x);
//
// Inputs:
//           layers - the layers of the network
//           activations - one per layer
//           chain - whether each layer reads the one before
//           x - points, one per row (N, in)
//
// Outputs:
//           y - the outputs, one per row (N, out)
//           d - the derivatives, of the shape of x (..., n)
//
// See also: priv_layers.h, evaluate.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/neuralNetwork/evaluate_points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The values of the activations -------------------------------------------------------------------

/// A product layer's halves along the axis.
std::pair<Tensor, Tensor> aux_halves(const Tensor &x, int axis) {
    const int a = axis < 0 ? int(x.ndim()) + axis : axis;
    const int64_t n = x.shape()[std::size_t(a)];
    if (n % 2 != 0) {
        CORA_FAIL(Error::dimension_mismatch,
                  "a product layer needs an even number of outputs, got " + std::to_string(n));
    }
    return {x.slice(a, 0, n / 2), x.slice(a, n / 2, n)};
}

/// The values of the activation at the points, the neurons along the axis.
Tensor aux_apply(Activation activation, const Tensor &x, int axis = -1) {
    switch (activation) {
    case Activation::product: {
        // [a o b; 0]
        const auto [a, b] = aux_halves(x, axis);
        const Tensor ab = a.multiply(b);
        return Tensor::concat({ab, ab.zeros_like()}, axis);
    }
    case Activation::identity:
        return x;
    case Activation::relu:
        return x.maximum(0.0);
    case Activation::sigmoid:
        return x.sigmoid();
    case Activation::tanh:
        return x.tanh();
    case Activation::square:
        return x.square();
    case Activation::sign:
        return x.sign();
    case Activation::floor:
        return x.floor();
    // nn4sys' x^3 / sum x^3: x^3 and 1 / x
    case Activation::cube:
        return x.square().multiply(x);
    case Activation::inverse:
        return x.ones_like().divide(x);
    case Activation::sin:
        return x.sin();
    case Activation::cos:
        return x.cos();
    // a softmax's parts
    case Activation::exp:
        return x.exp();
    case Activation::reciprocal:
        return x.ones_like().divide(x.maximum(1.0));
    // the softplus (sharpness 1), root and inverse square root layers
    case Activation::softplus:
        return (x.ones_like() + x.exp()).log();
    case Activation::root:
        return x.sqrt();
    case Activation::inv_sqrt_root:
        return x.pow(-0.5);
    case Activation::group_sort:
        break;
    }
    CORA_FAIL(Error::not_supported, "group_sort sorts the neurons of a layer; only "
                                    "NeuralNetwork::evaluate at points takes it (its group size)");
}


// The layers at points ----------------------------------------------------------------------------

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
            : aux_apply(activations[k], pre, 0);
    if (!outs.empty()) {
        outs[k + 1] = out;
    }
    return out;
}


// The derivatives ---------------------------------------------------------------------------------

/// m x for a neuron by neuron activation, [m_a a + m_b b; 0] for a product.
Tensor aux_slope_times_of(Activation activation, const Tensor &m, const Tensor &x) {
    // neuron by neuron: the slope times x
    if (activation != Activation::product) {
        return m.multiply(x);
    }
    // [m_a a + m_b b; 0]
    const auto [ma, mb] = aux_halves(m, -1);
    const auto [a, b] = aux_halves(x, -1);
    const Tensor y = ma.multiply(a) + mb.multiply(b);
    return Tensor::concat({y, y.zeros_like()}, -1);
}

/// The transpose of aux_slope_times_of.
Tensor aux_slope_times_t_of(Activation activation, const Tensor &m, const Tensor &g) {
    // neuron by neuron: the slope times g
    if (activation != Activation::product) {
        return m.multiply(g);
    }
    // [m_a g_a; m_b g_a]: the second half's outputs are 0
    const auto [ma, mb] = aux_halves(m, -1);
    const Tensor ga = aux_halves(g, -1).first;
    return Tensor::concat({ma.multiply(ga), mb.multiply(ga)}, -1);
}

/// f'(x) neuron by neuron, a product's two partial derivatives.
Tensor aux_derivative_of(Activation activation, const Tensor &x) {
    // f'(x) neuron by neuron; a product's two partial derivatives
    switch (activation) {
    case Activation::identity:
        return x.ones_like();
    case Activation::relu:
        return x.greater(x.zeros_like());
    case Activation::sigmoid: {
        const Tensor s = x.sigmoid();
        return s.multiply(1.0 - s);
    }
    case Activation::tanh:
        return 1.0 - x.tanh().square();
    case Activation::square:
        return x + x;
    case Activation::sign:
    case Activation::floor:
        return x.zeros_like();
    // 3 x^2 and -1 / x^2
    case Activation::cube:
        return x.square() * 3.0;
    case Activation::inverse:
        return x.ones_like().divide(x).square().negative();
    case Activation::sin:
        return x.cos();
    case Activation::cos:
        return x.sin().negative();
    case Activation::exp:
        return x.exp();
    case Activation::reciprocal: {
        // -1 / x^2 above 1, else 0
        const Tensor y = x.ones_like().divide(x.maximum(1.0));
        return Tensor::where(x.greater(x.ones_like()), y.square().negative(), x.zeros_like());
    }
    // sigmoid, 1 / (2 sqrt x), -1 / (2 x^(3/2))
    case Activation::softplus:
        return x.sigmoid();
    case Activation::root:
        return x.ones_like().divide(x.sqrt()) * 0.5;
    case Activation::inv_sqrt_root:
        return x.ones_like().divide(x.square().multiply(x).sqrt()).negative() * 0.5;
    case Activation::group_sort:
        CORA_FAIL(Error::not_supported, "group_sort permutes the neurons of its group; "
                                        "only backprop at points takes it");
    case Activation::product: {
        // d(a b) / da = b, d(a b) / db = a
        const auto [a, b] = aux_halves(x, -1);
        return Tensor::concat({b, a}, -1);
    }
    }
    CORA_FAIL(Error::wrong_value, "an unknown activation");
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The values and derivatives of the activations ---------------------------------------------------

Tensor priv_apply(Activation activation, const Tensor &x, int axis) {
    // 1. the values along the axis
    return aux_apply(activation, x, axis);
}

std::pair<Tensor, Tensor> priv_halves(const Tensor &x, int axis) {
    // 1. [a; b] along the axis
    return aux_halves(x, axis);
}

Tensor priv_slope_times(Activation activation, const Tensor &m, const Tensor &x) {
    // 1. the slope times x
    return aux_slope_times_of(activation, m, x);
}

Tensor priv_slope_times_t(Activation activation, const Tensor &m, const Tensor &g) {
    // 1. the transpose of the slope times g
    return aux_slope_times_t_of(activation, m, g);
}

Tensor priv_derivative(Activation activation, const Tensor &x) {
    // 1. the derivative at the points
    return aux_derivative_of(activation, x);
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
