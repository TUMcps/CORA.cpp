// priv_elementary_activations - values and derivatives of the activations without a proof
//
// Plain floating point, the parts of priv_apply, priv_derivative and priv_slope_times_t that no
// certified operation covers: the values of the elementary functions, the derivatives beyond
// the ReLU's, and the transpose of a product's slope. No enclosure.
//
// Syntax:
//           y = priv_elementary_value(activation, x);
//           d = priv_elementary_derivative(activation, x);
//           y = priv_product_slope_times_t(m, g);
//
// Inputs:
//           x - points, neurons along the last axis for a product (..., n)
//           m - a product's slope [m_a; m_b] (..., n)
//           g - gradients at the outputs (..., n)
//
// Outputs:
//           y - the values, or [m_a g_a; m_b g_a], of the shape of the inputs
//           d - the derivatives, of the shape of x
//
// See also: priv_layers.h, priv_evaluate_points.cpp, priv_slopes.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/neuralNetwork/elementary_activations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Values ------------------------------------------------------------------------------------------

/// The values of the activation at the points.
Tensor aux_value(Activation activation, const Tensor &x) {
    switch (activation) {
    case Activation::sigmoid:
        return x.sigmoid();
    case Activation::tanh:
        return x.tanh();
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
    // priv_apply's own
    case Activation::product:
    case Activation::identity:
    case Activation::relu:
    case Activation::square:
    case Activation::sign:
    case Activation::floor:
        break;
    case Activation::group_sort:
        CORA_FAIL(Error::not_supported, "group_sort sorts the neurons of a layer; only "
                                        "NeuralNetwork::evaluate at points takes it (its group "
                                        "size)");
    }
    CORA_FAIL(Error::wrong_value, "an activation of priv_apply");
}


// Derivatives -------------------------------------------------------------------------------------

/// f'(x) neuron by neuron, a product's two partial derivatives.
Tensor aux_derivative(Activation activation, const Tensor &x) {
    switch (activation) {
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
    // priv_derivative's own
    case Activation::identity:
    case Activation::relu:
        break;
    case Activation::group_sort:
        CORA_FAIL(Error::not_supported, "group_sort permutes the neurons of its group; "
                                        "only backprop at points takes it");
    case Activation::product: {
        // d(a b) / da = b, d(a b) / db = a
        const auto [a, b] = priv_halves(x, -1);
        return Tensor::concat({b, a}, -1);
    }
    }
    CORA_FAIL(Error::wrong_value, "an activation of priv_derivative");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_elementary_value(Activation activation, const Tensor &x) {
    // 1. the values neuron by neuron
    return aux_value(activation, x);
}

Tensor priv_elementary_derivative(Activation activation, const Tensor &x) {
    // 1. the derivatives neuron by neuron
    return aux_derivative(activation, x);
}

Tensor priv_product_slope_times_t(const Tensor &m, const Tensor &g) {
    // 1. [m_a g_a; m_b g_a]: the second half's outputs are 0
    const auto [ma, mb] = priv_halves(m, -1);
    const Tensor ga = priv_halves(g, -1).first;
    return Tensor::concat({ma.multiply(ga), mb.multiply(ga)}, -1);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
