// priv_slopes - the slope of an activation as a map of its layer, and its transpose
//
// A slope is one factor per neuron; a product layer's has two, those of its halves a and b. The
// products are exact up to the rounding of each entry.
//
// Syntax:
//           [a, b] = priv_halves(x, axis);
//           y = priv_slope_times(activation, m, x);
//           y = priv_slope_times_t(activation, m, g);
//           m = priv_derivative(activation, x);
//
// Inputs:
//           m - the slope (..., n)
//           x - points, neurons along the last axis (..., n)
//           g - gradients at the outputs (..., n)
//
// Outputs:
//           y - the slope or its transpose times the rows (..., n)
//           m - the derivatives at the points, a slope (..., n)
//
// See also: priv_layers.h, priv_evaluate_points.cpp, priv_elementary_activations.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/neuralNetwork/activation_slopes

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_halves(const Tensor &x, int axis) {
    // 1. the size of the axis
    const int a = axis < 0 ? int(x.ndim()) + axis : axis;
    const int64_t n = x.shape()[std::size_t(a)];
    // 2. an odd one is refused
    if (n % 2 != 0) {
        CORA_FAIL(Error::dimension_mismatch,
                  "a product layer needs an even number of outputs, got " + std::to_string(n));
    }
    // 3. [a; b] along the axis
    return {x.slice(a, 0, n / 2), x.slice(a, n / 2, n)};
}

Tensor priv_slope_times(Activation activation, const Tensor &m, const Tensor &x) {
    // 1. neuron by neuron: the slope times x
    if (activation != Activation::product) {
        return m.multiply(x);
    }
    // 2. a product's halves
    const auto [ma, mb] = priv_halves(m, -1);
    const auto [a, b] = priv_halves(x, -1);
    // 3. [m_a a + m_b b; 0]
    const Tensor y = ma.multiply(a) + mb.multiply(b);
    return Tensor::concat({y, y.zeros_like()}, -1);
}

Tensor priv_slope_times_t(Activation activation, const Tensor &m, const Tensor &g) {
    // 1. neuron by neuron: the slope times g; a product's transpose has no theorem
    return activation != Activation::product ? m.multiply(g) : priv_product_slope_times_t(m, g);
}

Tensor priv_derivative(Activation activation, const Tensor &x) {
    // 1. f'(x) neuron by neuron, a product's two partial derivatives
    switch (activation) {
    case Activation::identity:
        return x.ones_like();
    case Activation::relu:
        return x.greater(x.zeros_like());
    // the derivatives without a proof
    default:
        return priv_elementary_derivative(activation, x);
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
