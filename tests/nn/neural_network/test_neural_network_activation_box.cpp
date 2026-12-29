// test_neural_network_activation_box - the image of an interval under each activation
//
// On random intervals of widths 1e-3 to 10, also around 0 and beyond the peaks of the waves, the
// image contains the activation at the ends and at random points of the interval, up to the
// rounding of the values. An interval that is one point has its value as image.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the interval propagation of CORA's train, differentiable in the weights
// PROPERTY: coracpp/neuralNetwork/activation_box

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether lo <= y <= hi up to 1e-12 of the size of y.
bool aux_inside(const Tensor &lo, const Tensor &y, const Tensor &hi) {
    const Tensor slack = (y.abs() + 1.0) * 1e-12;
    return lo.less_equal(y + slack).multiply(hi.greater_equal(y - slack)).min().item() == 1.0;
}

/// The image on random intervals, moved to x > 0 if the activation is defined there only.
void random_intervals(const std::string &name, Activation a, bool positive) {
    Rng rng(4);
    const int64_t n = 200;
    for (int trial = 0; trial < 5; ++trial) {
        // the intervals
        const Tensor c = Tensor::from_data(rng.uniform(std::size_t(n), -5.0, 5.0), {1, n});
        const double width = std::pow(10.0, rng.uniform(-3.0, 1.0));
        const Tensor r = Tensor::from_data(rng.uniform(std::size_t(n), 0.0, width), {1, n});
        Tensor l = c - r, u = c + r;
        if (positive) {
            l = l.abs().minimum(u.abs()) + 0.1;
            u = l + r;
        }
        // the ends and points between them
        const auto [lo, hi] = priv_activation_box(a, l, u);
        test::check(aux_inside(lo, priv_apply(a, l), hi) && aux_inside(lo, priv_apply(a, u), hi),
                    name + ": the values at the ends");
        for (int k = 0; k < 20; ++k) {
            const Tensor t = Tensor::from_data(rng.uniform(std::size_t(n), 0.0, 1.0), {1, n});
            const Tensor x = (l + (u - l).multiply(t)).minimum(u);
            test::check(aux_inside(lo, priv_apply(a, x), hi), name + ": the value at a point");
        }
        // one point: its value
        const auto [low, high] = priv_activation_box(a, l, l);
        test::check(aux_inside(high, priv_apply(a, l), low), name + ": the image of a point");
    }
}

/// Every activation with an image, and the refusal of a product.
void activations() {
    const std::vector<std::pair<std::string, Activation>> all = {
        {"identity", Activation::identity}, {"relu", Activation::relu},
        {"sigmoid", Activation::sigmoid},   {"tanh", Activation::tanh},
        {"square", Activation::square},     {"sign", Activation::sign},
        {"exp", Activation::exp},           {"reciprocal", Activation::reciprocal},
        {"floor", Activation::floor},       {"cube", Activation::cube},
        {"sin", Activation::sin},           {"cos", Activation::cos},
        {"softplus", Activation::softplus}};
    for (const auto &[name, a] : all) {
        random_intervals(name, a, false);
    }
    random_intervals("inverse", Activation::inverse, true);
    random_intervals("root", Activation::root, true);
    // the products have no image here
    const Tensor x = Tensor({{0.0, 1.0}});
    test::check(
        test::raises([&] { priv_activation_box(Activation::product, x, x); }, Error::not_supported),
        "a product is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { activations(); });
    return test::finish("neuralNetwork activation box");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
