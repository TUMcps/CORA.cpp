// test_neural_network_forms_property - normal form and input order of random networks

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/getNormalForm.m
// PROPERTY: nn/@neuralNetwork/getNormalForm.m
// PROPERTY: nn/@neuralNetwork/getInputNeuronOrder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "record_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Linear layers in a row merge into one: the same outputs at random points.
void normal_form(Rng &rng, const std::string &b) {
    const auto linear = [&](int64_t out, int64_t in) {
        return Linear(random(rng, {out, in}) * 0.1, random(rng, {out}) * 0.1);
    };
    const NeuralNetwork net({linear(5, 3), linear(4, 5), ReLU(), linear(6, 4), linear(2, 6)});
    const NeuralNetwork normal = net.normal_form();
    check(normal.layers().size() == 3, b + ": getNormalForm: linear, ReLU, linear");
    const Tensor x = random(rng, {20, 3});
    check(test::close(normal.evaluate(x), net.evaluate(x), 1e-10),
          b + ": getNormalForm: the same function");
}

/// Every order is a permutation of the pixels; "snake" moves to a neighbour in every step, and
/// "sensitivity" sorts by the mean Jacobian, here the columns of the weights of a linear network.
void input_order(Rng &rng, const std::string &b) {
    const int64_t h = 3, w = 4;
    const Tensor W = random(rng, {2, h * w});
    const NeuralNetwork net({Linear(W, Tensor::zeros({2}))});
    const Tensor x = random(rng, {h * w});
    for (const std::string method : {"in-order", "snake", "sensitivity"}) {
        const std::vector<int64_t> order = net.input_neuron_order(method, x, {1, h, w});
        std::vector<int64_t> sorted = order, all(std::size_t(h * w));
        std::sort(sorted.begin(), sorted.end());
        std::iota(all.begin(), all.end(), int64_t(0));
        check(sorted == all, b + ": getInputNeuronOrder: " + method + " is a permutation");
        if (method == "snake") {
            for (std::size_t i = 0; i + 1 < order.size(); ++i) {
                const int64_t p = order[i], q = order[i + 1];
                check(std::abs(p / w - q / w) + std::abs(p % w - q % w) == 1,
                      b + ": getInputNeuronOrder: snake moves to a neighbour");
            }
        }
        // the Jacobian of a linear network is its weights
        if (method == "sensitivity" && order.size() == std::size_t(h * w)) {
            const std::vector<double> v = W.data();
            const auto weight = [&](int64_t i) {
                return std::abs(v[std::size_t(i)]) + std::abs(v[std::size_t(h * w + i)]);
            };
            for (std::size_t i = 0; i + 1 < order.size(); ++i) {
                check(weight(order[i]) <= weight(order[i + 1]),
                      b + ": getInputNeuronOrder: the least sensitive first");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(23);
        for (int k = 0; k < 5; ++k) {
            normal_form(rng, b);
            input_order(rng, b);
        }
    });
    return test::finish("neural network forms property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
