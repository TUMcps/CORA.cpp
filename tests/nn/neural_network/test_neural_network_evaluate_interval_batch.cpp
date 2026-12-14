// test_neural_network_evaluate_interval_batch - the outputs of a network over a batch of intervals
//
// The intervals of the outputs are those of interval arithmetic: exact through an affine layer, a
// point interval gives the point's output, and every sampled point of an interval lies in the
// output interval.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the interval propagation of CORA's train, differentiable in the weights

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/softmax.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two layers on two inputs with the activations a and the identity.
NeuralNetwork aux_network(Activation a) {
    return NeuralNetwork(cora::nn::detail::Pairs{},
                         {{Tensor({{1.0, -0.5}, {0.3, 0.8}}), Tensor({0.2, -0.1})},
                          {Tensor({{1.0, 2.0}}), Tensor({0.5})}},
                         {a, Activation::identity});
}

void intervals(const std::string &b) {
    // an affine layer is exact: [0, 1]^2 through (1, -2) is [-2, 1]
    const NeuralNetwork lin({{Tensor({{1.0, -2.0}}), Tensor({0.0})}});
    const auto [lo, hi] = lin.evaluate_interval_batch(Tensor({{0.0, 0.0}}), Tensor({{1.0, 1.0}}));
    check(test::close(lo, std::vector<double>{-2.0}, 1e-12) &&
              test::close(hi, std::vector<double>{1.0}, 1e-12),
          b + ": an affine layer is exact");
    // a point interval is the point's output, and the output interval of a wider one contains it
    for (const Activation a : {Activation::relu, Activation::tanh, Activation::sigmoid,
                               Activation::square, Activation::reciprocal}) {
        const NeuralNetwork nn = aux_network(a);
        const Tensor x({{0.4, 0.9}, {-0.6, 0.3}});
        const auto [pl, pu] = nn.evaluate_interval_batch(x, x);
        check(test::close(pl, nn.evaluate(x).data(), 1e-12) &&
                  test::close(pu, nn.evaluate(x).data(), 1e-12),
              b + ": a point interval gives the point's output (activation " +
                  std::to_string(int(a)) + ")");
        const Tensor r({{0.1, 0.1}, {0.1, 0.1}});
        const auto [wl, wu] = nn.evaluate_interval_batch(x - r, x + r);
        const std::vector<double> y = nn.evaluate(x).data(), l = wl.data(), u = wu.data();
        check(l[0] <= y[0] && y[0] <= u[0] && l[1] <= y[1] && y[1] <= u[1],
              b + ": the interval contains the output of the center (activation " +
                  std::to_string(int(a)) + ")");
    }
    // the intervals are rows of the input's size, and the layers a chain
    check(test::raises(
              [&] {
                  aux_network(Activation::relu)
                      .evaluate_interval_batch(Tensor({{0.0}}), Tensor({{1.0}}));
              },
              Error::dimension_mismatch),
          b + ": an interval of the wrong size");
    const NeuralNetwork graph({Softmax(2)});
    check(test::raises(
              [&] { graph.evaluate_interval_batch(Tensor({{0.0, 0.0}}), Tensor({{1.0, 1.0}})); },
              Error::not_supported),
          b + ": a graph of layers");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(
            lin.evaluate_interval_batch(Tensor({{0.0, 0.0}}), Tensor({{1.0, 1.0}})).first.defined(),
            b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { intervals(b); });
    return test::finish("neuralNetwork evaluate_interval_batch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
