// test_layer_composite - the composite layer: paths added or concatenated
//
// The network computes, at points, the sum or the concatenation of its paths' outputs (a skip
// connection is an empty path), along any dimension of the paths' output shapes; a composite nests
// in a path; an activation after it is the activation of its join; a batch of zonotopes through it
// stays enclosing.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/other/nnCompositeLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A path of one layer on two inputs: W x + b, then a ReLU if relu.
std::vector<AnyLayer> aux_path(double scale, bool relu) {
    std::vector<AnyLayer> path{Linear(Tensor({{scale, 1.0}, {0.5, -scale}}), Tensor({0.1, -0.2}))};
    if (relu) {
        path.push_back(ReLU());
    }
    return path;
}

/// The path's function.
std::vector<double> aux_apply(double scale, bool relu, double x0, double x1) {
    std::vector<double> y{scale * x0 + x1 + 0.1, 0.5 * x0 - scale * x1 - 0.2};
    for (double &v : y) {
        v = relu ? std::max(v, 0.0) : v;
    }
    return y;
}

void adding_and_joining(const std::string &b) {
    const std::vector<AnyLayer> one = aux_path(2.0, true), two = aux_path(-1.0, false);
    // an add: the sum, the second path two layers, the third the skip
    std::vector<AnyLayer> deep = aux_path(1.0, false);
    deep.insert(deep.end(), {Linear(Tensor({{1.0, 0.0}, {0.0, 3.0}}), Tensor({0.0, 0.0})), ReLU()});
    const NeuralNetwork sum({Composite({one, deep, {}}, Aggregation::add)});
    const double x0 = 0.7, x1 = -0.4;
    const std::vector<double> a = aux_apply(2.0, true, x0, x1), d = aux_apply(1.0, false, x0, x1);
    check(test::close(sum.evaluate(Tensor({{x0, x1}})),
                      {a[0] + std::max(d[0], 0.0) + x0, a[1] + std::max(3.0 * d[1], 0.0) + x1},
                      1e-12),
          b + ": the sum of three paths");
    // a concat of flat vectors
    const NeuralNetwork cat({Composite({one, two}, Aggregation::concat)});
    const std::vector<double> c = aux_apply(-1.0, false, x0, x1);
    check(test::close(cat.evaluate(Tensor({{x0, x1}})), {a[0], a[1], c[0], c[1]}, 1e-12),
          b + ": the concatenation of two paths");
    // outputs (2, 2) joined along dimension 1: rows interleave
    const NeuralNetwork rows({Composite({{Identity(4)}, {Identity(4), Exp()}}, Aggregation::concat,
                                        {{2, 2}, {2, 2}}, 1)});
    const std::vector<double> y = rows.evaluate(Tensor({{0.0, 1.0, 2.0, 3.0}})).data();
    check(test::close(Tensor::from_data(y, {8}),
                      {0.0, 1.0, 1.0, std::exp(1.0), 2.0, 3.0, std::exp(2.0), std::exp(3.0)},
                      1e-12),
          b + ": a join along the second dimension");
    // a batch of zonotopes through the graph holds the points of its interval
    const Tensor c0 = Tensor({{x0, x1}}), G = Tensor::from_data({0.05, 0.0, 0.0, 0.05}, {1, 2, 2});
    const ZonotopeBatch out = sum.evaluate_zonotope_batch(c0, G);
    // a point of the interval against the batch's center and reach
    const std::vector<double> y0 = sum.evaluate(Tensor({{x0 + 0.04, x1 - 0.03}})).data(),
                              cc = out.c.data();
    const std::vector<double> reach = out.G.abs().sum(1).data();
    bool inside = true;
    for (std::size_t i = 0; i < 2; ++i) {
        inside = inside && std::abs(y0[i] - cc[i]) <= reach[i] + 1e-12;
    }
    check(inside, b + ": a batch of zonotopes encloses a point");
}

void nesting_and_joining_an_activation(const std::string &b) {
    const double x0 = 0.7, x1 = -0.4;
    const std::vector<AnyLayer> one = aux_path(2.0, true), two = aux_path(-1.0, false);
    const std::vector<double> a = aux_apply(2.0, true, x0, x1), c = aux_apply(-1.0, false, x0, x1);
    // a composite in a path of a composite: (one + two) + x
    const NeuralNetwork nested(
        {Composite({{Composite({one, two}, Aggregation::add)}, {}}, Aggregation::add)});
    check(test::close(nested.evaluate(Tensor({{x0, x1}})), {a[0] + c[0] + x0, a[1] + c[1] + x1},
                      1e-12),
          b + ": a composite in a path");
    // a ReLU after the composite is the activation of its join, no pair of its own
    const NeuralNetwork fused({Composite({one, two}, Aggregation::add), ReLU()});
    const NeuralNetwork plain({Composite({one, two}, Aggregation::add)});
    check(fused.num_layers() == plain.num_layers() &&
              fused.activations().back() == Activation::relu,
          b + ": the ReLU joins the last pair");
    check(test::close(fused.evaluate(Tensor({{x0, x1}})),
                      {std::max(a[0] + c[0], 0.0), std::max(a[1] + c[1], 0.0)}, 1e-12),
          b + ": the ReLU of the sum");
    // a composite after a linear layer reads that layer's outputs
    const Tensor W({{1.0, 0.0}, {0.0, 2.0}}), zero({0.0, 0.0});
    const NeuralNetwork after({Linear(W, zero), Composite({one, {}}, Aggregation::add)});
    const std::vector<double> s = aux_apply(2.0, true, x0, 2.0 * x1);
    check(test::close(after.evaluate(Tensor({{x0, x1}})), {s[0] + x0, s[1] + 2.0 * x1}, 1e-12),
          b + ": a composite after a linear layer");
}

void mistakes(const std::string &b) {
    const std::vector<AnyLayer> one = aux_path(2.0, false);
    // a path of one output, and the mistakes that the constructor refuses
    const std::vector<AnyLayer> wide{Linear(Tensor({{1.0, 0.0}}), Tensor({0.0}))};
    check(test::raises([&] { Composite({}, Aggregation::add); }, Error::wrong_input_in_constructor),
          b + ": no paths");
    check(test::raises([&] { NeuralNetwork({Composite({one, wide}, Aggregation::add)}); },
                       Error::wrong_input_in_constructor),
          b + ": an add of different sizes");
    check(test::raises(
              [&] { NeuralNetwork({Composite({one, wide}, Aggregation::concat, {{3}, {1}})}); },
              Error::wrong_input_in_constructor),
          b + ": a shape that does not fit the outputs");
    // shapes that differ where they are not joined, and of different ranks
    check(test::raises(
              [&] {
                  NeuralNetwork({Composite({one, one}, Aggregation::concat, {{2, 1}, {1, 2}}, 0)});
              },
              Error::wrong_input_in_constructor),
          b + ": shapes that differ where they are not joined");
    check(test::raises(
              [&] { NeuralNetwork({Composite({one, one}, Aggregation::concat, {{2}, {2, 1}})}); },
              Error::wrong_input_in_constructor),
          b + ": shapes of different ranks");
    // a dimension that is none, an activation without a size at the start
    check(test::raises([&] { NeuralNetwork({Composite({one, one}, Aggregation::concat, {}, 3)}); },
                       Error::wrong_input_in_constructor),
          b + ": a dimension that is not one");
    check(test::raises([&] { NeuralNetwork({Composite({{ReLU()}, {}}, Aggregation::add)}); },
                       Error::wrong_input_in_constructor),
          b + ": a path of an activation without a size at the start");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(NeuralNetwork({Composite({one, one}, Aggregation::add)}).num_layers() == 3,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        adding_and_joining(b);
        nesting_and_joining_an_activation(b);
        mistakes(b);
    });
    return test::finish("Composite layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
