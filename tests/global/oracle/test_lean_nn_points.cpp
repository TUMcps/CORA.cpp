// test_lean_nn_points - a network at points, and the gradient there, against CORALean
//
// NeuralNetwork::evaluate at points against the center of neuralNetwork.evaluateGraph on the
// zonotope of the point alone, for every activation of priv_apply and every kind of map (dense,
// residuals, convolution, pools): exact zeros and integers, and points and biases scaled by
// 2^300 and 2^-300 (the results are scaled back, which is exact). The theorem behind the op
// (GraphNet.evaluateGraph_encloses) bounds the network's value by this center and the error
// interval; it states nothing about the center alone. The values of the named activations (exp,
// 1 / x, sin, cos, x^3, sigmoid, tanh and those above) against the box of
// neuralNetwork.evaluatePoint, which contains the exact value (NamedNet.evaluateBox_encloses) and
// at nearest is one point; their derivatives there against nnLayer.derivative, which holds the
// exact one (ActivationName.derivRange_mem). Then backprop at points of ReLU chains against the
// oracle's bounds. The oracle has no -0, so both sides read it as 0.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/evaluate.m
// ORACLE: coracpp/neuralNetwork/evaluate_points
// ORACLE: coracpp/neuralNetwork/activation_slopes
// ORACLE: coracpp/neuralNetwork/elementary_activations
// ORACLE: coracpp/neuralNetwork/trig_layers
// ORACLE: coracpp/neuralNetwork/product_layer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/avg_pool2d.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/cos.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/layer/nonlinear/product.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/sin.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn_graph_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kDraws = 25; // per kind of network and scale

/// The value with -0 as 0.
Tensor aux_zero(const Tensor &x) { return x + 0.0; }


// Points ------------------------------------------------------------------------------------------

/// The outputs at the points (N, n) times `back`, each against the center of the oracle's set of
/// the point alone; `single`: that set has no error interval at nearest (the lines of a square and
/// of a product have margins).
void aux_check_points(const std::string &what, const NeuralNetwork &nn, const Tensor &x,
                      double back = 1.0, bool single = true) {
    const Tensor y = nn.evaluate(x);
    const std::vector<bool> none(nn.pairs().layers.size(), true);
    for (int64_t i = 0; i < x.shape()[0]; ++i) {
        const Tensor point = x.slice(0, i, i + 1).squeeze(0);
        const lean::Zonotope Y = lean::evaluate_graph(
            aux_graph(nn, none), lean::Zonotope(Zonotope(point, x.zeros_like({0, x.shape()[1]}))));
        const Tensor center = Y.center().gather();
        const Tensor mine = y.slice(0, i, i + 1).matrix_transpose();
        oracle::check(what, aux_zero(mine * back), aux_zero(center * back));
        if (single) {
            const Tensor radius = Y.error().sup().gather();
            oracle::check(what + " error", aux_zero(radius), radius.zeros_like());
        }
    }
}

/// Three points of n values times `scale`, with a zero, a negative zero and the integers 2, -3.
Tensor aux_points(oracle::Random &rnd, int64_t n, double scale) {
    std::vector<double> x = rnd.matrix(3, n).data();
    x[0] = 0.0;
    x[1] = 2.0;
    x[std::size_t(n)] = -0.0;
    x[std::size_t(n) + 1] = -3.0;
    return Tensor::from_data(x, {3, n}) * scale;
}

/// W x + b with the activation, then a dense layer that also reads the input: the first row of W
/// and its bias are 0, the second picks the second input, so that activations meet 0 and integers.
/// The biases are scaled by the size of the values they join (2^k and 2^out).
NeuralNetwork aux_net(oracle::Random &rnd, Activation a, int k, int out, bool graph) {
    std::vector<double> W = rnd.matrix(4, 3).data(), b = rnd.point(4).data();
    for (std::size_t j = 0; j < 3; ++j) {
        W[j] = 0.0;
        W[3 + j] = j == 1 ? 1.0 : 0.0;
    }
    b[0] = b[1] = 0.0;
    Layer first{Tensor::from_data(W, {4, 3}), Tensor::from_data(b, {4}) * std::ldexp(1.0, k)};
    Layer second{rnd.matrix(2, 4), rnd.point(2) * std::ldexp(1.0, out)};
    if (graph) {
        const Tensor R = rnd.matrix(2, 3) * std::ldexp(1.0, out - k);
        second.residuals.push_back(
            {-1, std::make_shared<const Layer>(Layer{R, Tensor::zeros({2})})});
    }
    return {cora::nn::detail::Pairs{}, {first, second}, {a, Activation::identity}};
}

/// Every activation of priv_apply, as a chain and as a graph, on points of about 2^k.
void aux_check_activations(oracle::Random &rnd, int k) {
    // the size of the activation's values: 2^(degree k)
    const auto degree = [&](Activation a) {
        const bool square = a == Activation::square || a == Activation::product;
        const bool bounded = a == Activation::sign || (a == Activation::floor && k < 0);
        return square ? 2 : bounded ? 0 : 1;
    };
    for (const Activation a : {Activation::identity, Activation::relu, Activation::square,
                               Activation::sign, Activation::floor, Activation::product}) {
        const int out = degree(a) * k;
        for (int trial = 0; trial < kDraws; ++trial) {
            const bool graph = trial % 2 == 1;
            const std::string what =
                aux_activation(a) + (graph ? " graph" : " chain") + " at 2^" + std::to_string(k);
            aux_check_points(what, aux_net(rnd, a, k, out, graph),
                             aux_points(rnd, 3, std::ldexp(1.0, k)), std::ldexp(1.0, -out),
                             a != Activation::square && a != Activation::product);
        }
    }
}

/// Every activation that neuralNetwork.evaluatePoint names, as a chain and as a graph: both ends of
/// the oracle's box are the value (at nearest a point).
void aux_check_named(oracle::Random &rnd) {
    for (const Activation a :
         {Activation::identity, Activation::relu, Activation::square, Activation::sign,
          Activation::floor, Activation::product, Activation::sigmoid, Activation::tanh,
          Activation::exp, Activation::sin, Activation::cos, Activation::reciprocal,
          Activation::cube}) {
        for (int trial = 0; trial < kDraws; ++trial) {
            const NeuralNetwork nn = aux_net(rnd, a, 0, 0, trial % 2 == 1);
            const std::vector<lean::NnGraphLayer> layers = aux_graph(nn, {true, true});
            const Tensor x = aux_points(rnd, 3, 1.0), y = nn.evaluate(x);
            for (int64_t i = 0; i < x.shape()[0]; ++i) {
                const auto [lo, hi] =
                    lean::evaluate_point(layers, x.slice(0, i, i + 1).squeeze(0)).gather();
                const Tensor mine = aux_zero(y.slice(0, i, i + 1).matrix_transpose());
                const std::string what = "at a point: " + aux_activation(a);
                oracle::check(what + " inf", mine, aux_zero(lo));
                oracle::check(what + " sup", mine, aux_zero(hi));
            }
        }
    }
}

/// The outputs of nn at the points against the oracle's box of `ref`, both ends of which are the
/// value of that network.
void aux_check_boxes(const std::string &what, const NeuralNetwork &nn, const NeuralNetwork &ref,
                     const Tensor &x) {
    const std::vector<lean::NnGraphLayer> layers = aux_graph(ref, {true, true});
    const Tensor y = nn.evaluate(x);
    for (int64_t i = 0; i < x.shape()[0]; ++i) {
        const auto [lo, hi] =
            lean::evaluate_point(layers, x.slice(0, i, i + 1).squeeze(0)).gather();
        const Tensor mine = aux_zero(y.slice(0, i, i + 1).matrix_transpose());
        oracle::check(what + " inf", mine, aux_zero(lo));
        oracle::check(what + " sup", mine, aux_zero(hi));
    }
}

/// The network of the layer class between two dense layers against the oracle's network of the
/// activation it stands for, which the test names itself.
template <class L>
void aux_check_class(oracle::Random &rnd, Activation a) {
    const Linear in(rnd.matrix(4, 3), rnd.point(4)), out(rnd.matrix(2, 4), rnd.point(2));
    const NeuralNetwork ref(cora::nn::detail::Pairs{}, {in, out}, {a, Activation::identity});
    aux_check_boxes("the layer of " + aux_activation(a), NeuralNetwork({in, L(), out}), ref,
                    aux_points(rnd, 3, 1.0));
}

/// The layer classes of the sine, the cosine and the product (which fills the first half with the
/// product of the halves, the second with zeros).
void aux_check_classes(oracle::Random &rnd) {
    for (int trial = 0; trial < kDraws; ++trial) {
        aux_check_class<Sin>(rnd, Activation::sin);
        aux_check_class<Cos>(rnd, Activation::cos);
        aux_check_class<Product>(rnd, Activation::product);
    }
}

/// The maps with a plan (convolution, pools), and three layers with the input itself as residual.
void aux_check_maps(oracle::Random &rnd) {
    Conv2dOptions spec;
    spec.stride = {2, 1};
    spec.pads = {1, 0, 1, 1};
    for (int trial = 0; trial < kDraws; ++trial) {
        // 2 channels of 3 x 4, a 2 x 2 kernel to 2 channels of 2 x 4
        const NeuralNetwork conv(
            {Conv2d(rnd.matrix(2, 8).reshape({2, 2, 2, 2}), rnd.point(16), {2, 3, 4}, spec), ReLU(),
             MaxPool2d({2, 2}, {2, 2, 4})});
        aux_check_points("convolution, max pool", conv, aux_points(rnd, 24, 1.0));
        const NeuralNetwork pool({AvgPool2d({2, 2}, {1, 2, 4}), {rnd.matrix(3, 2), rnd.point(3)}});
        aux_check_points("average pool", pool, aux_points(rnd, 8, 1.0));
        Layer second{rnd.matrix(3, 3), rnd.point(3)}, third{rnd.matrix(3, 3), rnd.point(3)};
        second.residuals.push_back({-1, nullptr});
        third.residuals.push_back({0, nullptr});
        const NeuralNetwork block(cora::nn::detail::Pairs{},
                                  {{rnd.matrix(3, 3), rnd.point(3)}, second, third},
                                  {Activation::relu, Activation::relu, Activation::identity});
        aux_check_points("residual block", block, aux_points(rnd, 3, 1.0));
    }
}


// Gradients ---------------------------------------------------------------------------------------

/// The derivative of every named activation at points, a product's in both operands, also at the
/// kinks 0 and 1, against its range on the box of the point alone.
void aux_check_derivatives(oracle::Random &rnd) {
    for (const Activation a :
         {Activation::identity, Activation::relu, Activation::square, Activation::sign,
          Activation::floor, Activation::product, Activation::sigmoid, Activation::tanh,
          Activation::exp, Activation::sin, Activation::cos, Activation::reciprocal,
          Activation::cube}) {
        for (int trial = 0; trial < kDraws; ++trial) {
            const Tensor x = Tensor::concat({rnd.matrix(1, 4) * 3.0, Tensor({{0.0, 1.0}})}, 1);
            const lean::Tensor at(x.matrix_transpose());
            const auto [lo, hi] =
                lean::ask("nnLayer.derivative",
                          {{"activation", aux_activation(a)}, {"l", at}, {"u", at}})
                    .get<lean::Interval>("slope")
                    .gather();
            const Tensor mine = aux_zero(priv_derivative(a, x).matrix_transpose() + 0.0);
            const std::string what = "the derivative at a point: " + aux_activation(a);
            oracle::check(what + " inf", mine, aux_zero(lo));
            oracle::check(what + " sup", mine, aux_zero(hi));
        }
    }
}

/// The gradient at a point of a chain of the sizes, a ReLU after each layer but the last, against
/// both bounds of the oracle's.
void aux_check_gradient(oracle::Random &rnd, const std::vector<int64_t> &sizes) {
    std::vector<Layer> layers;
    std::vector<Activation> activations(sizes.size() - 1, Activation::relu);
    activations.back() = Activation::identity;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back({rnd.matrix(sizes[k + 1], sizes[k]), rnd.point(sizes[k + 1])});
    }
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, activations);
    const Tensor x = rnd.point(nn.input_dim()), g = rnd.point(nn.output_dim());
    const Tensor mine = aux_zero(nn.backprop(x.expand_dims(0), g.expand_dims(0)).squeeze(0));
    const auto [lo, hi] = lean::backprop(nn, x, g).gather();
    oracle::check("backprop inf", mine, aux_zero(lo));
    oracle::check("backprop sup", mine, aux_zero(hi));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const oracle::Tolerance rounding{
        1e-12, "at most 3 layers of sums of at most 24 terms of size one, in another order"};
    const auto points = [&](oracle::Random &rnd) {
        for (const int k : {0, 300, -300}) {
            aux_check_activations(rnd, k);
        }
        aux_check_maps(rnd);
    };
    oracle::run("neuralNetwork.evaluateGraph", points, rounding);
    // the named activations, and the layer classes that stand for three of them
    const auto named = [](oracle::Random &rnd) {
        aux_check_named(rnd);
        aux_check_classes(rnd);
    };
    oracle::run("neuralNetwork.evaluatePoint", named, rounding);
    const auto gradients = [&](oracle::Random &rnd) {
        for (int trial = 0; trial < kDraws; ++trial) {
            aux_check_gradient(rnd, {3, 4, 2});
            aux_check_gradient(rnd, {2, 3, 3, 1});
        }
    };
    oracle::run("neuralNetwork.backprop", gradients, rounding);
    oracle::run("nnLayer.derivative", aux_check_derivatives, rounding);
    return test::finish("lean nn points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
