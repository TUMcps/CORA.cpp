// test_neural_network_evaluate - a network on points, and its zonotope enclosure of the outputs

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller, Sebastian Sigl
// CORA: nn/@neuralNetwork/evaluate.m
// CORA: nn/@neuralNetwork/neuralNetwork.m
// CORA: nn/layers/nonlinear/nnReLULayer.m
// CORA: nn/layers/nonlinear/nnTanhLayer.m
// CORA: nn/layers/nonlinear/nnSigmoidLayer.m
// CORA: nn/layers/nonlinear/nnSShapeLayer.m
// CORA: nn/@neuralNetwork/evaluate_.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotope.m
// PROPERTY: nn/@neuralNetwork/evaluate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A matrix of the given size with normal entries of standard deviation `sigma`.
Tensor random_matrix(cora::Rng &rng, int64_t rows, int64_t cols, double sigma) {
    std::vector<double> data(rows * cols);
    rng.normal(data.data(), data.size(), sigma);
    return Tensor::from_data(data, {rows, cols});
}

/// A random network with the given layer sizes (input first).
NeuralNetwork random_network(cora::Rng &rng, const std::vector<int64_t> &sizes) {
    std::vector<AnyLayer> layers;
    for (std::size_t k = 1; k < sizes.size(); ++k) {
        if (k > 1) {
            layers.push_back(ReLU());
        }
        layers.emplace_back(Linear(random_matrix(rng, sizes[k], sizes[k - 1], 1.0),
                                   random_matrix(rng, sizes[k], 1, 0.5).squeeze(-1)));
    }
    return NeuralNetwork(layers);
}

void points_follow_the_layers(const std::string &b) {
    const NeuralNetwork nn({{Tensor({{1, -1}, {2, 0}}), Tensor({0.0, -1.0})},
                            ReLU(),
                            {Tensor({{1, 1}}), Tensor({0.5})}});
    const Tensor y = nn.evaluate(Tensor({{1.0, 2.0}, {3.0, 1.0}}));
    // (1, 2): hidden (-1, 1) -> (0, 1) -> 1.5;  (3, 1): hidden (2, 5) -> 7.5
    check(y.shape() == std::vector<int64_t>({2, 1}), b + ": one output row per point");
    check(test::close(y, std::vector<double>{1.5, 7.5}), b + ": the outputs of two points");
    check(nn.input_dim() == 2 && nn.output_dim() == 1 && nn.pairs().layers.size() == 2,
          b + ": the sizes");
}

/// Without a ReLU (one layer) the set is mapped exactly.
void an_affine_network_maps_the_set_exactly(const std::string &b) {
    cora::Rng rng(1);
    const NeuralNetwork nn = random_network(rng, {3, 2});
    const Zonotope X = Zonotope::generate_random(rng, 3, std::nullopt, 4);
    const Zonotope Y = nn.evaluate(X);
    const Zonotope want = X.linear_map(nn.pairs().layers[0].W) + nn.pairs().layers[0].b;
    check(test::close(Y.center(), want.center()) && test::close(Y.generators(), want.generators()),
          b + ": W X + b");
}

/// A neuron that keeps its sign is exact: the identity for x > 0, the zero set for x < 0.
void stable_neurons_are_exact(const std::string &b) {
    const Tensor I = Tensor::eye(2), zero = Tensor({0.0, 0.0});
    const NeuralNetwork nn({{I, zero}, ReLU(), {I, zero}});
    const Zonotope positive(Tensor({5.0, 6.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}}));
    const Zonotope negative(Tensor({-5.0, -6.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}}));
    cora::Rng rng(2);
    for (int k = 0; k < 10; ++k) {
        const std::vector<double> d = test::random_direction(rng, 2);
        check(test::close(test::support(nn.evaluate(positive), d), test::support(positive, d)),
              b + ": a positive set passes unchanged");
        check(test::close(test::support(nn.evaluate(negative), d), 0.0),
              b + ": a negative set gives 0");
    }
}

/// One neuron over [-1, 3]: the upper end of the range is exact, the lower one is -0.75.
void a_crossing_neuron_gets_the_tightest_parallelogram(const std::string &b) {
    const NeuralNetwork nn(
        {{Tensor({{1.0}}), Tensor({0.0})}, ReLU(), {Tensor({{1.0}}), Tensor({0.0})}});
    const Interval range = nn.evaluate(Zonotope(Tensor({1.0}), Tensor({{2.0}}))).interval();
    check(test::close(range.sup().data()[0], 3.0), b + ": the upper end is 3");
    check(test::close(range.inf().data()[0], -0.75), b + ": the lower end is -0.75");
}

/// The outputs of every sampled point lie in the enclosure: support along random directions.
void the_enclosure_contains_the_outputs(const std::string &b) {
    cora::Rng rng(3);
    const NeuralNetwork nn = random_network(rng, {3, 6, 5, 2});
    const Zonotope X = Zonotope::generate_random(rng, 3, std::nullopt, 5);
    const Zonotope Y = nn.evaluate(X);
    int violations = 0;
    for (const std::string type : {"standard", "extreme"}) {
        const std::vector<double> y =
            nn.evaluate(X.rand_point(200, type, rng)).matrix_transpose().data(); // rows 0, 1
        for (int k = 0; k < 10; ++k) {
            const std::vector<double> d = test::random_direction(rng, 2);
            const double bound = test::support(Y, d);
            for (int j = 0; j < 200; ++j) {
                violations += d[0] * y[j] + d[1] * y[200 + j] > bound + 1e-9;
            }
        }
    }
    check(violations == 0, b + ": " + std::to_string(violations) + " outputs left the enclosure");
}

/// A network of the four activations: the points follow the layers, the enclosure holds them.
NeuralNetwork mixed_network(cora::Rng &rng) {
    return NeuralNetwork(
        {{random_matrix(rng, 4, 3, 1.0), random_matrix(rng, 4, 1, 0.5).squeeze(-1)},
         Tanh(),
         {random_matrix(rng, 4, 4, 1.0), random_matrix(rng, 4, 1, 0.5).squeeze(-1)},
         Sigmoid(),
         {random_matrix(rng, 3, 4, 1.0), random_matrix(rng, 3, 1, 0.5).squeeze(-1)},
         ReLU(),
         {random_matrix(rng, 2, 3, 1.0), random_matrix(rng, 2, 1, 0.5).squeeze(-1)}});
}

void activations_follow_their_functions(const std::string &b) {
    const Tensor one({{1.0}});
    const Tensor x({{0.5}});
    for (const auto &[act, want] : std::vector<std::pair<Activation, double>>{
             {Activation::tanh, std::tanh(0.5)},
             {Activation::sigmoid, 1.0 / (1.0 + std::exp(-0.5))},
             {Activation::relu, 0.5},
             {Activation::identity, 0.5}}) {
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{one, Tensor({0.0})}}, {act});
        check(test::close(nn.evaluate(x).data()[0], want), b + ": an activation at 0.5");
    }
}

/// tanh and sigmoid: the enclosure of a set holds every output, and a degenerate set is a point.
void s_shaped_enclosures_hold_the_outputs(const std::string &b) {
    cora::Rng rng(4);
    const NeuralNetwork nn = mixed_network(rng);
    const Zonotope X = Zonotope::generate_random(rng, 3, std::nullopt, 4);
    const Zonotope Y = nn.evaluate(X);
    int violations = 0;
    for (const std::string type : {"standard", "extreme"}) {
        const std::vector<double> y =
            nn.evaluate(X.rand_point(200, type, rng)).matrix_transpose().data();
        for (int k = 0; k < 10; ++k) {
            const std::vector<double> d = test::random_direction(rng, 2);
            const double bound = test::support(Y, d);
            for (int j = 0; j < 200; ++j) {
                violations += d[0] * y[j] + d[1] * y[200 + j] > bound + 1e-9;
            }
        }
    }
    check(violations == 0, b + ": " + std::to_string(violations) + " outputs left the enclosure");
    // a set of one point is mapped to the output of the point
    const Tensor p({0.3, -0.2, 0.1});
    const Zonotope point = nn.evaluate(Zonotope(p, p.zeros_like({1, 3})));
    check(test::close(point.center(), nn.evaluate(p.expand_dims(0)).squeeze(0)),
          b + ": a point set gives the point");
}

/// evaluate_with_input: the first rows are the input set, the pairs (x, N(x)) of the points lie in
/// the set (the same factor), and the polynomial zonotope keeps the exponents and identifiers.
void the_joint_set_holds_the_pairs(const std::string &b) {
    // the entry (row i, point j) of an array of 300 points
    const auto at = [](int i, int j) { return std::size_t(i) * 300 + std::size_t(j); };
    // a random network and set
    cora::Rng rng(5);
    const NeuralNetwork nn = mixed_network(rng);
    const Zonotope X = Zonotope::generate_random(rng, 3, std::nullopt, 4);
    const Zonotope XY = nn.evaluate_with_input(X);
    check(XY.dim() == 5, b + ": the pairs have dimension in + out");
    // the part of the input is X itself
    const Interval hull = XY.interval();
    check(test::close(hull.inf().slice(0, 0, 3), X.interval().inf()) &&
              test::close(hull.sup().slice(0, 0, 3), X.interval().sup()),
          b + ": the input part is the input set");
    // a pair (x, N(x)) of a point x of X lies in the set: the support along random directions
    int violations = 0;
    const Tensor x = X.rand_point(300, "extreme", rng).matrix_transpose(); // columns (n, N)
    const Tensor y = nn.evaluate(x.matrix_transpose()).matrix_transpose(); // columns (out, N)
    const std::vector<double> xs = x.data(), ys = y.data();
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, 5);
        const double bound = test::support(XY, d);
        for (int j = 0; j < 300; ++j) {
            double value = 0;
            for (int i = 0; i < 3; ++i) {
                value += d[std::size_t(i)] * xs[at(i, j)];
            }
            for (int i = 0; i < 2; ++i) {
                value += d[std::size_t(3) + std::size_t(i)] * ys[at(i, j)];
            }
            violations += value > bound + 1e-9;
        }
    }
    check(violations == 0, b + ": " + std::to_string(violations) + " pairs left the set");
    // the polynomial zonotope: factors and exponents stay, errors as independent or new factors
    const PolyZonotope P(X);
    const PolyZonotope in_gi = nn.evaluate_with_input(P);
    check(in_gi.ids() == P.ids() && in_gi.num_dependent() == P.num_dependent() &&
              in_gi.exponents() == P.exponents(),
          b + ": the factors and the exponents stay");
    const PolyZonotope as_factors = nn.evaluate_with_input(P, {.add_approx_error_to_gi = false});
    // the errors as new factors leave no independent generators
    check(as_factors.num_factors() > P.num_factors() &&
              as_factors.independent_generators().shape()[0] == 0,
          b + ": the errors become new factors");
    // both enclose the pairs: the zonotope enclosure of each holds them
    for (const PolyZonotope *Q : {&in_gi, &as_factors}) {
        const Zonotope QZ = Q->zonotope();
        int out = 0;
        for (int k = 0; k < 20; ++k) {
            const std::vector<double> d = test::random_direction(rng, 5);
            const double bound = test::support(QZ, d);
            // the value of the pair j along d
            for (int j = 0; j < 300; ++j) {
                double value = 0;
                for (int i = 0; i < 3; ++i) {
                    value += d[std::size_t(i)] * xs[at(i, j)];
                }
                for (int i = 0; i < 2; ++i) {
                    value += d[std::size_t(3) + std::size_t(i)] * ys[at(i, j)];
                }
                out += value > bound + 1e-9;
            }
        }
        check(out == 0, b + ": " + std::to_string(out) + " pairs left the polynomial zonotope");
    }
}

void wrong_arguments_are_described(const std::string &b) {
    // layers and sets that do not fit are refused
    const Tensor W = Tensor({{1, 2}, {3, 4}}), bias = Tensor({0.0, 0.0});
    check(test::throws([&] { NeuralNetwork(std::vector<AnyLayer>{}); }), b + ": no layers");
    check(test::throws([&] { NeuralNetwork({{W, Tensor({0.0, 0.0, 0.0})}}); }),
          b + ": a bias of another size");
    check(test::throws([&] { NeuralNetwork({{W, Tensor({{0.0}, {0.0}})}}); }),
          b + ": CORA's column (out, 1) is no bias (#163)");
    check(test::throws(
              [&] { NeuralNetwork({{W, bias}, ReLU(), {Tensor({{1, 2, 3}}), Tensor({0.0})}}); }),
          b + ": layers that do not fit");
    check(test::throws([&] {
              NeuralNetwork(cora::nn::detail::Pairs{}, {{W, bias}},
                            {Activation::relu, Activation::tanh});
          }),
          b + ": one activation per layer");
    const NeuralNetwork nn({{W, bias}});
    check(test::throws([&] { nn.evaluate(Tensor({1.0, 2.0, 3.0})); }),
          b + ": a point of another dimension");
    // a set of another dimension
    check(test::throws([&] { nn.evaluate(Zonotope(Tensor({1.0}), Tensor({{1.0}}))); }),
          b + ": a set of another dimension");
}

/// Points of the wrong dimension are refused; with the checks off the outputs are the same.
void checks_and_their_switch() {
    const NeuralNetwork net({{Tensor({{1.0, -1.0}, {0.5, 2.0}}), Tensor({0.0, 1.0})}});
    check(test::raises([&] { net.evaluate(Tensor({{1.0}, {0.0}, {0.0}})); },
                       Error::dimension_mismatch),
          "evaluate: a point of three dimensions");
    const Tensor x({{1.0, 2.0}});
    const Tensor on = net.evaluate(x);
    ChecksScope off(false);
    check(test::close(net.evaluate(x), on, 0), "evaluate: the same with the checks off");
}

/// The evaluations and verify refuse sets of another dimension, a batch, an option out of range,
/// and a method for another set; each message names the function the user called.
void refusals() {
    // a network 2-2-1 with ReLU, one with sigmoid, and sets of three dimensions
    const std::vector<Layer> layers = {{Tensor({{1.0, -0.5}, {0.3, 0.8}}), Tensor({0.1, 0.2})},
                                       {Tensor({{1.0, 1.0}}), Tensor({0.0})}};
    const NeuralNetwork relu(cora::nn::detail::Pairs{}, layers,
                             {Activation::relu, Activation::identity});
    const NeuralNetwork sigmoid(cora::nn::detail::Pairs{}, layers,
                                {Activation::sigmoid, Activation::identity});
    const PolyZonotope three(Zonotope(Tensor::zeros({3}), Tensor::eye(3)));
    const ConZonotope batch(Tensor::zeros({3, 2}), Tensor::ones({3, 2, 2}),
                            Tensor::zeros({3, 1, 2}), Tensor::zeros({3, 1}));
    const NnProperty property{Tensor({{-1.0, -1.0}}),
                              Tensor({{1.0, 1.0}}),
                              {0},
                              Tensor::ones({1, 1, 1}),
                              Tensor({{5.0}})};
    const Error::Id size = Error::dimension_mismatch;
    test::refuses_all({
        // evaluate of three dimensions, and the cases below it
        {"evaluate of three dimensions", [&] { relu.evaluate(three); }, size,
         "NeuralNetwork.evaluate"},
        {"approx_errors of three dimensions", [&] { relu.approx_errors(three); }, size,
         "NeuralNetwork.approx_errors"},
        // what the paths for constrained zonotopes, verify and the methods refuse
        {"a batch of constrained zonotopes", [&] { relu.evaluate_con_zonotope(batch); },
         Error::not_supported, "NeuralNetwork.evaluate_con_zonotope"},
        {"a dual step of 0",
         [&] {
             NnVerifyOptions o;
             o.dual_step_size = 0.0;
             relu.verify(property, 1.0, o);
         },
         Error::wrong_field_value, "NeuralNetwork.verify"},
        // a method that only polynomial zonotopes take
        {"ridge regression for a zonotope",
         [&] {
             sigmoid.evaluate(Zonotope(Tensor::zeros({2}), Tensor::eye(2)),
                              {.poly_method = PolyMethod::ridge_regression});
         },
         Error::not_supported, "NeuralNetwork.evaluate"},
    });
}

/// NaN and infinite inputs give no finite set. A range that leaves the float range (a finite set
/// whose radius overflows) gives a finite set for the bounded activations only, and it holds the
/// whole range of the activation; exp, cube and softplus refuse it.
void bounds_that_are_not_finite(const std::string &b) {
    const double inf = std::numeric_limits<double>::infinity(), nan = std::nan("");
    const auto finite = [](const Zonotope &Y) {
        return Y.center().isfinite().min().item() != 0 &&
               Y.generators().isfinite().min().item() != 0;
    };
    // one neuron of each kind, the identity map before it
    for (const Activation a :
         {Activation::identity, Activation::relu, Activation::sigmoid, Activation::tanh,
          Activation::square, Activation::sign, Activation::floor, Activation::reciprocal}) {
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{Tensor::eye(1), Tensor::zeros({1})}},
                               {a});
        for (const PolyMethod method : {PolyMethod::singh, PolyMethod::regression}) {
            NnOptions options;
            options.poly_method = method;
            // NaN or Inf in the center or a generator: refused, or a set that is not finite
            bool none = true;
            for (const auto &[c, g] : std::vector<std::pair<double, double>>{
                     {inf, 1.0}, {-inf, 1.0}, {nan, 1.0}, {1.0, inf}, {1.0, nan}}) {
                const Zonotope Z(Tensor::from_data({c}, {1}), Tensor::from_data({g}, {1, 1}));
                try {
                    none = none && !finite(nn.evaluate(Z, options));
                } catch (const Error &e) {
                    none = none && e.id() == Error::out_of_float_range;
                }
            }
            check(none,
                  b + ": no finite set from NaN or Inf, activation " + std::to_string(int(a)));
            // a finite set whose radius overflows: refused, not finite, or the whole range
            const Zonotope wide(Tensor::from_data({1.0}, {1}),
                                Tensor::from_data({1e308, 1e308}, {2, 1}));
            // the identity needs no range: it maps the set exactly
            if (a == Activation::identity) {
                continue;
            }
            bool sound = false;
            try {
                const Zonotope Y = nn.evaluate(wide, options);
                const double low = a == Activation::sigmoid ? 0.0 : -1.0;
                const bool bounded =
                    a == Activation::sigmoid || a == Activation::tanh || a == Activation::sign;
                sound = !finite(Y) ||
                        (bounded && Y.center().item() - Y.generators().abs().sum().item() <= low &&
                         Y.center().item() + Y.generators().abs().sum().item() >= 1.0);
            } catch (const Error &e) {
                sound = e.id() == Error::out_of_float_range;
            }
            check(sound, b + ": an overflowed range, activation " + std::to_string(int(a)));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        bounds_that_are_not_finite(b);
        points_follow_the_layers(b);
        an_affine_network_maps_the_set_exactly(b);
        stable_neurons_are_exact(b);
        a_crossing_neuron_gets_the_tightest_parallelogram(b);
        the_enclosure_contains_the_outputs(b);
        activations_follow_their_functions(b);
        s_shaped_enclosures_hold_the_outputs(b);
        the_joint_set_holds_the_pairs(b);
        wrong_arguments_are_described(b);
    });
    checks_and_their_switch();
    refusals();
    return test::finish("neuralNetwork evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
