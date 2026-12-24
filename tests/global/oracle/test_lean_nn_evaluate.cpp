// test_lean_nn_evaluate - NeuralNetwork::evaluate on a zonotope against the CORALean oracle
//
// The oracle's nnLayer.evaluateZonotope and neuralNetwork.evaluate at poly_method "singh" (order
// 1): a layer is the exact map by the slope and the interval enclosure of the offset and the error
// added as a zonotope. Hand-made networks of every activation kind (CORA.cpp's lines of exp, 1 /
// max(x, 1), x^3, 1 / x, softplus, root and inv_sqrt_root in their domains, a softmax as evaluate
// lowers it) and of the layer Floor, then the AINNCS networks ACC, TORA and Docking on their
// initial sets, the wide ones by their first layers. The same at poly_method "regression" with
// CORALean's errors, "bracket" and "extremum": hand-made layers on narrow, wide and one-point
// ranges, and (the long tier) the networks of QUAD, NAV, CartPole and Docking. The polynomial
// zonotope in the GI form (add_approx_error_to_GI) is checked on the same networks. The long tier
// also checks the extremum on narrow intervals around 0 and on intervals whose end lies at the
// stationary point, a few ulps inside and outside. Every activation with a line also in two layers:
// the pairs (x, N(x)) of evaluate_with_input, the GI form, and single layers with other exponents.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       12-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/evaluate.m
// ORACLE: nn/@neuralNetwork/evaluate_.m
// ORACLE: nn/layers/nonlinear/nnReLULayer.m
// ORACLE: nn/layers/nonlinear/nnLeakyReLULayer.m
// ORACLE: nn/layers/nonlinear/nnSigmoidLayer.m
// ORACLE: nn/layers/nonlinear/nnTanhLayer.m
// ORACLE: nn/layers/nonlinear/nnSShapeLayer.m
// ORACLE: nn/layers/nonlinear/nnExpLayer.m
// ORACLE: nn/layers/nonlinear/nnSoftmaxLayer.m
// ORACLE: nn/layers/nonlinear/nnSoftPlusLayer.m
// ORACLE: nn/layers/nonlinear/nnRootLayer.m
// ORACLE: nn/layers/nonlinear/nnInvSqrtRootLayer.m
// ORACLE: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotope.m
// ORACLE: nn/layers/nonlinear/@nnActivationLayer/computeApproxPoly.m
// CORA.cpp: coracpp/neuralNetwork/floor_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/floor.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

// the folder of the instance data, set before the benchmark header is read
#define CORACPP_BENCHMARK_DATA "."
#include "../../../examples/cpp/benchmarks/benchmark_neur_net.h"

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The layers of a network as the oracle's: a linear layer, then its activation unless identity.
std::vector<lean::NnLayer> aux_lean_layers(const NeuralNetwork &nn) {
    std::vector<lean::NnLayer> layers;
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        layers.push_back(lean::NnLayer::linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b));
        // the oracle's layer of the activation
        switch (nn.pairs().activations[k]) {
        case Activation::relu:
            layers.push_back(lean::NnLayer::relu());
            break;
        case Activation::sigmoid:
            layers.push_back(lean::NnLayer::sigmoid());
            break;
        case Activation::tanh:
            layers.push_back(lean::NnLayer::tanh());
            break;
        case Activation::sign:
            layers.push_back(lean::NnLayer::sign());
            break;
        case Activation::floor:
            // a line of its own
            layers.push_back(lean::NnLayer::floor());
            break;
        case Activation::square:
            layers.push_back(lean::NnLayer::square());
            break;
        case Activation::identity:
            break;
        // CORA.cpp's activations with a line of their own: one kind each
        case Activation::exp:
            layers.push_back(lean::NnLayer::line("exp"));
            break;
        case Activation::reciprocal:
            layers.push_back(lean::NnLayer::line("reciprocal"));
            break;
        // x^3 and 1 / x
        case Activation::cube:
            layers.push_back(lean::NnLayer::line("cube"));
            break;
        case Activation::inverse:
            layers.push_back(lean::NnLayer::line("inverse"));
            break;
        // the monotone lines
        case Activation::softplus:
            layers.push_back(lean::NnLayer::line("softplus"));
            break;
        case Activation::root:
            layers.push_back(lean::NnLayer::line("root"));
            break;
        case Activation::inv_sqrt_root:
            layers.push_back(lean::NnLayer::line("invSqrt"));
            break;
        // the activations CORALean has no layer of
        case Activation::sin:
        case Activation::cos:
        case Activation::product:
        case Activation::group_sort:
            throw std::invalid_argument("aux_lean_layers: the oracle has no product, sin, cos or "
                                        "group_sort layer");
        }
    }
    return layers;
}

/// A random network of the layer sizes with the activation after each layer.
NeuralNetwork aux_random_network(oracle::Random &rnd, const std::vector<int64_t> &sizes,
                                 const std::vector<Activation> &activations) {
    std::vector<Layer> layers;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back({rnd.matrix(sizes[k + 1], sizes[k]), rnd.point(sizes[k + 1])});
    }
    return {cora::nn::detail::Pairs{}, layers, activations};
}

/// A random network as aux_random_network whose first layer's bias puts every neuron's input at
/// 0.5 or above on Z (the domain of root, inverse and inv_sqrt_root).
NeuralNetwork aux_positive_network(oracle::Random &rnd, const std::vector<int64_t> &sizes,
                                   const std::vector<Activation> &activations, const Zonotope &Z) {
    const NeuralNetwork nn = aux_random_network(rnd, sizes, activations);
    std::vector<Layer> layers = nn.pairs().layers;
    // the interval enclosure of Z, then the lowest input of each neuron of the first layer
    const std::vector<double> c = Z.center().data(), G = Z.generators().data(),
                              W = layers[0].W.data();
    const auto n = std::size_t(sizes[0]), h = G.size() / n;
    std::vector<double> b(static_cast<std::size_t>(sizes[1]));
    for (std::size_t i = 0; i < b.size(); ++i) {
        double low = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            double radius = 0.0;
            for (std::size_t k = 0; k < h; ++k) {
                radius += std::abs(G[k * n + j]);
            }
            low += W[i * n + j] * c[j] - std::abs(W[i * n + j]) * radius;
        }
        // a multiple of 1/64, so that the bias is exact
        b[i] = std::ceil((0.75 - low) * 64.0) / 64.0;
    }
    layers[0].b = Tensor::from_data(b, {sizes[1]});
    return {cora::nn::detail::Pairs{}, layers, activations};
}

/// The oracle's set without the zero generators that its linear layers add (CORALean's plus of the
/// bias is the sum with the zonotope of an interval, one generator per output, of radius zero).
lean::Zonotope aux_without_bias_generators(const lean::Zonotope &Y,
                                           const std::vector<lean::NnLayer> &layers,
                                           int64_t inputs) {
    const Tensor G = Y.generators().gather();
    // the generators of the input stay, then each activation's; a linear layer's are zero
    std::vector<int64_t> keep;
    keep.reserve(static_cast<size_t>(G.shape()[1]));
    for (int64_t j = 0; j < inputs; ++j) {
        keep.push_back(j);
    }
    int64_t h = inputs, n = G.shape()[0];
    for (const lean::NnLayer &layer : layers) {
        if (layer.kind == "linear") {
            n = layer.W.shape()[0];
        } else {
            for (int64_t i = 0; i < n; ++i) {
                keep.push_back(h + i);
            }
        }
        h += n;
    }
    return lean::Zonotope(Y.center().gather(), G.take(keep, -1));
}

/// The first k layers of the network (the oracle takes minutes for the wide layers).
NeuralNetwork aux_prefix(const NeuralNetwork &nn, std::size_t k) {
    return {cora::nn::detail::Pairs{},
            std::vector<Layer>(nn.pairs().layers.begin(), nn.pairs().layers.begin() + k),
            std::vector<Activation>(nn.pairs().activations.begin(),
                                    nn.pairs().activations.begin() + k)};
}

/// The first k layers with the hidden layers cut to their first `width` neurons (the oracle takes
/// minutes for the 256 wide layers of Docking).
NeuralNetwork aux_narrow(const NeuralNetwork &nn, std::size_t k, int64_t width) {
    std::vector<Layer> layers;
    for (std::size_t i = 0; i < k; ++i) {
        const Layer &L = nn.pairs().layers[i];
        const int64_t rows = std::min(width, L.W.shape()[0]),
                      cols = std::min(width, L.W.shape()[1]);
        layers.push_back({L.W.slice(0, 0, rows).slice(1, 0, cols), L.b.slice(0, 0, rows)});
    }
    return {cora::nn::detail::Pairs{}, layers,
            std::vector<Activation>(nn.pairs().activations.begin(),
                                    nn.pairs().activations.begin() + k)};
}

/// The options of a method: "" is singh, "bracket" and "extremum" are regression with CORALean's
/// error of that name.
NnOptions aux_options(const std::string &error) {
    NnOptions options;
    options.poly_method = error.empty() ? PolyMethod::singh : PolyMethod::regression;
    options.regression_error =
        error == "extremum" ? RegressionError::extremum : RegressionError::bracket;
    return options;
}

/// CORA.cpp's and the oracle's output set of the network on Z, at the method of the error name.
void aux_check_network(const NeuralNetwork &nn, const Zonotope &Z, const std::string &error = "") {
    const std::vector<lean::NnLayer> layers = aux_lean_layers(nn);
    const lean::Zonotope Y = lean::evaluate_network(layers, lean::Zonotope(Z),
                                                    error.empty() ? "singh" : "regression", error);
    oracle::check(nn.evaluate(Z, aux_options(error)),
                  aux_without_bias_generators(Y, layers, Z.nr_generators()));
}

/// The indices of the columns of M with a nonzero entry: CORA.cpp's polynomial zonotope drops the
/// zero generators that the oracle keeps.
Tensor aux_nonzero(const Tensor &M) {
    std::vector<int64_t> keep;
    const std::vector<double> v = M.data();
    const int64_t cols = M.shape()[1];
    for (int64_t j = 0; j < cols; ++j) {
        for (int64_t i = 0; i < M.shape()[0]; ++i) {
            if (v[std::size_t(i * cols + j)] != 0.0) {
                keep.push_back(j);
                break;
            }
        }
    }
    return M.take(keep, -1);
}

/// The pairs (x, N(x)) of evaluate_with_input on the zonotope Z: the input rows are Z's, the output
/// rows the oracle's set of the network.
void aux_check_pairs(const std::string &label, const NeuralNetwork &nn, const Zonotope &Z,
                     const std::string &error) {
    const std::vector<lean::NnLayer> layers = aux_lean_layers(nn);
    const Zonotope Y = aux_without_bias_generators(
                           lean::evaluate_network(layers, lean::Zonotope(Z),
                                                  error.empty() ? "singh" : "regression", error),
                           layers, Z.nr_generators())
                           .gather()
                           .first;
    const Zonotope XY = nn.evaluate_with_input(Z, aux_options(error));
    const int64_t n = Z.dim(), m = Y.dim();
    const Tensor G = XY.generators().matrix_transpose(), GY = Y.generators().matrix_transpose();
    oracle::check(label + " pairs c", XY.center().slice(0, n, n + m), Y.center());
    oracle::check(label + " pairs G", aux_nonzero(G.slice(0, n, n + m)), aux_nonzero(GY));
    test::check((XY.center().slice(0, 0, n) - Z.center()).abs().max().item() == 0,
                label + " pairs: the input center");
    const Tensor GX = Z.generators().matrix_transpose();
    test::check((G.slice(0, 0, n).slice(1, 0, GX.shape()[1]) - GX).abs().max().item() == 0 &&
                    G.slice(0, 0, n).slice(1, GX.shape()[1], G.shape()[1]).abs().sum().item() == 0,
                label + " pairs: the input generators");
}

/// One activation on a polynomial zonotope with squared and mixed factors, against the oracle's
/// nnLayer.evaluatePolyZonotope. Every generator has an odd exponent: CORALean's layer takes the
/// range without the tightening of an all-even generator.
void aux_check_exponents(const std::string &name, Activation activation, const Tensor &c,
                         const Tensor &G, const Tensor &GI) {
    const int64_t n = c.shape()[0];
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{Tensor::eye(n), Tensor::zeros({n})}},
                           {activation});
    const std::vector<lean::NnLayer> layers = aux_lean_layers(nn);
    const PolyZonotope X(c, G, GI, {{2, 1}, {1, 1}, {0, 3}}, {1, 2});
    const PolyZonotope out = nn.evaluate(X);
    const PolyZonotope ref = lean::evaluate_layer(layers[1], lean::PolyZonotope(X)).gather();
    oracle::check(name + " exponents c", out.center(), ref.center());
    oracle::check(name + " exponents G", aux_nonzero(out.generators().matrix_transpose()),
                  aux_nonzero(ref.generators().matrix_transpose()));
    oracle::check(name + " exponents GI",
                  aux_nonzero(out.independent_generators().matrix_transpose()),
                  aux_nonzero(ref.independent_generators().matrix_transpose()));
}

/// CORA.cpp's and the oracle's polynomial zonotope (c, G, GI) of the network, the errors as
/// independent generators (the oracle's errorForm GI; its linear layers add zero generators).
void aux_check_gi(const std::string &label, const NeuralNetwork &nn, const Tensor &c,
                  const Tensor &G, const Tensor &GI, const std::string &error) {
    NnOptions options = aux_options(error);
    options.add_approx_error_to_gi = true;
    const std::vector<lean::NnLayer> layers = aux_lean_layers(nn);
    const lean::NnPolyResult Y = lean::evaluate_network_poly(
        layers, c, G, GI, error.empty() ? "singh" : "regression", "GI", error);
    // the factors 1..h with the identity exponents
    const int64_t h = G.shape()[1];
    Exponents E(std::size_t(h), std::vector<int>(std::size_t(h), 0));
    std::vector<int64_t> ids;
    for (int64_t j = 0; j < h; ++j) {
        E[std::size_t(j)][std::size_t(j)] = 1;
        ids.push_back(j + 1);
    }
    // the set of the columns, as rows; the results are compared in CORA's columns again
    const PolyZonotope X(c.squeeze(-1), G.matrix_transpose(), GI.matrix_transpose(), E, ids);
    const auto columns = [](const Tensor &rows) { return rows.matrix_transpose(); };
    const PolyZonotope out = nn.evaluate(X, options);
    oracle::check(label + " c", out.center().expand_dims(-1), Y.c);
    oracle::check(label + " G", columns(out.generators()), aux_nonzero(Y.G));
    oracle::check(label + " GI", columns(out.independent_generators()), aux_nonzero(Y.GI));
    // the pairs of evaluate_with_input, the closed loop's call: below the input rows, the same set
    const PolyZonotope XY = nn.evaluate_with_input(X, options);
    const int64_t n = c.shape()[0], m = Y.c.shape()[0];
    oracle::check(label + " pairs c", XY.center().slice(0, n, n + m).expand_dims(-1), Y.c);
    oracle::check(label + " pairs G", aux_nonzero(columns(XY.generators().slice(-1, n, n + m))),
                  aux_nonzero(Y.G));
    oracle::check(label + " pairs GI",
                  aux_nonzero(columns(XY.independent_generators().slice(-1, n, n + m))),
                  aux_nonzero(Y.GI));
}

/// CORA.cpp's and the oracle's output set of one layer of the activation on Z.
void aux_check_layer(const std::string &name, Activation activation, const Zonotope &Z,
                     const std::string &error) {
    const int64_t n = Z.center().expand_dims(-1).shape()[0];
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{Tensor::eye(n), Tensor::zeros({n})}},
                           {activation});
    const lean::NnLayer layer = name == "relu"      ? lean::NnLayer::relu()
                                : name == "sigmoid" ? lean::NnLayer::sigmoid()
                                                    : lean::NnLayer::tanh();
    oracle::check(name + " " + error, nn.evaluate(Z, aux_options(error)),
                  lean::evaluate_layer(layer, lean::Zonotope(Z), "regression", error));
}

/// The upper end u of the interval [l, u] at which the stationary point t0 of the regression line
/// reaches u (in double arithmetic, by bisection), 0 where there is none; the tanh's interval is
/// the sigmoid's at twice the ends.
double aux_edge(double l, bool tanh) {
    const double scale = tanh ? 2.0 : 1.0;
    const auto sigma = [](double t) { return 1.0 / (1.0 + std::exp(-t)); };
    // t0(u) - u: positive while the stationary point lies beyond the end
    const auto gap = [&](double u) {
        const double a = scale * l, b = scale * u;
        double sum = 0.0;
        for (int i = 0; i < 20; ++i) {
            sum += (2 * i - 19) * sigma(a + i * (b - a) / 19.0);
        }
        const double m = sum / (70.0 * (b - a));
        return 2.0 * std::atanh(std::sqrt(std::max(0.0, 1.0 - 4.0 * m))) - b;
    };
    double lo = 1e-3, hi = 10.0;
    if (!(gap(lo) > 0.0) || !(gap(hi) < 0.0)) {
        return 0.0;
    }
    for (int i = 0; i < 200; ++i) {
        (gap(0.5 * (lo + hi)) > 0.0 ? lo : hi) = 0.5 * (lo + hi);
    }
    return 0.5 * (lo + hi);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // order 1 only: no benchmark runs order k (docs/oracle-requests.md, activation layers)
    if (!oracle::available() || !oracle::serves("neuralNetwork.evaluate")) {
        return 0;
    }
    const std::vector<std::pair<std::string, Activation>> kinds{
        {"relu", Activation::relu}, {"sigmoid", Activation::sigmoid}, {"tanh", Activation::tanh}};
    // plus the lines of verify without a CORA layer: sign, and the square's chord-tangent band
    std::vector<std::pair<std::string, Activation>> all_kinds = kinds;
    all_kinds.insert(all_kinds.end(), {{"sign", Activation::sign}, {"square", Activation::square}});

    // one activation layer of every kind on zonotopes with neurons below, above and across 0
    oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &rnd) {
        for (const auto &[name, activation] : all_kinds) {
            for (const auto &[n, m] : std::vector<std::pair<int, int>>{{2, 3}, {5, 4}, {12, 12}}) {
                const Zonotope Z(rnd.point(n) * 2.0, rnd.matrix(n, m).matrix_transpose());
                const NeuralNetwork nn(cora::nn::detail::Pairs{},
                                       {{Tensor::eye(n), Tensor::zeros({n})}}, {activation});
                const lean::NnLayer layer = name == "relu"      ? lean::NnLayer::relu()
                                            : name == "sigmoid" ? lean::NnLayer::sigmoid()
                                            : name == "tanh"    ? lean::NnLayer::tanh()
                                            : name == "sign"    ? lean::NnLayer::sign()
                                                                : lean::NnLayer::square();
                NnOptions options;
                options.poly_method = PolyMethod::singh;
                oracle::check(name, nn.evaluate(Z, options),
                              lean::evaluate_layer(layer, lean::Zonotope(Z), "singh"));
                // CORA's ReLU is nnLeakyReLULayer at alpha 0, whose computeApproxPoly is this line
                if (activation == Activation::relu) {
                    oracle::check("leaky relu 0", nn.evaluate(Z, options),
                                  lean::evaluate_layer(lean::NnLayer::leaky_relu(0.0),
                                                       lean::Zonotope(Z), "singh"));
                }
            }
        }
    });

    // networks of several layers, mixed activations, and the last layer without one
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const auto &[name, activation] : all_kinds) {
            const NeuralNetwork nn = aux_random_network(
                rnd, {3, 6, 5, 2}, {activation, activation, Activation::identity});
            aux_check_network(nn,
                              Zonotope(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.3));
        }
        const NeuralNetwork mixed = aux_random_network(
            rnd, {4, 7, 7, 3}, {Activation::relu, Activation::tanh, Activation::sigmoid});
        aux_check_network(mixed, Zonotope(rnd.point(4), rnd.matrix(4, 9).matrix_transpose() * 0.2));
    });

    // the networks of the AINNCS instances on their initial sets
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &) {
        const std::string folder = (std::filesystem::path(__FILE__).parent_path() / "../../.." /
                                    "examples/data/benchmarks")
                                       .lexically_normal()
                                       .string();
        test::set_env("CORACPP_BENCHMARK_DATA", folder.c_str());
        using cora::bench::box_zonotope;
        aux_check_network(bench::load_network("acc"),
                          box_zonotope({90, 32, 0, 10, 30, 0}, {110, 32.2, 0, 11, 30.2, 0}));
        const Zonotope tora = box_zonotope({0.6, -0.7, -0.4, 0.5}, {0.7, -0.6, -0.3, 0.6});
        aux_check_network(aux_prefix(bench::load_network("tora_relu"), 1), tora);
        aux_check_network(bench::load_network("tora_tanh"), tora);
        aux_check_network(bench::load_network("tora_sigmoid"), tora);
        // the 256 wide layers of the docking network take the oracle minutes: its first two
        aux_check_network(aux_prefix(bench::load_network("docking"), 2),
                          box_zonotope({9.5, -4.5, 2.1, 1.5}, {9.55, -4.45, 2.11, 1.51}));
    });
    const std::vector<std::string> errors{"bracket", "extremum"};

    // the activations with a line of their own in networks, inputs in the domain, at both methods
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const Activation a :
             {Activation::exp, Activation::reciprocal, Activation::cube, Activation::inverse,
              Activation::softplus, Activation::root, Activation::inv_sqrt_root}) {
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.3);
            const NeuralNetwork nn =
                aux_positive_network(rnd, {3, 6, 2}, {a, Activation::identity}, Z);
            aux_check_network(nn, Z);
            aux_check_network(nn, Z, "bracket");
        }
        // two activation layers of the lines after one another
        const Zonotope Z(rnd.point(3), rnd.matrix(3, 5).matrix_transpose() * 0.2);
        for (const auto &[first, second] : std::vector<std::pair<Activation, Activation>>{
                 {Activation::softplus, Activation::cube},
                 {Activation::root, Activation::softplus},
                 {Activation::inv_sqrt_root, Activation::exp},
                 {Activation::exp, Activation::reciprocal}}) {
            const NeuralNetwork nn =
                aux_positive_network(rnd, {3, 5, 4, 2}, {first, second, Activation::identity}, Z);
            aux_check_network(nn, Z);
            aux_check_network(nn, Z, "bracket");
        }
    });

    // the layer Floor of a network, over ranges inside one integer step and across several
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const double scale : {0.05, 1.0, 40.0}) {
            const NeuralNetwork nn({{rnd.matrix(6, 3), rnd.point(6)},
                                    Floor(),
                                    {rnd.matrix(4, 6), rnd.point(4)},
                                    Floor(4),
                                    {rnd.matrix(2, 4), rnd.point(2)}});
            test::check(nn.pairs().activations == std::vector<Activation>{Activation::floor,
                                                                          Activation::floor,
                                                                          Activation::identity},
                        "the activations of a network with Floor");
            const Zonotope Z(rnd.point(3) * scale, rnd.matrix(3, 4).matrix_transpose() * scale);
            aux_check_network(nn, Z);
            aux_check_pairs("floor", nn, Z, "");
            aux_check_gi("floor GI", nn, Z.center().expand_dims(-1), rnd.matrix(3, 3) * scale,
                         rnd.matrix(3, 2) * scale, "");
        }
    });

    // a softmax as evaluate lowers it (x_t - x_q, exp, the sums, 1 / max(s, 1)) as dense layers
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const int64_t n : {2, 4}) {
            std::vector<double> D(std::size_t(n * n * n), 0.0), S(std::size_t(n * n * n), 0.0);
            for (int64_t t = 0; t < n; ++t) {
                for (int64_t q = 0; q < n; ++q) {
                    const int64_t row = t * n + q;
                    D[std::size_t(row * n + t)] += 1.0;
                    D[std::size_t(row * n + q)] -= 1.0;
                    S[std::size_t(q * n * n + row)] = 1.0;
                }
            }
            const NeuralNetwork dense({{Tensor::from_data(D, {n * n, n}), Tensor::zeros({n * n})},
                                       Exp(),
                                       {Tensor::from_data(S, {n, n * n}), Tensor::zeros({n})},
                                       Reciprocal()});
            const Zonotope Z(rnd.point(n), rnd.matrix(n, 3).matrix_transpose() * 0.4);
            aux_check_network(dense, Z);
        }
    });

    // regression with CORALean's errors: one layer on ranges from a point to 60 wide
    oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &rnd) {
        for (const auto &[name, activation] : kinds) {
            const int n = 8, m = 5;
            const Tensor widths =
                Tensor::from_data({0.0, 1e-9, 1e-3, 0.05, 0.3, 3.0, 30.0, 0.7}, {n, 1});
            const Tensor G = widths.diag().matmul(rnd.matrix(n, m));
            const Zonotope Z = Zonotope(rnd.point(n) * 2.0, G.matrix_transpose());
            for (const std::string &error : errors) {
                aux_check_layer(name, activation, Z, error);
            }
        }
    });

    // every activation with a line: pairs (x, N(x)), the GI form, single layers with exponents
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const auto &[name, activation] : std::vector<std::pair<std::string, Activation>>{
                 {"relu", Activation::relu},
                 {"sigmoid", Activation::sigmoid},
                 {"tanh", Activation::tanh},
                 {"sign", Activation::sign},
                 {"square", Activation::square},
                 {"exp", Activation::exp},
                 {"reciprocal", Activation::reciprocal},
                 {"cube", Activation::cube},
                 {"inverse", Activation::inverse},
                 {"softplus", Activation::softplus},
                 {"root", Activation::root},
                 {"invSqrt", Activation::inv_sqrt_root}}) {
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.2);
            // the activation twice where any input stays in its domain and the floats, else once
            const bool repeat = activation != Activation::exp && activation != Activation::cube &&
                                activation != Activation::inverse &&
                                activation != Activation::root &&
                                activation != Activation::inv_sqrt_root;
            const NeuralNetwork nn = aux_positive_network(
                rnd, {3, 5, 4, 2},
                {activation, repeat ? activation : Activation::sigmoid, Activation::identity}, Z);
            const Tensor G = rnd.matrix(3, 3) * 0.1, GI = rnd.matrix(3, 2) * 0.05;
            aux_check_pairs(name, nn, Z, "");
            aux_check_pairs(name + " bracket", nn, Z, "bracket");
            // the GI form on the first layer alone, whose inputs are in the domain of every kind
            const NeuralNetwork first = aux_prefix(nn, 1);
            aux_check_gi(name + " GI", first, Z.center().expand_dims(-1), G, GI, "");
            aux_check_gi(name + " GI bracket", first, Z.center().expand_dims(-1), G, GI, "bracket");
        }
        for (const auto &[name, activation] : all_kinds) {
            aux_check_exponents(name, activation, rnd.point(3), rnd.matrix(3, 3) * 0.4,
                                rnd.matrix(2, 3) * 0.1);
        }
    });

    // the long tier: the sweeps of narrow intervals (the oracle takes 90 s for them)
    if (test::long_tier()) {
        // narrow intervals around 0 (4 m near 1) and the stationary point at an end, a few ulps off
        oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &) {
            for (const auto &[name, activation] : kinds) {
                if (activation == Activation::relu) {
                    continue;
                }
                std::vector<double> lo, hi;
                for (const double w : {1e-300, 1e-100, 1e-20, 1e-12, 1e-9, 1e-6, 1e-3, 0.1, 1.0}) {
                    for (const auto &[a, b] : std::vector<std::pair<double, double>>{
                             {-w, w}, {0.0, w}, {-w, 0.0}, {w, 2 * w}, {-2 * w, -w}, {-w, 3 * w}}) {
                        lo.push_back(a), hi.push_back(b);
                    }
                }
                // the interval [l, u] whose stationary point t0 is u, then at its neighbours
                for (const double l : {-0.3, -1.0, -3.0, -8.0, -20.0}) {
                    const double u = aux_edge(l, activation == Activation::tanh);
                    if (u <= l) {
                        continue;
                    }
                    for (const int ulps : {0, 1, -1, 2, -2, 5, -5, 1000, -1000}) {
                        double v = u;
                        for (int i = 0; i < std::abs(ulps); ++i) {
                            v = std::nextafter(v, ulps > 0 ? 1e300 : -1e300);
                        }
                        lo.push_back(l), hi.push_back(v);
                        // and the mirror image, where it is -t0 at the lower end
                        lo.push_back(-v), hi.push_back(-l);
                    }
                }
                const Zonotope Z = cora::bench::box_zonotope(lo, hi);
                for (const std::string &error : errors) {
                    aux_check_layer(name, activation, Z, error);
                }
            }
        });
    }

    // networks of several layers at regression, and in the GI form of a polynomial zonotope
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        // a random network of each activation kind with a random zonotope and its GI form
        for (const auto &[name, activation] : kinds) {
            const NeuralNetwork nn = aux_random_network(
                rnd, {3, 6, 5, 2}, {activation, activation, Activation::identity});
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.3);
            const Tensor G = rnd.matrix(3, 3) * 0.2, GI = rnd.matrix(3, 2) * 0.1;
            aux_check_gi(name + " singh", nn, Z.center().expand_dims(-1), G, GI, "");
            for (const std::string &error : errors) {
                aux_check_network(nn, Z, error);
                aux_check_gi(name + " " + error, nn, Z.center().expand_dims(-1), G, GI, error);
            }
        }
        const NeuralNetwork mixed = aux_random_network(
            rnd, {4, 7, 7, 3}, {Activation::relu, Activation::tanh, Activation::sigmoid});
        const Zonotope Z(rnd.point(4), rnd.matrix(4, 9).matrix_transpose() * 0.2);
        const Tensor c = rnd.vector(4), G = rnd.matrix(4, 3) * 0.2, GI = rnd.matrix(4, 2) * 0.1;
        for (const std::string &error : errors) {
            aux_check_network(mixed, Z, error);
            aux_check_gi("mixed " + error, mixed, c, G, GI, error);
        }
    });

    // the long tier: the benchmark networks at regression (the oracle takes 50 s for them)
    if (test::long_tier()) {
        // the networks of QUAD, NAV, CartPole and Docking at regression, on the initial sets
        oracle::run("neuralNetwork.evaluate", [&](oracle::Random &) {
            // the folder of the instance data
            const std::string folder = (std::filesystem::path(__FILE__).parent_path() / "../../.." /
                                        "examples/data/benchmarks")
                                           .lexically_normal()
                                           .string();
            test::set_env("CORACPP_BENCHMARK_DATA", folder.c_str());
            using cora::bench::box_zonotope;
            std::vector<double> lo(12, 0.0), hi(12, 0.0);
            for (int i = 0; i < 6; ++i) {
                lo[std::size_t(i)] = -0.4, hi[std::size_t(i)] = 0.4;
            }
            const Zonotope quad = box_zonotope(lo, hi);
            const Zonotope nav = box_zonotope({2.9, 2.9, 0, 0}, {3.1, 3.1, 0, 0});
            const Zonotope cart =
                box_zonotope({-0.04, -0.02, -0.04, -0.02}, {0.04, 0.02, 0.04, 0.02});
            // the first three layers cut to 32 neurons: the third's tanh is the first activation
            const Zonotope docking = box_zonotope({70, 70, -0.14, -0.14}, {106, 106, 0.14, 0.14});
            for (const std::string &error : errors) {
                aux_check_network(aux_prefix(bench::load_network("quad"), 2), quad, error);
                aux_check_gi("quad " + error, aux_prefix(bench::load_network("quad"), 2),
                             quad.center().expand_dims(-1), quad.generators().matrix_transpose(),
                             Tensor::zeros({12, 1}), error);
                aux_check_network(bench::load_network("nav_point"), nav, error);
                aux_check_gi("nav " + error, bench::load_network("nav_set"),
                             nav.center().expand_dims(-1), nav.generators().matrix_transpose(),
                             Tensor::zeros({4, 1}), error);
                aux_check_network(bench::load_network("cartpole"), cart, error);
                aux_check_gi("cartpole " + error, bench::load_network("cartpole"),
                             cart.center().expand_dims(-1), cart.generators().matrix_transpose(),
                             Tensor::zeros({4, 1}), error);
                aux_check_network(aux_narrow(bench::load_network("docking"), 3, 32), docking,
                                  error);
            }
        });
    }
    return test::finish("lean nn evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
