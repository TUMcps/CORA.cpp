// test_lean_nn_evaluate - NeuralNetwork::evaluate on a zonotope against the CORALean oracle
//
// The oracle's nnLayer.evaluateZonotope and neuralNetwork.evaluate at poly_method "singh" and
// "regression" (errors "bracket" and "extremum") on zonotopes and, in the GI form, polynomial
// zonotopes: single layers and networks of every activation with a line, a softmax as evaluate
// lowers it, the AINNCS networks (the wide ones by their first layers), the pairs (x, N(x)), other
// exponents. The test writes every matrix, bias and activation itself or reads them from the
// network's file; both sides are made of these numbers. The errors as new factors
// (add_approx_error_to_gi false) and approx_errors are the oracle's GI form layer by layer. What
// has no line, no domain or no finite bound is refused. The long tier adds the networks at
// regression, and the extremum on narrow intervals around 0 and at a stationary point on an end.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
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

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/cos.h"
#include "cora/nn/layer/nonlinear/cube.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/floor.h"
#include "cora/nn/layer/nonlinear/group_sort.h"
#include "cora/nn/layer/nonlinear/inv_sqrt_root.h"
#include "cora/nn/layer/nonlinear/inverse.h"
#include "cora/nn/layer/nonlinear/product.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/root.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/sign.h"
#include "cora/nn/layer/nonlinear/sin.h"
#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/nn/layer/nonlinear/square.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_layers.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../examples/cpp/benchmarks/benchmark_data.h"
#include "../../../examples/cpp/benchmarks/benchmark_neur_net.h"

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A linear layer and the name of its activation ("identity": none), as the test writes them.
struct Pair {
    Tensor W, b;
    std::string activation;
};

/// A network as the list of its pairs.
using Pairs = std::vector<Pair>;

/// CORA.cpp's layer of the activation.
AnyLayer aux_activation(const std::string &name) {
    const std::vector<std::pair<std::string, AnyLayer>> layers{
        {"relu", ReLU()},       {"sigmoid", Sigmoid()},
        {"tanh", Tanh()},       {"sign", Sign()},
        {"square", Square()},   {"exp", Exp()},
        {"cube", Cube()},       {"reciprocal", Reciprocal()},
        {"inverse", Inverse()}, {"softplus", Softplus()},
        {"root", Root()},       {"invSqrt", InvSqrtRoot()},
        {"floor", Floor()}};
    for (const auto &[text, layer] : layers) {
        if (text == name) {
            return layer;
        }
    }
    throw std::invalid_argument("aux_activation: no layer " + name);
}

/// CORA.cpp's network of the pairs, a list of its layer classes.
NeuralNetwork aux_network(const Pairs &pairs) {
    std::vector<AnyLayer> layers;
    for (const Pair &p : pairs) {
        layers.emplace_back(Linear(p.W, p.b));
        if (p.activation != "identity") {
            layers.push_back(aux_activation(p.activation));
        }
    }
    return NeuralNetwork(layers);
}

/// The oracle's layers of the pairs: a linear layer, then its activation unless identity.
std::vector<lean::NnLayer> aux_lean_layers(const Pairs &pairs) {
    const std::vector<std::pair<std::string, lean::NnLayer>> own{
        {"relu", lean::NnLayer::relu()},     {"sigmoid", lean::NnLayer::sigmoid()},
        {"tanh", lean::NnLayer::tanh()},     {"sign", lean::NnLayer::sign()},
        {"square", lean::NnLayer::square()}, {"floor", lean::NnLayer::floor()}};
    std::vector<lean::NnLayer> layers;
    for (const Pair &p : pairs) {
        layers.push_back(lean::NnLayer::linear(p.W, p.b));
        if (p.activation == "identity") {
            continue;
        }
        // CORA.cpp's activations with a line of their own: one kind each
        const auto it = std::find_if(
            own.begin(), own.end(), [&](const auto &entry) { return entry.first == p.activation; });
        layers.push_back(it == own.end() ? lean::NnLayer::line(p.activation) : it->second);
    }
    return layers;
}

/// The pairs of a benchmark network, read from its file.
Pairs aux_load(const std::string &name) {
    const std::string file =
        std::string(std::getenv("CORACPP_BENCHMARK_DATA")) + "/networks/" + name + ".nn";
    const Json meta = Json::parse(bench::read_file(file + ".json"));
    const std::string bin = bench::read_file(file + ".bin");
    std::vector<double> numbers(bin.size() / sizeof(double));
    std::memcpy(numbers.data(), bin.data(), numbers.size() * sizeof(double));
    const auto part = [&](const Json &at, int64_t size) {
        const auto first = numbers.begin() + std::ptrdiff_t(at.integer());
        return std::vector<double>(first, first + std::ptrdiff_t(size));
    };
    // W row by row and b at their places in the file, and the activation by name
    Pairs pairs;
    for (const Json &layer : meta["layers"].items) {
        const int64_t rows = layer["out"].integer(), cols = layer["in"].integer();
        pairs.push_back({Tensor::from_data(part(layer["W"], rows * cols), {rows, cols}),
                         Tensor::from_data(part(layer["b"], rows), {rows}),
                         layer["activation"].text});
    }
    return pairs;
}

/// A random network of the layer sizes with the activation after each layer.
Pairs aux_random_network(oracle::Random &rnd, const std::vector<int64_t> &sizes,
                         const std::vector<std::string> &activations) {
    Pairs pairs;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        const Tensor W = rnd.matrix(sizes[k + 1], sizes[k]);
        pairs.push_back({W, rnd.point(sizes[k + 1]), activations[k]});
    }
    return pairs;
}

/// A random network as aux_random_network whose first layer's bias puts every neuron's input at
/// 0.5 or above on Z (the domain of root, inverse and inv_sqrt_root).
Pairs aux_positive_network(oracle::Random &rnd, const std::vector<int64_t> &sizes,
                           const std::vector<std::string> &activations, const Zonotope &Z) {
    Pairs pairs = aux_random_network(rnd, sizes, activations);
    // the interval enclosure of Z, then the lowest input of each neuron of the first layer
    const std::vector<double> c = Z.center().data(), G = Z.generators().data(),
                              W = pairs[0].W.data();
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
    pairs[0].b = Tensor::from_data(b, {sizes[1]});
    return pairs;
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
Pairs aux_prefix(const Pairs &net, std::size_t k) {
    return Pairs(net.begin(), net.begin() + std::ptrdiff_t(k));
}

/// The first k layers with the hidden layers cut to their first `width` neurons (the oracle takes
/// minutes for the 256 wide layers of Docking).
Pairs aux_narrow(const Pairs &net, std::size_t k, int64_t width) {
    Pairs pairs = aux_prefix(net, k);
    for (Pair &p : pairs) {
        const int64_t rows = std::min(width, p.W.shape()[0]),
                      cols = std::min(width, p.W.shape()[1]);
        p.W = p.W.slice(0, 0, rows).slice(1, 0, cols);
        p.b = p.b.slice(0, 0, rows);
    }
    return pairs;
}

/// One layer of the activation behind the identity map.
Pairs aux_single(int64_t n, const std::string &activation) {
    return {{Tensor::eye(n), Tensor::zeros({n}), activation}};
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
void aux_check_network(const Pairs &net, const Zonotope &Z, const std::string &error = "") {
    const std::vector<lean::NnLayer> layers = aux_lean_layers(net);
    const lean::Zonotope Y = lean::evaluate_network(layers, lean::Zonotope(Z),
                                                    error.empty() ? "singh" : "regression", error);
    oracle::check(aux_network(net).evaluate(Z, aux_options(error)),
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
void aux_check_pairs(const std::string &label, const Pairs &net, const Zonotope &Z,
                     const std::string &error) {
    const std::vector<lean::NnLayer> layers = aux_lean_layers(net);
    const Zonotope Y = aux_without_bias_generators(
                           lean::evaluate_network(layers, lean::Zonotope(Z),
                                                  error.empty() ? "singh" : "regression", error),
                           layers, Z.nr_generators())
                           .gather()
                           .first;
    const Zonotope XY = aux_network(net).evaluate_with_input(Z, aux_options(error));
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
/// nnLayer.evaluatePolyZonotope: the range of its inputs, then its set.
void aux_check_exponents(const std::string &name, const Tensor &c, const Tensor &G,
                         const Tensor &GI, const Exponents &E) {
    const int64_t n = c.shape()[0];
    const Pairs net = aux_single(n, name);
    const std::vector<lean::NnLayer> layers = aux_lean_layers(net);
    const PolyZonotope X(c, G, GI, E, {1, 2});
    // the range of the inputs: a generator of only even exponents is in [0, 1] times its value
    PrivRows r;
    r.c = c.reshape({n, 1});
    r.G = G.matrix_transpose();
    r.GI = GI.matrix_transpose();
    r.even = priv_even_mask(r.c, E);
    const auto [l, u] = priv_bounds(r);
    const auto [ref_l, ref_u] = lean::input_range(lean::PolyZonotope(X));
    oracle::check(name + " exponents l", l, ref_l);
    oracle::check(name + " exponents u", u, ref_u);
    // the set of the outputs
    const PolyZonotope out = aux_network(net).evaluate(X);
    const PolyZonotope ref = lean::evaluate_layer(layers[1], lean::PolyZonotope(X)).gather();
    oracle::check(name + " exponents c", out.center(), ref.center());
    oracle::check(name + " exponents G", aux_nonzero(out.generators().matrix_transpose()),
                  aux_nonzero(ref.generators().matrix_transpose()));
    oracle::check(name + " exponents GI",
                  aux_nonzero(out.independent_generators().matrix_transpose()),
                  aux_nonzero(ref.independent_generators().matrix_transpose()));
}

/// The polynomial zonotope of CORA's columns c (n, 1), G and GI, the factors 1..h of G with the
/// identity exponents.
PolyZonotope aux_set(const Tensor &c, const Tensor &G, const Tensor &GI) {
    const int64_t h = G.shape()[1];
    Exponents E(std::size_t(h), std::vector<int>(std::size_t(h), 0));
    std::vector<int64_t> ids;
    for (int64_t j = 0; j < h; ++j) {
        E[std::size_t(j)][std::size_t(j)] = 1;
        ids.push_back(j + 1);
    }
    return {c.squeeze(-1), G.matrix_transpose(), GI.matrix_transpose(), E, ids};
}

/// CORA.cpp's and the oracle's polynomial zonotope (c, G, GI) of the network, the errors as
/// independent generators (the oracle's errorForm GI; its linear layers add zero generators).
void aux_check_gi(const std::string &label, const Pairs &net, const Tensor &c, const Tensor &G,
                  const Tensor &GI, const std::string &error) {
    NnOptions options = aux_options(error);
    options.add_approx_error_to_gi = true;
    const std::vector<lean::NnLayer> layers = aux_lean_layers(net);
    const lean::NnPolyResult Y = lean::evaluate_network_poly(
        layers, c, G, GI, error.empty() ? "singh" : "regression", "GI", error);
    const NeuralNetwork nn = aux_network(net);
    const PolyZonotope X = aux_set(c, G, GI);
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

/// The errors of the activations as new factors, and approx_errors, against the oracle's GI form of
/// one layer after the other: its last generators, the errors, join the dependent ones.
void aux_check_factors(const std::string &label, const Pairs &net, const Tensor &c0,
                       const Tensor &G0, const Tensor &GI0, const std::string &error) {
    NnOptions options = aux_options(error);
    options.add_approx_error_to_gi = false;
    const NeuralNetwork nn = aux_network(net);
    const PolyZonotope X = aux_set(c0, G0, GI0);
    const std::vector<std::vector<double>> errors = nn.approx_errors(X, options);
    test::check(errors.size() == net.size(), label + ": errors of every layer");
    // the oracle's set, layer by layer
    Tensor c = c0, G = G0, GI = GI0;
    for (std::size_t k = 0; k < net.size(); ++k) {
        const lean::NnPolyResult Y =
            lean::evaluate_network_poly(aux_lean_layers({net[k]}), c, G, GI,
                                        error.empty() ? "singh" : "regression", "GI", error);
        const int64_t q = GI.shape()[1], m = Y.c.shape()[0], all = Y.GI.shape()[1];
        c = Y.c;
        G = Y.G;
        GI = Y.GI.slice(-1, 0, q);
        if (net[k].activation == "identity") {
            test::check(errors[k].empty(), label + ": no error of the identity");
            continue;
        }
        // the errors on the diagonal of the last columns
        const Tensor D = Y.GI.slice(-1, all - m, all);
        // of one layer also the line alone, without its error
        if (net.size() == 1) {
            NnOptions line = options;
            line.use_approx_error = false;
            const PolyZonotope alone = nn.evaluate(X, line);
            oracle::check(label + " no error c", alone.center().expand_dims(-1), c);
            oracle::check(label + " no error G", alone.generators().matrix_transpose(),
                          aux_nonzero(G));
            oracle::check(label + " no error GI", alone.independent_generators().matrix_transpose(),
                          aux_nonzero(GI));
        }
        oracle::check(label + " errors of layer " + std::to_string(k),
                      Tensor::from_data(errors[k], {m, 1}).diag(), D);
        G = Tensor::concat({G, aux_nonzero(D)}, -1);
    }
    // the set of the network: the old factors, then one per error that is not zero
    const PolyZonotope out = nn.evaluate(X, options);
    const Tensor dependent = out.generators().matrix_transpose();
    oracle::check(label + " c", out.center().expand_dims(-1), c);
    oracle::check(label + " G", dependent, aux_nonzero(G));
    oracle::check(label + " GI", out.independent_generators().matrix_transpose(), aux_nonzero(GI));
    // each generator is linear in a factor of its own, in the order of the factors
    std::size_t next = 0;
    for (const std::vector<int> &column : out.exponents()) {
        std::vector<int> unit(out.ids().size(), 0);
        while (next < unit.size() && column[next] == 0) {
            ++next;
        }
        test::check(next < unit.size(), label + ": a factor of its own");
        if (next < unit.size()) {
            unit[next] = 1;
        }
        test::check(column == unit, label + ": the exponents");
        ++next;
    }
}

/// CORA.cpp's and the oracle's output set of one layer of the activation on Z.
void aux_check_layer(const std::string &name, const Zonotope &Z, const std::string &error) {
    const int64_t n = Z.center().expand_dims(-1).shape()[0];
    const Pairs net = aux_single(n, name);
    oracle::check(
        name + " " + error, aux_network(net).evaluate(Z, aux_options(error)),
        lean::evaluate_layer(aux_lean_layers(net)[1], lean::Zonotope(Z), "regression", error));
}

/// sin and cos, which are no layer of the oracle: the set that its line of the kind over the range
/// [c - r, c + r] of every neuron makes of the box, the error around the line's middle.
void aux_check_line_kind(oracle::Random &rnd, const std::string &kind, const AnyLayer &layer) {
    const Tensor c = rnd.matrix(5, 1) * 2.0, r = rnd.matrix(5, 1).abs();
    const lean::NnLine line = lean::relaxation(kind, c - r, c + r);
    const Tensor slope = line.slope.gather(), offset = line.offset.gather(),
                 error = line.error.gather();
    const Tensor lo = offset - error, hi = offset + error, middle = (lo + hi) * 0.5;
    // the input's generators, then one per neuron
    const Tensor center = slope.multiply(c) + 0.0 + middle,
                 reach = (hi - middle).maximum(middle - lo),
                 G = Tensor::concat({slope.multiply(r.diag()) + 0.0, reach.diag()}, -1);
    const NeuralNetwork nn({Linear(Tensor::eye(5), Tensor::zeros({5})), layer});
    oracle::check(kind, nn.evaluate(Zonotope(c.squeeze(-1), r.diag()), aux_options("")),
                  lean::Zonotope(center, G));
}

/// The verification of e^x <= -1 on [700, 800], where the bounds leave the floats, stays open.
void aux_check_open_verdict() {
    NnProperty property;
    property.lo = Tensor::from_data({700.0}, {1, 1});
    property.hi = Tensor::from_data({800.0}, {1, 1});
    property.poly_case = {0};
    property.A = Tensor::from_data({1.0}, {1, 1, 1});
    property.b = Tensor::from_data({-1.0}, {1, 1});
    NnVerifyOptions options;
    options.dtype = DType::float64;
    std::string status;
    try {
        status = aux_network(aux_single(1, "exp")).verify(property, 1.0, options).status;
    } catch (const std::exception &error) {
        status = error.what();
    }
    test::check(status == "unknown", "bounds beyond the floats leave the verdict open: " + status);
}

/// What evaluate refuses: a range outside the domain or the floats, a layer without a line, a
/// network that is no chain of matrices, and wrong options.
void aux_check_refusals() {
    // one neuron on [middle - 1, middle + 1]
    const auto refused = [](const std::string &name, double middle, const std::string &error,
                            Error::Id id) {
        const Zonotope Z(Tensor::from_data({middle}, {1}), Tensor::eye(1));
        const NeuralNetwork nn = aux_network(aux_single(1, name));
        test::check(test::raises([&] { nn.evaluate(Z, aux_options(error)); }, id),
                    name + " at " + std::to_string(middle) + " " + error);
    };
    for (const std::string error : {"", "bracket"}) {
        // 1 / x and x^(-1/2) need x > 0, sqrt x needs x >= 0
        refused("inverse", 1.0, error, Error::out_of_float_range);
        refused("inverse", -2.0, error, Error::out_of_float_range);
        refused("invSqrt", 1.0, error, Error::out_of_domain);
        refused("root", 0.5, error, Error::out_of_domain);
        // the values beyond the largest double
        refused("exp", 710.0, error, Error::out_of_float_range);
        refused("cube", 1e103, error, Error::out_of_float_range);
        refused("softplus", 710.0, error, Error::out_of_float_range);
    }

    // the layers without a line of their bounds, and those that are no matrix or no chain
    const Tensor eye = Tensor::eye(2), zero = Tensor::zeros({2});
    const Zonotope Z(zero, eye);
    const Linear linear(eye, zero);
    const Error::Id unsupported = Error::not_supported;
    const auto on_set = [&](const NeuralNetwork &nn, const std::string &what, Error::Id id,
                            const NnOptions &options = {}) {
        test::check(test::raises([&] { nn.evaluate(Z, options); }, id), what);
        const PolyZonotope P(zero, Z.generators(), Tensor::zeros({0, 2}), {{1, 0}, {0, 1}}, {1, 2});
        test::check(test::raises([&] { nn.evaluate(P, options); }, id), what + ", polynomial");
    };
    on_set(NeuralNetwork({linear, Product()}), "a product", unsupported);
    on_set(NeuralNetwork({linear, GroupSort(2)}), "a group sort", unsupported);
    on_set(NeuralNetwork({Gather({1, 0}, 2, zero), ReLU()}), "a gather", unsupported);
    // a layer that adds the input, and one that reads the input instead of the layer before
    Layer first{eye, zero}, back{eye, zero}, plus{eye, zero}, join{eye, zero};
    back.source = -1;
    plus.residuals = {{-1, nullptr}};
    join.residuals = {{0, nullptr}};
    for (const std::vector<Layer> &layers :
         {std::vector<Layer>{first, plus}, std::vector<Layer>{first, back, join}}) {
        const std::vector<Activation> relus(layers.size(), Activation::relu);
        on_set(NeuralNetwork(cora::nn::detail::Pairs{}, layers, relus), "a graph", unsupported);
    }

    // the options: the orders from 1, no negative number of generators; a set of the input's size
    const NeuralNetwork relu({linear, ReLU()});
    const PolyZonotope P(zero, eye, Tensor::zeros({0, 2}), {{1, 0}, {0, 1}}, {1, 2});
    NnOptions order, generators, taylor;
    order.orders = {{0}};
    generators.num_generators = -1;
    taylor.poly_method = PolyMethod::taylor;
    test::check(test::raises([&] { relu.evaluate(P, order); }, Error::wrong_value), "an order 0");
    test::check(test::raises([&] { relu.evaluate(P, generators); }, Error::wrong_value),
                "a negative number of generators");
    test::check(test::raises([&] { relu.evaluate(Z, taylor); }, unsupported),
                "a zonotope by a Taylor polynomial");
    const Zonotope small(Tensor::zeros({1}), Tensor::eye(1));
    test::check(test::raises([&] { relu.evaluate(small); }, Error::dimension_mismatch),
                "a zonotope of another dimension");
    // points and polynomial zonotopes of one dimension less
    const PolyZonotope line(Tensor::zeros({1}), Tensor::eye(1), Tensor::zeros({0, 1}), {{1}}, {1});
    const Error::Id size = Error::dimension_mismatch;
    test::check(test::raises([&] { relu.evaluate(Tensor::zeros({4, 1})); }, size),
                "points of another dimension");
    test::check(test::raises([&] { relu.evaluate_with_input(line); }, size),
                "the pairs of a set of another dimension");
    test::check(test::raises([&] { relu.approx_errors(line); }, size),
                "the errors on a set of another dimension");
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
    const std::vector<std::string> kinds{"relu", "sigmoid", "tanh"};
    // plus the lines of verify without a CORA layer: sign, and the square's chord-tangent band
    std::vector<std::string> all_kinds = kinds;
    all_kinds.insert(all_kinds.end(), {"sign", "square"});

    // one activation layer of every kind on zonotopes with neurons below, above and across 0
    oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &rnd) {
        for (const std::string &name : all_kinds) {
            for (const auto &[n, m] : std::vector<std::pair<int, int>>{{2, 3}, {5, 4}, {12, 12}}) {
                const Zonotope Z(rnd.point(n) * 2.0, rnd.matrix(n, m).matrix_transpose());
                const Pairs net = aux_single(n, name);
                const NeuralNetwork nn = aux_network(net);
                NnOptions options;
                options.poly_method = PolyMethod::singh;
                oracle::check(
                    name, nn.evaluate(Z, options),
                    lean::evaluate_layer(aux_lean_layers(net)[1], lean::Zonotope(Z), "singh"));
                // CORA's ReLU is nnLeakyReLULayer at alpha 0, whose computeApproxPoly is this line
                if (name == "relu") {
                    oracle::check("leaky relu 0", nn.evaluate(Z, options),
                                  lean::evaluate_layer(lean::NnLayer::leaky_relu(0.0),
                                                       lean::Zonotope(Z), "singh"));
                }
            }
        }
    });

    // the lines that are no layer of the oracle
    oracle::run("nnLayer.relaxation", [&](oracle::Random &rnd) {
        for (int k = 0; k < 5; ++k) {
            aux_check_line_kind(rnd, "sin", Sin());
            aux_check_line_kind(rnd, "cos", Cos());
        }
        aux_check_open_verdict();
    });

    // networks of several layers, mixed activations, and the last layer without one
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const std::string &name : all_kinds) {
            const Pairs net = aux_random_network(rnd, {3, 6, 5, 2}, {name, name, "identity"});
            aux_check_network(net,
                              Zonotope(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.3));
        }
        const Pairs mixed = aux_random_network(rnd, {4, 7, 7, 3}, {"relu", "tanh", "sigmoid"});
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
        aux_check_network(aux_load("acc"),
                          box_zonotope({90, 32, 0, 10, 30, 0}, {110, 32.2, 0, 11, 30.2, 0}));
        const Zonotope tora = box_zonotope({0.6, -0.7, -0.4, 0.5}, {0.7, -0.6, -0.3, 0.6});
        aux_check_network(aux_prefix(aux_load("tora_relu"), 1), tora);
        aux_check_network(aux_load("tora_tanh"), tora);
        aux_check_network(aux_load("tora_sigmoid"), tora);
        // the 256 wide layers of the docking network take the oracle minutes: its first two
        aux_check_network(aux_prefix(aux_load("docking"), 2),
                          box_zonotope({9.5, -4.5, 2.1, 1.5}, {9.55, -4.45, 2.11, 1.51}));
    });
    const std::vector<std::string> errors{"bracket", "extremum"};

    // the activations with a line of their own in networks, inputs in the domain, at both methods
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const std::string name :
             {"exp", "reciprocal", "cube", "inverse", "softplus", "root", "invSqrt"}) {
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.3);
            const Pairs net = aux_positive_network(rnd, {3, 6, 2}, {name, "identity"}, Z);
            aux_check_network(net, Z);
            aux_check_network(net, Z, "bracket");
        }
        // two activation layers of the lines after one another
        const Zonotope Z(rnd.point(3), rnd.matrix(3, 5).matrix_transpose() * 0.2);
        for (const auto &[first, second] :
             std::vector<std::pair<std::string, std::string>>{{"softplus", "cube"},
                                                              {"root", "softplus"},
                                                              {"invSqrt", "exp"},
                                                              {"exp", "reciprocal"}}) {
            const Pairs net =
                aux_positive_network(rnd, {3, 5, 4, 2}, {first, second, "identity"}, Z);
            aux_check_network(net, Z);
            aux_check_network(net, Z, "bracket");
        }
    });

    // the layer Floor of a network, over ranges inside one integer step and across several
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        test::check(NeuralNetwork({Linear(Tensor::eye(4), Tensor::zeros({4})), Floor(4)})
                            .pairs()
                            .activations == std::vector<Activation>{Activation::floor},
                    "the activation of a Floor with its size");
        for (const double scale : {0.05, 1.0, 40.0}) {
            const Pairs net = aux_random_network(rnd, {3, 6, 4, 2}, {"floor", "floor", "identity"});
            const Zonotope Z(rnd.point(3) * scale, rnd.matrix(3, 4).matrix_transpose() * scale);
            aux_check_network(net, Z);
            aux_check_pairs("floor", net, Z, "");
            aux_check_gi("floor GI", net, Z.center().expand_dims(-1), rnd.matrix(3, 3) * scale,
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
            const Pairs dense{{Tensor::from_data(D, {n * n, n}), Tensor::zeros({n * n}), "exp"},
                              {Tensor::from_data(S, {n, n * n}), Tensor::zeros({n}), "reciprocal"}};
            const Zonotope Z(rnd.point(n), rnd.matrix(n, 3).matrix_transpose() * 0.4);
            aux_check_network(dense, Z);
        }
    });

    // regression with CORALean's errors: one layer on ranges from a point to 60 wide
    oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &rnd) {
        for (const std::string &name : kinds) {
            const int n = 8, m = 5;
            const Tensor widths =
                Tensor::from_data({0.0, 1e-9, 1e-3, 0.05, 0.3, 3.0, 30.0, 0.7}, {n, 1});
            const Tensor G = widths.diag().matmul(rnd.matrix(n, m));
            const Zonotope Z = Zonotope(rnd.point(n) * 2.0, G.matrix_transpose());
            for (const std::string &error : errors) {
                aux_check_layer(name, Z, error);
            }
        }
    });

    // every activation with a line: pairs (x, N(x)), the GI form, single layers with exponents
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const std::string name :
             {"relu", "sigmoid", "tanh", "sign", "square", "exp", "reciprocal", "cube", "inverse",
              "softplus", "root", "invSqrt"}) {
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.2);
            // the activation twice where any input stays in its domain and the floats, else once
            const bool repeat = name != "exp" && name != "cube" && name != "inverse" &&
                                name != "root" && name != "invSqrt";
            const Pairs net = aux_positive_network(
                rnd, {3, 5, 4, 2}, {name, repeat ? name : "sigmoid", "identity"}, Z);
            const Tensor G = rnd.matrix(3, 3) * 0.1, GI = rnd.matrix(3, 2) * 0.05;
            aux_check_pairs(name, net, Z, "");
            aux_check_pairs(name + " bracket", net, Z, "bracket");
            // the GI form on the first layer alone, whose inputs are in the domain of every kind
            const Pairs first = aux_prefix(net, 1);
            aux_check_gi(name + " GI", first, Z.center().expand_dims(-1), G, GI, "");
            aux_check_gi(name + " GI bracket", first, Z.center().expand_dims(-1), G, GI, "bracket");
            aux_check_factors(name + " factors", first, Z.center().expand_dims(-1), G, GI, "");
        }
        for (const std::string &name : all_kinds) {
            // every exponent list with an odd one, then two generators in [0, 1] times their value
            for (const Exponents &E :
                 {Exponents{{2, 1}, {1, 1}, {0, 3}}, Exponents{{2, 0}, {1, 1}, {2, 4}}}) {
                aux_check_exponents(name, rnd.point(3), rnd.matrix(3, 3) * 0.4,
                                    rnd.matrix(2, 3) * 0.1, E);
            }
        }
    });

    // the long tier: the sweeps of narrow intervals (the oracle takes 90 s for them)
    if (test::long_tier()) {
        // narrow intervals around 0 (4 m near 1) and the stationary point at an end, a few ulps off
        oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &) {
            for (const std::string &name : kinds) {
                if (name == "relu") {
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
                    const double u = aux_edge(l, name == "tanh");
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
                    aux_check_layer(name, Z, error);
                }
            }
        });
    }

    // networks of several layers at regression, and in the GI form of a polynomial zonotope
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        // a random network of each activation kind with a random zonotope and its GI form
        for (const std::string &name : kinds) {
            const Pairs net = aux_random_network(rnd, {3, 6, 5, 2}, {name, name, "identity"});
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 4).matrix_transpose() * 0.3);
            const Tensor G = rnd.matrix(3, 3) * 0.2, GI = rnd.matrix(3, 2) * 0.1;
            aux_check_gi(name + " singh", net, Z.center().expand_dims(-1), G, GI, "");
            for (const std::string &error : errors) {
                aux_check_network(net, Z, error);
                aux_check_gi(name + " " + error, net, Z.center().expand_dims(-1), G, GI, error);
                aux_check_factors(name + " factors " + error, net, Z.center().expand_dims(-1), G,
                                  GI, error);
            }
        }
        const Pairs mixed = aux_random_network(rnd, {4, 7, 7, 3}, {"relu", "tanh", "sigmoid"});
        const Zonotope Z(rnd.point(4), rnd.matrix(4, 9).matrix_transpose() * 0.2);
        const Tensor c = rnd.vector(4), G = rnd.matrix(4, 3) * 0.2, GI = rnd.matrix(4, 2) * 0.1;
        for (const std::string &error : errors) {
            aux_check_network(mixed, Z, error);
            aux_check_gi("mixed " + error, mixed, c, G, GI, error);
            aux_check_factors("mixed factors " + error, mixed, c, G, GI, error);
        }
    });

    // what has no line, no finite bound or a wrong option
    oracle::run("neuralNetwork.evaluate", [](oracle::Random &) { aux_check_refusals(); });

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
                aux_check_network(aux_prefix(aux_load("quad"), 2), quad, error);
                aux_check_gi("quad " + error, aux_prefix(aux_load("quad"), 2),
                             quad.center().expand_dims(-1), quad.generators().matrix_transpose(),
                             Tensor::zeros({12, 1}), error);
                aux_check_network(aux_load("nav_point"), nav, error);
                aux_check_gi("nav " + error, aux_load("nav_set"), nav.center().expand_dims(-1),
                             nav.generators().matrix_transpose(), Tensor::zeros({4, 1}), error);
                aux_check_network(aux_load("cartpole"), cart, error);
                aux_check_gi("cartpole " + error, aux_load("cartpole"),
                             cart.center().expand_dims(-1), cart.generators().matrix_transpose(),
                             Tensor::zeros({4, 1}), error);
                aux_check_network(aux_narrow(aux_load("docking"), 3, 32), docking, error);
            }
        });
    }
    return test::finish("lean nn evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
