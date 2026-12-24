// test_lean_nn_graph - graph networks (residuals, MaxPool, a dot product) against CORALean
//
// ZonoNet::forward of verify on graph networks is, bit for bit, the oracle's
// neuralNetwork.evaluateGraph: a residual block (a ReLU layer that adds the input), MaxPool as
// b + relu(a - b) (relu of the differences, then the second entries as a residual of an earlier
// output), the two in a row, a dot product (a product layer, then the sum) and square and sign
// layers; the port's MaxPool2d after a ReLU layer, on windows of 4 and of 3 pixels in two
// channels, and its Composite of a ReLU and an identity branch, added and concatenated. The test
// writes the oracle's layers itself, the matrices of the port's layers from their definition; no
// matrix, bias or activation is read from CORA.cpp's network. Each with
// every error in a slot, every error in the interval center (dr, the oracle's
// error interval) and the first layer's alone in it; with the record and without (a layer's error
// generators then wait for the next map). Products and falling lines after errors without a
// generator, and a residual of both signs that reads them. The bounds of a line from its source's
// interval, given bounds that the zonotope's do not meet, and bounds beyond the float range. Not
// served: splits, alpha slopes, the slots chosen by length, sigmoid and tanh.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       23-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/evaluateZonotopeBatch_.m
// ORACLE: nn/@neuralNetwork/evaluate_.m
// ORACLE: nn/layers/nonlinear/@nnActivationLayer/evaluateZonotopeBatch.m
// ORACLE: coracpp/neuralNetwork/activation_slopes
// ORACLE: nn/layers/nonlinear/nnMaxPool2DLayer.m
// ORACLE: nn/layers/other/nnCompositeLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// A network beside the oracle's layers of it, both from the numbers of the test.
struct Net {
    NeuralNetwork nn;
    std::vector<lean::NnGraphLayer> layers;
};

/// ZonoNet::forward of the zonotope (one member) against the oracle: c, G, and dr (zero where
/// undefined) against the error interval's upper end.
void aux_check(const std::string &what, const Net &net, const Zonotope &X,
               const std::vector<bool> &none, bool record) {
    ZonoNet mine(net.nn, kInf, kInf, "singh", "sequential");
    std::vector<lean::NnGraphLayer> theirs = net.layers;
    // the errors of the marked layers stay in the error interval
    for (std::size_t k = 0; k < none.size(); ++k) {
        if (none[k]) {
            mine.slots[k] = 0;
            theirs[k].slots = "none";
        }
    }
    const ZonoPropagation out =
        mine.forward(X.center().expand_dims(0), Tensor(), X.generators().expand_dims(0), Tensor(),
                     nullptr, record);
    const lean::Zonotope Y = lean::evaluate_graph(theirs, lean::Zonotope(X));
    // CORA's columns (m, 1) and (m, q); the radius of the interval center as a column
    const int64_t m = out.c.shape()[1];
    const std::string name = what + (record ? " (recorded)" : "");
    oracle::check(name + " c", out.c.reshape({m, 1}), Y.center());
    oracle::check(name + " G", out.G.squeeze(0).matrix_transpose(), Y.generators());
    const Tensor dr = out.dr.defined() ? out.dr.reshape({m, 1}) : out.c.zeros_like({m, 1});
    oracle::check(name + " dr", dr, Y.error().sup());
}

/// The network with every error in a slot, every one in dr, and the first layer's alone in dr;
/// with the record and without.
void aux_check_all(const std::string &what, const Net &net, const Zonotope &X) {
    const std::size_t L = net.layers.size();
    test::check(net.nn.pairs().layers.size() == L, what + ": the number of layers");
    std::vector<bool> first(L, false);
    first[0] = true;
    for (const bool record : {false, true}) {
        aux_check(what + ", slots all", net, X, std::vector<bool>(L, false), record);
        aux_check(what + ", slots none", net, X, std::vector<bool>(L, true), record);
        aux_check(what + ", the first layer's in dr", net, X, first, record);
    }
}

/// The oracle's layer W y + b and the activation, y the output of `source`, with residuals.
lean::NnGraphLayer aux_layer(const Tensor &W, const Tensor &b, const std::string &activation,
                             int64_t source = lean::NnGraphLayer::kPrevious,
                             const std::vector<lean::NnGraphResidual> &residuals = {}) {
    lean::NnGraphLayer layer{W, b, source};
    layer.residuals = residuals;
    layer.activation = activation;
    return layer;
}

/// The same layer of CORA.cpp's.
Layer aux_mine(const lean::NnGraphLayer &g) {
    Layer layer{g.W, g.b};
    layer.source = g.source;
    // a residual through a matrix, the identity without one
    for (const lean::NnGraphResidual &r : g.residuals) {
        layer.residuals.push_back(
            {r.source,
             r.R.defined() ? std::make_shared<const Layer>(Layer{r.R, Tensor()}) : nullptr});
    }
    return layer;
}

/// CORA.cpp's name of the oracle's activation.
Activation aux_kind(const std::string &name) {
    for (const auto &[text, kind] :
         std::vector<std::pair<std::string, Activation>>{{"identity", Activation::identity},
                                                         {"relu", Activation::relu},
                                                         {"sign", Activation::sign},
                                                         {"square", Activation::square},
                                                         {"product", Activation::product}}) {
        if (text == name) {
            return kind;
        }
    }
    throw std::invalid_argument("aux_kind: no activation " + name);
}

/// The network of the oracle's layers.
Net aux_net(const std::vector<lean::NnGraphLayer> &graph) {
    std::vector<Layer> layers;
    std::vector<Activation> activations;
    for (const lean::NnGraphLayer &g : graph) {
        layers.push_back(aux_mine(g));
        activations.push_back(aux_kind(g.activation));
    }
    return {NeuralNetwork(cora::nn::detail::Pairs{}, layers, activations), graph};
}

/// The matrix of the rows (r, c).
Tensor aux_mat(const std::vector<double> &data, int64_t rows, int64_t cols) {
    return Tensor::from_data(data, {rows, cols});
}


// The networks ------------------------------------------------------------------------------------

/// relu(W1 x + b1), relu(W2 y + b2 + x), then W3 z + b3 (2-3-2-1).
std::vector<lean::NnGraphLayer> aux_residual_block(oracle::Random &rnd, double scale) {
    std::vector<lean::NnGraphLayer> graph;
    // one statement per layer: the draws in this order
    graph.push_back(aux_layer(rnd.matrix(3, 2) * scale, rnd.point(3) * 0.25, "relu"));
    graph.push_back(aux_layer(rnd.matrix(2, 3) * scale, rnd.point(2) * 0.25, "relu",
                              lean::NnGraphLayer::kPrevious, {{-1, Tensor()}}));
    graph.push_back(aux_layer(rnd.matrix(1, 2), rnd.point(1), "identity"));
    return graph;
}

/// relu(W x + b) (4 values), then MaxPool of the pairs: relu(a - b), plus b as a residual.
std::vector<lean::NnGraphLayer> aux_max_pool(oracle::Random &rnd, double scale) {
    const Tensor D = aux_mat({1, -1, 0, 0, 0, 0, 1, -1}, 2, 4);
    const Tensor B = aux_mat({0, 1, 0, 0, 0, 0, 0, 1}, 2, 4), zero = Tensor::zeros({2});
    return {aux_layer(rnd.matrix(4, 3) * scale, rnd.point(4) * 0.25, "relu"),
            aux_layer(D, zero, "relu"),
            aux_layer(Tensor::eye(2), zero, "identity", lean::NnGraphLayer::kPrevious, {{0, B}})};
}

/// The residual block's two outputs, then their max: relu(y0 - y1) plus y1 of layer 1.
std::vector<lean::NnGraphLayer> aux_block_then_pool(oracle::Random &rnd, double scale) {
    std::vector<lean::NnGraphLayer> graph = aux_residual_block(rnd, scale);
    graph.pop_back();
    const Tensor zero = Tensor::zeros({1});
    graph.push_back(aux_layer(aux_mat({1, -1}, 1, 2), zero, "relu"));
    graph.push_back(aux_layer(aux_mat({1}, 1, 1), zero, "identity", lean::NnGraphLayer::kPrevious,
                              {{1, aux_mat({0, 1}, 1, 2)}}));
    return graph;
}

/// a . b of two linear images of the input: a product of the halves, then their sum.
std::vector<lean::NnGraphLayer> aux_dot(oracle::Random &rnd, int64_t n, double scale) {
    std::vector<double> sum(std::size_t(2 * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        sum[std::size_t(i)] = 1.0;
    }
    return {aux_layer(rnd.matrix(2 * n, 2) * scale, rnd.point(2 * n) * 0.25, "product"),
            aux_layer(aux_mat(sum, 1, 2 * n), Tensor::zeros({1}), "identity")};
}

/// relu(W1 x + b1), then the product of the halves of W2 y + b2: on the errors in dr as well.
std::vector<lean::NnGraphLayer> aux_relu_dot(oracle::Random &rnd) {
    std::vector<lean::NnGraphLayer> graph;
    graph.push_back(aux_layer(rnd.matrix(3, 2), rnd.point(3) * 0.25, "relu"));
    graph.push_back(aux_layer(rnd.matrix(4, 3), rnd.point(4) * 0.25, "product"));
    graph.push_back(aux_layer(rnd.matrix(1, 4), rnd.point(1), "identity"));
    return graph;
}

/// (W2 relu(W1 x + b1) - 4)^2, whose lines fall, plus relu's output through a matrix of both signs.
std::vector<lean::NnGraphLayer> aux_falling(oracle::Random &rnd, double scale) {
    std::vector<lean::NnGraphLayer> graph;
    graph.push_back(aux_layer(rnd.matrix(4, 2) * scale, rnd.point(4) * 0.25, "relu"));
    graph.push_back(aux_layer(rnd.matrix(3, 4) * 0.5, rnd.point(3) - 4.0, "square"));
    graph.push_back(aux_layer(rnd.matrix(2, 3), rnd.point(2), "identity",
                              lean::NnGraphLayer::kPrevious,
                              {{0, aux_mat({1, -1, 0.5, -2, -0.25, 1, -1, 0.75}, 2, 4)}}));
    return graph;
}

/// x^2, then sign, then a sum with the input through R.
std::vector<lean::NnGraphLayer> aux_square_sign(oracle::Random &rnd, double scale) {
    std::vector<lean::NnGraphLayer> graph;
    graph.push_back(aux_layer(rnd.matrix(2, 2) * scale, rnd.point(2) * 0.125, "square"));
    graph.push_back(aux_layer(rnd.matrix(2, 2), rnd.point(2) * 0.125, "sign"));
    graph.push_back(aux_layer(aux_mat({1, 1}, 1, 2), Tensor::zeros({1}), "identity",
                              lean::NnGraphLayer::kPrevious, {{-1, rnd.matrix(1, 2) * 0.25}}));
    return graph;
}


// The port's layers ------------------------------------------------------------------------------

/// The windows of a max pooling with the stride of the pool: the image (channels, height, width)
/// and the pool (height, width).
struct Pooling {
    std::vector<int64_t> image;
    std::array<int64_t, 2> pool;

    int64_t windows() const { return (image[1] / pool[0]) * (image[2] / pool[1]); }

    /// The value of the image at the item t of the window p of the channel c.
    int64_t pixel(int64_t c, int64_t t, int64_t p) const {
        const int64_t across = image[2] / pool[1];
        const int64_t row = (p / across) * pool[0] + t / pool[1],
                      col = (p % across) * pool[1] + t % pool[1];
        return (c * image[1] + row) * image[2] + col;
    }
};

/// Appends the oracle's layers of the max pooling of the last layer's output: rounds of pairwise
/// maxima b + relu(a - b) of the items of each window, an odd last item kept.
void aux_append_pool(std::vector<lean::NnGraphLayer> &graph, const Pooling &P) {
    const int64_t C = P.image[0], n = P.windows();
    int64_t items = P.pool[0] * P.pool[1], size = C * P.image[1] * P.image[2];
    // the value of the item t of the window p: in the image, then one item after another
    std::function<int64_t(int64_t, int64_t, int64_t)> at = [&](int64_t c, int64_t t, int64_t p) {
        return P.pixel(c, t, p);
    };
    while (items > 1) {
        const int64_t pairs = items / 2, next = pairs + items % 2;
        std::vector<double> D(std::size_t(C * pairs * n * size), 0.0),
            B(std::size_t(C * next * n * size), 0.0), S(std::size_t(C * next * n * C * pairs * n));
        // the result j of the window p of the channel c
        for (int64_t e = 0; e < C * next * n; ++e) {
            const int64_t c = e / (next * n), j = e / n % next, p = e % n;
            // an odd last item has no partner
            if (j == pairs) {
                B[std::size_t(e * size + at(c, 2 * j, p))] = 1.0;
                continue;
            }
            const int64_t d = (c * pairs + j) * n + p;
            D[std::size_t(d * size + at(c, 2 * j, p))] = 1.0;
            D[std::size_t(d * size + at(c, 2 * j + 1, p))] = -1.0;
            B[std::size_t(e * size + at(c, 2 * j + 1, p))] = 1.0;
            S[std::size_t(e * C * pairs * n + d)] = 1.0;
        }
        // relu(a - b), then its values at their places plus b
        const auto from = int64_t(graph.size()) - 1;
        graph.push_back(
            aux_layer(aux_mat(D, C * pairs * n, size), Tensor::zeros({C * pairs * n}), "relu"));
        graph.push_back(aux_layer(
            aux_mat(S, C * next * n, C * pairs * n), Tensor::zeros({C * next * n}), "identity",
            lean::NnGraphLayer::kPrevious, {{from, aux_mat(B, C * next * n, size)}}));
        items = next;
        size = C * items * n;
        at = [items, n](int64_t c, int64_t t, int64_t p) { return (c * items + t) * n + p; };
    }
}

/// relu(W x + b), the values an image, then the port's MaxPool.
Net aux_port_max_pool(oracle::Random &rnd, const Pooling &P) {
    const int64_t size = P.image[0] * P.image[1] * P.image[2];
    std::vector<lean::NnGraphLayer> graph{
        aux_layer(rnd.matrix(size, 3), rnd.point(size) * 0.25, "relu")};
    const NeuralNetwork nn({aux_mine(graph[0]), ReLU(), MaxPool2d(P.pool, P.image)});
    aux_append_pool(graph, P);
    return {nn, graph};
}

/// The port's composite of a ReLU branch and an identity branch on the input, added or
/// concatenated, then a dense layer.
Net aux_composite(oracle::Random &rnd, Aggregation aggregation) {
    const bool add = aggregation == Aggregation::add;
    const Tensor W1 = rnd.matrix(3, 2), b1 = rnd.point(3) * 0.25, W2 = rnd.matrix(3, 2),
                 b2 = rnd.point(3) * 0.25;
    const Tensor W3 = rnd.matrix(2, add ? 3 : 6), b3 = rnd.point(2);
    const NeuralNetwork nn(
        {Composite({{Linear(W1, b1), ReLU()}, {Linear(W2, b2)}}, aggregation), Layer{W3, b3}});
    // the first branch on top of the second, or both on the same values
    const Tensor one = Tensor::eye(3), none = Tensor::zeros({3, 3});
    const Tensor first = add ? one : Tensor::concat({one, none}, 0),
                 second = add ? Tensor() : Tensor::concat({none, one}, 0);
    return {nn,
            {aux_layer(W1, b1, "relu", -1), aux_layer(W2, b2, "identity", -1),
             aux_layer(first, Tensor::zeros({add ? 3 : 6}), "identity", 0, {{1, second}}),
             aux_layer(W3, b3, "identity")}};
}

/// A zonotope of n dimensions and m generators of radius about `scale`.
Zonotope aux_input(oracle::Random &rnd, int64_t n, int64_t m, double scale) {
    return {rnd.point(n) * 0.5, rnd.matrix(m, n) * scale};
}


// The bounds of the lines -------------------------------------------------------------------------

/// A 1 / max(x, 1), 1 / x or x^3 layer that reads an exp, x^3 or ReLU layer alone takes its bounds
/// also from the interval of that layer's outputs: the zonotope's bounds, cut by the image of the
/// interval (an exp's by the oracle's nnLayer.softmaxSumBounds). With a residual it does not.
/// `single`: a sum of one term, whose two upper bounds differ by their rounding alone.
void aux_check_range(oracle::Random &rnd, Activation source, Activation reader, bool residual,
                     bool single) {
    // 1. the network, its sums positive, and the record of its propagation
    const int64_t n = 4, m = 3;
    // 1 / x needs positive bounds: positive cubes, and without their interval a large bias
    const bool inverse = reader == Activation::inverse;
    const Tensor V = rnd.matrix(m, n).abs().multiply(single ? Tensor::eye(n).slice(0, 0, m)
                                                            : Tensor::ones({m, n})),
                 b = rnd.point(m).abs() + (inverse && residual ? 1000.0 : 0.5);
    Layer sums{V, b};
    if (residual) {
        sums.residuals = {
            {-1, std::make_shared<const Layer>(Layer{rnd.matrix(m, 2) * 0.01, Tensor()})}};
    }
    const Layer first_layer{rnd.matrix(n, 2), rnd.point(n) + (inverse ? 3.0 : 0.5)};
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {first_layer, sums}, {source, reader});
    const ZonoNet net(nn, kInf, kInf, "singh", "sequential");
    const Zonotope X = aux_input(rnd, 2, 3, 0.5);
    const ZonoPropagation out = net.forward(X.center().expand_dims(0), Tensor(),
                                            X.generators().expand_dims(0), Tensor(), nullptr, true);
    const ZonoLayerRecord &first = out.layers[0], &second = out.layers[1];

    // 2. the zonotope's own bounds, and the interval of the source's outputs
    const Tensor r = second.G_in.abs().sum(1);
    Tensor l = second.c_in - r, u = second.c_in + r;
    const auto f = [&](double v) {
        return source == Activation::exp    ? std::exp(v)
               : source == Activation::cube ? v * v * v
                                            : std::max(v, 0.0);
    };
    if (!residual) {
        std::vector<double> lo = first.l.data(), hi = first.u.data();
        for (std::size_t i = 0; i < lo.size(); ++i) {
            lo[i] = f(lo[i]);
            hi[i] = f(hi[i]);
        }
        auto [inf, sup] =
            priv_box_image(net, 1, Tensor::like(l, lo, {1, n}), Tensor::like(l, hi, {1, n}));
        if (source == Activation::exp) {
            const auto [a, z] = lean::softmax_sum_bounds(
                V, b.reshape({m, 1}), first.l.reshape({n, 1}), first.u.reshape({n, 1}));
            inf = a.gather().reshape({1, m});
            sup = z.gather().reshape({1, m});
        }
        test::check(sup.less(u).max().item() + l.less(inf).max().item() > 0,
                    "the image cuts the zonotope's bounds");
        l = l.maximum(inf);
        u = u.minimum(sup).maximum(l);
    }

    // 3. the bounds of the reader's lines
    oracle::check("range, lower", second.l, lean::Tensor(l));
    oracle::check("range, upper", second.u, lean::Tensor(u));
}

/// Bounds given for a layer that the zonotope's do not meet are not used: the propagation is the
/// oracle's without them.
void aux_check_disjoint(oracle::Random &rnd) {
    const Net both = aux_net(aux_residual_block(rnd, 1.0));
    const Zonotope X = aux_input(rnd, 2, 3, 0.5);
    const ZonoNet net(both.nn, kInf, kInf, "singh", "sequential");
    ZonoBounds given;
    given.l = {Tensor::from_data({50.0, 50.0, -60.0}, {1, 3}), Tensor(), Tensor()};
    given.u = {Tensor::from_data({60.0, 60.0, -50.0}, {1, 3}), Tensor(), Tensor()};
    const ZonoPropagation out =
        net.forward(X.center().expand_dims(0), Tensor(), X.generators().expand_dims(0), Tensor(),
                    nullptr, true, nullptr, &given);
    const lean::Zonotope Y = lean::evaluate_graph(both.layers, lean::Zonotope(X));
    oracle::check("disjoint bounds c", out.c.reshape({1, 1}), Y.center());
    oracle::check("disjoint bounds G", out.G.squeeze(0).matrix_transpose(), Y.generators());
}

/// Bounds beyond the float range are none: a center that overflows, or is no number, leaves the
/// neuron open on both sides, not fixed on one.
void aux_check_overflow() {
    const Tensor big = aux_mat({1e200, 0, 0, 1e200}, 2, 2), zero = Tensor::zeros({2});
    const NeuralNetwork nn(
        cora::nn::detail::Pairs{},
        {Layer{big, zero}, Layer{big, zero}, Layer{aux_mat({1, 0, 1, -1}, 2, 2), zero}},
        {Activation::relu, Activation::relu, Activation::relu});
    const ZonoNet net(nn, kInf, kInf, "singh", "sequential");
    const ZonoPropagation out =
        net.forward(Tensor({{1.0, 2.0}}), Tensor(), aux_mat({0.5, 0, 0, 0.5}, 2, 2).expand_dims(0),
                    Tensor(), nullptr, true);
    for (std::size_t k = 1; k < 3; ++k) {
        test::check(out.layers[k].l.max().item() == -kInf && out.layers[k].u.min().item() == kInf,
                    "bounds beyond the float range are none");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.evaluateGraph")) {
        return 0;
    }

    oracle::run("neuralNetwork.evaluateGraph", [&](oracle::Random &rnd) {
        // narrow and wide inputs: some neurons fixed, most crossing zero
        for (const double scale : {0.125, 0.5}) {
            const std::string at = " at " + std::to_string(scale);
            aux_check_all("residual block" + at, aux_net(aux_residual_block(rnd, 1.0)),
                          aux_input(rnd, 2, 3, scale));
            aux_check_all("max pool" + at, aux_net(aux_max_pool(rnd, 1.0)),
                          aux_input(rnd, 3, 4, scale));
            aux_check_all("residual block, then max pool" + at,
                          aux_net(aux_block_then_pool(rnd, 1.0)), aux_input(rnd, 2, 2, scale));
            aux_check_all("dot product" + at, aux_net(aux_dot(rnd, 2, 1.0)),
                          aux_input(rnd, 2, 2, scale));
            aux_check_all("dot product of 3" + at, aux_net(aux_dot(rnd, 3, 1.0)),
                          aux_input(rnd, 2, 3, scale));
            aux_check_all("relu, dot product" + at, aux_net(aux_relu_dot(rnd)),
                          aux_input(rnd, 2, 2, scale));
            aux_check_all("falling square, residual" + at, aux_net(aux_falling(rnd, 1.0)),
                          aux_input(rnd, 2, 3, scale));
            aux_check_all("square, sign" + at, aux_net(aux_square_sign(rnd, 1.0)),
                          aux_input(rnd, 2, 2, scale));
            // the port's MaxPool and composite layers
            aux_check_all("port max pool" + at, aux_port_max_pool(rnd, {{1, 2, 4}, {2, 2}}),
                          aux_input(rnd, 3, 3, scale));
            aux_check_all("port max pool of 3" + at, aux_port_max_pool(rnd, {{2, 3, 2}, {3, 1}}),
                          aux_input(rnd, 3, 3, scale));
            aux_check_all("composite add" + at, aux_composite(rnd, Aggregation::add),
                          aux_input(rnd, 2, 3, scale));
            aux_check_all("composite concat" + at, aux_composite(rnd, Aggregation::concat),
                          aux_input(rnd, 2, 3, scale));
        }
    });
    // the bounds of the lines: sources' intervals, given bounds that are disjoint, overflow
    oracle::run("nnLayer.softmaxSumBounds", [&](oracle::Random &rnd) {
        for (const auto &[residual, single] :
             std::vector<std::pair<bool, bool>>{{false, false}, {false, true}, {true, false}}) {
            aux_check_range(rnd, Activation::exp, Activation::reciprocal, residual, single);
            aux_check_range(rnd, Activation::cube, Activation::inverse, residual, single);
            aux_check_range(rnd, Activation::relu, Activation::cube, residual, single);
        }
        aux_check_overflow();
    });
    oracle::run("neuralNetwork.evaluateGraph", aux_check_disjoint);
    return test::finish("graph networks against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
