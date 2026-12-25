// test_lean_nn_same_forms - the copies among a product's operands and their bounds, CORALean
//
// Bit for bit on lean: priv_same_forms against neuralNetwork.sameForms on chains of matrices and
// gathers above a layer with equal rows (two and three gathers, rows that pick nothing, sums,
// factors, biases, forms that agree only once they are computed) and on operands that read two
// layers; priv_crown_bounds, which bounds one of the copies and hands its bounds to the others,
// against neuralNetwork.crownBounds through a product.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/crown_same_forms

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int64_t kBytes = int64_t(1) << 30;

/// A matrix on the wire; a vector as a column.
Json aux_wire(const Tensor &T) {
    return lean::Tensor(T.shape().size() == 1 ? T.expand_dims(-1) : T).to_json();
}

/// A linear layer as the oracle's matrix and CORA.cpp's layer (a gather's plan or the matrix).
struct Linear {
    Tensor W, b;
    Layer layer;
};

/// The layer of the rows and biases.
Linear aux_dense(const Tensor &W, const Tensor &b) { return {W, b, Layer{W, b}}; }

/// The gather of the inputs index (-1: none) of n values, without a bias.
Linear aux_gather(const std::vector<int64_t> &index, int64_t n) {
    const auto m = int64_t(index.size());
    std::vector<double> W(std::size_t(m * n), 0.0);
    for (std::size_t i = 0; i < index.size(); ++i) {
        if (index[i] >= 0) {
            W[i * std::size_t(n) + std::size_t(index[i])] = 1.0;
        }
    }
    const Tensor b = Tensor::zeros({m});
    return {Tensor::from_data(W, {m, n}), b, Gather(index, n, b)};
}


// The copies --------------------------------------------------------------------------------------

/// The oracle's first neuron of the same form, per neuron after the matrices.
std::vector<int64_t> aux_lean_same(const std::vector<Linear> &chain) {
    Json layers = Json::array();
    for (const Linear &l : chain) {
        layers.push(Json::object().set("W", aux_wire(l.W)).set("b", aux_wire(l.b)));
    }
    return lean::ask("neuralNetwork.sameForms",
                     {{"layers", lean::Wire(layers, lean::Tensor(chain[0].W).dtype())}})
        .get<std::vector<int64_t>>("same");
}

/// The copies of a product's operands after the chain, those of the oracle; how many there are.
int64_t aux_check_same(const std::string &what, const std::vector<Linear> &chain) {
    std::vector<Layer> layers;
    layers.reserve(chain.size());
    for (const Linear &l : chain) {
        layers.push_back(l.layer);
    }
    std::vector<Activation> act(layers.size(), Activation::identity);
    act.back() = Activation::product;
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    const ZonoNet net(nn, kInf, kInf, "singh", "length");
    const Tensor x = Tensor::zeros({1, chain[0].W.shape()[1]});
    const std::vector<int64_t> mine = priv_same_forms(net, layers.size() - 1, x, kBytes);
    test::check(mine == aux_lean_same(chain), what + ": the oracle's copies");
    int64_t copies = 0;
    for (std::size_t i = 0; i < mine.size(); ++i) {
        copies += mine[i] != int64_t(i) ? 1 : 0;
    }
    return copies;
}

/// Chains with a known number of copies.
void aux_check_known(oracle::Random &rnd) {
    // five neurons of three inputs: 0 and 2 are the same, 1 and 3 but for their biases
    const Tensor M = rnd.matrix(5, 3).take({0, 1, 0, 1, 4}, 0);
    const Linear base = aux_dense(M, Tensor::from_data({0.5, 1.0, 0.5, -1.0, 0.0}, {5}));
    const auto expect = [](const std::string &what, const std::vector<Linear> &chain, int64_t n) {
        const int64_t copies = aux_check_same(what, chain);
        test::check(copies == n, what + ": " + std::to_string(copies) + " copies");
    };
    // the operands 0, 2, 2 and 4: the last is nobody's copy
    expect("no gather", {aux_dense(M.slice(0, 0, 4), base.b.slice(0, 0, 4))}, 1);
    expect("a gather", {base, aux_gather({0, 2, 2, 4}, 5)}, 2);
    expect("two gathers", {base, aux_gather({4, 3, 2, 1, 0}, 5), aux_gather({4, 2, 2, 0}, 5)}, 2);
    expect("three gathers",
           {base, aux_gather({1, 0, 2, 4}, 5), aux_gather({3, 2, 1, 0, 1}, 4),
            aux_gather({1, 2, 4, 3, 0, 1}, 5)},
           3);
    expect("equal rows, different biases", {base, aux_gather({1, 3, 4, 0}, 5)}, 0);
    // the first gather's neuron is the row of a sum, the second's a neuron of the layer below
    expect("a pick beside a sum",
           {base,
            aux_dense(Tensor({{1, 0, 0, 0, 0}, {1, 1, 0, 0, 0}, {1, 1, 0, 0, 0}, {0, 0, 1, 0, 0}}),
                      Tensor::zeros({4}))},
           2);
    // [2 0] [1 1; 2 2] = [0 1] [1 1; 2 2], but the stored rows differ
    expect("equal once computed",
           {aux_dense(Tensor({{1, 1}, {2, 2}}), Tensor::zeros({2})),
            aux_dense(Tensor({{2, 0}, {0, 1}}), Tensor::zeros({2}))},
           0);
    // numbers so far apart that a sum of the row does not see the smaller one
    expect("equal but for a tiny number",
           {aux_dense(Tensor({{1, 0}, {1, 1e-30}}), Tensor::zeros({2}))}, 0);
    // a factor or a bias picks nothing: the neurons below are not compared
    expect("a factor", {base, aux_dense(aux_gather({0, 2}, 5).W * 0.5, Tensor::zeros({2}))}, 0);
    expect("a bias", {base, aux_dense(aux_gather({0, 2}, 5).W, Tensor::ones({2}))}, 0);
}

/// Random chains: few different rows, gathers that miss inputs, now and then another entry.
void aux_check_random(oracle::Random &rnd) {
    int64_t copies = 0;
    for (int trial = 0; trial < 30; ++trial) {
        const auto pick = [&](int64_t m, int64_t n, double low) {
            std::vector<int64_t> index;
            index.reserve(std::size_t(m));
            for (int64_t i = 0; i < m; ++i) {
                index.push_back(int64_t(std::floor(rnd.uniform(low, double(n)))));
            }
            return index;
        };
        std::vector<Linear> chain{aux_dense(rnd.matrix(3, 3).take(pick(6, 3, 0), 0),
                                            rnd.point(2).take(pick(6, 2, 0), 0))};
        for (int g = 0; g < 1 + trial % 3; ++g) {
            Linear next = aux_gather(pick(6, 6, -0.5), 6);
            // an entry more in one row of the matrix
            if (trial % 2 == 1) {
                std::vector<double> W = next.W.data();
                W[std::size_t(rnd.uniform(0, 36))] += trial % 4 == 1 ? 1.0 : 0.5;
                next = aux_dense(Tensor::from_data(W, {6, 6}), next.b);
            }
            chain.push_back(next);
        }
        copies += aux_check_same("random " + std::to_string(trial), chain);
    }
    test::check(copies > 30, "random chains with copies");
}

/// The copies of the operands of a graph's last layer: the oracle's of the matrices, n of them.
void aux_check_graph(const std::string &what, const std::vector<Layer> &layers,
                     const std::vector<Activation> &act, const std::vector<Linear> &chain,
                     int64_t inputs, const std::vector<int64_t> &expected) {
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    const ZonoNet net(nn, kInf, kInf, "singh", "length");
    const Tensor x = Tensor::zeros({1, inputs});
    const std::vector<int64_t> mine = priv_same_forms(net, layers.size() - 1, x, kBytes);
    test::check(mine == aux_lean_same(chain), what + ": the oracle's copies");
    test::check(mine == expected, what + ": the copies by hand");
    // beyond the memory every neuron is itself
    const std::vector<int64_t> none = priv_same_forms(net, layers.size() - 1, x, 1);
    for (std::size_t i = 0; i < none.size(); ++i) {
        test::check(none[i] == int64_t(i), what + ": no copy beyond the memory");
    }
}

/// Operands that read two layers, the halves by a gather each: the oracle's matrices beside each
/// other; and operands behind a product, whose own copies are no copies of its values.
void aux_check_graphs(oracle::Random &rnd) {
    const Activation kId = Activation::identity, kProduct = Activation::product;
    const Linear a = aux_dense(rnd.matrix(3, 2).take({0, 1, 1, 2}, 0), Tensor::zeros({4}));
    const Linear b = aux_dense(rnd.matrix(2, 2).take({0, 0, 1, 1}, 0), Tensor::ones({4}));
    const Linear left = aux_gather({0, 1, 2, 3, -1, -1, -1, -1}, 4);
    const Linear right = aux_gather({-1, -1, -1, -1, 0, 1, 2, 2}, 4);
    // the second layer reads the input, the operands both
    Layer second = b.layer, operands = right.layer;
    second.source = -1;
    operands.residuals.push_back({0, std::make_shared<const Layer>(left.layer)});
    const auto stack = [](const Tensor &S, const Tensor &T) { return Tensor::concat({S, T}, 0); };
    const Linear beside = aux_dense(Tensor::concat({left.W, right.W}, 1), left.b);
    aux_check_graph("two layers", {a.layer, second, operands}, {kId, kId, kProduct},
                    {aux_dense(stack(a.W, b.W), stack(a.b, b.b)), beside}, 2,
                    {0, 1, 1, 3, 4, 4, 6, 6});
    // the second layer turns the first one around: copies across the halves
    const Linear turn = aux_gather({3, 2, 1, 0}, 4);
    aux_check_graph("a layer and its gather", {a.layer, turn.layer, operands}, {kId, kId, kProduct},
                    {a, aux_dense(stack(Tensor::eye(4), turn.W), Tensor::zeros({8})), beside}, 2,
                    {0, 1, 1, 3, 3, 1, 1, 1});
    // the products x0 x1 and x0 x0: the first operands are the same, the products are not
    const Linear pairs = aux_gather({0, 0, 1, 0}, 2), read = aux_gather({0, 1, 0, 1}, 4);
    aux_check_graph("behind a product", {pairs.layer, read.layer}, {kProduct, kProduct}, {read}, 2,
                    {0, 1, 0, 1});
}


// The bounds --------------------------------------------------------------------------------------

/// The bounds of the layers' inputs of a ReLU layer and a product whose operands have copies; with
/// cut the record's bounds of the copies differ.
void aux_check_bounds(oracle::Random &rnd, int64_t steps, bool cut) {
    const int64_t n = 3, h = 5, q = 3;
    const Tensor W1 = rnd.matrix(h, n) * 0.6, b1 = rnd.point(h) * 0.3;
    // the operands 0 and 2 are the same, and 1, 3 and 4
    const std::vector<int64_t> rows{0, 1, 0, 1, 1, 2};
    const Tensor W2 = (rnd.matrix(3, h) * 0.6).take(rows, 0), b2 = rnd.point(3).take(rows, 0);
    const Tensor W3 = rnd.matrix(2, 2 * q), b3 = rnd.point(2);
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{W1, b1}, {W2, b2}, {W3, b3}},
                           {Activation::relu, Activation::product, Activation::identity});
    // the propagation with few errors: its bounds are looser than CROWN's
    const ZonoNet net(nn, kInf, 1, "singh", "length");
    const Tensor x = rnd.matrix(1, n) * 0.5, r = rnd.matrix(1, n).abs() * 0.8;
    const ZonoInput in = net.input_zonotope(x, r);
    ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    // a record that knows more of some copies than of others
    if (cut) {
        ZonoLayerRecord &rec = out.layers[1];
        const Tensor width = rec.u - rec.l;
        rec.l = rec.l + width.multiply(rnd.matrix(1, 2 * q).abs() * 0.4);
        rec.u = rec.u - width.multiply(rnd.matrix(1, 2 * q).abs() * 0.4);
    }
    const double start = 0.25, step = 0.25;
    const ZonoBounds mine =
        priv_crown_bounds(out, net, x, r, steps, step, kBytes, kInf, false, nullptr, true, start);
    // the oracle's layers: the ReLU's box, the operands' set and box
    const auto linear = [](const Tensor &W, const Tensor &b) {
        return Json::object().set("kind", "linear").set("W", aux_wire(W)).set("b", aux_wire(b));
    };
    const ZonoLayerRecord &one = out.layers[0], &two = out.layers[1];
    Json product = Json::object()
                       .set("kind", "product")
                       .set("l", aux_wire(two.l.squeeze(0)))
                       .set("u", aux_wire(two.u.squeeze(0)))
                       .set("Z", lean::Zonotope(two.c_in.matrix_transpose(),
                                                two.G_in.squeeze(0).matrix_transpose())
                                     .to_json())
                       .set("p", int64_t(60));
    // the radii of the operands' interval center
    if (two.dr_in.defined()) {
        product.set("dr", aux_wire(two.dr_in.squeeze(0)));
    }
    // the chain of the three layers
    Json layers = Json::array();
    layers.push(linear(W1, b1));
    layers.push(Json::object()
                    .set("kind", "relu")
                    .set("l", aux_wire(one.l.squeeze(0)))
                    .set("u", aux_wire(one.u.squeeze(0))));
    layers.push(linear(W2, b2));
    layers.push(product);
    layers.push(linear(W3, b3));
    // the box, the planes' start and Adam's constants
    const std::string dtype = lean::Tensor(W1).dtype();
    std::vector<lean::Operand> args{{"layers", lean::Wire(layers, dtype)},
                                    {"x", lean::Wire(aux_wire(x.squeeze(0)), dtype)},
                                    {"r", lean::Wire(aux_wire(r.squeeze(0)), dtype)},
                                    {"product_start", start}};
    if (steps > 0) {
        std::vector<double> p1, p2;
        for (int64_t t = 1; t <= steps; ++t) {
            p1.push_back(std::pow(0.9, double(t)));
            p2.push_back(std::pow(0.999, double(t)));
        }
        args.insert(args.end(), {{"steps", steps},
                                 {"step", step},
                                 {"beta1_pow", lean::Tensor(Tensor::from_data(p1, {steps, 1}))},
                                 {"beta2_pow", lean::Tensor(Tensor::from_data(p2, {steps, 1}))},
                                 {"adam_floor", numerics::kAdamEpsilon}});
    }
    // both layers' bounds, those of the operands closer than the record's
    const std::vector<lean::Reply> theirs =
        lean::ask("neuralNetwork.crownBounds", args).list("layers");
    test::check(theirs.size() == 2, "the bounds of the ReLU and of the product");
    for (std::size_t k = 0; k < theirs.size(); ++k) {
        const std::string at = std::to_string(steps) +
                               (cut ? " steps, cut, layer " : " steps, layer ") + std::to_string(k);
        const Tensor l = theirs[k].get<lean::Tensor>("l").gather().reshape(mine.l[k].shape());
        const Tensor u = theirs[k].get<lean::Tensor>("u").gather().reshape(mine.u[k].shape());
        oracle::check(at + ": l", mine.l[k] + 0.0, l + 0.0);
        oracle::check(at + ": u", mine.u[k] + 0.0, u + 0.0);
    }
    const Tensor closer = mine.l[1].greater(two.l) + mine.u[1].less(two.u);
    test::check(cut || closer.sum().item() > 0, "CROWN's bounds of the operands are closer");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.sameForms", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_known(rnd);
            aux_check_random(rnd);
            aux_check_graphs(rnd);
        }
    });
    oracle::run("neuralNetwork.crownBounds", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            for (const int64_t steps : {0, 0, 0, 3, 3}) {
                aux_check_bounds(rnd, steps, false);
                aux_check_bounds(rnd, steps, true);
            }
        }
    });
    return test::finish("the copies among a product's operands against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
