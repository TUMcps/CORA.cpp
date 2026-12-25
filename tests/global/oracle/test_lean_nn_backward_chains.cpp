// test_lean_nn_backward_chains - CROWN through chains of products and softmaxes against CORALean
//
// priv_backward_lower where a layer is no ReLU, bit for bit against CORALean's CROWN bounds of a
// chain with the bounds of the record. The bounds of the layers' inputs with steps
// (neuralNetwork.crownBounds): behind a product by its planes, whose mix and side take steps, or
// by its one slope, and behind a softmax by its upper line, whose outputs at the corner the next
// ReLU's slopes step by. The bounds of the output's rows (neuralNetwork.backwardBound) where a pass
// takes the lines that an earlier pass on other rows kept.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/backward_bounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kStep = 0.25;  ///< Adam's step
constexpr double kStart = 0.25; ///< the mix that the products' planes start at

/// A matrix on the wire; a vector as a column.
Json aux_wire(const Tensor &T) {
    return lean::Tensor(T.shape().size() == 1 ? T.expand_dims(-1) : T).to_json();
}


// A chain and its record --------------------------------------------------------------------------

/// A chain, its propagation over the interval (x, r) (1, n) and rows (R, m) on its output.
struct Case {
    std::vector<Layer> layers;
    std::vector<Activation> act;
    ZonoNet net;
    Tensor x, r, rows, others;
    ZonoPropagation out;
};

/// The record of the layers over a random interval.
Case aux_case(oracle::Random &rnd, const std::vector<Layer> &layers,
              const std::vector<Activation> &act, double radius) {
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    // few error slots: the propagation's bounds are looser than CROWN's
    Case c{layers, act, ZonoNet(nn, kInf, 1, "singh", "length"), {}, {}, {}, {}, {}};
    const int64_t n = layers.front().W.shape()[1], m = layers.back().W.shape()[0];
    c.x = rnd.matrix(1, n) * 0.5;
    c.r = rnd.matrix(1, n).abs() * radius;
    c.rows = rnd.matrix(4, m);
    c.others = rnd.matrix(3, m);
    const ZonoInput in = c.net.input_zonotope(c.x, c.r);
    c.out = c.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    return c;
}

/// Two products in a row, then two ReLUs: the first one's slopes take steps at the products'
/// outputs, when the second one's inputs are bounded.
Case aux_products(oracle::Random &rnd) {
    const std::vector<Layer> layers{{rnd.matrix(6, 3) * 0.6, rnd.point(6) * 0.3},
                                    {rnd.matrix(4, 6) * 0.6, rnd.point(4) * 0.3},
                                    {rnd.matrix(5, 4) * 0.6, rnd.point(5) * 0.1},
                                    {rnd.matrix(5, 5) * 0.6, rnd.point(5) * 0.1},
                                    {rnd.matrix(2, 5), rnd.point(2)}};
    return aux_case(rnd, layers,
                    {Activation::product, Activation::product, Activation::relu, Activation::relu,
                     Activation::identity},
                    0.8);
}

/// A ReLU, a softmax's exponentials and reciprocals, then two ReLUs: the first one's slopes take
/// steps at the softmax's outputs.
Case aux_softmax(oracle::Random &rnd) {
    const std::vector<Layer> layers{{rnd.matrix(5, 3) * 0.6, rnd.point(5) * 0.3},
                                    {rnd.matrix(4, 5) * 0.5, rnd.point(4) * 0.2},
                                    {rnd.matrix(3, 4).abs(), rnd.point(3).abs() + 0.5},
                                    {rnd.matrix(6, 3), rnd.point(6) * 0.1},
                                    {rnd.matrix(5, 6), rnd.point(5) * 0.1},
                                    {rnd.matrix(2, 5), rnd.point(2)}};
    return aux_case(rnd, layers,
                    {Activation::relu, Activation::exp, Activation::reciprocal, Activation::relu,
                     Activation::relu, Activation::identity},
                    0.8);
}


// The oracle's request ----------------------------------------------------------------------------

/// The oracle's layers at the record's bounds; with lse a softmax is one layer with the upper line,
/// else its exponentials and reciprocals are two.
Json aux_layers(const Case &c, bool lse) {
    const auto linear = [&](std::size_t k) {
        return Json::object()
            .set("kind", "linear")
            .set("W", aux_wire(c.layers[k].W))
            .set("b", aux_wire(c.layers[k].b));
    };
    Json layers = Json::array();
    for (std::size_t k = 0; k < c.layers.size(); ++k) {
        layers.push(linear(k));
        if (c.act[k] == Activation::identity) {
            continue;
        }
        const ZonoLayerRecord &rec = c.out.layers[k];
        Json layer = Json::object()
                         .set("l", aux_wire(rec.l.squeeze(0)))
                         .set("u", aux_wire(rec.u.squeeze(0)));
        // the depths of the roots, exp and log are unused at nearest
        if (c.act[k] == Activation::relu) {
            layer.set("kind", "relu");
        } else if (c.act[k] == Activation::reciprocal) {
            layer.set("kind", "reciprocal").set("p", int64_t(60));
        } else if (c.act[k] == Activation::product) {
            const lean::Zonotope Z(rec.c_in.matrix_transpose(),
                                   rec.G_in.squeeze(0).matrix_transpose());
            layer.set("kind", "product").set("Z", Z.to_json()).set("p", int64_t(60));
            if (rec.dr_in.defined()) {
                layer.set("dr", aux_wire(rec.dr_in.squeeze(0)));
            }
        } else {
            layer.set("kind", "exp").set("k", int64_t(30)).set("p", int64_t(60));
            if (lse) {
                // the sums are the next layer
                ++k;
                const ZonoLayerRecord &sums = c.out.layers[k];
                layer.set("kind", "softmax")
                    .set("W", aux_wire(c.layers[k].W))
                    .set("b", aux_wire(c.layers[k].b))
                    .set("sum_l", aux_wire(sums.l.squeeze(0)))
                    .set("sum_u", aux_wire(sums.u.squeeze(0)));
            }
        }
        layers.push(layer);
    }
    return layers;
}

/// The request over the case's interval: the layers, and Adam's constants for the steps.
std::vector<lean::Operand> aux_request(const Case &c, bool lse, int64_t steps) {
    const std::string dtype = lean::Tensor(c.x).dtype();
    std::vector<lean::Operand> args{{"layers", lean::Wire(aux_layers(c, lse), dtype)},
                                    {"x", lean::Wire(aux_wire(c.x.squeeze(0)), dtype)},
                                    {"r", lean::Wire(aux_wire(c.r.squeeze(0)), dtype)}};
    if (steps == 0) {
        return args;
    }
    // the powers of Adam's constants from the first on
    std::vector<double> p1, p2;
    for (int64_t t = 1; t <= steps; ++t) {
        p1.push_back(std::pow(0.9, double(t)));
        p2.push_back(std::pow(0.999, double(t)));
    }
    args.insert(args.end(), {{"steps", steps},
                             {"step", kStep},
                             {"beta1_pow", lean::Tensor(Tensor::from_data(p1, {steps, 1}))},
                             {"beta2_pow", lean::Tensor(Tensor::from_data(p2, {steps, 1}))},
                             {"adam_floor", numerics::kAdamEpsilon}});
    return args;
}


// The bounds of the layers' inputs ----------------------------------------------------------------

/// Every layer's bounds with steps on the slopes, and with `planes` on the products' planes; the
/// number of the last layer's that are closer than the record's.
double aux_check_layers(const std::string &what, const Case &c, int64_t steps, bool lse,
                        bool planes) {
    const ZonoBounds mine = priv_crown_bounds(c.out, c.net, c.x, c.r, steps, kStep,
                                              int64_t(1) << 30, kInf, lse, nullptr, planes, kStart);
    std::vector<lean::Operand> args = aux_request(c, lse, steps);
    if (planes) {
        args.push_back({"product_start", kStart});
    }
    const std::vector<lean::Reply> theirs =
        lean::ask("neuralNetwork.crownBounds", args).list("layers");
    test::check(theirs.size() + 1 == c.layers.size(), what + ": every activation has bounds");
    for (std::size_t k = 0; k < theirs.size(); ++k) {
        const std::string at =
            what + ", " + std::to_string(steps) + " steps, layer " + std::to_string(k);
        const Tensor l = theirs[k].get<lean::Tensor>("l").gather().reshape(mine.l[k].shape());
        const Tensor u = theirs[k].get<lean::Tensor>("u").gather().reshape(mine.u[k].shape());
        oracle::check(at + ": l", mine.l[k] + 0.0, l + 0.0);
        oracle::check(at + ": u", mine.u[k] + 0.0, u + 0.0);
    }
    const std::size_t last = theirs.size() - 1;
    const ZonoLayerRecord &rec = c.out.layers[last];
    return (mine.l[last].greater(rec.l) + mine.u[last].less(rec.u)).sum().item();
}


// The lines of an earlier pass --------------------------------------------------------------------

/// The bounds of the rows by a pass alone, by the first pass that keeps its lines, and by later
/// passes that take them, on other rows and on the same.
void aux_check_lines(const std::string &what, const Case &c, bool lse) {
    const auto theirs = [&](const Tensor &rows) {
        std::vector<lean::Operand> args = aux_request(c, lse, 0);
        args.push_back({"C", lean::Tensor(rows)});
        return lean::ask("neuralNetwork.backwardBound", args).get<lean::Tensor>("lower");
    };
    const lean::Tensor rows = theirs(c.rows), others = theirs(c.others);
    ZonoLineCache lines;
    ZonoBackward opt;
    opt.softmax_lse = lse;
    const auto check = [&](const std::string &pass, const Tensor &C, const lean::Tensor &lower) {
        const Tensor mine = priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, C, nullptr, &opt);
        oracle::check(what + ": " + pass, mine.reshape({C.shape()[0], 1}), lower);
    };
    check("a pass alone", c.rows, rows);
    opt.lines = &lines;
    check("the pass that keeps its lines", c.others, others);
    check("the lines kept, other rows", c.rows, rows);
    check("the lines kept, the same rows", c.others, others);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.crownBounds", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        // per kind of the chain's lines how many of the last ReLU's bounds got closer
        double planes = 0, slope = 0, upper = 0, two = 0;
        for (int trial = 0; trial < 3; ++trial) {
            for (const int64_t steps : {0, 4}) {
                const Case products = aux_products(rnd), softmax = aux_softmax(rnd);
                planes += aux_check_layers("the planes", products, steps, false, true);
                slope += aux_check_layers("the products' slope", products, steps, false, false);
                upper += aux_check_layers("the softmax's upper line", softmax, steps, true, false);
                two += aux_check_layers("the softmax's two lines", softmax, steps, false, false);
            }
        }
        test::check(planes > 0 && slope > 0, "CROWN's bounds behind the products are closer");
        test::check(upper > 0 && two > 0, "CROWN's bounds behind the softmax are closer");
    });
    oracle::run("neuralNetwork.backwardBound", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (int trial = 0; trial < 3; ++trial) {
            const Case products = aux_products(rnd), softmax = aux_softmax(rnd);
            aux_check_lines("the products' lines", products, false);
            aux_check_lines("the softmax's upper line", softmax, true);
            aux_check_lines("the softmax's two lines", softmax, false);
        }
    });
    return test::finish("CROWN through products and softmaxes against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
