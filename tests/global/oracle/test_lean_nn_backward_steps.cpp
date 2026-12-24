// test_lean_nn_backward_steps - the ascent of CROWN's slopes and its layer bounds, CORALean
//
// Bit for bit on lean, on ReLU chains at the propagation's records: priv_backward_alpha and each
// step of priv_adam_slopes on the gradient of priv_backward_lower against neuralNetwork.
// backwardBound with `steps`; priv_crown_bounds against neuralNetwork.crownBounds, also from bounds
// that do not hold, whose intersection with CROWN's is empty. The gradient in a node's multipliers
// is the split neuron's input at the corner: the oracle's gradient in the slope of a copy of that
// neuron that is off at the start and that an output of its own reads. The gradient in the side of
// a product's planes is the difference of the oracle's planes at both ends of the side.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/slope_steps
// ORACLE: coracpp/neuralNetwork/backward_bounds
// ORACLE: coracpp/neuralNetwork/crown_bounds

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
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kStep = 0.25;

/// The value with -0 as 0.
Tensor aux_zero(const Tensor &x) { return x + 0.0; }


// The oracle's passes -----------------------------------------------------------------------------

/// A linear layer of the pass, and the bounds (n) of the ReLU after it (undefined: none).
struct Dense {
    Tensor W, b, l, u;
};

/// A matrix on the wire; a vector as a column.
Json aux_wire(const Tensor &T) {
    return lean::Tensor(T.shape().size() == 1 ? T.expand_dims(-1) : T).to_json();
}

/// The request over the interval (x, r) (n): the layers, and Adam's constants for the steps.
std::vector<lean::Operand> aux_request(const std::vector<Dense> &chain, const Tensor &x,
                                       const Tensor &r, int64_t steps) {
    const std::string dtype = lean::Tensor(chain[0].W).dtype();
    Json layers = Json::array();
    for (const Dense &d : chain) {
        layers.push(
            Json::object().set("kind", "linear").set("W", aux_wire(d.W)).set("b", aux_wire(d.b)));
        if (d.l.defined()) {
            layers.push(
                Json::object().set("kind", "relu").set("l", aux_wire(d.l)).set("u", aux_wire(d.u)));
        }
    }
    // the powers of Adam's constants from the first on
    std::vector<double> p1, p2;
    for (int64_t t = 1; t <= steps; ++t) {
        p1.push_back(std::pow(0.9, double(t)));
        p2.push_back(std::pow(0.999, double(t)));
    }
    std::vector<lean::Operand> args{{"layers", lean::Wire(layers, dtype)},
                                    {"x", lean::Wire(aux_wire(x), dtype)},
                                    {"r", lean::Wire(aux_wire(r), dtype)}};
    if (steps > 0) {
        args.insert(args.end(), {{"steps", steps},
                                 {"step", kStep},
                                 {"beta1_pow", lean::Tensor(Tensor::from_data(p1, {steps, 1}))},
                                 {"beta2_pow", lean::Tensor(Tensor::from_data(p2, {steps, 1}))},
                                 {"adam_floor", numerics::kAdamEpsilon}});
    }
    return args;
}

/// A step of the oracle's ascent for one row: the gradient that it takes, the slopes after it (a
/// vector per ReLU layer each) and the bound there.
struct Step {
    std::vector<Tensor> gradient, slopes;
    double lower = 0;
};

/// neuralNetwork.backwardBound with steps: the best bounds of the rows C (R, m), and each row's
/// steps.
std::pair<Tensor, std::vector<std::vector<Step>>> aux_lean_steps(const std::vector<Dense> &chain,
                                                                 const Tensor &x, const Tensor &r,
                                                                 const Tensor &C, int64_t steps) {
    std::vector<lean::Operand> args = aux_request(chain, x, r, steps);
    args.push_back({"C", lean::Tensor(C)});
    const lean::Reply reply = lean::ask("neuralNetwork.backwardBound", args);
    const auto columns = [](const lean::Reply &at, const char *key) {
        std::vector<Tensor> out;
        for (const lean::Tensor &t : at.get<std::vector<lean::Tensor>>(key)) {
            out.push_back(t.gather().squeeze(-1));
        }
        return out;
    };
    // per row the list of its steps
    std::vector<std::vector<Step>> rows;
    const std::string dtype = lean::Tensor(C).dtype();
    for (const Json &row : reply.get<Json>("steps").items) {
        rows.emplace_back();
        for (const Json &step : row.items) {
            const lean::Reply at(dtype, step);
            rows.back().push_back(
                {columns(at, "gradient"), columns(at, "slopes"), at.get<double>("lower")});
        }
    }
    return {reply.get<lean::Tensor>("lower").gather().squeeze(-1), rows};
}


// One propagation ---------------------------------------------------------------------------------

/// A random ReLU chain, its propagation over the interval (x, r) (1, n) and its rows (R, m).
struct Case {
    std::vector<Dense> chain; ///< with the record's bounds
    ZonoNet net;
    Tensor x, r, rows;
    ZonoPropagation out;
};

/// The chain of the sizes, a ReLU after all but the last layer.
Case aux_case(oracle::Random &rnd, const std::vector<int64_t> &sizes, double radius) {
    std::vector<Layer> layers;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back({rnd.matrix(sizes[k + 1], sizes[k]) * 0.6, rnd.point(sizes[k + 1]) * 0.3});
    }
    std::vector<Activation> act(layers.size(), Activation::relu);
    act.back() = Activation::identity;
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    Case c{{}, ZonoNet(nn, kInf, kInf, "singh", "length"), {}, {}, {}, {}};
    c.x = rnd.matrix(1, sizes[0]) * 0.5;
    c.r = rnd.matrix(1, sizes[0]).abs() * radius;
    c.rows = rnd.matrix(3, sizes.back());
    // the recorded bounds of each ReLU
    const ZonoInput in = c.net.input_zonotope(c.x, c.r);
    c.out = c.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    for (std::size_t k = 0; k < layers.size(); ++k) {
        c.chain.push_back({layers[k].W, layers[k].b, {}, {}});
        if (k + 1 < layers.size()) {
            c.chain.back().l = c.out.layers[k].l.squeeze(0);
            c.chain.back().u = c.out.layers[k].u.squeeze(0);
        }
    }
    return c;
}


// The steps on the slopes -------------------------------------------------------------------------

/// The ascent as a whole, then its steps: the gradient of each pass, the slopes after it and the
/// bound there.
void aux_check_steps(const std::string &what, const Case &c, int64_t steps) {
    const std::size_t L = c.chain.size() - 1;
    const int64_t R = c.rows.shape()[0];
    const auto [lower, lean] =
        aux_lean_steps(c.chain, c.x.squeeze(0), c.r.squeeze(0), c.rows, steps);
    const Tensor mine = priv_backward_alpha(c.out, c.net, Tensor(), c.x, c.r, c.rows, steps, kStep);
    oracle::check(what + ": the ascent's bounds", mine.squeeze(0), lower);
    // the start: a slope of 1 where u > -l, per row
    std::vector<Tensor> alpha(L), m1(L), m2(L), g;
    for (std::size_t k = 0; k < L; ++k) {
        const Tensor start = c.out.layers[k].u.greater(c.out.layers[k].l.negative()) + 0.0;
        alpha[k] = start.expand_dims(1).broadcast_to({1, R, start.shape()[1]}) + 0.0;
    }
    ZonoBackward opt;
    opt.row_alpha = &alpha;
    const auto pass = [&](std::vector<Tensor> *gradient) {
        opt.g_alpha = gradient;
        return priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt);
    };
    // step by step, every row's part of the tensors against the oracle's
    for (int64_t t = 1; t <= steps; ++t) {
        pass(&g);
        priv_adam_slopes(alpha, m1, m2, g, t, kStep);
        const Tensor bound = pass(nullptr);
        for (int64_t i = 0; i < R; ++i) {
            const Step &at = lean[std::size_t(i)][std::size_t(t - 1)];
            const std::string name =
                what + ", row " + std::to_string(i) + ", step " + std::to_string(t);
            for (std::size_t k = 0; k < L; ++k) {
                const auto row = [&](const Tensor &T) { return T.squeeze(0).slice(0, i, i + 1); };
                // off the crossing neurons a slope is not read
                const Tensor cross = priv_crossing(c.out.layers[k].l, c.out.layers[k].u);
                oracle::check(name + ": the gradient", aux_zero(row(g[k])),
                              aux_zero(at.gradient[k].expand_dims(0)));
                oracle::check(name + ": the slopes", row(alpha[k]).multiply(cross),
                              at.slopes[k].expand_dims(0).multiply(cross));
            }
            oracle::check(name + ": the bound", bound.slice(1, i, i + 1).item(), at.lower);
        }
    }
}


// The gradients of a node and of a product --------------------------------------------------------

/// The gradient in the multipliers of a node's splits at 0: sigma times the split neuron's input at
/// the row's corner. In the oracle each split neuron has a copy whose lower slope starts at 0, so
/// it changes nothing, read with the weight 1 by an output of its own.
void aux_check_multipliers(const std::string &what, const Case &c, std::size_t layer) {
    const std::size_t L = c.chain.size() - 1;
    const ZonoLayerRecord &rec = c.out.layers[layer];
    const int64_t n = rec.l.shape()[1], R = c.rows.shape()[0];
    // the crossing neurons split, each other one to the other side
    std::vector<double> sides = priv_crossing(rec.l, rec.u).multiply(rec.l.ones_like()).data();
    double turn = 1;
    for (double &s : sides) {
        s *= turn;
        turn = s == 0 ? turn : -turn;
    }
    std::vector<Tensor> sign(L + 1), beta(L + 1), g_beta;
    sign[layer] = Tensor::from_data(sides, {1, n});
    beta[layer] = Tensor::zeros({1, R, n});
    ZonoBackward opt;
    opt.split_sign = &sign;
    opt.beta = &beta;
    opt.g_beta = &g_beta;
    priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt);
    // the oracle's chain: the split neurons' boxes on their sides, the copies' off at the start
    std::vector<Dense> chain = c.chain;
    Dense &at = chain[layer];
    const Tensor s = sign[layer].squeeze(0), zero = at.l.zeros_like();
    const Tensor l = Tensor::where(s.less(zero), zero, at.l);
    const Tensor u = Tensor::where(s.greater(zero), zero, at.u);
    at.W = Tensor::concat({at.W, at.W}, 0);
    at.b = Tensor::concat({at.b, at.b}, 0);
    at.l = Tensor::concat({l, zero - 2.0}, 0);
    at.u = Tensor::concat({u, zero + 1.0}, 0);
    // one neuron per later layer, always on, passes the copies' sum
    int64_t extra = n;
    for (std::size_t k = layer + 1; k <= L; ++k) {
        Dense &d = chain[k];
        const int64_t rows = d.W.shape()[0], cols = d.W.shape()[1];
        d.W = Tensor::concat(
            {Tensor::concat({d.W, Tensor::zeros({rows, extra})}, 1),
             Tensor::concat({Tensor::zeros({1, cols}), Tensor::ones({1, extra})}, 1)},
            0);
        d.b = Tensor::concat({d.b, Tensor::zeros({1})}, 0);
        if (d.l.defined()) {
            d.l = Tensor::concat({d.l, Tensor::zeros({1})}, 0);
            d.u = Tensor::concat({d.u, Tensor::ones({1})}, 0);
        }
        extra = 1;
    }
    const Tensor C = Tensor::concat({c.rows, Tensor::ones({R, 1})}, 1);
    const auto steps = aux_lean_steps(chain, c.x.squeeze(0), c.r.squeeze(0), C, 1).second;
    for (int64_t i = 0; i < R; ++i) {
        const Tensor input = steps[std::size_t(i)][0].gradient[layer].slice(0, n, 2 * n);
        const Tensor mine = g_beta[layer].squeeze(0).slice(0, i, i + 1).squeeze(0);
        oracle::check(what + ": the multipliers' gradient, row " + std::to_string(i),
                      aux_zero(mine), aux_zero(input.multiply(s)));
    }
}

/// The gradient in the side of the products' planes at a point z: the row's coefficient times
/// the mix times the two planes' difference there, each plane the oracle's at one end of the side.
/// Numbers of few digits, so that the planes at z are exact.
void aux_check_side(oracle::Random &rnd) {
    const int64_t n = 4;
    const auto eighths = [&](int64_t rows, int64_t cols, double low, double high) {
        std::vector<double> v(std::size_t(rows * cols));
        for (double &x : v) {
            x = std::floor(rnd.uniform(8 * low, 8 * high)) / 8;
        }
        return Tensor::from_data(v, {rows, cols});
    };
    const Tensor eye = Tensor::eye(2 * n), zero = Tensor::zeros({2 * n});
    // a product's outputs: n products, then n zeros
    const Tensor read = Tensor::concat({Tensor::eye(n), Tensor::zeros({n, n})}, 1);
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{eye, zero}, {read, Tensor::zeros({n})}},
                           {Activation::product, Activation::identity});
    const ZonoNet net(nn, kInf, kInf, "singh", "length");
    const Tensor x = eighths(1, 2 * n, -1, 1), r = eighths(1, 2 * n, 1, 2);
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    // the bound at a point z alone, off the center, where both planes are equal
    const Tensor z = x + r.multiply(eighths(1, 2 * n, 0.125, 0.875));
    const Tensor rows = Tensor::concat({Tensor::eye(n), Tensor::eye(n) * -1.0}, 0);
    std::vector<Tensor> mix{eighths(2 * n, n, 0.25, 0.75).expand_dims(0), Tensor()};
    std::vector<Tensor> side{mix[0] * 0.0 + 0.5, Tensor()}, g_side;
    ZonoBackward opt;
    opt.product_mix = &mix;
    opt.product_side = &side;
    opt.g_product_side = &g_side;
    priv_backward_lower(out, net, Tensor(), z, r * 0.0, rows, nullptr, &opt);
    // the oracle's planes at the mix 1: the side 1 and the side 0
    const auto column = [](const Tensor &t) { return t.reshape({t.numel(), 1}); };
    const Tensor G = in.G.squeeze(0).matrix_transpose(), c = column(x), ones = Tensor::ones({n, 1});
    const Tensor a = column(z).slice(0, 0, n), b = column(z).slice(0, n, 2 * n);
    for (const bool up : {false, true}) {
        const auto plane = [&](double at) {
            const lean::NnPlanes P = lean::product_planes(c, G, c * 0.0, c - column(r),
                                                          c + column(r), ones, ones * at, up);
            return P.slope_a.gather().multiply(a) + P.slope_b.gather().multiply(b) +
                   P.offset.gather();
        };
        // McCormick's planes at z are multiples of 1 / 512, those of the oracle some ulps outside
        std::vector<double> gap = (plane(1.0) - plane(0.0)).multiply(ones * (up ? -1 : 1)).data();
        for (double &v : gap) {
            v = std::round(v * 512) / 512;
            test::check(v != 0, "the side's planes differ at z");
        }
        // row i of its sign reads product i alone
        const Tensor mine = g_side[0].squeeze(0).slice(0, up ? n : 0, up ? 2 * n : n);
        const Tensor weight = mix[0].squeeze(0).slice(0, up ? n : 0, up ? 2 * n : n);
        oracle::check(
            "the side's gradient", aux_zero(mine),
            aux_zero(Tensor::eye(n).multiply(weight).multiply(Tensor::from_data(gap, {n, 1}))));
    }
}


// The bounds of the layers' inputs ----------------------------------------------------------------

/// CROWN's bounds of every ReLU layer from the record's; the counts of the neurons whose bounds got
/// closer, and of the crossing ones that kept the record's.
std::pair<double, double> aux_check_layers(const std::string &what, const Case &c, int64_t steps) {
    const ZonoBounds mine =
        priv_crown_bounds(c.out, c.net, c.x, c.r, steps, kStep, int64_t(1) << 30);
    const lean::Reply reply = lean::ask(
        "neuralNetwork.crownBounds", aux_request(c.chain, c.x.squeeze(0), c.r.squeeze(0), steps));
    double closer = 0, kept = 0;
    std::size_t k = 0;
    for (const lean::Reply &layer : reply.list("layers")) {
        const std::string at =
            what + ", " + std::to_string(steps) + " steps, layer " + std::to_string(k);
        const Tensor l = layer.get<lean::Tensor>("l").gather().reshape(mine.l[k].shape());
        const Tensor u = layer.get<lean::Tensor>("u").gather().reshape(mine.u[k].shape());
        oracle::check(at + ": l", aux_zero(mine.l[k]), aux_zero(l));
        oracle::check(at + ": u", aux_zero(mine.u[k]), aux_zero(u));
        // whether the record's bounds changed
        const ZonoLayerRecord &rec = c.out.layers[k];
        const Tensor moved = l.greater(rec.l).maximum(u.less(rec.u)) + 0.0;
        closer += moved.sum().item();
        kept += priv_crossing(rec.l, rec.u).multiply(1.0 - moved).sum().item();
        ++k;
    }
    test::check(k + 1 == c.chain.size(), what + ": every ReLU layer has bounds");
    return {closer, kept};
}

/// The bounds from a propagation's record, and from a record whose second layer's bounds are
/// moved: where CROWN's bounds do not meet them, the record's stay.
void aux_check_crown_bounds(oracle::Random &rnd) {
    double closer = 0, kept = 0;
    for (const int64_t steps : {0, 3}) {
        for (int trial = 0; trial < 3; ++trial) {
            Case c = aux_case(rnd, {3, 6, 5, 4, 2}, 0.5);
            closer += aux_check_layers("the record's bounds", c, steps).first;
            // small intervals about 0, which CROWN's true bounds need not meet
            ZonoLayerRecord &rec = c.out.layers[1];
            rec.l = rec.l.zeros_like() - 1e-3;
            rec.u = rec.u.zeros_like() + 1e-3;
            c.chain[1].l = rec.l.squeeze(0);
            c.chain[1].u = rec.u.squeeze(0);
            c.r = c.r * 1e-3;
            kept += aux_check_layers("bounds that do not hold", c, steps).second;
        }
    }
    test::check(closer > 0, "CROWN's bounds are closer somewhere");
    test::check(kept > 0, "an empty intersection keeps the record's bounds");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.backwardBound", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (int trial = 0; trial < 3; ++trial) {
            const Case two = aux_case(rnd, {3, 5, 2}, 0.8),
                       four = aux_case(rnd, {4, 7, 6, 5, 3}, 0.5);
            aux_check_steps("two layers", two, 6);
            aux_check_steps("four layers", four, 4);
            // a node that splits the last, the middle and the first ReLU layer
            aux_check_multipliers("two layers", two, 0);
            for (std::size_t layer = 0; layer < 3; ++layer) {
                aux_check_multipliers("four layers, layer " + std::to_string(layer), four, layer);
            }
        }
    });
    oracle::run("nnLayer.productPlanes", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_side(rnd);
        }
    });
    oracle::run("neuralNetwork.crownBounds", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_crown_bounds(rnd);
        }
    });
    return test::finish("the ascent of CROWN's slopes against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
