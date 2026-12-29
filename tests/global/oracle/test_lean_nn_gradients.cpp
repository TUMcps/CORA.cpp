// test_lean_nn_gradients - the gradients of the recorded zonotope propagation against CORALean
//
// Bit for bit on lean: priv_alpha_gradients against neuralNetwork.slopeGradient on ReLU chains and
// graphs, every error a generator, with the recorded bounds of the activations' inputs;
// priv_frad_gradients and the biases' gradient of priv_backprop_set against
// neuralNetwork.backpropZonotopeBatch at the same seeds; the points of ZonoNet::evaluate against
// neuralNetwork.evaluatePoint. What CORA.cpp has and the oracle has not is compared through a
// network of the oracle that is the same function: radii in the interval center as generators
// (weights of one sign per layer), given bounds as an affine neuron with an error of its own, and
// the chord as a slope that moves with the bounds. Those cases take numbers of few digits, so that
// both sides compute exactly and the order of a sum does not matter. The lines of other
// activations: held ones as a linear layer of the oracle, the square's by the chain rule through
// nnLayer.lineJacobian, on numbers of few digits as well.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/zonotope_gradients

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_graph_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr Activation kRelu = Activation::relu, kId = Activation::identity;

/// The value with -0 as 0: a sum of zero products has the sign of its order.
Tensor aux_zero(const Tensor &x) { return x + 0.0; }

/// Eighths in [low / 8, high / 8] without 0, all of one sign for low > 0: exact in every product.
Tensor aux_eighths(oracle::Random &rnd, const std::vector<int64_t> &shape, int low, int high) {
    int64_t n = 1;
    for (const int64_t s : shape) {
        n *= s;
    }
    std::vector<double> v(static_cast<std::size_t>(n));
    for (double &x : v) {
        const double k = std::floor(rnd.uniform(low, high + 1));
        x = (k == 0 ? 1.0 : k) / 8;
    }
    return Tensor::from_data(v, shape);
}


// The oracle's gradients --------------------------------------------------------------------------

/// What the oracle gives of the slopes: the output's center (m) and generators (q, m), and each
/// ReLU layer's gradient (n).
struct SlopeGradient {
    Tensor c, G;
    std::vector<Tensor> gradient;
};

/// A vector (n) as a column (n, 1).
Tensor aux_column(const Tensor &v) { return v.expand_dims(-1); }

/// A matrix on the wire; a vector as a column.
Json aux_wire(const Tensor &T) {
    return lean::Tensor(T.shape().size() == 1 ? T.expand_dims(-1) : T).to_json();
}

/// neuralNetwork.slopeGradient over the interval (x, r) (n) at a slope vector per ReLU layer, from
/// the derivatives gc (m) and g_gens (q, m) in the output's center and generators: its boxes, for
/// which there is a theorem.
SlopeGradient aux_lean_gradient(const NeuralNetwork &nn, const Tensor &x, const Tensor &r,
                                const std::vector<Tensor> &slopes, const Tensor &gc,
                                const Tensor &g_gens) {
    // the network as verifyZonotack reads it, each map as its matrix
    Json layers = Json::array(), lines = Json::array();
    for (const lean::NnGraphLayer &g : aux_graph(nn, std::vector<bool>(nn.pairs().layers.size()))) {
        Json layer = Json::object();
        layer.set("W", aux_wire(g.W)).set("b", aux_wire(g.b)).set("activation", g.activation);
        Json residuals = Json::array();
        for (const lean::NnGraphResidual &res : g.residuals) {
            residuals.push(
                Json::object().set("source", Json(res.source)).set("R", aux_wire(res.R)));
        }
        if (!g.residuals.empty()) {
            layer.set("residuals", residuals);
        }
        layers.push(std::move(layer));
    }
    for (const Tensor &a : slopes) {
        lines.push(aux_wire(a));
    }
    // the request, and the output's set beside the gradients
    const std::string dtype = lean::Tensor(g_gens).dtype();
    const lean::Reply reply =
        lean::ask("neuralNetwork.slopeGradient", {{"layers", lean::Wire(layers, dtype)},
                                                  {"x", lean::Wire(aux_wire(x), dtype)},
                                                  {"r", lean::Wire(aux_wire(r), dtype)},
                                                  {"slopes", lean::Wire(lines, dtype)},
                                                  {"gc", lean::Wire(aux_wire(gc), dtype)},
                                                  {"gG", lean::Tensor(g_gens.matrix_transpose())},
                                                  {"box", true}});
    const lean::Reply Z = reply.member("Z");
    SlopeGradient out{Z.get<lean::Tensor>("c").gather().squeeze(-1),
                      Z.get<lean::Tensor>("G").gather().matrix_transpose(),
                      {}};
    // the boxes that hold the real gradient, points at nearest
    for (const Json &g : reply.get<Json>("gradient").items) {
        const lean::Reply box(dtype, Json::object().set("I", g));
        const auto [lo, hi] = box.get<lean::Interval>("I").gather();
        oracle::check("the gradient's box is a point", aux_zero(lo), aux_zero(hi));
        out.gradient.push_back(lo);
    }
    return out;
}


// The slopes' gradient ----------------------------------------------------------------------------

/// One propagation of CORA.cpp at given slopes: the net, its input set and its output.
struct Run {
    ZonoNet net;
    ZonoInput in;
    std::vector<Tensor> alpha; ///< per layer (1, n), undefined without a ReLU
    ZonoPropagation out;
};

/// The propagation over the interval (x, r) (n) with the limits on generators and error slots.
Run aux_run(const NeuralNetwork &nn, const Tensor &x, const Tensor &r,
            const std::vector<Tensor> &slopes, double gens, double errors,
            const ZonoBounds *bounds = nullptr) {
    Run run{ZonoNet(nn, gens, errors, "singh", "length"), {}, {}, {}};
    std::size_t next = 0;
    for (const Activation a : run.net.activations) {
        run.alpha.push_back(a == kRelu ? slopes[next++] : Tensor());
        if (run.alpha.back().defined()) {
            run.alpha.back() = run.alpha.back().expand_dims(0);
        }
    }
    run.net.record_bounds = true;
    run.in = run.net.input_zonotope(x.expand_dims(0), r.expand_dims(0));
    run.out =
        run.net.forward(run.in.c, run.in.dr, run.in.G, Tensor(), nullptr, true, &run.alpha, bounds);
    return run;
}

/// The gradients of a run from the seeds (gc (m), g_gens (q, m), gdr (m) or undefined), one per
/// ReLU.
std::vector<Tensor> aux_gradients(const Run &run, const Tensor &gc, const Tensor &g_gens,
                                  const Tensor &gdr) {
    std::vector<Tensor> g;
    for (const Tensor &t : priv_alpha_gradients(run.out, run.net, Tensor(), run.alpha,
                                                gc.expand_dims(0), g_gens.expand_dims(0),
                                                gdr.defined() ? gdr.expand_dims(0) : Tensor())) {
        if (t.defined()) {
            g.push_back(t.squeeze(0));
        }
    }
    return g;
}

/// Every layer's gradient of CORA.cpp against the oracle's; a run without a crossing neuron says
/// nothing, so some entry is not 0.
void aux_check_gradients(const std::string &what, const std::vector<Tensor> &mine,
                         const std::vector<Tensor> &theirs) {
    test::check(mine.size() == theirs.size(), what + ": a gradient per ReLU layer");
    double size = 0;
    for (std::size_t k = 0; k < mine.size() && k < theirs.size(); ++k) {
        oracle::check(what + " in the slopes of ReLU layer " + std::to_string(k), aux_zero(mine[k]),
                      aux_zero(theirs[k]));
        size += theirs[k].abs().sum().item();
    }
    test::check(size > 0, what + ": a gradient other than 0");
}

/// The recorded bounds of the activations' inputs of a chain: those of the oracle's set where the
/// network ends before the activation.
void aux_check_record(const std::string &what, const NeuralNetwork &nn, const Run &run,
                      const Tensor &x, const Tensor &r, const std::vector<Tensor> &slopes) {
    const std::vector<Layer> &layers = nn.pairs().layers;
    for (std::size_t k = 0; k + 1 < layers.size(); ++k) {
        std::vector<Activation> act(k + 1, kRelu);
        act.back() = kId;
        const auto end = std::ptrdiff_t(k);
        const NeuralNetwork before(cora::nn::detail::Pairs{},
                                   {layers.begin(), layers.begin() + end + 1}, act);
        const int64_t m = before.output_dim();
        // the generators there: the inputs' and an error per neuron before
        int64_t q = before.input_dim();
        for (std::size_t j = 0; j < k; ++j) {
            q += layers[j].outputs();
        }
        const SlopeGradient lean =
            aux_lean_gradient(before, x, r, {slopes.begin(), slopes.begin() + end},
                              Tensor::ones({m}), Tensor::zeros({q, m}));
        const Tensor reach = lean.G.abs().sum(0);
        const std::string at = what + ": the bounds of layer " + std::to_string(k);
        oracle::check(at + ", lower", run.out.bounds.l[k].squeeze(0), lean.c - reach);
        oracle::check(at + ", upper", run.out.bounds.u[k].squeeze(0), lean.c + reach);
    }
}

/// Chains and graphs of random weights, every error a generator: the output set and the gradient.
void aux_check_slopes(oracle::Random &rnd, const std::vector<int64_t> &sizes, bool graph) {
    std::vector<Layer> layers;
    std::vector<Tensor> slopes;
    int64_t q = sizes[0];
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back({rnd.matrix(sizes[k + 1], sizes[k]) * 0.6, rnd.point(sizes[k + 1]) * 0.3});
        if (k + 2 < sizes.size()) {
            slopes.push_back(rnd.box(sizes[k + 1]).sup() * 0.0 + 0.5);
            slopes.back() =
                slopes.back() + rnd.point(sizes[k + 1]).minimum(1.5).maximum(-1.5) * 0.3;
            q += sizes[k + 1];
        }
    }
    if (graph) {
        layers.back().residuals = {
            {0, std::make_shared<Layer>(
                    Layer{rnd.matrix(sizes.back(), sizes[1]), Tensor::zeros({sizes.back()})})}};
    }
    std::vector<Activation> act(layers.size(), kRelu);
    act.back() = kId;
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    // the interval, the seeds, both sides
    const Tensor x = rnd.point(sizes[0]) * 0.25, r = rnd.point(sizes[0]).abs() * 0.5 + 0.25;
    const Tensor gc = rnd.point(sizes.back()), g_gens = rnd.matrix(q, sizes.back());
    const Run run = aux_run(nn, x, r, slopes, kInf, kInf);
    const SlopeGradient lean = aux_lean_gradient(nn, x, r, slopes, gc, g_gens);
    const std::string what =
        std::string(graph ? "graph" : "chain") + " of " + std::to_string(layers.size()) + " layers";
    oracle::check(what + ": the center", aux_zero(run.out.c.squeeze(0)), aux_zero(lean.c));
    oracle::check(what + ": the generators", aux_zero(run.out.G.squeeze(0)), aux_zero(lean.G));
    aux_check_gradients(what, aux_gradients(run, gc, g_gens, Tensor()), lean.gradient);
    if (!graph) {
        aux_check_record(what, nn, run, x, r, slopes);
    }
}


// Radii in the interval center --------------------------------------------------------------------

/// Three layers whose weights have one sign each, the third reading the first too (kind 1) or the
/// second a convolution (kind 2).
NeuralNetwork aux_signed_net(oracle::Random &rnd, int kind) {
    Layer first{aux_eighths(rnd, {4, 3}, 1, 8), aux_eighths(rnd, {4}, -4, 4)};
    Layer second{aux_eighths(rnd, {4, 4}, -8, -1), aux_eighths(rnd, {4}, 1, 24)};
    Layer third{aux_eighths(rnd, {2, 4}, 1, 8), aux_eighths(rnd, {2}, -8, 8)};
    if (kind == 1) {
        // the input reaches the third layer with the sign that it has through the first two
        second.residuals = {{-1, std::make_shared<Layer>(
                                     Layer{aux_eighths(rnd, {4, 3}, -8, -1), Tensor::zeros({4})})}};
        third.residuals = {{0, std::make_shared<Layer>(
                                   Layer{aux_eighths(rnd, {2, 4}, -8, -1), Tensor::zeros({2})})}};
    } else if (kind == 2) {
        second = Conv2d(aux_eighths(rnd, {1, 1, 2, 2}, -8, -1), aux_eighths(rnd, {4}, 4, 12),
                        {1, 2, 2}, {{1, 1}, {1, 1}, {1, 1, 0, 0}});
    }
    return {cora::nn::detail::Pairs{}, {first, second, third}, {kRelu, kRelu, kId}};
}

/// A run with radii in its interval center against the oracle's generators for the same radii: a
/// generator g of one source adds |g| to the radii, and its derivative is the radii's times its
/// sign, as every layer keeps the signs of the set's entries together.
void aux_check_radii(oracle::Random &rnd, int kind, double gens, double errors) {
    const NeuralNetwork nn = aux_signed_net(rnd, kind);
    const Tensor x = aux_eighths(rnd, {3}, -8, 8), r = aux_eighths(rnd, {3}, 2, 8);
    const std::vector<Tensor> slopes{aux_eighths(rnd, {4}, 1, 7), aux_eighths(rnd, {4}, 1, 7)};
    const Run run = aux_run(nn, x, r, slopes, gens, errors);
    const std::string what = "radii, net " + std::to_string(kind) + ", " + std::to_string(gens) +
                             " generators, " + std::to_string(errors) + " errors";
    test::check(run.out.dr.defined(), what + ": an interval center");
    // the place of each of CORA.cpp's generators among the oracle's: 3 inputs, 4 and 4 neurons
    std::vector<int64_t> place;
    for (const double d : run.in.dims.data()) {
        place.push_back(int64_t(d));
    }
    int64_t start = 3;
    for (const ZonoLayerRecord &rec : run.out.layers) {
        if (rec.slot_neurons.defined()) {
            for (const double i : rec.slot_neurons.data()) {
                place.push_back(start + int64_t(i));
            }
        }
        start += 4;
    }
    // the seeds: per generator of CORA.cpp's its own, of the radii one, times the sign elsewhere
    const Tensor gc = aux_eighths(rnd, {2}, -8, 8), gdr = aux_eighths(rnd, {2}, -8, 8);
    const Tensor g_gens = aux_eighths(rnd, {int64_t(place.size()), 2}, -8, 8);
    const Tensor zeros = Tensor::zeros({start, 2});
    const Tensor G = aux_lean_gradient(nn, x, r, slopes, gc, zeros).G;
    std::vector<double> seed = G.sign().multiply(gdr.expand_dims(0)).data();
    const std::vector<double> own = g_gens.data();
    for (std::size_t g = 0; g < place.size(); ++g) {
        for (std::size_t j = 0; j < 2; ++j) {
            seed[std::size_t(place[g]) * 2 + j] = own[g * 2 + j];
        }
    }
    const SlopeGradient lean =
        aux_lean_gradient(nn, x, r, slopes, gc, Tensor::from_data(seed, {start, 2}));
    // the radii are those of the generators that CORA.cpp has not
    const Tensor all = G.abs().sum(0), kept = run.out.G.squeeze(0).abs().sum(0);
    oracle::check(what + ": the radii", run.out.dr.squeeze(0), all - kept);
    aux_check_gradients(what, aux_gradients(run, gc, g_gens, gdr), lean.gradient);
}


// Given bounds, and the chord ---------------------------------------------------------------------

/// Given bounds that replaced the zonotope's do not move with the slopes before them: the second
/// layer's neurons are then a z + h / 2 with an error of h / 2, in the oracle a neuron above 0 on
/// a z + h / 2 + 64 + e with an input e of radius h / 2.
void aux_check_given_bounds(oracle::Random &rnd) {
    const int64_t n = 2, m = 3;
    const Tensor W1 = aux_eighths(rnd, {m, n}, -8, 8), b1 = aux_eighths(rnd, {m}, -2, 2);
    const Tensor W2 = aux_eighths(rnd, {n, m}, -8, 8);
    const Tensor W3 = aux_eighths(rnd, {2, n}, -8, 8), b3 = aux_eighths(rnd, {2}, -8, 8);
    const std::vector<Activation> act{kRelu, kRelu, kId};
    const Tensor x = aux_eighths(rnd, {n}, -2, 2), r = Tensor::ones({n});
    const Tensor a1 = aux_eighths(rnd, {m}, 1, 7), a2 = aux_eighths(rnd, {n}, 1, 7);
    // the second layer's bias centers its inputs, so that given bounds can be closer
    const auto net = [&](const Tensor &b2) {
        return NeuralNetwork(cora::nn::detail::Pairs{}, {{W1, b1}, {W2, b2}, {W3, b3}}, act);
    };
    const Run free = aux_run(net(Tensor::zeros({n})), x, r, {a1, a2}, kInf, kInf);
    const Tensor lo = free.out.layers[1].l, up = free.out.layers[1].u, reach = (up - lo) * 0.5;
    const Tensor b2 = (lo + up).squeeze(0) * -0.5;
    const NeuralNetwork nn = net(b2);
    ZonoBounds given;
    given.l = {Tensor(), reach.multiply(Tensor({{-0.5, -0.0625}})), Tensor()};
    given.u = {Tensor(), reach.multiply(Tensor({{0.0625, 0.5}})), Tensor()};
    const Run run = aux_run(nn, x, r, {a1, a2}, kInf, kInf, &given);
    const ZonoLayerRecord &rec = run.out.layers[1];
    test::check(rec.held_l.defined() && rec.held_l.min().item() == 1.0 &&
                    rec.held_u.min().item() == 1.0,
                "given bounds: closer than the zonotope's");
    // the oracle's network: the inputs x and e, the first layer passes e + 64
    const Tensor l = given.l[1].squeeze(0), u = given.u[1].squeeze(0), I = Tensor::eye(n);
    const Tensor half = a2.multiply(l).negative().maximum(u - a2.multiply(u)) * 0.5;
    const Tensor none = Tensor::zeros({m, n}), far = Tensor::ones({n}) * 64.0;
    const Tensor V1 = Tensor::concat(
        {Tensor::concat({W1, none}, 1), Tensor::concat({Tensor::zeros({n, n}), I}, 1)}, 0);
    const Tensor V2 = Tensor::concat({a2.expand_dims(-1).multiply(W2), I}, 1);
    const Tensor c3 = b3 - W3.matmul(far.expand_dims(-1)).squeeze(-1);
    const NeuralNetwork same(
        cora::nn::detail::Pairs{},
        {{V1, Tensor::concat({b1, far}, 0)}, {V2, a2.multiply(b2) + half}, {W3, c3}}, act);
    const Tensor xe = Tensor::concat({x, Tensor::zeros({n})}, 0), re = Tensor::concat({r, half}, 0);
    const std::vector<Tensor> slopes{Tensor::concat({a1, far * 0.0}, 0), a2};
    // the generators: x, (e), the first layer's (and two more), the errors e are the second's
    const Tensor gc = aux_eighths(rnd, {2}, -8, 8),
                 g_gens = aux_eighths(rnd, {n + m + n, 2}, -8, 8);
    const Tensor seed = Tensor::concat({g_gens.slice(0, 0, n), g_gens.slice(0, n + m, n + m + n),
                                        g_gens.slice(0, n, n + m), Tensor::zeros({2 * n, 2})},
                                       0);
    const SlopeGradient lean = aux_lean_gradient(same, xe, re, slopes, gc, seed);
    oracle::check("given bounds: the center", run.out.c.squeeze(0), lean.c);
    aux_check_gradients("given bounds", {aux_gradients(run, gc, g_gens, Tensor())[0]},
                        {lean.gradient[0].slice(0, 0, m)});
}

/// A layer on its chords p = u / (u - l) after a layer at given slopes: the oracle's gradient at
/// the slope p held, plus its gradient in p times p's own derivative in the bounds, whose
/// derivatives are the oracle's of the network up to there. u - l is a power of 2, so p is exact.
void aux_check_chord(oracle::Random &rnd) {
    const int64_t n = 3;
    // the last input reaches the second layer alone, past the first ReLU by 64
    std::vector<double> w1 = aux_eighths(rnd, {n, n}, -8, 8).data();
    w1[2] = w1[5] = w1[6] = w1[7] = 0.0;
    w1[8] = 1.0;
    std::vector<double> w2 = aux_eighths(rnd, {1, n}, 2, 8).data();
    w2[2] = 1.0;
    const Layer first{Tensor::from_data(w1, {n, n}), Tensor({0.125, -0.25, 64.0})};
    const Layer third{aux_eighths(rnd, {2, 1}, -8, 8), aux_eighths(rnd, {2}, -8, 8)};
    const auto net = [&](double bias) {
        const Layer second{Tensor::from_data(w2, {1, n}), Tensor({bias})};
        return NeuralNetwork(cora::nn::detail::Pairs{}, {first, second, third},
                             {kRelu, kRelu, kId});
    };
    const Tensor x = Tensor({0.125, 0.25, 0.0}), a1 = aux_eighths(rnd, {n}, 1, 7);
    // the last input's radius and the bias make the second layer's inputs [-7.5, 8.5]
    const Run narrow = aux_run(net(0.0), x, Tensor({1.0, 1.0, 0.0}), {a1, Tensor()}, kInf, kInf);
    const double low = narrow.out.layers[1].l.item(), high = narrow.out.layers[1].u.item();
    const Tensor r = Tensor({1.0, 1.0, 8.0 - (high - low) / 2});
    const NeuralNetwork nn = net(0.5 - (low + high) / 2);
    const Run run = aux_run(nn, x, r, {a1, Tensor()}, kInf, kInf);
    const double l = run.out.layers[1].l.item(), u = run.out.layers[1].u.item(), width = 16;
    test::check(r.min().item() > 0 && l == -7.5 && u == 8.5, "chord: the bounds");
    // at the slope p held, then through p: dp = (p dl + (1 - p) du) / 16
    const double p = u / width;
    const Tensor gc = aux_eighths(rnd, {2}, -8, 8),
                 g_gens = aux_eighths(rnd, {2 * n + 1, 2}, -8, 8);
    const SlopeGradient held =
        aux_lean_gradient(nn, x, r, {a1, Tensor::from_data({p}, {1})}, gc, g_gens);
    const NeuralNetwork before(cora::nn::detail::Pairs{}, {first, nn.pairs().layers[1]},
                               {kRelu, kId});
    const Tensor one = Tensor::ones({1}),
                 sign =
                     aux_lean_gradient(before, x, r, {a1}, one, Tensor::zeros({2 * n, 1})).G.sign();
    const double gp = held.gradient[1].item() / width;
    const SlopeGradient through =
        aux_lean_gradient(before, x, r, {a1}, one * gp, sign * ((1 - 2 * p) * gp));
    const Tensor lean = held.gradient[0] + through.gradient[0];
    test::check(gp != 0, "chord: the gradient in the chord counts");
    aux_check_gradients("chord", aux_gradients(run, gc, g_gens, Tensor()), {lean});
}


// The lines of the other activations --------------------------------------------------------------

/// The input set's gradients of the last propagation, the lines' own derivatives included, against
/// the oracle's reverse pass `lean` with the generators as columns.
void aux_check_input(const std::string &what, const ZonotopeBatch &mine,
                     const lean::NnZonoGrad &lean) {
    const Tensor c = lean.g_c.gather().first, G = lean.g_gen.gather().first.matrix_transpose();
    oracle::check(what + ": the center's gradient", aux_zero(mine.c.reshape(c.shape())),
                  aux_zero(c));
    oracle::check(what + ": the generators' gradient", aux_zero(mine.G.squeeze(0)), aux_zero(G));
}

/// Lines that are held at the bounds: the network is the linear chain with the slopes as a diagonal
/// matrix between its maps, through which the oracle goes back.
void aux_check_held_line(oracle::Random &rnd, Activation activation) {
    const int64_t n = 4;
    // the inputs of the activation lie above 1, in the domain of each
    const Layer first{rnd.matrix(n, 3) * 0.1, rnd.point(n).abs() * 0.1 + 3.0};
    const Layer last{rnd.matrix(2, n), rnd.point(2)};
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {first, last}, {activation, kId});
    const Tensor x = rnd.point(3) * 0.25, r = rnd.point(3).abs() * 0.5 + 0.25;
    const Run run = aux_run(nn, x, r, {}, kInf, kInf);
    const ZonoLayerRecord &rec = run.out.layers[0];
    const Tensor m =
        priv_layer_line(run.net, 0, rec.c_in, rec.G_in, rec.dr_in, rec.l, rec.u).slope.reshape({n});
    const NeuralNetwork chain(cora::nn::detail::Pairs{},
                              {first, {Tensor::eye(n).multiply(m), Tensor::zeros({n})}, last},
                              {kId, kId, kId});
    // the errors of the lines do not reach the input: the oracle's seeds are the input's rows alone
    const int64_t q = run.out.G.shape()[1], q0 = run.in.G.shape()[1];
    const Tensor gc = rnd.point(2), g_gens = rnd.matrix(q, 2);
    const ZonotopeBatch mine = priv_backprop_set(run.out, run.net, gc.expand_dims(0),
                                                 g_gens.expand_dims(0), Tensor(), true, nullptr);
    aux_check_input("held line of activation " + std::to_string(int(activation)), mine,
                    lean::backprop_zonotope_batch(chain, x, run.in.G.squeeze(0).matrix_transpose(),
                                                  gc, g_gens.slice(0, 0, q0).matrix_transpose()));
}

/// The square's line, which moves with the bounds l = c - sum |G|, u = c + sum |G| of its input: by
/// the chain rule through the oracle's derivatives of the line, between its reverse passes of the
/// two linear maps.
void aux_check_square_line(oracle::Random &rnd) {
    const int64_t n = 3;
    const Layer first{aux_eighths(rnd, {n, 2}, -8, 8), aux_eighths(rnd, {n}, -8, 8)};
    const Layer last{aux_eighths(rnd, {2, n}, -8, 8), aux_eighths(rnd, {2}, -8, 8)};
    const auto linear = [](const Layer &layer) {
        return NeuralNetwork(cora::nn::detail::Pairs{}, {layer}, {kId});
    };
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {first, last}, {Activation::square, kId});
    const Tensor x = aux_eighths(rnd, {2}, -8, 8), r = aux_eighths(rnd, {2}, 1, 8);
    const Run run = aux_run(nn, x, r, {}, kInf, kInf);
    const ZonoLayerRecord &rec = run.out.layers[0];
    const int64_t q = run.out.G.shape()[1], q0 = run.in.G.shape()[1];
    const Tensor gc = aux_eighths(rnd, {2}, -8, 8), g_gens = aux_eighths(rnd, {q, 2}, -8, 8);
    // the seeds behind the line: the center's, the input rows' and each error's at its neuron
    const lean::NnZonoGrad behind = lean::backprop_zonotope_batch(
        linear(last), Tensor::zeros({n}), Tensor::zeros({n, q}), gc, g_gens.matrix_transpose());
    const Tensor s_c = behind.g_c.gather().first.reshape({n}),
                 s_all = behind.g_gen.gather().first.matrix_transpose(),
                 s_gen = s_all.slice(0, 0, q0);
    std::vector<double> error(std::size_t(n), 0.0);
    const std::vector<double> neurons = rec.slot_neurons.data(), all = s_all.data();
    for (std::size_t s = 0; s < neurons.size(); ++s) {
        const auto i = std::size_t(neurons[s]);
        error[i] = all[(std::size_t(q0) + s) * std::size_t(n) + i];
    }
    const Tensor s_error = Tensor::from_data(error, {n});
    // the line's derivatives in l and u
    const Tensor l = rec.l.reshape({n}), u = rec.u.reshape({n});
    const lean::Reply line =
        lean::ask("nnLayer.lineJacobian", {{"kind", std::string("square")},
                                           {"l", lean::Tensor(aux_column(l))},
                                           {"u", lean::Tensor(aux_column(u))}});
    const Tensor c1 = rec.c_in.reshape({n}), G1 = rec.G_in.squeeze(0);
    const Tensor in_slope = s_c.multiply(c1) + s_gen.multiply(G1).sum(0);
    const auto in_end = [&](const std::string &end) {
        const auto part = [&](const std::string &name) {
            return line.get<lean::Interval>((name + "_" + end).c_str()).gather().first.reshape({n});
        };
        return in_slope.multiply(part("slope")) + s_c.multiply(part("offset")) +
               s_error.multiply(part("error"));
    };
    const Tensor g_l = in_end("l"), g_u = in_end("u"), slope = l + u;
    // the seeds before the line, and back through the first map
    const Tensor b_c = s_c.multiply(slope) + g_l + g_u,
                 b_gen = s_gen.multiply(slope) + G1.sign().multiply(g_u - g_l);
    test::check(g_l.abs().sum().item() > 0 && g_u.abs().sum().item() > 0,
                "square: a gradient through the bounds");
    const ZonotopeBatch mine = priv_backprop_set(run.out, run.net, gc.expand_dims(0),
                                                 g_gens.expand_dims(0), Tensor(), true, nullptr);
    aux_check_input("square", mine,
                    lean::backprop_zonotope_batch(linear(first), x,
                                                  run.in.G.squeeze(0).matrix_transpose(), b_c,
                                                  b_gen.matrix_transpose()));
}


// The F-radius, the biases and the points ---------------------------------------------------------

/// The F-radius' gradient in each input generator's value: the oracle's reverse pass from the
/// derivative G / F of the F-radius F, at the generator's own dimension; errors: the error slots
/// per layer (0: the oracle's error generators, one per neuron, get no seed).
void aux_check_frad(const std::string &what, const NeuralNetwork &nn, const Tensor &x,
                    const Tensor &r, bool exact, double errors = kInf) {
    const int64_t n = nn.input_dim();
    const ZonoNet net(nn, kInf, errors, "singh", "length");
    const ZonoInput in = net.input_zonotope(x.expand_dims(0), r.expand_dims(0));
    ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const Tensor G = out.G.squeeze(0), mine = priv_frad_gradients(out, in, net, Tensor(), exact);
    // the F-radius, smoothed as CORA.cpp's
    const Tensor frad = (G.square().sum(-1).sum() + numerics::kFradSmoothing).sqrt();
    Tensor seeds = G.divide(frad);
    for (const ZonoLayerRecord &rec : out.layers) {
        if (!rec.slot_neurons.defined()) {
            seeds = Tensor::concat({seeds, Tensor::zeros({rec.l.shape()[1], nn.output_dim()})}, 0);
            oracle::check(what + ": no gradient of an error without a generator", rec.grad,
                          Tensor::zeros(rec.l.shape()));
        }
    }
    const lean::NnZonoGrad lean =
        lean::backprop_zonotope_batch(nn, x, in.G.squeeze(0).matrix_transpose(),
                                      Tensor::zeros({nn.output_dim()}), seeds.matrix_transpose());
    std::vector<double> own;
    const std::vector<double> g = lean.g_gen.gather().first.data(), dims = in.dims.data();
    own.reserve(dims.size());
    for (std::size_t i = 0; i < dims.size(); ++i) {
        own.push_back(g[std::size_t(dims[i]) * std::size_t(n) + i]);
    }
    oracle::check(what, aux_zero(mine.squeeze(0)), aux_zero(Tensor::from_data(own, {n})));
}

/// The F-radius' gradients: exact ones of random linear chains, and with the lines held at a
/// matrix of ones and signs, whose generators' F-radius is a power of 2.
void aux_check_frads(oracle::Random &rnd) {
    const NeuralNetwork chain(cora::nn::detail::Pairs{},
                              {{rnd.matrix(4, 3), rnd.point(4)}, {rnd.matrix(2, 4), rnd.point(2)}},
                              {kId, kId});
    const Tensor x = rnd.point(3), r = rnd.point(3).abs() + 0.1;
    aux_check_frad("exact F-radius", chain, x, r, true);
    // neurons that are on or off over the whole input, without a slot for an error
    const NeuralNetwork stable(
        cora::nn::detail::Pairs{},
        {{rnd.matrix(4, 3), Tensor({40.0, -40.0, 40.0, 40.0})}, {rnd.matrix(2, 4), rnd.point(2)}},
        {kRelu, kId});
    aux_check_frad("exact F-radius without error generators", stable, x, r, true, 0.0);
    // 9 + 4 + 1 + 1 + 1 = 16 per row; the smoothing is below the last digit of 2^60
    const Tensor W =
        Tensor({{1, 1, 1, 1, -1}, {1, -1, 1, 1, 1}, {1, 1, -1, 1, 1}, {1, 1, 1, -1, 1}});
    const NeuralNetwork signs(cora::nn::detail::Pairs{}, {{W, Tensor::zeros({4})}}, {kId});
    const Tensor sizes = Tensor({3.0, 2.0, 1.0, 1.0, 1.0}) * std::ldexp(1.0, 30);
    aux_check_frad("F-radius with the lines held", signs, Tensor::zeros({5}), sizes, false);
    aux_check_frad("exact F-radius of the signs", signs, Tensor::zeros({5}), sizes, true);
}

/// The first bias' gradient: behind the identity map it is the gradient in the input's center.
void aux_check_biases(oracle::Random &rnd) {
    const int64_t n = 4;
    const NeuralNetwork nn(cora::nn::detail::Pairs{},
                           {{Tensor::eye(n), Tensor::zeros({n})}, {rnd.matrix(3, n), rnd.point(3)}},
                           {kRelu, kId});
    ZonoNet net(nn, kInf, kInf, "singh", "length");
    net.record_inputs = true;
    const Tensor x = rnd.point(n) * 0.5, r = rnd.point(n).abs();
    const ZonoInput in = net.input_zonotope(x.expand_dims(0), r.expand_dims(0));
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const Tensor gc = rnd.point(3), g_gens = rnd.matrix(2 * n, 3);
    WeightGradients weights;
    priv_backprop_set(out, net, gc.expand_dims(0), g_gens.expand_dims(0), Tensor(), false,
                      &weights);
    const lean::NnZonoGrad lean = lean::backprop_zonotope_batch(
        nn, x, in.G.squeeze(0).matrix_transpose(), gc, g_gens.matrix_transpose());
    oracle::check("the first bias", aux_zero(weights.b[0]),
                  aux_zero(lean.g_c.gather().first.reshape({n})));
    oracle::check("the last bias", aux_zero(weights.b[1]), aux_zero(gc));
}

/// The points of a ReLU graph through the propagation's network.
void aux_check_points(oracle::Random &rnd) {
    Layer second{rnd.matrix(3, 5), rnd.point(3)};
    second.residuals = {{-1, std::make_shared<Layer>(Layer{rnd.matrix(3, 4), Tensor::zeros({3})})}};
    const NeuralNetwork nn(
        cora::nn::detail::Pairs{},
        {{rnd.matrix(5, 4), rnd.point(5)}, second, {rnd.matrix(2, 3), rnd.point(2)}},
        {kRelu, kRelu, kId});
    const Tensor x = rnd.matrix(4, 4);
    const Tensor y = ZonoNet(nn, kInf, kInf, "singh", "length").evaluate(x);
    for (int64_t i = 0; i < 4; ++i) {
        const lean::Interval Y = lean::evaluate_point(aux_graph(nn, {true, true, true}),
                                                      x.slice(0, i, i + 1).squeeze(0));
        const auto [lo, hi] = Y.gather();
        const Tensor mine = y.slice(0, i, i + 1).reshape(lo.shape());
        oracle::check("a point's image, from below", aux_zero(mine), aux_zero(lo));
        oracle::check("a point's image, from above", aux_zero(mine), aux_zero(hi));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.slopeGradient", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (int trial = 0; trial < 4; ++trial) {
            // random numbers, every error a generator
            aux_check_slopes(rnd, {3, 5, 2}, false);
            aux_check_slopes(rnd, {3, 5, 4, 2}, false);
            aux_check_slopes(rnd, {4, 6, 5, 4, 3}, true);
            // few digits: radii, given bounds and chords
            for (int kind = 0; kind < 3; ++kind) {
                aux_check_radii(rnd, kind, 1, 0);
                aux_check_radii(rnd, kind, 2, 2);
                aux_check_radii(rnd, kind, 3, 1);
            }
            aux_check_given_bounds(rnd);
            aux_check_chord(rnd);
        }
    });
    oracle::run("neuralNetwork.backpropZonotopeBatch", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_frads(rnd);
            aux_check_biases(rnd);
            // the lines of the other activations: held, and moving with the bounds
            for (const Activation a :
                 {Activation::sign, Activation::floor, Activation::exp, Activation::reciprocal,
                  Activation::cube, Activation::inverse, Activation::sin, Activation::cos,
                  Activation::softplus, Activation::root, Activation::inv_sqrt_root}) {
                aux_check_held_line(rnd, a);
            }
            for (int trial = 0; trial < 4; ++trial) {
                aux_check_square_line(rnd);
            }
        }
    });
    oracle::run("neuralNetwork.evaluatePoint", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_points(rnd);
        }
    });
    return test::finish("the gradients of the zonotope propagation against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
