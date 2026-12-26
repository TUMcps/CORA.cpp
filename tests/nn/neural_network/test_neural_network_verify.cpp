// test_neural_network_verify - the verdicts of verify, its options, strategies and sets
//
// Small ReLU, sigmoid and tanh networks whose properties are known: an unsafe set far below the
// outputs is "unsat" for both boundings, one around a sampled output is "sat" with a counterexample
// whose output lies in it. The batched zonotope with every slot is the output zonotope of
// NeuralNetwork::evaluate, and with few slots (an interval center) it still holds sampled outputs;
// Fourier-Motzkin in both orders holds the feasible points of random systems; the three repairs and
// every switch of CORA's verify run. exact_backprop's F-radius gradient is the difference quotient.
// Many cases of few polytopes (lindex) decide chunk by chunk.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       21-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/verify.m
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch_.m
// CORA: nn/@neuralNetwork/prepareForZonoBatchEval.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluateZonotopeBatch.m
// CORA: nn/@neuralNetwork/computePGDAttack.m
// CORA: nn/@neuralNetwork/computeFGSMAttack.m
// PROPERTY: nn/@neuralNetwork/evaluateZonotopeBatch_.m
// PROPERTY: coracpp/neuralNetwork/backward_bounds
// PROPERTY: coracpp/neuralNetwork/slope_steps
// PROPERTY: coracpp/neuralNetwork/zonotope_gradients
// PROPERTY: coracpp/neuralNetwork/crown_same_forms
// PROPERTY: coracpp/neuralNetwork/crown_windows
// PROPERTY: coracpp/neuralNetwork/crown_product_planes
// PROPERTY: coracpp/neuralNetwork/product_planes
// PROPERTY: coracpp/neuralNetwork/softmax_upper_line
// PROPERTY: coracpp/neuralNetwork/zono_line_jacobians
// PROPERTY: coracpp/neuralNetwork/lean_root_check
// PROPERTY: coracpp/neuralNetwork/verify_case_chunks
// PROPERTY: coracpp/neuralNetwork/verify_points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/sign.h"
#include "cora/nn/layer/nonlinear/softmax.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "sets/con_zonotope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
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

constexpr double kInfinity = std::numeric_limits<double>::infinity();

/// A random network of the sizes with the activation after each hidden layer.
NeuralNetwork aux_network(Rng &rng, const std::vector<int64_t> &sizes, Activation hidden) {
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        std::vector<double> W(static_cast<std::size_t>(sizes[k + 1] * sizes[k])),
            b(static_cast<std::size_t>(sizes[k + 1]));
        rng.normal(W.data(), W.size(), 1.0 / std::sqrt(double(sizes[k])));
        rng.normal(b.data(), b.size(), 0.3);
        layers.push_back(
            {Tensor::from_data(W, {sizes[k + 1], sizes[k]}), Tensor::from_data(b, {sizes[k + 1]})});
        acts.push_back(k + 2 < sizes.size() ? hidden : Activation::identity);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// A random net 3 -> ReLU 5 -> 4 logits -> softmax -> ReLU 4 -> 2 (softmax_out: ends at the
/// softmax).
NeuralNetwork aux_softmax_network(Rng &rng, double scale, bool softmax_out) {
    const NeuralNetwork front = aux_network(rng, {3, 5, 4}, Activation::relu);
    std::vector<Layer> layers = front.pairs().layers;
    for (Layer &layer : layers) {
        layer.W = layer.W * scale;
    }
    std::vector<AnyLayer> list{layers[0], ReLU(), layers[1], Softmax()};
    if (!softmax_out) {
        // a ReLU after the softmax: its bounds' slope steps go back through the softmax
        const NeuralNetwork back = aux_network(rng, {4, 4, 2}, Activation::relu);
        Layer first = back.pairs().layers[0], second = back.pairs().layers[1];
        first.source = second.source = kPrevious;
        list.insert(list.end(), {first, ReLU(), second});
    }
    return NeuralNetwork(list);
}

/// The interval [lo, hi]^n with the unsafe set y_0 <= t.
NnProperty aux_below(int64_t n, int64_t m, double lo, double hi, double t) {
    NnProperty p;
    p.lo = Tensor::from_data(std::vector<double>(std::size_t(n), lo), {1, n});
    p.hi = Tensor::from_data(std::vector<double>(std::size_t(n), hi), {1, n});
    std::vector<double> A(std::size_t(m), 0.0);
    A[0] = 1.0;
    p.A = Tensor::from_data(A, {1, 1, m});
    p.b = Tensor::from_data(std::vector<double>{t}, {1, 1});
    p.poly_case = {0};
    return p;
}

/// The least sampled y_0 of the network over the interval.
double aux_least_output(const NeuralNetwork &nn, Rng &rng, int64_t n, double lo, double hi) {
    std::vector<double> x(std::size_t(4000 * n));
    rng.uniform(x.data(), x.size(), lo, hi);
    const std::vector<double> y = nn.evaluate(Tensor::from_data(x, {4000, n})).data();
    double least = std::numeric_limits<double>::infinity();
    const std::size_t m = y.size() / 4000;
    for (std::size_t i = 0; i < 4000; ++i) {
        least = std::min(least, y[i * m]);
    }
    return least;
}

/// The options of a small run: the bounding, dtype float64 on lean (which has no float32).
NnVerifyOptions aux_options(const std::string &bounding, const std::string &b) {
    NnVerifyOptions o = bounding == "zonotope" ? NnVerifyOptions{} : cora_vnncomp_options("test");
    o.bounding_method = bounding;
    o.alpha_iterations = 5;
    if (b == "lean") {
        o.dtype = DType::float64;
    }
    o.pgd_restarts = 8;
    o.pgd_steps = 20;
    o.mini_batch_size = 16;
    return o;
}

/// unsat far below the outputs, sat around the least sampled output, for both boundings.
void verdicts(const std::string &b) {
    Rng rng(3);
    for (const Activation a : {Activation::relu, Activation::sigmoid, Activation::tanh}) {
        const NeuralNetwork nn = aux_network(rng, {3, 8, 8, 2}, a);
        const double least = aux_least_output(nn, rng, 3, -0.2, 0.2);
        for (const std::string bounding : {"conzonotope", "zonotope", "zonotope-alpha"}) {
            NnVerifyOptions o = aux_options(bounding, b);
            o.falsification_order = "bound-first";
            const NnVerifyResult safe = nn.verify(aux_below(3, 2, -0.2, 0.2, least - 1.0), 20, o);
            check(safe.status == "unsat", b + " " + bounding + ": far below the outputs is unsat");
            const NnVerifyResult unsafe =
                nn.verify(aux_below(3, 2, -0.2, 0.2, least + 0.01), 20, o);
            check(unsafe.status == "sat" && unsafe.y.size() == 2 && unsafe.y[0] <= least + 0.01,
                  b + " " + bounding + ": around the least output is sat, with its output");
            // the root check first: far below, the bounds decide before any attack; near, sat still
            o.falsification_order = "attack-first";
            o.root_check_first = true;
            const NnVerifyResult early = nn.verify(aux_below(3, 2, -0.2, 0.2, least - 1.0), 20, o);
            check(early.status == "unsat" && early.stats.count("attack_seconds") == 0,
                  b + " " + bounding + ": the root check decides unsat before the attack");
            const NnVerifyResult near_sat =
                nn.verify(aux_below(3, 2, -0.2, 0.2, least + 0.01), 20, o);
            check(near_sat.status == "sat", b + " " + bounding + ": sat after the root check");
        }
    }
    // the look-ahead neuron splits (fsb), the backward bound and the chord rows, on a ReLU network
    {
        const NeuralNetwork nn = aux_network(rng, {3, 8, 8, 2}, Activation::relu);
        const double least = aux_least_output(nn, rng, 3, -0.2, 0.2);
        NnVerifyOptions o = aux_options("conzonotope", b);
        o.falsification_order = "bound-first";
        o.neuron_split_heuristic = "fsb";
        o.num_neuron_splits = 1;
        o.backward_bound = true;
        o.num_relu_constraints = std::numeric_limits<double>::infinity();
        o.relu_constraint_faces = "triangle";
        NnVerifyResult r = nn.verify(aux_below(3, 2, -0.2, 0.2, least - 0.05), 20, o);
        check(r.status == "unsat", b + ": fsb splits and chord rows verify below the outputs");
        r = nn.verify(aux_below(3, 2, -0.2, 0.2, least + 0.01), 20, o);
        check(r.status == "sat", b + ": fsb splits falsify around the least output");
    }
    // every attack finds an unsafe set that holds most of the interval
    const NeuralNetwork nn = aux_network(rng, {2, 6, 2}, Activation::relu);
    for (const std::string attack : {"pgd", "fgsm", "center", "zonotack"}) {
        NnVerifyOptions o = aux_options("conzonotope", b);
        o.falsification_method = attack;
        const double t = aux_least_output(nn, rng, 2, -0.5, 0.5) + 10.0;
        check(nn.verify(aux_below(2, 2, -0.5, 0.5, t), 20, o).status == "sat",
              b + ": the attack " + attack + " finds a counterexample");
    }
}

/// The batched zonotope: every slot is NeuralNetwork::evaluate's set; few slots hold the outputs.
void batched_zonotopes(const std::string &b) {
    Rng rng(5);
    const NeuralNetwork nn = aux_network(rng, {3, 6, 5, 2}, Activation::relu);
    const ZonoNet full(nn, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity(), "singh", "length");
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.2, 0.1, 0.3}, {0.05, 0.2, 0.1}});
    const ZonoInput in = full.input_zonotope(x, r);
    const ZonoPropagation out = full.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const Zonotope Y = nn.evaluate(Zonotope(in.c, in.G));
    check(test::close(out.c, Y.center(), 1e-12) && test::close(out.G, Y.generators(), 1e-12),
          b + ": every slot gives evaluate's zonotope");
    check(out.layers.size() == 2 && !out.dr.defined(), b + ": two records, a point center");
    // two error slots per layer and two input generators: the rest goes into dr
    for (const std::string order : {"length", "sensitivity*length", "sequential"}) {
        const ZonoNet few(nn, 2, 2, "bounds", order);
        const ZonoInput fin = few.input_zonotope(x, r);
        const ZonoSensitivity s = few.sensitivity(x);
        const ZonoPropagation fo = few.forward(fin.c, fin.dr, fin.G, Tensor(), &s.layer_sum, false);
        check(few.interval_center && fo.dr.defined() && fo.G.shape()[1] == 6,
              b + " " + order + ": 2 + 2 + 2 generators and an interval center");
        // sampled outputs of the intervals lie in the zonotopes with their interval centers
        const Tensor lo = fo.c - fo.G.abs().sum(1) - fo.dr, hi = fo.c + fo.G.abs().sum(1) + fo.dr;
        std::vector<double> u(400 * 3);
        rng.uniform(u.data(), u.size(), -1.0, 1.0);
        bool inside = true;
        for (int64_t i = 0; i < 2; ++i) {
            const Tensor pts =
                x.slice(0, i, i + 1) + r.slice(0, i, i + 1).multiply(Tensor::like(x, u, {400, 3}));
            const Tensor y = nn.evaluate(pts);
            inside = inside && y.greater_equal(lo.slice(0, i, i + 1) - 1e-12).min().item() > 0 &&
                     y.less_equal(hi.slice(0, i, i + 1) + 1e-12).min().item() > 0;
        }
        check(inside, b + " " + order + ": the sampled outputs lie in the sets");
    }
}

/// The F-radius of the output of the batch's set i, the input zonotope with G.
double aux_frad(const ZonoNet &net, const ZonoInput &in, const Tensor &G, const Tensor &splits,
                int64_t i) {
    const ZonoPropagation out = net.forward(in.c, in.dr, G, splits, nullptr, false);
    const std::vector<double> rows = out.G.square().sum(-1).sum(-1).data();
    return std::sqrt(rows[std::size_t(i)] + numerics::kFradSmoothing);
}

/// exact_backprop's reverse pass is the central difference of the F-radius in every input
/// generator's value, for each activation and line, with splits and an interval center.
void frad_gradients(const std::string &b) {
    Rng rng(11);
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.4, 0.3, 0.5}, {0.25, 0.4, 0.3}});
    const Tensor splits = Tensor({{-3.0, 5.0}, {0.0, 2.0}});
    for (const Activation a : {Activation::relu, Activation::sigmoid, Activation::tanh}) {
        const NeuralNetwork nn = aux_network(rng, {3, 6, 5, 2}, a);
        for (const std::string method : {"bounds", "singh"}) {
            const ZonoNet net(nn, 2, 3, method, "length");
            const ZonoInput in = net.input_zonotope(x, r);
            ZonoPropagation out = net.forward(in.c, in.dr, in.G, splits, nullptr, true);
            const std::vector<double> g = priv_frad_gradients(out, in, net, splits, true).data();
            // the difference quotient at each generator's value
            const std::vector<double> dims = in.dims.data();
            bool close = true;
            for (int64_t i = 0; i < 2; ++i) {
                for (int64_t s = 0; s < net.q0; ++s) {
                    const double h = 1e-6;
                    std::vector<double> e(std::size_t(2 * net.q0 * 3), 0.0);
                    e[std::size_t((i * net.q0 + s) * 3) +
                      std::size_t(dims[std::size_t(i * net.q0 + s)])] = h;
                    const Tensor E = Tensor::like(in.G, e, {2, net.q0, 3});
                    const double fd = (aux_frad(net, in, in.G + E, splits, i) -
                                       aux_frad(net, in, in.G - E, splits, i)) /
                                      (2 * h);
                    const double exact = g[std::size_t(i * net.q0 + s)];
                    close = close && std::abs(fd - exact) <= 1e-5 * std::max(1.0, std::abs(fd));
                }
            }
            check(close, b + " " + method + ": the exact gradient is the difference quotient");
        }
    }
}

/// The lower bound of a y over the output of set i, the slopes alpha, and the sampled least.
double aux_alpha_lower(const ZonoNet &net, const ZonoInput &in, const Tensor &splits,
                       const std::vector<Tensor> &alpha, const Tensor &a, int64_t i) {
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, splits, nullptr, false, &alpha);
    Tensor lower = out.c.matmul(a) - out.G.matmul(a).abs().sum(1);
    if (out.dr.defined()) {
        lower = lower - out.dr.matmul(a.abs());
    }
    return lower.data()[std::size_t(i)];
}

/// zonotope-alpha's reverse pass is the central difference of a lower bound in every slope, with
/// splits and an interval center; every slope in [0, 1] bounds the sampled outputs.
void alpha_gradients(const std::string &b) {
    Rng rng(13);
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.4, 0.3, 0.5}, {0.25, 0.4, 0.3}});
    const Tensor splits = Tensor({{-3.0, 5.0}, {0.0, 2.0}}), a = Tensor({{1.0}, {-0.7}});
    const NeuralNetwork nn = aux_network(rng, {3, 6, 5, 2}, Activation::relu);
    for (const double slots : {2.0, std::numeric_limits<double>::infinity()}) {
        const ZonoNet net(nn, 3, slots, "bounds", "length");
        // the start of the slopes, then random ones in (0.1, 0.9)
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation first = net.forward(in.c, in.dr, in.G, splits, nullptr, true);
        std::vector<Tensor> alpha = priv_alpha_start(first, net, splits);
        for (Tensor &t : alpha) {
            if (!t.defined()) {
                continue;
            }
            std::vector<double> v(t.data().size());
            rng.uniform(v.data(), v.size(), 0.1, 0.9);
            t = Tensor::like(t, v, t.shape());
        }
        // the seeds of the lower bound of a y, then the gradient in every slope
        const ZonoPropagation out = net.forward(in.c, in.dr, in.G, splits, nullptr, true, &alpha);
        const Tensor at = a.matrix_transpose();
        const Tensor S = out.G.matmul(a).sign();
        const std::vector<Tensor> g = priv_alpha_gradients(
            out, net, splits, alpha, at.broadcast_to({2, 2}), S.matmul(at).negative(),
            out.dr.defined() ? at.abs().broadcast_to({2, 2}).negative() : Tensor());
        // the difference quotient in each slope of each set
        bool close = true;
        int64_t compared = 0;
        for (std::size_t k = 0; k < alpha.size(); ++k) {
            if (!alpha[k].defined()) {
                continue;
            }
            const std::vector<double> gk = g[k].data(), ak = alpha[k].data();
            for (std::size_t j = 0; j < ak.size(); ++j) {
                const double h = 1e-6;
                std::vector<Tensor> plus = alpha, minus = alpha;
                std::vector<double> e(ak.size(), 0.0);
                e[j] = h;
                plus[k] = alpha[k] + Tensor::like(alpha[k], e, alpha[k].shape());
                minus[k] = alpha[k] - Tensor::like(alpha[k], e, alpha[k].shape());
                // the set of the slope, its lower bound up and down
                const auto i = int64_t(j) / alpha[k].shape()[1];
                const double fd = (aux_alpha_lower(net, in, splits, plus, a, i) -
                                   aux_alpha_lower(net, in, splits, minus, a, i)) /
                                  (2 * h);
                close = close && std::abs(fd - gk[j]) <= 1e-5 * std::max(1.0, std::abs(fd));
                compared += gk[j] != 0.0 ? 1 : 0;
            }
        }
        check(close && compared > 0, b + ": the slopes' gradient is the difference quotient");
        // the sampled outputs of set 0 lie above the lower bound, at every slope
        std::vector<double> pts(std::size_t(2000 * 3));
        rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
        const Tensor xs =
            Tensor::from_data(pts, {2000, 3}).multiply(r.slice(0, 0, 1)) + x.slice(0, 0, 1);
        // the points that respect the splits of set 0 (neuron 3 at least 0, neuron 5 at most 0)
        const Tensor h1 = xs.matmul(net.W[0]) + net.b[0];
        const std::vector<double> hv = h1.data(), y = nn.evaluate(xs).matmul(a).data();
        double least = std::numeric_limits<double>::infinity();
        for (std::size_t p = 0; p < 2000; ++p) {
            if (hv[p * 6 + 2] >= 0 && hv[p * 6 + 4] <= 0) {
                least = std::min(least, y[p]);
            }
        }
        check(aux_alpha_lower(net, in, splits, alpha, a, 0) <= least,
              b + ": the slopes' zonotope holds the sampled outputs");
    }
}

/// priv_backward_lower as it was before ZonoBackward (CORALean's CrownNet.backwardBound_le):
/// the default call must stay bit-identical to it.
Tensor aux_reference_backward(const ZonoPropagation &out, const ZonoNet &net, const Tensor &splits,
                              const Tensor &x, const Tensor &rad, const Tensor &rows,
                              const std::vector<Tensor> *alpha) {
    const int64_t B = x.shape()[0], R = rows.shape()[0];
    std::vector<Tensor> lams(net.W.size() + 1);
    lams.back() = rows.expand_dims(0).broadcast_to({B, R, rows.shape()[1]});
    Tensor constant = x.zeros_like({B, R});
    const bool split = splits.defined() && splits.shape()[1] > 0;
    std::size_t next = out.layers.size();
    // from the output back: the activation's lines at the clamped bounds, then the linear layer
    for (std::size_t k = net.W.size(); k-- > 0;) {
        Tensor lam = std::move(lams[k + 1]);
        if (net.activations[k] != Activation::identity) {
            const ZonoLayerRecord &rec = out.layers[--next];
            const auto [lc, uc] =
                split ? net.clamp(rec.first_id, rec.l, rec.u, splits) : std::pair{rec.l, rec.u};
            Tensor sl, su, bl, bu;
            if (net.activations[k] == Activation::relu) {
                // the chord above, CROWN's or the given slope below
                const Tensor zero = lc.zeros_like();
                const Tensor cross = uc.greater(zero).multiply(lc.less(zero));
                const Tensor on = lc.greater_equal(zero);
                const Tensor chord = uc.divide((uc - lc).maximum(numerics::kTiny));
                su = Tensor::where(cross, chord, on);
                bu = Tensor::where(cross, priv_relu_chord_offset(lc, uc, chord), zero);
                const bool given = alpha && k < alpha->size() && (*alpha)[k].defined();
                sl = Tensor::where(cross, given ? (*alpha)[k] : uc.greater(lc.negative()), on);
                bl = zero;
            } else {
                // the zonotope line's parallels (a product's on its set)
                const PrivLine line =
                    net.activations[k] == Activation::product
                        ? priv_product_line(rec.c_in, rec.G_in, rec.dr_in)
                        : priv_verify_line(net.activations[k], lc, uc, net.poly_method);
                sl = su = line.slope;
                bl = line.offset - line.radius;
                bu = line.offset + line.radius;
            }
            // Lambda's signs pick the line, the offsets into the constant
            const Tensor pos = lam.maximum(0.0), neg = lam.minimum(0.0);
            constant = constant + pos.matmul(bl.expand_dims(-1)).squeeze(-1) +
                       neg.matmul(bu.expand_dims(-1)).squeeze(-1);
            lam = net.activations[k] != Activation::product
                      ? pos.multiply(sl.expand_dims(1)) + neg.multiply(su.expand_dims(1))
                      : priv_slope_times_t(Activation::product, sl.expand_dims(1), lam);
        }
        constant = constant + lam.multiply(net.b[k]).sum(-1);
        net.linear_t(k, lam, lams);
    }
    const Tensor &lam = lams[0];
    return lam.matmul(x.expand_dims(-1)).squeeze(-1) -
           lam.abs().matmul(rad.expand_dims(-1)).squeeze(-1) + constant;
}

/// The default priv_backward_lower is bit-identical to the reference on ReLU, sigmoid, tanh and
/// product nets, with splits and given slopes.
void backward_bit_identical(const std::string &b) {
    Rng rng(41);
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.4, 0.3, 0.5}, {0.25, 0.4, 0.3}});
    const Tensor splits = Tensor({{-3.0, 5.0}, {0.0, 0.0}}),
                 rows = Tensor({{1.0, -0.7}, {-0.3, 1.0}, {0.2, 0.9}});
    // a net of each activation
    std::vector<NeuralNetwork> nets;
    for (const Activation a : {Activation::relu, Activation::sigmoid, Activation::tanh}) {
        nets.push_back(aux_network(rng, {3, 6, 5, 2}, a));
    }
    {
        // a product layer between two ReLU layers
        NeuralNetwork base = aux_network(rng, {3, 6, 4, 2}, Activation::relu);
        std::vector<Activation> acts = base.pairs().activations;
        acts[1] = Activation::product;
        nets.emplace_back(cora::nn::detail::Pairs{}, base.pairs().layers, acts);
    }
    nets.push_back(aux_softmax_network(rng, 1.0, false)); // a softmax: exp and reciprocal lines
    // with and without splits and given slopes: the same bits
    bool same = true;
    for (const NeuralNetwork &nn : nets) {
        const ZonoNet net(nn, 3, 2, "bounds", "length");
        const ZonoInput in = net.input_zonotope(x, r);
        for (const bool split : {false, true}) {
            const Tensor si = split ? splits : x.zeros_like({2, 0});
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, si, nullptr, true);
            // the slopes 0.375 where given, CROWN's otherwise
            std::vector<Tensor> half = priv_alpha_start(out, net, si);
            for (Tensor &t : half) {
                if (t.defined()) {
                    t = t.full_like(t.shape(), 0.375);
                }
            }
            for (const std::vector<Tensor> *alpha :
                 {(const std::vector<Tensor> *)nullptr, (const std::vector<Tensor> *)&half}) {
                const std::vector<double> got =
                    priv_backward_lower(out, net, si, x, r, rows, alpha).data();
                const std::vector<double> want =
                    aux_reference_backward(out, net, si, x, r, rows, alpha).data();
                same = same && got == want;
                // a node of no split and beta 0, its outputs asked for: the same bits
                std::vector<Tensor> zero_sign, zero_beta, ic;
                for (std::size_t k = 0; k < net.W.size(); ++k) {
                    zero_sign.push_back(x.zeros_like({2, net.widths[k]}));
                    zero_beta.push_back(x.zeros_like({2, 3, net.widths[k]}));
                }
                Tensor corner;
                ZonoBackward node;
                node.split_sign = &zero_sign;
                node.beta = &zero_beta;
                node.intercepts = &ic;
                node.corner = &corner;
                // the rows' Lambda at every neuron asked for too
                std::vector<std::vector<int64_t>> every(net.W.size());
                for (std::size_t k = 0; k < net.W.size(); ++k) {
                    for (int64_t i = 0; i < net.widths[k]; ++i) {
                        every[k].push_back(i);
                    }
                }
                ZonoAffineRows affine;
                node.affine_at = &every;
                node.affine = &affine;
                const std::vector<double> got_node =
                    priv_backward_lower(out, net, si, x, r, rows, alpha, &node).data();
                same = same && got_node == want && corner.shape()[1] == 3 &&
                       affine.input.shape()[2] == 3;
                // the other layers' lines kept from the first pass: the second's bits the same
                ZonoLineCache kept;
                node.lines = &kept;
                for (int pass = 0; pass < 2; ++pass) {
                    same =
                        same &&
                        priv_backward_lower(out, net, si, x, r, rows, alpha, &node).data() == want;
                }
            }
        }
    }
    check(same, b + ": priv_backward_lower's default call is bit-identical to the reference");
}

/// priv_backward_lower's node of split signs and multipliers (beta-CROWN): the sampled inputs on
/// the splits' sides lie above its bound at random slopes and multipliers, a negative multiplier
/// counts as 0, and its gradient in beta is the difference quotient.
void crown_split_nodes(const std::string &b) {
    Rng rng(53);
    const NeuralNetwork nn = aux_network(rng, {3, 8, 8, 2}, Activation::relu);
    const ZonoNet net(nn, 3, 2, "bounds", "length");
    const int64_t B = 6, R = 2, P = 6000;
    const Tensor x0 = Tensor({{0.1, -0.2, 0.3}}), r0 = Tensor({{0.6, 0.5, 0.7}});
    const Tensor rows = Tensor({{1.0, -0.7}, {-0.3, 1.0}});
    const ZonoInput in = net.input_zonotope(x0, r0);
    const ZonoPropagation out =
        net.forward(in.c, in.dr, in.G, x0.zeros_like({1, 0}), nullptr, true);
    const Tensor x = x0.broadcast_to({B, 3}) + 0.0, r = r0.broadcast_to({B, 3}) + 0.0;
    // per node: random sides of random crossing neurons, random slopes and multipliers
    std::vector<Tensor> sign(net.W.size()), alpha(net.W.size()), beta(net.W.size());
    std::vector<std::vector<double>> sv(net.W.size());
    for (const ZonoLayerRecord &rec : out.layers) {
        const auto k = std::size_t(rec.index);
        const int64_t n = net.widths[k];
        const std::vector<double> l = rec.l.data(), u = rec.u.data();
        sv[k].assign(std::size_t(B * n), 0.0);
        std::vector<double> coin(sv[k].size());
        rng.uniform(coin.data(), coin.size(), 0.0, 1.0);
        for (std::size_t i = 0; i < sv[k].size(); ++i) {
            const std::size_t j = i % std::size_t(n);
            if (l[j] < 0 && u[j] > 0 && coin[i] < 0.4) {
                sv[k][i] = coin[i] < 0.2 ? -1.0 : 1.0;
            }
        }
        sign[k] = Tensor::from_data(sv[k], {B, n});
        std::vector<double> a(std::size_t(B * R * n)), m(a.size());
        rng.uniform(a.data(), a.size(), 0.0, 1.0);
        rng.uniform(m.data(), m.size(), -0.5, 2.0); // below 0: as 0
        alpha[k] = Tensor::from_data(a, {B, R, n});
        beta[k] = Tensor::from_data(m, {B, R, n});
    }
    std::vector<Tensor> ga, gb;
    ZonoBackward opt;
    opt.row_alpha = &alpha;
    opt.split_sign = &sign;
    opt.beta = &beta;
    opt.g_alpha = &ga;
    opt.g_beta = &gb;
    const Tensor none = x.zeros_like({B, 0});
    const std::vector<double> lower =
        priv_backward_lower(out, net, none, x, r, rows, nullptr, &opt).data();
    // the samples and their layers' inputs
    std::vector<double> pts(std::size_t(P * 3));
    rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
    const Tensor xs = Tensor::from_data(pts, {P, 3}).multiply(r0) + x0;
    const Tensor h0 = xs.matmul(net.W[0]) + net.b[0];
    const Tensor h1 = h0.maximum(0.0).matmul(net.W[1]) + net.b[1];
    const std::vector<double> hv0 = h0.data(), hv1 = h1.data();
    const std::vector<double> y = nn.evaluate(xs).matmul(rows.matrix_transpose()).data();
    bool holds = true;
    int64_t counted = 0;
    for (int64_t node = 0; node < B; ++node) {
        for (int64_t p = 0; p < P; ++p) {
            // on the node's sides: sigma z <= 0 for every split
            bool inside = true;
            for (int64_t i = 0; i < 8; ++i) {
                const std::size_t at = std::size_t(node * 8 + i), pi = std::size_t(p * 8 + i);
                inside = inside && sv[0][at] * hv0[pi] <= 0 && sv[1][at] * hv1[pi] <= 0;
            }
            if (!inside) {
                continue;
            }
            ++counted;
            for (int64_t j = 0; j < R; ++j) {
                holds = holds && lower[std::size_t(node * R + j)] <= y[std::size_t(p * R + j)];
            }
        }
    }
    check(holds && counted > 0, b + ": a node's beta-CROWN bound holds its sampled inputs");
    // the gradient in beta: the difference quotient where beta > 0 and the pass is smooth
    int64_t close = 0, compared = 0;
    const std::vector<double> g1 = gb[1].data(), m1 = beta[1].data();
    for (std::size_t i = 0; i < g1.size() && compared < 12; ++i) {
        if (g1[i] == 0 || m1[i] <= 0.01) {
            continue;
        }
        // the bound at beta +- h in one entry
        const double h = 1e-6;
        std::vector<double> up = m1, down = m1;
        up[i] += h;
        down[i] -= h;
        std::vector<Tensor> bu = beta, bd = beta;
        bu[1] = Tensor::from_data(up, beta[1].shape());
        bd[1] = Tensor::from_data(down, beta[1].shape());
        // the two passes' bounds of the entry's row
        ZonoBackward pu, pd;
        pu.row_alpha = pd.row_alpha = &alpha;
        pu.split_sign = pd.split_sign = &sign;
        pu.beta = &bu;
        pd.beta = &bd;
        const std::size_t row = i / std::size_t(8);
        const double fd =
            (priv_backward_lower(out, net, none, x, r, rows, nullptr, &pu).data()[row] -
             priv_backward_lower(out, net, none, x, r, rows, nullptr, &pd).data()[row]) /
            (2 * h);
        ++compared;
        close += std::abs(fd - g1[i]) <= 1e-5 * std::max(1.0, std::abs(fd)) ? 1 : 0;
    }
    check(compared > 0 && 2 * close >= compared,
          b + ": the gradient in beta is the difference quotient");
}

/// The affine forms of priv_affine_table hold every sampled input: with the input's factors and
/// each crossing neuron's e = (relu(z) - a z - h) / h in [-1, 1], every neuron's input and the
/// output rows are their forms; and a node's bound holds the samples on its sides.
void affine_forms(const std::string &b) {
    Rng rng(61);
    const int64_t P = 3000;
    bool in_box = true, forms = true, rows_hold = true, nodes_hold = true, roots = true;
    int64_t counted = 0, moved = 0;
    for (int net_i = 0; net_i < 4; ++net_i) {
        NeuralNetwork nn = aux_network(rng, {3, 8, 8, 2}, Activation::relu);
        if (net_i % 2 == 1) {
            // a residual: layer 1 adds layer 0's output
            std::vector<Layer> layers = nn.pairs().layers;
            layers[1].residuals.push_back({0, nullptr});
            nn = NeuralNetwork(cora::nn::detail::Pairs{}, layers, nn.pairs().activations);
        }
        const ZonoNet net(nn, 3, 2, "bounds", "length");
        const Tensor x = Tensor({{0.1, -0.2, 0.3}}), r = Tensor({{0.6, 0.5, 0.7}});
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
        // the chords, or random slopes (below 0: the chord; above 1: clamped)
        std::vector<Tensor> slopes;
        if (net_i >= 2) {
            for (std::size_t k = 0; k < net.W.size(); ++k) {
                std::vector<double> a(std::size_t(net.widths[k]));
                rng.uniform(a.data(), a.size(), -0.3, 1.2);
                slopes.push_back(Tensor::from_data(a, {1, net.widths[k]}));
            }
        }
        const AffineTable t = priv_affine_table(out, net, ZonoBounds{}, x, r, slopes, 1 << 30);
        if (!t.applicable || t.pos[0].empty() || t.pos[1].empty()) {
            continue;
        }
        const Tensor rows = Tensor({{1.0, -0.7}, {-0.3, 1.0}});
        const auto [D, dc] = priv_affine_rows(t, out, net, ZonoBounds{}, rows);
        // the samples, their layers' inputs and outputs
        std::vector<double> pts(std::size_t(P * 3));
        rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
        const Tensor e0 = Tensor::from_data(pts, {P, 3});
        const Tensor xs = e0.multiply(r) + x;
        const Tensor h0 = xs.matmul(net.W[0]) + net.b[0];
        const Tensor y0 = h0.maximum(0.0);
        const Tensor h1 = y0.matmul(net.W[1]) + net.b[1] + (net_i % 2 == 1 ? y0 : y0 * 0.0);
        const Tensor y = nn.evaluate(xs).matmul(rows.matrix_transpose());
        // each crossing neuron's factor from its true input and output
        const Tensor z = Tensor::concat({h0.take(t.pos[0], 1), h1.take(t.pos[1], 1)}, 1);
        const Tensor e1 = (z.maximum(0.0) - z.multiply(t.slope) - t.half).divide(t.half);
        const Tensor e = Tensor::concat({e0, e1}, 1); // (P, n)
        // in the box, and every form at them the true value
        in_box = in_box && e1.abs().max().item() <= 1 + 1e-9;
        forms = forms && (e.matmul(t.A.matrix_transpose()) + t.c - z).abs().max().item() <= 1e-9;
        rows_hold =
            rows_hold && (e.matmul(D.matrix_transpose()) + dc - y).abs().max().item() <= 1e-9;
        // a row's root bound is the pass's
        ZonoBackward opt;
        opt.one_slope = &t.slopes;
        const Tensor low =
            priv_backward_lower(out, net, x.zeros_like({1, 0}), x, r, rows, nullptr, &opt);
        roots = roots && (dc - D.abs().sum(-1) - low.squeeze(0)).abs().max().item() <= 1e-9;
        // nodes of random sides on the first splits of the order: the samples on their sides
        const Tensor row = rows.slice(0, 0, 1), offset = Tensor::from_data({0.0}, {1});
        const std::vector<double> zv = z.data(), yv = y.data();
        for (const int64_t depth :
             {int64_t(1), std::min<int64_t>(3, t.U), std::min<int64_t>(6, t.U)}) {
            const int64_t N = 8;
            std::vector<double> coin(std::size_t(N * depth));
            rng.uniform(coin.data(), coin.size(), -1.0, 1.0);
            for (double &c : coin) {
                c = c < 0 ? -1.0 : 1.0;
            }
            const Tensor sides = Tensor::from_data(coin, {N, depth});
            // the nodes' bounds at multipliers 0, then after steps
            std::vector<int64_t> order;
            const std::vector<double> none =
                priv_affine_node_bounds(t, out, net, ZonoBounds{}, row, offset, sides, 0, &order)
                    .data();
            for (const int64_t steps : {0, 1, 4, -3}) {
                const std::vector<double> low_n =
                    priv_affine_node_bounds(t, out, net, ZonoBounds{}, row, offset, sides,
                                            std::max<int64_t>(steps, 0), nullptr,
                                            steps < 0 ? -steps : 0) // Polyak's steps
                        .data();
                // no step lowers a bound, and no sample on a node's sides lies below it
                for (int64_t node = 0; node < N; ++node) {
                    moved += low_n[std::size_t(node)] > none[std::size_t(node)] + 1e-9 ? 1 : 0;
                    nodes_hold =
                        nodes_hold && low_n[std::size_t(node)] >= none[std::size_t(node)] - 1e-9;
                    for (int64_t p = 0; p < P; ++p) {
                        // on the node's sides: sigma z <= 0 for every split
                        bool inside = true;
                        for (int64_t j = 0; j < depth; ++j) {
                            inside = inside &&
                                     coin[std::size_t(node * depth + j)] *
                                             zv[std::size_t(p * t.U + order[std::size_t(j)])] <=
                                         0;
                        }
                        if (!inside) {
                            continue;
                        }
                        // the sample's row is at least the node's bound
                        ++counted;
                        nodes_hold =
                            nodes_hold && low_n[std::size_t(node)] <= yv[std::size_t(p * 2)] + 1e-9;
                    }
                }
            }
        }
    }
    check(in_box, b + ": a crossing neuron's factor of a sampled input lies in [-1, 1]");
    check(forms, b + ": the crossing neurons' inputs are their affine forms at the factors");
    check(rows_hold, b + ": the output rows are their affine forms at the factors");
    check(roots, b + ": an affine form's minimum over the box is the pass's bound");
    check(nodes_hold && counted > 0, b + ": an affine node's bound holds its sampled inputs");
    check(moved > 0, b + ": the multipliers' steps raise affine nodes' bounds");
}

/// priv_affine_bab verifies only what every sample satisfies, splits, and stays open at its
/// limits (the deadline, the frontier's bytes, another activation, rows beyond the budget).
void affine_bab_verdicts(const std::string &b) {
    Rng rng(67);
    int wrong = 0, decided = 0, open_limits = 0, limits = 0;
    double nodes = 0;
    for (int net_i = 0; net_i < 5; ++net_i) {
        const NeuralNetwork nn = aux_network(rng, {3, 10, 10, 2}, Activation::relu);
        const ZonoNet net(nn, 3, 2, "bounds", "length");
        const Tensor x = Tensor({{0.1, -0.2, 0.3}}), r = Tensor({{0.6, 0.5, 0.7}});
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
        std::vector<double> pts(std::size_t(4000 * 3));
        rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
        const std::vector<double> y =
            nn.evaluate(Tensor::from_data(pts, {4000, 3}).multiply(r) + x).data();
        double least = kInfinity;
        for (std::size_t i = 0; i < 4000; ++i) {
            least = std::min(least, y[i * 2]);
        }
        const Tensor row = Tensor({{1.0, 0.0}});
        std::map<std::string, double> stats;
        // the row's slopes at the root (crown-bab's), or the chords
        CrownBabOptions co;
        co.root_steps = 10;
        const std::vector<Tensor> slopes =
            net_i % 2 == 0 ? priv_crown_bab_slopes(out, net, ZonoBounds{}, x, r, row,
                                                   Tensor::from_data({least}, {1}), co, stats)
                           : std::vector<Tensor>{};
        const AffineTable t = priv_affine_table(out, net, ZonoBounds{}, x, r, slopes, 1 << 30);
        for (const double gap : {0.5, 0.1, 0.02}) {
            const Tensor offset = Tensor::from_data(std::vector<double>{least - gap}, {1});
            AffineBabOptions o;
            o.batch = net_i % 2 == 0 ? 6 : 4096; // a few nodes at once: the parts' slicing
            o.steps = net_i % 3;
            o.polyak = net_i % 2 == 0 ? 2 : 0; // Polyak's steps, the line search, or none
            if (b != "lean" && net_i % 2 == 1) {
                o.search_dtype = DType::float32; // the steps in float32 where there is
            }
            o.deadline = now_seconds() + 5;
            const int res = priv_affine_bab(t, out, net, ZonoBounds{}, row, offset, o, stats);
            decided += res;
            if (res == 1) {
                for (std::size_t i = 0; i < 4000; ++i) {
                    wrong += y[i * 2] <= least - gap;
                }
            }
            // its limits leave the row open: no time, no bytes for the open nodes
            AffineBabOptions late = o, small = o;
            late.deadline = now_seconds() - 1;
            small.frontier_bytes = 1;
            std::map<std::string, double> s2;
            const Tensor hard = Tensor::from_data(std::vector<double>{least - 1e-4}, {1});
            if (priv_affine_bab(t, out, net, ZonoBounds{}, row, hard, o, s2) == 0 ||
                s2["affine_bab_nodes"] > 0) {
                ++limits;
                open_limits +=
                    priv_affine_bab(t, out, net, ZonoBounds{}, row, hard, late, s2) == 0 &&
                    priv_affine_bab(t, out, net, ZonoBounds{}, row, hard, small, s2) == 0;
            }
        }
        if (stats.count("affine_bab_nodes")) {
            nodes += stats.at("affine_bab_nodes");
        }
        // not applicable: rows beyond the budget, a layer that is not a ReLU
        const AffineTable none = priv_affine_table(out, net, ZonoBounds{}, x, r, {}, 1);
        std::vector<Activation> acts = nn.pairs().activations;
        acts[0] = Activation::tanh;
        const NeuralNetwork other(cora::nn::detail::Pairs{}, nn.pairs().layers, acts);
        const ZonoNet net_o(other, 3, 2, "bounds", "length");
        const ZonoPropagation out_o =
            net_o.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
        const AffineTable tanh_t = priv_affine_table(out_o, net_o, ZonoBounds{}, x, r, {}, 1 << 30);
        AffineBabOptions o;
        ++limits;
        open_limits += (t.U == 0 || !none.applicable) && !tanh_t.applicable &&
                       priv_affine_bab(tanh_t, out_o, net_o, ZonoBounds{}, row,
                                       Tensor::from_data({least - 1.0}, {1}), o, stats) == 0;
    }
    check(wrong == 0, b + ": affine-bab verifies no row that a sample violates");
    check(decided > 0 && nodes > 0, b + ": affine-bab splits and verifies");
    check(open_limits == limits, b + ": affine-bab stays open at its limits");
}

/// A product layer's planes per row (ZonoBackward::product_mix): at mix 0 the bound is the set's
/// line's, at random mixes and sides it holds every sampled output, and its gradients in mix and
/// side are the difference quotients.
void product_planes(const std::string &b) {
    Rng rng(71);
    const int64_t P = 4000, R = 2;
    bool same = true, holds = true;
    int64_t close = 0, compared = 0, moved = 0;
    for (int net_i = 0; net_i < 4; ++net_i) {
        // a product layer between ReLU layers
        NeuralNetwork base = aux_network(rng, {3, 6, 4, 6, 2}, Activation::relu);
        std::vector<Activation> acts = base.pairs().activations;
        acts[1] = Activation::product;
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, base.pairs().layers, acts);
        const ZonoNet net(nn, 3, 2, "bounds", "length");
        const Tensor x = Tensor({{0.1, -0.2, 0.3}}), r = Tensor({{0.5, 0.4, 0.5}});
        const Tensor rows = Tensor({{1.0, -0.7}, {-0.3, 1.0}});
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
        const Tensor none = x.zeros_like({1, 0});
        const std::vector<double> plain = priv_backward_lower(out, net, none, x, r, rows).data();
        // the samples' outputs
        std::vector<double> pts(std::size_t(P * 3));
        rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
        const std::vector<double> y = nn.evaluate(Tensor::from_data(pts, {P, 3}).multiply(r) + x)
                                          .matmul(rows.matrix_transpose())
                                          .data();
        const auto bound = [&](const std::vector<double> &mv, const std::vector<double> &sv,
                               std::vector<Tensor> *gm, std::vector<Tensor> *gs) {
            std::vector<Tensor> mix(net.W.size()), side(net.W.size());
            mix[1] = Tensor::from_data(mv, {1, R, 2});
            side[1] = Tensor::from_data(sv, {1, R, 2});
            ZonoBackward opt;
            opt.product_mix = &mix;
            opt.product_side = &side;
            opt.g_product_mix = gm;
            opt.g_product_side = gs;
            return priv_backward_lower(out, net, none, x, r, rows, nullptr, &opt).data();
        };
        // mix 0: the set's line, up to the sums' order
        const std::vector<double> zero =
            bound(std::vector<double>(4, 0.0), {0.3, 0.6, 0.1, 0.9}, nullptr, nullptr);
        for (std::size_t j = 0; j < 2; ++j) {
            same = same && std::abs(zero[j] - plain[j]) <= 1e-9;
        }
        for (int trial = 0; trial < 6; ++trial) {
            // random mixes and sides (beyond [0, 1]: clamped)
            std::vector<double> mv(4), sv(4);
            rng.uniform(mv.data(), mv.size(), trial < 2 ? -0.2 : 0.05, trial < 2 ? 1.2 : 0.95);
            rng.uniform(sv.data(), sv.size(), trial < 2 ? -0.2 : 0.05, trial < 2 ? 1.2 : 0.95);
            std::vector<Tensor> gm, gs;
            const std::vector<double> low = bound(mv, sv, &gm, &gs);
            for (int64_t p = 0; p < P; ++p) {
                for (int64_t j = 0; j < R; ++j) {
                    holds = holds && low[std::size_t(j)] <= y[std::size_t(p * R + j)] + 1e-9;
                }
            }
            for (std::size_t j = 0; j < 2; ++j) {
                moved += std::abs(low[j] - plain[j]) > 1e-6;
            }
            if (trial < 2) {
                continue;
            }
            // the gradients: the difference quotients where the pass is smooth
            const std::vector<double> g1 = gm[1].data(), g2 = gs[1].data();
            for (std::size_t i = 0; i < 4; ++i) {
                const double h = 1e-6;
                for (const bool in_mix : {true, false}) {
                    // the bound at +- h in the entry of mix or side
                    std::vector<double> up = in_mix ? mv : sv, down = up;
                    up[i] += h;
                    down[i] -= h;
                    const double hi = (in_mix ? bound(up, sv, nullptr, nullptr)
                                              : bound(mv, up, nullptr, nullptr))[i / 2];
                    const double lo = (in_mix ? bound(down, sv, nullptr, nullptr)
                                              : bound(mv, down, nullptr, nullptr))[i / 2];
                    const double fd = (hi - lo) / (2 * h), g = in_mix ? g1[i] : g2[i];
                    ++compared;
                    close += std::abs(fd - g) <= 1e-4 * std::max(1.0, std::abs(fd)) ? 1 : 0;
                }
            }
        }
    }
    check(same, b + ": a product's planes at mix 0 give the set's line's bound");
    check(holds && moved > 0, b + ": a product's mixed planes hold every sampled output");
    check(compared > 0 && 4 * close >= 3 * compared,
          b + ": the gradients in a product's mix and side are the difference quotients");
}

/// The lean root check (lean_root_check): an interval with few moved inputs is decided by one
/// unrecorded zonotope with a generator per moved input and a slot per neuron with an error;
/// that zonotope holds the sampled outputs, and no violated property is unsat.
void lean_root(const std::string &b) {
    Rng rng(73);
    int wrong = 0, lean = 0, proved = 0, inside = 0, nets = 0;
    for (int net_i = 0; net_i < 5; ++net_i) {
        const NeuralNetwork nn = aux_network(rng, {6, 12, 12, 2}, Activation::relu);
        // two of the six inputs move
        NnProperty p = aux_below(6, 2, 0.0, 0.0, 0.0);
        std::vector<double> lo(6, 0.1), hi(6, 0.1);
        lo[1] = -0.3;
        hi[1] = 0.5;
        lo[4] = -0.4;
        hi[4] = 0.2;
        p.lo = Tensor::from_data(lo, {1, 6});
        p.hi = Tensor::from_data(hi, {1, 6});
        // the samples of the interval and their least y_0
        std::vector<double> xs(std::size_t(4000 * 6));
        rng.uniform(xs.data(), xs.size(), 0.0, 1.0);
        for (std::size_t i = 0; i < xs.size(); ++i) {
            xs[i] = lo[i % 6] + xs[i] * (hi[i % 6] - lo[i % 6]);
        }
        const std::vector<double> y = nn.evaluate(Tensor::from_data(xs, {4000, 6})).data();
        double least = kInfinity, most = -kInfinity;
        for (std::size_t i = 0; i < 4000; ++i) {
            least = std::min(least, y[i * 2]);
            most = std::max(most, y[i * 2]);
        }
        // the unrecorded zonotope with dynamic slots: its y_0 holds the samples'
        ZonoNet net(nn, 2, kInfinity, "bounds", "length");
        net.dynamic_slot_bytes = net_i % 2 == 0 ? int64_t(1) << 30 : 8 * 12 * 6; // or few slots
        const Tensor x = (p.lo + p.hi) * 0.5, r = (p.hi - p.lo) * 0.5;
        const ZonoInput in = net.input_zonotope(x, r, Tensor({{1.0, 4.0}}));
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, false);
        const double reach =
            out.G.abs().sum(1).data()[0] + (out.dr.defined() ? out.dr.data()[0] : 0.0);
        ++nets;
        inside += out.c.data()[0] - reach <= least + 1e-9 && out.c.data()[0] + reach >= most - 1e-9;
        // verify with the lean root check: far below, just below and above the least sample
        NnVerifyOptions o = aux_options("zonotope-alpha", b);
        o.lean_root_check = true;
        o.falsification_order = "bound-first";
        for (const double t : {least - 3.0, least - 0.05, least + 0.05}) {
            p.b = Tensor::from_data(std::vector<double>{t}, {1, 1});
            const NnVerifyResult res = nn.verify(p, 20, o);
            if (res.status == "unsat") {
                for (std::size_t i = 0; i < 4000; ++i) {
                    wrong += y[i * 2] <= t ? 1 : 0;
                }
            }
            lean += res.stats.count("lean_root_verified") ? 1 : 0;
            proved += t == least - 3.0 && res.status == "unsat" ? 1 : 0;
        }
    }
    // more moved inputs than one plan takes (16): the generators go through in parts
    {
        const NeuralNetwork nn = aux_network(rng, {18, 12, 2}, Activation::relu);
        const Tensor lo = Tensor::from_data(std::vector<double>(18, -0.2), {1, 18});
        const Tensor hi = Tensor::from_data(std::vector<double>(18, 0.3), {1, 18});
        std::vector<double> xs(std::size_t(2000 * 18));
        rng.uniform(xs.data(), xs.size(), -0.2, 0.3);
        const std::vector<double> y = nn.evaluate(Tensor::from_data(xs, {2000, 18})).data();
        double least = kInfinity, most = -kInfinity;
        for (std::size_t i = 0; i < 2000; ++i) {
            least = std::min(least, y[i * 2]);
            most = std::max(most, y[i * 2]);
        }
        ZonoNet net(nn, 18, kInfinity, "bounds", "length");
        net.dynamic_slot_bytes = int64_t(1) << 30;
        const Tensor x = (lo + hi) * 0.5, r = (hi - lo) * 0.5;
        const ZonoInput in = net.input_zonotope(x, r); // a generator per input (18)
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, false);
        const double reach =
            out.G.abs().sum(1).data()[0] + (out.dr.defined() ? out.dr.data()[0] : 0.0);
        check(in.G.shape()[1] == 18 && out.c.data()[0] - reach <= least + 1e-9 &&
                  out.c.data()[0] + reach >= most - 1e-9,
              b + ": 18 moved inputs go through in parts and the zonotope holds the samples");
    }
    check(inside == nets, b + ": the unrecorded zonotope with dynamic slots holds the samples");
    check(wrong == 0, b + ": the lean root check is never unsat where a sample violates");
    check(lean > 0 && proved == nets, b + ": the lean root check decides wide margins at the root");
}

/// Three convolutions (the second with stride 2) and a linear layer on a 2 x 6 x 6 input.
NeuralNetwork aux_conv_chain(Rng &rng) {
    const auto conv = [&](int64_t cin, int64_t cout, int64_t side, int64_t stride) {
        std::vector<double> kernel(std::size_t(cout * cin * 9));
        rng.normal(kernel.data(), kernel.size(), 0.6 / std::sqrt(double(cin * 9)));
        const int64_t out = (side + 2 - 3) / stride + 1;
        std::vector<double> bias(std::size_t(cout * out * out));
        rng.normal(bias.data(), bias.size(), 0.2);
        // a 3 x 3 kernel with padding 1, a bias per output
        Conv2dOptions spec;
        spec.stride = {stride, stride};
        spec.pads = {1, 1, 1, 1};
        return Conv2d(Tensor::from_data(kernel, {cout, cin, 3, 3}),
                      Tensor::from_data(bias, {cout * out * out}), {cin, side, side}, spec);
    };
    std::vector<Layer> layers{conv(2, 3, 6, 1), conv(3, 4, 6, 2), conv(4, 3, 3, 1)};
    std::vector<double> W(std::size_t(2 * 27)), c(2);
    rng.normal(W.data(), W.size(), 0.3);
    rng.normal(c.data(), c.size(), 0.3);
    layers.push_back({Tensor::from_data(W, {2, 27}), Tensor::from_data(c, {2})});
    return {cora::nn::detail::Pairs{},
            layers,
            {Activation::relu, Activation::relu, Activation::relu, Activation::identity}};
}

/// verify with native convolutions (native_conv, the float32 nets' only): crown-bab's search copy
/// and the attack on a convolution chain give no unsat where a sample violates, prove a wide
/// margin and find the counterexample of a violated property, as with the patches' products.
void native_convolutions(const std::string &b) {
    if (b == "lean") {
        return; // many small verifications: slow on lean
    }
    Rng rng(83);
    const NeuralNetwork nn = aux_conv_chain(rng);
    std::vector<double> xs(std::size_t(8000 * 72));
    rng.uniform(xs.data(), xs.size(), -0.2, 0.2);
    const std::vector<double> y = nn.evaluate(Tensor::from_data(xs, {8000, 72})).data();
    double least = kInfinity;
    for (std::size_t i = 0; i < 8000; ++i) {
        least = std::min(least, y[i * 2]);
    }
    int wrong = 0, proved = 0, sat = 0, runs = 0;
    for (const std::string method : {"crown-bab", "zonotack"}) {
        for (const bool native : {false, true}) {
            NnVerifyOptions o = aux_options("zonotope-alpha", b);
            o.refinement_method = method;
            o.affine_bab = method == "crown-bab";
            o.relu_bab_crown_windows = true;
            o.native_conv = native;
            o.crown_bab_search = native; // the search copy's steps by the native convolutions
            // far below, just below and above the least sample
            for (const double t : {least - 2.0, least - 0.05, least + 0.05}) {
                const NnVerifyResult r = nn.verify(aux_below(72, 2, -0.2, 0.2, t), 30, o);
                if (r.status == "unsat") {
                    for (std::size_t i = 0; i < 8000; ++i) {
                        wrong += y[i * 2] <= t ? 1 : 0;
                    }
                }
                proved += t == least - 2.0 && r.status == "unsat" ? 1 : 0;
                sat += t == least + 0.05 && r.status == "sat" ? 1 : 0;
            }
            ++runs;
        }
    }
    check(wrong == 0, b + ": native convolutions give no unsat where a sample violates");
    check(proved == runs && sat == runs,
          b + ": native convolutions prove a wide margin and find a counterexample");
}

/// CROWN's layer bounds of a convolution chain on the windows of the receptive fields
/// (priv_crown_bounds' windows) are the whole layers' bounds, with and without slope steps, and
/// hold the sampled layer inputs.
void crown_windows(const std::string &b) {
    Rng rng(79);
    const NeuralNetwork nn = aux_conv_chain(rng);
    // an interval of different radii, the root's zonotope of few generators and slots
    std::vector<double> xv(72), rv(72);
    rng.uniform(xv.data(), xv.size(), -0.5, 0.5);
    rng.uniform(rv.data(), rv.size(), 0.05, 0.3);
    const Tensor x = Tensor::from_data(xv, {1, 72}), r = Tensor::from_data(rv, {1, 72});
    const ZonoNet net(nn, 4, 2, "bounds", "length");
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
    // the samples' inputs of the three ReLU layers
    std::vector<double> pts(std::size_t(2000 * 72));
    rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
    std::vector<Tensor> zs;
    Tensor h = Tensor::from_data(pts, {2000, 72}).multiply(r) + x;
    for (std::size_t k = 0; k < 3; ++k) {
        zs.push_back(net.map(k, h) + net.b[k]);
        h = zs.back().maximum(0.0);
    }
    const double inf = std::numeric_limits<double>::infinity();
    bool same = true, holds = true, narrower = false;
    for (const int64_t steps : {0, 4}) {
        // the whole layers, then the windows (a budget of few entries a chunk too)
        const ZonoBounds whole = priv_crown_bounds(out, net, x, r, steps, 0.25, int64_t(1) << 30);
        for (const int64_t bytes : {int64_t(1) << 30, int64_t(1) << 16}) {
            const ZonoBounds wins = priv_crown_bounds(out, net, x, r, steps, 0.25, bytes, inf,
                                                      false, nullptr, false, 1.0, inf, true);
            for (std::size_t k = 0; k < 3; ++k) {
                same = same && (wins.l[k] - whole.l[k]).abs().max().item() <= 1e-9 &&
                       (wins.u[k] - whole.u[k]).abs().max().item() <= 1e-9;
                holds = holds && zs[k].greater_equal(wins.l[k] - 1e-9).min().item() > 0 &&
                        zs[k].less_equal(wins.u[k] + 1e-9).min().item() > 0;
                narrower = narrower || (wins.u[k] - wins.l[k]).sum().item() <
                                           (out.layers[k].u - out.layers[k].l).sum().item() - 1e-6;
            }
        }
    }
    // out of memory on the windows: half the entries, then the whole layers; the same bounds
    bool backed = true;
    for (const int64_t count : {1, 1000}) {
        const ZonoBounds whole = priv_crown_bounds(out, net, x, r, 0, 0.25, int64_t(1) << 30);
        std::map<std::string, double> stats;
        priv_inject_oom("crown_windows", 0, count);
        const ZonoBounds wins = priv_crown_bounds(out, net, x, r, 0, 0.25, int64_t(1) << 30, inf,
                                                  false, &stats, false, 1.0, inf, true);
        priv_inject_oom("crown_windows", 0, 0);
        for (std::size_t k = 0; k < 3; ++k) {
            backed = backed && stats["relu_bab_crown_oom"] > 0 &&
                     (count == 1 || stats["fallback_windows"] > 0) &&
                     (wins.l[k] - whole.l[k]).abs().max().item() <= 1e-9 &&
                     (wins.u[k] - whole.u[k]).abs().max().item() <= 1e-9;
        }
    }
    check(backed, b + ": the windows out of memory back off to the whole layers' bounds");
    check(same, b + ": CROWN's bounds on the windows are the whole layers' bounds");
    check(holds && narrower, b + ": the windows' bounds hold the sampled inputs and narrow some");
}

/// The branch and bound bounds one interval: a batch of two is refused by the table of affine-bab
/// and by each entry of crown-bab, before anything else is read.
void bab_one_interval(const std::string &b) {
    Rng rng(71);
    const NeuralNetwork nn = aux_network(rng, {3, 6, 2}, Activation::relu);
    const ZonoNet net(nn, 3, 2, "bounds", "length");
    // two intervals in one call
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.1, -0.1}}),
                 r = Tensor({{0.5, 0.4, 0.5}, {0.3, 0.3, 0.3}});
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, x.zeros_like({2, 0}), nullptr, true);
    // the rows of a polytope and the options, nothing of which is read before the refusal
    const ZonoBounds bounds;
    const Tensor rows = Tensor({{1.0, 0.0}}), offsets = Tensor({0.0});
    const CrownBabOptions o;
    std::map<std::string, double> stats;
    const auto confirmed = [](const Tensor &) { return false; };
    // each entry of the branch and bound refuses with its own name
    check(test::raises([&] { priv_affine_table(out, net, bounds, x, r, {}, 1 << 20); },
                       Error::wrong_value, "affine-bab bounds one interval"),
          b + ": affine-bab: a batch of two intervals");
    check(test::raises(
              [&] { priv_crown_bab(out, net, bounds, x, r, rows, offsets, o, confirmed, stats); },
              Error::wrong_value, "crown-bab bounds one interval"),
          b + ": crown-bab: a batch of two intervals");
    check(
        test::raises([&] { priv_crown_bab_roots(out, net, bounds, x, r, rows, offsets, o, stats); },
                     Error::wrong_value, "crown-bab bounds one interval"),
        b + ": crown-bab roots: a batch of two intervals");
    check(test::raises(
              [&] { priv_crown_bab_slopes(out, net, bounds, x, r, rows, offsets, o, stats); },
              Error::wrong_value, "crown-bab bounds one interval"),
          b + ": crown-bab slopes: a batch of two intervals");
}

/// priv_crown_bab on nets of other activations (a product, a softmax's exp and reciprocal): its
/// nodes batch the lines of the root's record, a verified polytope holds every sample.
void crown_bab_other_layers(const std::string &b) {
    Rng rng(59);
    std::vector<NeuralNetwork> nets;
    {
        NeuralNetwork base = aux_network(rng, {3, 6, 4, 6, 2}, Activation::relu);
        std::vector<Activation> acts = base.pairs().activations;
        acts[1] = Activation::product;
        nets.emplace_back(cora::nn::detail::Pairs{}, base.pairs().layers, acts);
    }
    nets.push_back(aux_softmax_network(rng, 1.0, false));
    {
        // a residual: layer 1 adds layer 0's output
        NeuralNetwork base = aux_network(rng, {3, 6, 6, 2}, Activation::relu);
        std::vector<Layer> layers = base.pairs().layers;
        layers[1].residuals.push_back({0, nullptr});
        nets.emplace_back(cora::nn::detail::Pairs{}, layers, base.pairs().activations);
    }
    int wrong = 0, decided = 0;
    double nodes = 0;
    for (const NeuralNetwork &nn : nets) {
        for (const bool lse : {false, true}) {
            // the root's record and the least sampled output
            const ZonoNet net(nn, 3, 2, "bounds", "length");
            const Tensor x = Tensor({{0.1, -0.2, 0.3}}), r = Tensor({{0.5, 0.4, 0.5}});
            const ZonoInput in = net.input_zonotope(x, r);
            const ZonoPropagation out =
                net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
            std::vector<double> pts(std::size_t(4000 * 3));
            rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
            const Tensor xs = Tensor::from_data(pts, {4000, 3}).multiply(r) + x;
            const std::vector<double> y = nn.evaluate(xs).data();
            double least = kInfinity;
            for (std::size_t i = 0; i < 4000; ++i) {
                least = std::min(least, y[i * 2]);
            }
            for (const double gap : {0.4, 0.05}) {
                CrownBabOptions o;
                // a few steps, small batches and the look-ahead
                o.steps = 5;
                o.root_steps = 10;
                o.batch = 4;
                o.fsb = 2;
                o.softmax_lse = lse;
                o.product_steps = lse ? 6 : 0; // the products' planes per row, from McCormick's
                o.product_start = gap > 0.1 ? 1.0 : 0.0;
                o.deadline = now_seconds() + 5;
                std::map<std::string, double> stats;
                const Tensor rows = Tensor({{1.0, 0.0}});
                const Tensor offsets = Tensor::from_data(std::vector<double>{least - gap}, {1});
                // the steps in float32 where the backend has it (not lean)
                const ZonoNet net_s = priv_zono_net_to(net, DType::float32);
                const ZonoPropagation out_s = priv_record_to(out, DType::float32);
                const ZonoBounds bounds_s = priv_bounds_to(ZonoBounds{}, DType::float32);
                const CrownBabSearch search{&out_s, &net_s, &bounds_s};
                const int res = priv_crown_bab(
                    out, net, ZonoBounds{}, x, r, rows, offsets, o,
                    [](const Tensor &) { return false; }, stats,
                    b != "lean" && lse ? &search : nullptr);
                decided += res == 1 ? 1 : 0;
                if (res == 1) {
                    for (std::size_t i = 0; i < 4000; ++i) {
                        wrong += y[i * 2] <= least - gap;
                    }
                }
                if (stats.count("crown_bab_nodes")) {
                    nodes += stats.at("crown_bab_nodes");
                }
            }
        }
    }
    check(wrong == 0, b + ": crown-bab on other activations holds every sample it verifies");
    check(decided > 0 && nodes > 0, b + ": crown-bab splits and verifies on other activations");
}

/// crown-bab is never unsat where a sample violates the property, proves most properties of a
/// wide margin, and finds a checked counterexample of a violated one.
void crown_bab_verdicts(const std::string &b) {
    if (b == "lean") {
        return; // many small verifications: slow on lean
    }
    Rng rng(37);
    int wrong = 0, proved = 0, wide = 0, sat = 0, violated = 0, two_roots = 0;
    double nodes = 0, affine = 0;
    for (int net_i = 0; net_i < 6; ++net_i) {
        const NeuralNetwork nn = aux_network(rng, {2, 10, 10, 2}, Activation::relu);
        std::vector<double> xs(std::size_t(20000 * 2));
        rng.uniform(xs.data(), xs.size(), -1.0, 1.0);
        const std::vector<double> y = nn.evaluate(Tensor::from_data(xs, {20000, 2})).data();
        double least = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < 20000; ++i) {
            least = std::min(least, y[i * 2]);
        }
        NnVerifyOptions o = aux_options("zonotope-alpha", b);
        o.refinement_method = "crown-bab";
        o.falsification_order = "bound-first";
        o.crown_bab_batch = 8; // a few nodes at once: the stack and the batches' slicing
        o.crown_bab_fsb = net_i % 2 == 0 ? 0 : 3; // BaBSR's score, or the look-ahead
        o.crown_bab_search = net_i % 3 == 0;      // the steps in the search dtype, float64 decides
        o.affine_bab = net_i >= 3;                // first on the root's affine form
        o.affine_bab_slopes = net_i == 3 ? "chord" : "crown";
        o.affine_bab_batch = 16;
        for (const double t : {least - 0.3, least - 0.02, least + 0.05}) {
            const NnVerifyResult r = nn.verify(aux_below(2, 2, -1.0, 1.0, t), 30, o);
            if (r.status == "unsat") {
                for (std::size_t i = 0; i < 20000; ++i) {
                    wrong += y[i * 2] <= t ? 1 : 0;
                }
            }
            if (r.stats.count("crown_bab_nodes")) {
                nodes += r.stats.at("crown_bab_nodes");
            }
            if (r.stats.count("affine_bab_verified")) {
                affine += r.stats.at("affine_bab_verified");
            }
            if (t == least + 0.05) {
                ++violated;
                sat += r.status == "sat" ? 1 : 0;
            }
            if (t != least - 0.3) {
                continue;
            }
            ++wide;
            proved += r.status == "unsat" ? 1 : 0;
            // two polytopes, y_0 <= t or -y_0 <= -(least + 2): their roots at once first
            NnProperty two = aux_below(2, 2, -1.0, 1.0, t);
            two.A = Tensor::from_data(std::vector<double>{1.0, 0.0, -1.0, 0.0}, {2, 1, 2});
            two.b = Tensor({{t}, {-(least + 2.0)}});
            two.poly_case = {0, 0};
            const NnVerifyResult r2 = nn.verify(two, 30, o);
            if (r2.status == "unsat") {
                for (std::size_t i = 0; i < 20000; ++i) {
                    wrong += y[i * 2] <= t || y[i * 2] >= least + 2.0 ? 1 : 0;
                }
            }
            if (r2.stats.count("crown_bab_roots_seconds")) {
                ++two_roots;
            }
        }
    }
    check(wrong == 0, b + ": crown-bab is never unsat where a sample violates the property");
    check(2 * proved >= wide, b + ": crown-bab proves most properties of a wide margin");
    check(sat == violated, b + ": crown-bab finds the counterexample of a violated property");
    check(nodes > 0, b + ": crown-bab splits nodes");
    check(two_roots > 0, b + ": crown-bab bounds the roots of several polytopes at once");
    check(affine > 0, b + ": crown-bab's polytopes are verified on their affine forms first");
}

/// A step on the slopes stays in [0, 1] for gradients of any size, where every slope bounds the
/// sampled outputs. A gradient that is not a number, or infinite, never proves anything: the bound
/// at its slopes is above no margin, in the propagation and in the backward pass.
void slope_steps(const std::string &b) {
    // 1. a network, two sets and what the outputs reach
    Rng rng(31);
    const double inf = std::numeric_limits<double>::infinity(),
                 nan = std::numeric_limits<double>::quiet_NaN();
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.4, 0.3, 0.5}, {0.25, 0.4, 0.3}}), a = Tensor({{1.0}, {-0.7}});
    const NeuralNetwork nn = aux_network(rng, {3, 6, 5, 2}, Activation::relu);
    const ZonoNet net(nn, 3, inf, "bounds", "length");
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    std::vector<double> pts(std::size_t(2000 * 3)), least;
    rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
    for (int64_t i = 0; i < 2; ++i) {
        const Tensor xs =
            Tensor::from_data(pts, {2000, 3}).multiply(r.slice(0, i, i + 1)) + x.slice(0, i, i + 1);
        least.push_back(nn.evaluate(xs).matmul(a).min().item());
    }

    // 2. one step with the gradient g in every slope of layer `at`, zero in the others
    const std::vector<Tensor> start = priv_alpha_start(out, net, Tensor());
    const auto stepped = [&](double g, std::size_t at) {
        std::vector<Tensor> alpha = start, m1(start.size()), m2(start.size()), grad(start.size());
        for (std::size_t k = 0; k < start.size(); ++k) {
            if (start[k].defined()) {
                grad[k] = start[k].full_like(start[k].shape(), k == at ? g : 0.0);
            }
        }
        priv_adam_slopes(alpha, m1, m2, grad, 1, 3.0);
        return alpha;
    };

    // 3. finite gradients: slopes in [0, 1], bounds below the samples; the others: no bound at all
    bool inside = true, holds = true, none = true;
    for (std::size_t k = 0; k < start.size(); ++k) {
        if (!start[k].defined()) {
            continue;
        }
        for (const double g : {1e-3, -1e-3, 1e6, -1e6, nan, inf, -inf}) {
            const std::vector<Tensor> alpha = stepped(g, k);
            const Tensor back =
                priv_backward_lower(out, net, Tensor(), x, r, a.matrix_transpose(), &alpha);
            for (int64_t i = 0; i < 2; ++i) {
                const double forward = aux_alpha_lower(net, in, Tensor(), alpha, a, i),
                             backward = back.data()[std::size_t(i)];
                if (std::isfinite(g)) {
                    inside = inside && alpha[k].min().item() >= 0 && alpha[k].max().item() <= 1;
                    holds = holds && forward <= least[std::size_t(i)] &&
                            backward <= least[std::size_t(i)];
                } else {
                    // above no margin, not even one below every output
                    none = none && !(forward > least[std::size_t(i)]) &&
                           !(backward > least[std::size_t(i)]);
                }
            }
        }
    }
    check(inside, b + ": a step on the slopes stays in [0, 1]");
    check(holds, b + ": the bounds at the stepped slopes hold the sampled outputs");
    check(none, b + ": a gradient that is not finite proves nothing");
}

/// CROWN's backward bound holds the sampled outputs of the intervals, with splits, for every
/// activation and with given ReLU slopes; on an interval around a point it is close to the output.
void backward_bounds(const std::string &b) {
    Rng rng(17);
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.4, 0.3, 0.5}, {0.25, 0.4, 0.3}});
    const Tensor splits = Tensor({{-3.0, 5.0}, {0.0, 0.0}}),
                 rows = Tensor({{1.0, -0.7}, {-0.3, 1.0}});
    std::vector<double> pts(std::size_t(3000 * 3));
    rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
    for (const Activation a : {Activation::relu, Activation::sigmoid, Activation::tanh}) {
        const NeuralNetwork nn = aux_network(rng, {3, 6, 5, 2}, a);
        const ZonoNet net(nn, 3, 2, "bounds", "length");
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out = net.forward(in.c, in.dr, in.G, splits, nullptr, true);
        std::vector<Tensor> half;
        if (a == Activation::relu) {
            half = priv_alpha_start(out, net, splits);
        }
        for (Tensor &t : half) {
            if (t.defined()) {
                t = t.full_like(t.shape(), 0.5);
            }
        }
        // CROWN's slopes, then the given ones (ReLU only)
        for (const bool given : {false, true}) {
            if (given && a != Activation::relu) {
                continue;
            }
            const std::vector<double> lower =
                priv_backward_lower(out, net, splits, x, r, rows, given ? &half : nullptr).data();
            bool holds = true;
            for (int64_t i = 0; i < 2; ++i) {
                const Tensor xs = Tensor::from_data(pts, {3000, 3}).multiply(r.slice(0, i, i + 1)) +
                                  x.slice(0, i, i + 1);
                const std::vector<double> hv = (xs.matmul(net.W[0]) + net.b[0]).data();
                const std::vector<double> y =
                    nn.evaluate(xs).matmul(rows.matrix_transpose()).data();
                for (std::size_t p = 0; p < 3000; ++p) {
                    // set 0 holds neuron 3 at least 0 and neuron 5 at most 0
                    if (i == 0 && (hv[p * 6 + 2] < 0 || hv[p * 6 + 4] > 0)) {
                        continue;
                    }
                    for (std::size_t j = 0; j < 2; ++j) {
                        holds = holds && lower[std::size_t(i) * 2 + j] <= y[p * 2 + j];
                    }
                }
            }
            check(holds, b + ": CROWN's backward bound holds the sampled outputs" +
                             (given ? " (slopes given)" : ""));
        }
        // alpha-CROWN: the optimized slopes hold the sampled outputs, at least CROWN's bound
        const Tensor crown = priv_backward_lower(out, net, splits, x, r, rows);
        const Tensor opt = priv_backward_alpha(out, net, splits, x, r, rows, 20, 0.1);
        bool holds = opt.greater_equal(crown - 1e-9).min().item() > 0;
        const std::vector<double> lower = opt.data();
        for (int64_t i = 0; i < 2; ++i) {
            const Tensor xs = Tensor::from_data(pts, {3000, 3}).multiply(r.slice(0, i, i + 1)) +
                              x.slice(0, i, i + 1);
            const std::vector<double> hv = (xs.matmul(net.W[0]) + net.b[0]).data();
            const std::vector<double> y = nn.evaluate(xs).matmul(rows.matrix_transpose()).data();
            for (std::size_t p = 0; p < 3000; ++p) {
                if (i == 0 && (hv[p * 6 + 2] < 0 || hv[p * 6 + 4] > 0)) {
                    continue;
                }
                for (std::size_t j = 0; j < 2; ++j) {
                    holds = holds && lower[std::size_t(i) * 2 + j] <= y[p * 2 + j];
                }
            }
        }
        check(holds, b + ": alpha-CROWN holds the sampled outputs, at least CROWN's bound");
    }
}

/// The chord above a crossing ReLU holds at both ends at the stored slope, in long double, at the
/// witness l = -0.006077605996286801, u = 0.008781622029526388, where -chord l alone is 1.9e-19
/// short of relu(u) (CORALean !971, fixture 9529).
void relu_chord_both_ends(const std::string &b) {
    const double lv = -0.006077605996286801, uv = 0.008781622029526388;
    const Tensor l({{lv}}), u({{uv}});
    const Tensor chord = u.divide((u - l).maximum(numerics::kTiny));
    const long double s = chord.item(), o = priv_relu_chord_offset(l, u, chord).item();
    const long double old = chord.multiply(l).negative().item();
    check(s * uv + o >= (long double)uv && s * lv + o >= 0.0L,
          b + ": the ReLU's chord above holds at both ends at the witness");
    // Only an extended long double sees the 1.9e-19 shortfall (MSVC's long double is double).
    if (sizeof(long double) > sizeof(double)) {
        check(s * uv + old < (long double)uv, b + ": -chord l alone is short at the witness");
    }
}

/// The dual rows' chord face y <= s x + o holds at both ends at the stored slope in long double at
/// relu_chord_both_ends' witness: one neuron's record with zero centers and output generators, so
/// the face's offset is priv_relu_chord_offset itself (-s l alone is 1.9e-19 short).
void dual_chord_face(const std::string &b) {
    const double lv = -0.006077605996286801, uv = 0.008781622029526388;
    const NeuralNetwork nn({{Tensor({{1.0}}), Tensor::zeros({1})}, ReLU()});
    const ZonoNet net(nn, 1, 1, "bounds", "length");
    ZonoPropagation out;
    ZonoLayerRecord rec;
    rec.l = Tensor({{lv}});
    rec.u = Tensor({{uv}});
    rec.er = Tensor({{1.0}});
    rec.c_in = rec.c_out = Tensor({{0.0}});
    rec.G_in = Tensor::ones({1, 1, 1});
    rec.G_out = Tensor::zeros({1, net.q, 1});
    out.layers.push_back(rec);
    const auto [C, d] = priv_dual_rows(out, net, Tensor(), 1);
    check(d.defined() && d.shape()[1] == 3, b + ": the three faces of the crossing neuron");
    if (!d.defined() || d.shape()[1] != 3) {
        return;
    }
    // the third face y - s x <= o at (u, u) and (l, 0); its row G_out - s G_in is -s exactly
    const long double o = d.slice(1, 2, 3).item(), s = -C.slice(1, 2, 3).slice(2, 0, 1).item();
    check(s * uv + o >= (long double)uv && s * lv + o >= 0.0L,
          b + ": the chord face of the dual rows holds at both ends at the witness");
}

/// The certificate on rows of very different norms is at most the program's optimum: min w beta
/// over beta in [-1, 1] with c_i beta <= d_i, exact in long double (weak duality on the rows as
/// given, not on rows rescaled to unit norm and rounded).
void dual_unscaled_rows(const std::string &b) {
    Rng rng(29);
    std::vector<double> v(std::size_t(200 * 7));
    rng.uniform(v.data(), v.size(), -1.0, 1.0);
    int violations = 0;
    for (std::size_t t = 0; t < 200; ++t) {
        const double *x = v.data() + 7 * t;
        // three rows c beta <= d of norms 1e-3 to 1e3, all holding at beta = x[6] / 2
        const double beta0 = x[6] / 2, w = x[0];
        std::vector<double> c, d;
        long double lo = -1, hi = 1;
        for (int i = 0; i < 3; ++i) {
            const double ci = x[1 + i] * std::pow(10.0, 3.0 * (i - 1)),
                         di = ci * beta0 + 0.1 * x[4];
            c.push_back(ci);
            d.push_back(std::max(di, ci * beta0));
            const long double r = (long double)(d.back()) / ci;
            if (ci > 0) {
                hi = std::min(hi, r);
            }
            if (ci < 0) {
                lo = std::max(lo, r);
            }
        }
        // the optimum at an end of the feasible interval, and the certificate
        const long double opt = w > 0 ? w * lo : w * hi;
        const double h =
            priv_dual_lower(Tensor::from_data({w}, {1, 1, 1}), Tensor::from_data(c, {1, 3, 1}),
                            Tensor::from_data(d, {1, 3}), 40, 0.1, DType::float64)
                .item();
        violations += (long double)h > opt + 1e-15L;
    }
    check(violations == 0, b + ": the dual certificate is at most the optimum on unequal rows");
}

/// A softmax's log-sum-exp line (ZonoBackward::softmax_lse): ZonoNet finds the softmax, its bounds
/// hold the sampled outputs, alone and in CROWN's layer bounds (inside the zonotope's), and it is
/// tighter than the exp and reciprocal lines on some row.
void softmax_lse(const std::string &b) {
    Rng rng(43);
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.3, 0.2, 0.4}, {0.15, 0.3, 0.2}});
    std::vector<double> pts(std::size_t(3000 * 3));
    rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
    bool found = true, holds = true, inside = true, tighter = false;
    for (const bool softmax_out : {true, false}) {
        for (const double scale : {0.5, 2.0}) {
            const NeuralNetwork nn = aux_softmax_network(rng, scale, softmax_out);
            const ZonoNet net(nn, 3, 4, "bounds", "length");
            for (std::size_t k = 0; k < net.softmax.size(); ++k) {
                found = found && net.softmax[k] == (k == 3);
            }
            const ZonoInput in = net.input_zonotope(x, r);
            const ZonoPropagation out =
                net.forward(in.c, in.dr, in.G, x.zeros_like({2, 0}), nullptr, true);
            // the rows +-e_i of every output: lower and upper bounds
            const int64_t m = net.num_outputs;
            const Tensor eye = x.eye_like(m), rows = Tensor::concat({eye, eye.negative()}, 0);
            ZonoBackward soft;
            soft.softmax_lse = true;
            const Tensor plain = priv_backward_lower(out, net, Tensor(), x, r, rows);
            const Tensor lse = priv_backward_lower(out, net, Tensor(), x, r, rows, nullptr, &soft);
            tighter = tighter || lse.greater(plain + 1e-9).max(1).max(0).item() > 0;
            // CROWN's layer bounds with the line, without and with slope steps
            const ZonoBounds crown =
                priv_crown_bounds(out, net, x, r, 0, 0.25, int64_t(1) << 30, kInfinity, true);
            const ZonoBounds steps =
                priv_crown_bounds(out, net, x, r, 5, 0.25, int64_t(1) << 30, kInfinity, true);
            const ZonoPropagation with = net.forward(in.c, in.dr, in.G, x.zeros_like({2, 0}),
                                                     nullptr, true, nullptr, &crown);
            ZonoBackward given = soft;
            given.bounds = &crown;
            const Tensor at = priv_backward_lower(with, net, Tensor(), x, r, rows, nullptr, &given);
            for (int64_t i = 0; i < 2; ++i) {
                // the samples' inputs of every activation layer and outputs
                Tensor h = Tensor::from_data(pts, {3000, 3}).multiply(r.slice(0, i, i + 1)) +
                           x.slice(0, i, i + 1);
                const Tensor y = nn.evaluate(h);
                const Tensor ys = Tensor::concat({y, y.negative()}, 1);
                for (const Tensor *bound : {&lse, &at}) {
                    holds = holds && ys.greater_equal(bound->slice(0, i, i + 1)).min().item() > 0;
                }
                // every activation layer's sampled inputs inside its bounds
                std::size_t next = 0;
                std::vector<Tensor> outs{h};
                for (std::size_t k = 0; k < net.W.size(); ++k) {
                    const Tensor z = net.linear(k, outs);
                    outs.push_back(priv_apply(net.activations[k], z));
                    if (net.activations[k] == Activation::identity) {
                        continue;
                    }
                    const ZonoLayerRecord &rec = out.layers[next++];
                    // inside CROWN's bounds, which lie inside the zonotope's
                    for (const ZonoBounds *bd : {&crown, &steps}) {
                        const Tensor l = bd->l[k].slice(0, i, i + 1),
                                     u = bd->u[k].slice(0, i, i + 1);
                        holds = holds && z.greater_equal(l).min().item() > 0 &&
                                z.less_equal(u).min().item() > 0;
                        inside = inside &&
                                 l.greater_equal(rec.l.slice(0, i, i + 1)).min().item() > 0 &&
                                 u.less_equal(rec.u.slice(0, i, i + 1)).min().item() > 0;
                    }
                }
            }
        }
    }
    check(found && vnncomp_options("vit").crown_softmax_lse,
          b + ": ZonoNet finds the softmax's reciprocal of the exps' sums (on for vit)");
    check(holds, b + ": the softmax's log-sum-exp line holds the sampled outputs and layer inputs");
    check(inside, b + ": CROWN's bounds with the softmax's line lie inside the zonotope's");
    check(tighter, b + ": the softmax's line is tighter than the exp and reciprocal lines");
    // verify with the line: the check's and relu-bab's (the softmax keeps its slots)
    const NeuralNetwork nn = aux_softmax_network(rng, 1.0, false);
    const double least = aux_least_output(nn, rng, 3, -0.2, 0.2);
    for (const std::string refinement : {"naive", "relu-bab"}) {
        NnVerifyOptions o = aux_options("zonotope-alpha", b);
        o.falsification_order = "bound-first";
        o.refinement_method = refinement;
        o.crown_softmax_lse = true;
        o.backward_bound = true;
        const NnVerifyResult safe = nn.verify(aux_below(3, 2, -0.2, 0.2, least - 1.0), 20, o);
        const NnVerifyResult unsafe = nn.verify(aux_below(3, 2, -0.2, 0.2, least + 0.01), 20, o);
        check(safe.status == "unsat" && unsafe.status != "unsat",
              b + " " + refinement + ": with the softmax's line unsat far below the outputs only");
    }
}

/// CROWN's bounds of the layers' inputs (priv_crown_bounds) hold the sampled inputs of every
/// activation layer, inside the zonotope's, alpha-CROWN's at least as tight; the zonotope with its
/// lines at them holds the sampled outputs. ReLU nets and one of every other activation.
void crown_bounds(const std::string &b) {
    Rng rng(23);
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.4, 0.3, 0.5}, {0.25, 0.4, 0.3}});
    std::vector<double> pts(std::size_t(3000 * 3));
    rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
    // a ReLU net, then one of every activation (small weights: exp and the products stay small)
    const NeuralNetwork relu = aux_network(rng, {3, 8, 8, 6, 2}, Activation::relu);
    std::vector<Layer> layers;
    const std::vector<Activation> acts{
        Activation::relu,    Activation::tanh,    Activation::exp,    Activation::reciprocal,
        Activation::sigmoid, Activation::product, Activation::square, Activation::identity};
    const std::vector<int64_t> sizes{3, 8, 6, 6, 6, 6, 4, 4, 2};
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        std::vector<double> W(static_cast<std::size_t>(sizes[k + 1] * sizes[k])),
            c(static_cast<std::size_t>(sizes[k + 1]));
        rng.normal(W.data(), W.size(), 0.8 / std::sqrt(double(sizes[k])));
        rng.normal(c.data(), c.size(), 0.3);
        layers.push_back(
            {Tensor::from_data(W, {sizes[k + 1], sizes[k]}), Tensor::from_data(c, {sizes[k + 1]})});
    }
    const NeuralNetwork mixed(cora::nn::detail::Pairs{}, layers, acts);
    // the same with copies among the product's operands (a gather's): rows 1 and 3 of its layer
    std::vector<Layer> twice = layers;
    {
        std::vector<double> W = twice[5].W.data(), c = twice[5].b.data();
        for (int64_t j = 0; j < 6; ++j) {
            W[std::size_t(1 * 6 + j)] = W[std::size_t(j)];
            W[std::size_t(3 * 6 + j)] = W[std::size_t(2 * 6 + j)];
        }
        c[1] = c[0];
        c[3] = c[2];
        twice[5] = {Tensor::from_data(W, {4, 6}), Tensor::from_data(c, {4})};
    }
    const NeuralNetwork copies(cora::nn::detail::Pairs{}, twice, acts);
    bool holds = true, inside = true, tighter = true, outputs = true, narrower = false;
    bool copied = true;
    for (const NeuralNetwork *nn : {&relu, &mixed, &copies}) {
        // few slots and input generators: the zonotope's bounds are loose
        const ZonoNet net(*nn, 2, 2, "bounds", "length");
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x.zeros_like({2, 0}), nullptr, true);
        const ZonoBounds crown = priv_crown_bounds(out, net, x, r, 0, 0.25, int64_t(1) << 30);
        const ZonoBounds alpha = priv_crown_bounds(out, net, x, r, 10, 0.25, 2000);
        // a product's operands too, the earlier products' planes stepped; the steps' time over
        const double inf = std::numeric_limits<double>::infinity();
        const ZonoBounds planes =
            priv_crown_bounds(out, net, x, r, 4, 0.25, int64_t(1) << 30, inf, false, nullptr, true);
        const ZonoBounds plain = priv_crown_bounds(out, net, x, r, 4, 0.25, int64_t(1) << 30, inf,
                                                   false, nullptr, true, 0.3, now_seconds() - 1);
        if (nn == &copies) {
            copied =
                (planes.u[5].slice(1, 0, 1) - planes.u[5].slice(1, 1, 2)).abs().max().item() == 0 &&
                (planes.l[5].slice(1, 2, 3) - planes.l[5].slice(1, 3, 4)).abs().max().item() == 0;
        }
        const ZonoPropagation with =
            net.forward(in.c, in.dr, in.G, x.zeros_like({2, 0}), nullptr, true, nullptr, &crown);
        for (int64_t i = 0; i < 2; ++i) {
            // the samples' inputs of every layer
            Tensor h = Tensor::from_data(pts, {3000, 3}).multiply(r.slice(0, i, i + 1)) +
                       x.slice(0, i, i + 1);
            const Tensor y = nn->evaluate(h);
            std::size_t next = 0;
            for (std::size_t k = 0; k < net.W.size(); ++k) {
                const Tensor z = h.matmul(net.W[k]) + net.b[k];
                h = priv_apply(net.activations[k], z);
                if (net.activations[k] == Activation::identity) {
                    continue;
                }
                const ZonoLayerRecord &rec = out.layers[next++];
                for (const ZonoBounds *bd : {&crown, &alpha, &planes, &plain}) {
                    const Tensor l = bd->l[k].slice(0, i, i + 1), u = bd->u[k].slice(0, i, i + 1);
                    holds = holds && z.greater_equal(l).min().item() > 0 &&
                            z.less_equal(u).min().item() > 0;
                    inside = inside && l.greater_equal(rec.l.slice(0, i, i + 1)).min().item() > 0 &&
                             u.less_equal(rec.u.slice(0, i, i + 1)).min().item() > 0;
                }
                // the second activation layer: the same relaxation below, alpha-CROWN from CROWN's
                if (next == 2) {
                    tighter = tighter &&
                              alpha.l[k].greater_equal(crown.l[k] - 1e-9).min().item() > 0 &&
                              alpha.u[k].less_equal(crown.u[k] + 1e-9).min().item() > 0;
                }
                narrower = narrower || (crown.u[k] - crown.l[k]).sum().item() <
                                           (rec.u - rec.l).sum().item() - 1e-6;
            }
            // the output zonotope with the lines at CROWN's bounds holds the sampled outputs
            Tensor lo = with.c - with.G.abs().sum(1), hi = with.c + with.G.abs().sum(1);
            if (with.dr.defined()) {
                lo = lo - with.dr;
                hi = hi + with.dr;
            }
            outputs = outputs && y.greater_equal(lo.slice(0, i, i + 1)).min().item() > 0 &&
                      y.less_equal(hi.slice(0, i, i + 1)).min().item() > 0;
        }
    }
    check(holds, b + ": CROWN's bounds hold the sampled inputs of every activation layer");
    check(inside, b + ": CROWN's bounds lie inside the zonotope's");
    check(copied, b + ": a product's copied operands take the bounded copy's bounds");
    check(tighter, b + ": alpha-CROWN's bounds are at least CROWN's over the same relaxations");
    check(narrower, b + ": CROWN's bounds narrow some layer's zonotope bounds");
    check(outputs, b + ": the zonotope with its lines at CROWN's bounds holds the sampled outputs");
    // the check with CROWN's bounds (check_crown_rounds): unsat far below, sat around the least
    NnVerifyOptions o = aux_options("zonotope-alpha", b);
    o.falsification_order = "bound-first";
    o.check_crown_rounds = 2;
    o.check_crown_iterations = 3;
    o.num_init_gens = 1;
    o.num_approx_err = 1;
    const double least = aux_least_output(relu, rng, 3, -0.2, 0.2);
    const NnVerifyResult safe = relu.verify(aux_below(3, 2, -0.2, 0.2, least - 1.0), 20, o);
    const NnVerifyResult unsafe = relu.verify(aux_below(3, 2, -0.2, 0.2, least + 0.01), 20, o);
    check(safe.status == "unsat" && unsafe.status == "sat" &&
              safe.stats.count("check_crown_seconds") == 1,
          b + ": the check with CROWN's bounds is unsat far below the outputs, sat around them");
}

/// The optional checks of a set on y = -max(x, 0), x in [-1, 1]: the bound -1 is reached, so just
/// above it the property fails, also beside a polytope that the zonotope excludes.
void optional_checks(const std::string &b) {
    const Tensor one = Tensor::ones({1, 1}), zero = Tensor::zeros({1});
    // max(x + 2, 0) - 2 is x: CROWN cuts the bounds of the layers after the first alone
    const NeuralNetwork nn(cora::nn::detail::Pairs{},
                           {{one, zero + 2.0}, {one, zero - 2.0}, {one * -1.0, zero}},
                           {Activation::relu, Activation::relu, Activation::identity});
    NnProperty p = aux_below(1, 1, -1.0, 1.0, -0.97);
    p.A = Tensor::ones({2, 1, 1});
    p.b = Tensor::from_data({-5.0, -0.97}, {2, 1});
    p.poly_case = {0, 0};
    // CROWN's bounds of the layers in the check, or the dual certificate
    for (const bool dual : {false, true}) {
        NnVerifyOptions o = aux_options("conzonotope", b);
        o.falsification_order = "bound-first";
        o.dual_certificate = dual;
        o.check_crown_rounds = dual ? 0 : 1;
        const NnVerifyResult r = nn.verify(p, 20, o);
        check(r.status == "sat" &&
                  r.stats.count(dual ? "dual_seconds" : "check_crown_seconds") == 1,
              b + (dual ? ": the dual certificate" : ": the check with CROWN's bounds") +
                  " leaves a polytope open that is reached");
    }
}

/// The dual certificate holds the sampled outputs under the splits, is at least the zonotope's
/// bound, and on a small program reaches its optimum.
void dual_bounds(const std::string &b) {
    Rng rng(23);
    // min beta1 + beta2 over [-1, 1]^2 with beta1 + beta2 >= 0 is 0; lambda = 1 attains it
    const Tensor w = Tensor::from_data({1.0, 1.0}, {1, 1, 2});
    const Tensor C = Tensor::from_data({-1.0, -1.0}, {1, 1, 2}), d = Tensor::zeros({1, 1});
    const double opt = priv_dual_lower(w, C, d, 60, 0.1, DType::float32).item();
    check(opt <= 0 && opt > -0.05, b + ": the dual bound reaches the program's optimum");
    const Tensor x = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.5, -0.1}}),
                 r = Tensor({{0.4, 0.3, 0.5}, {0.25, 0.4, 0.3}});
    const Tensor splits = Tensor({{-3.0, 5.0}, {0.0, 0.0}}),
                 rows = Tensor({{1.0, -0.7}, {-0.3, 1.0}});
    std::vector<double> pts(std::size_t(3000 * 3));
    rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
    const NeuralNetwork nn = aux_network(rng, {3, 6, 5, 2}, Activation::relu);
    for (const double slots : {2.0, 6.0}) {
        const ZonoNet net(nn, 3, slots, "bounds", "length");
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out = net.forward(in.c, in.dr, in.G, splits, nullptr, true);
        const auto [Cr, dr] = priv_dual_rows(out, net, splits, 8);
        // the zonotope's bound of the rows and the dual one
        const Tensor wr = out.G.matmul(rows.matrix_transpose()).permute_dims({0, 2, 1});
        Tensor base = out.c.matmul(rows.matrix_transpose());
        if (out.dr.defined()) {
            base = base - out.dr.matmul(rows.abs().matrix_transpose());
        }
        const Tensor zono = base - wr.abs().sum(-1);
        const Tensor dual = base + priv_dual_lower(wr, Cr, dr, 30, 0.1, DType::float32);
        const std::vector<double> lower = dual.data();
        bool holds = dual.greater_equal(zono).min().item() > 0;
        for (int64_t i = 0; i < 2; ++i) {
            const Tensor xs = Tensor::from_data(pts, {3000, 3}).multiply(r.slice(0, i, i + 1)) +
                              x.slice(0, i, i + 1);
            const std::vector<double> hv = (xs.matmul(net.W[0]) + net.b[0]).data();
            const std::vector<double> y = nn.evaluate(xs).matmul(rows.matrix_transpose()).data();
            for (std::size_t p = 0; p < 3000; ++p) {
                // set 0 holds neuron 3 at least 0 and neuron 5 at most 0
                if (i == 0 && (hv[p * 6 + 2] < 0 || hv[p * 6 + 4] > 0)) {
                    continue;
                }
                for (std::size_t j = 0; j < 2; ++j) {
                    holds = holds && lower[std::size_t(i) * 2 + j] <= y[p * 2 + j];
                }
            }
        }
        check(holds, b + ": the dual certificate holds the sampled outputs, above the zonotope's");
    }
    // the table of one set's crossing neurons: priv_dual_rows' rows of their splits
    const ZonoNet net(nn, 3, 6.0, "bounds", "length");
    const Tensor x0 = x.slice(0, 0, 1), r0 = r.slice(0, 0, 1);
    const ZonoInput in = net.input_zonotope(x0, r0);
    const ZonoPropagation root = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const PrivSplitTable table = priv_split_table(root, net);
    const std::vector<double> ids = table.ids.data();
    const int64_t U = int64_t(ids.size());
    check(U >= 2, b + ": the set has crossing neurons to split");
    if (U < 2) {
        return;
    }
    // the first and the last crossing neuron, below and above 0: priv_dual_rows' -id and +id
    const Tensor some = Tensor::like(x0, {-ids.front(), ids.back()}, {1, 2});
    const auto [Cd, dd] = priv_dual_rows(root, net, some, 0);
    const int64_t L = Cd.shape()[1] / 2; // one block of the two splits per layer
    const Tensor Cs = Cd.reshape({1, L, 2, net.q}).sum(1), ds = dd.reshape({1, L, 2}).sum(1);
    const Tensor R = table.rows.take({0, U - 1}, 0), c = table.c.take({0, U - 1}, 0),
                 dr = table.dr.take({0, U - 1}, 0);
    const Tensor sg = Tensor::like(x0, {-1.0, 1.0}, {1, 2});
    check(test::close(R.multiply(sg.reshape({2, 1})).expand_dims(0), Cs, 1e-12) &&
              test::close(sg.multiply(c.negative()) + dr, ds, 1e-12),
          b + ": the table's rows with the signs are priv_dual_rows'");
    // the bound of nodes of shared rows: at 0 steps priv_dual_lower's, better with steps, sound
    const Tensor wr = root.G.matmul(rows.matrix_transpose()).permute_dims({0, 2, 1}).squeeze(0);
    const Tensor nodes = Tensor::like(x0, {-1.0, 1.0, 1.0, -1.0, 1.0, 1.0}, {3, 2});
    const Tensor at0 = priv_dual_lower_signs(wr, R, c, dr, nodes, 0, 0.1, DType::float32);
    bool same = true;
    for (int64_t k = 0; k < 3; ++k) {
        const Tensor sk = nodes.slice(0, k, k + 1);
        const Tensor Ck = R.multiply(sk.reshape({2, 1})).expand_dims(0);
        const Tensor dk = sk.multiply(c.negative()) + dr;
        same =
            same &&
            test::close(at0.slice(0, k, k + 1),
                        priv_dual_lower(wr.expand_dims(0), Ck, dk, 0, 0.1, DType::float32), 1e-10);
    }
    check(same, b + ": the nodes' bound at 0 steps is priv_dual_lower's");
    Tensor best;
    const Tensor at30 =
        priv_dual_lower_signs(wr, R, c, dr, nodes, 30, 0.1, DType::float32, Tensor(), &best);
    const Tensor warm = priv_dual_lower_signs(wr, R, c, dr, nodes, 0, 0.1, DType::float32, best);
    check(at30.greater_equal(at0 - 1e-12).min().item() > 0 && test::close(warm, at30, 1e-6),
          b + ": the steps raise the nodes' bound, a warm start keeps it");
    // sound: below the sampled generator sums of the factors that satisfy each node's rows
    std::vector<double> bs(std::size_t(20000 * net.q));
    rng.uniform(bs.data(), bs.size(), -1.0, 1.0);
    const Tensor beta = Tensor::from_data(bs, {20000, net.q});
    const Tensor zs = beta.matmul(R.matrix_transpose()) + c; // the split neurons' inputs
    const Tensor vals = beta.matmul(wr.matrix_transpose());  // (20000, K)
    const std::vector<double> z = zs.data(), v = vals.data(), lo = at30.data(), ns = nodes.data(),
                              rad = dr.data();
    const int64_t K = wr.shape()[0];
    bool sound = true;
    for (int64_t k = 0; k < 3; ++k) {
        for (int64_t p = 0; p < 20000; ++p) {
            bool in_node = true;
            for (int64_t j = 0; j < 2; ++j) {
                // s_j z_j <= dr_j: the input's side, its error at the worst
                const double sj = ns[std::size_t(k * 2 + j)];
                in_node = in_node && sj * z[std::size_t(p * 2 + j)] <= rad[std::size_t(j)];
            }
            if (!in_node) {
                continue;
            }
            for (int64_t i = 0; i < K; ++i) {
                sound = sound && lo[std::size_t(k * K + i)] <= v[std::size_t(p * K + i)] + 1e-9;
            }
        }
    }
    check(sound, b + ": the nodes' bound holds the sampled factors in each node");
    // z = beta, y = 2 beta - 0.5: inactive is infeasible by its y rows only (y = 0 at beta = 0.25)
    PrivSplitTable one;
    one.rows = Tensor::like(x0, {1.0}, {1, 1});
    one.c = one.dr = one.dr_out = Tensor::like(x0, {0.0}, {1});
    one.rows_out = Tensor::like(x0, {2.0}, {1, 1});
    one.c_out = Tensor::like(x0, {-0.5}, {1});
    const Tensor none = Tensor::like(x0, {0.0}, {1, 1}), inactive = Tensor::like(x0, {1.0}, {1, 1});
    const double halfspace =
        priv_dual_lower_signs(none, one.rows, one.c, one.dr, inactive, 20, 0.1, DType::float32)
            .item();
    const double phase =
        priv_dual_lower_phases(none, one, inactive, 20, 0.1, DType::float32).item();
    const double active =
        priv_dual_lower_phases(none, one, inactive.negative(), 20, 0.1, DType::float32).item();
    check(halfspace <= 0 && phase > 1e-3 && active <= 0,
          b + ": an inactive phase infeasible by its output rows only gets Farkas' certificate");
    // z = beta_0 over [-1, 1], y = z / 2 + 1/4 + beta_1 / 4: min y is -1/2, 0 with the faces
    PrivSplitTable tri;
    tri.rows = Tensor::like(x0, {1.0, 0.0}, {1, 2});
    tri.rows_out = Tensor::like(x0, {0.5, 0.25}, {1, 2});
    tri.c = tri.dr = tri.dr_out = Tensor::like(x0, {0.0}, {1});
    tri.c_out = Tensor::like(x0, {0.25}, {1});
    tri.l = Tensor::like(x0, {-1.0}, {1});
    tri.u = Tensor::like(x0, {1.0}, {1});
    const Tensor wy = Tensor::like(x0, {0.5, 0.25}, {1, 2}),
                 unsplit = Tensor::like(x0, {0.0}, {1, 1});
    const double plain = 0.25 - wy.abs().sum().item();
    const double faced =
        0.25 + priv_dual_lower_phases(wy, tri, unsplit, 200, 0.1, DType::float32).item();
    check(plain < -0.49 && faced > -0.05 && faced <= 1e-12,
          b + ": an unsplit neuron's faces raise the bound to the triangle's, not above");
}

/// Rows of norms 1e-6 and 1e6: the nodes' bounds are the Lagrangian of the returned multipliers on
/// the unscaled rows (evaluated here on the host), below the sampled least value.
void dual_bounds_unscaled(const std::string &b) {
    Rng rng(29);
    // two split neurons, the first of rows near 1e-6, the second near 1e6
    PrivSplitTable t;
    t.rows = Tensor::from_data({1e-6, -0.7e-6, 0.4e6, 1e6}, {2, 2});
    t.c = Tensor::from_data({0.1e-6, -0.2e6}, {2});
    t.dr = Tensor::from_data({0.3e-6, 0.5e6}, {2});
    t.rows_out = Tensor::from_data({0.6e-6, -0.2e-6, 0.3e6, 0.9e6}, {2, 2});
    t.c_out = Tensor::from_data({0.2e-6, 0.1e6}, {2});
    t.dr_out = Tensor::from_data({0.2e-6, 0.4e6}, {2});
    const Tensor w = Tensor::from_data({1.0, -0.5, 0.3, 1.0}, {2, 2});
    // the four nodes of their signs, bounded with 30 steps
    const std::vector<double> sv = {1, 1, 1, -1, -1, 1, -1, -1};
    const Tensor nodes = Tensor::from_data(sv, {4, 2});
    const std::vector<double> R = t.rows.data(), c = t.c.data(), dr = t.dr.data(),
                              Ro = t.rows_out.data(), co = t.c_out.data(), dro = t.dr_out.data(),
                              wv = w.data();
    Tensor nu, lam;
    const std::vector<double> phases =
        priv_dual_lower_phases(w, t, nodes, 30, 0.1, DType::float32, Tensor(), &nu).data();
    const std::vector<double> signs =
        priv_dual_lower_signs(w, t.rows, t.c, t.dr, nodes, 30, 0.1, DType::float32, Tensor(), &lam)
            .data();
    // the Lagrangian of lambda = nu / norm on the host, from the unscaled rows
    const std::vector<double> nv = nu.data(), lv = lam.data();
    const auto norm = [](double a0, double a1) { return std::abs(a0) + std::abs(a1); };
    bool same = true;
    for (std::size_t n = 0; n < 4; ++n) {
        for (std::size_t k = 0; k < 2; ++k) {
            // the halfspaces s_j (R_j beta + c_j) <= dr_j; the phases' rows of either side
            double tp[2] = {wv[k * 2], wv[k * 2 + 1]}, ts[2] = {tp[0], tp[1]}, op = 0, os = 0;
            for (std::size_t j = 0; j < 2; ++j) {
                // the phase's row and offsets of split j at node n
                const double sj = sv[n * 2 + j], r0 = R[j * 2], r1 = R[j * 2 + 1];
                const bool on = sj < 0;
                const double p0 = on ? Ro[j * 2] - r0 : Ro[j * 2],
                             p1 = on ? Ro[j * 2 + 1] - r1 : Ro[j * 2 + 1];
                const double e = on ? c[j] - co[j] : -co[j], D = on ? dr[j] + dro[j] : dro[j];
                const auto at = [&](std::size_t blk) { return nv[(n * 2 + k) * 6 + blk * 2 + j]; };
                // its multipliers in the rows' own units, and their terms
                const double l1 = std::max(at(0), 0.0) / norm(r0, r1),
                             l2 = std::max(at(1), 0.0) / norm(p0, p1),
                             l3 = std::max(at(2), 0.0) / norm(p0, p1);
                tp[0] += l1 * sj * r0 + (l2 - l3) * p0;
                tp[1] += l1 * sj * r1 + (l2 - l3) * p1;
                op += l1 * (-sj * c[j] + dr[j]) + l2 * (e + D) + l3 * (D - e);
                const double ls = std::max(lv[(n * 2 + k) * 2 + j], 0.0) / norm(r0, r1);
                ts[0] += ls * sj * r0;
                ts[1] += ls * sj * r1;
                os += ls * (-sj * c[j] + dr[j]);
            }
            const double free = -norm(wv[k * 2], wv[k * 2 + 1]);
            const double ep = std::max(-norm(tp[0], tp[1]) - op, free),
                         es = std::max(-norm(ts[0], ts[1]) - os, free);
            same = same && std::abs(ep - phases[n * 2 + k]) <= 1e-12 * (1 + std::abs(ep)) &&
                   std::abs(es - signs[n * 2 + k]) <= 1e-12 * (1 + std::abs(es));
        }
    }
    check(same, b + ": the nodes' bounds are the Lagrangian on the unscaled rows");
    // sound: below w beta at the sampled factors and input errors of the points of each node
    std::vector<double> bs(std::size_t(200000 * 2)), ds(std::size_t(200000 * 2));
    rng.uniform(bs.data(), bs.size(), -1.0, 1.0);
    rng.uniform(ds.data(), ds.size(), -1.0, 1.0);
    bool sound = true;
    int64_t hits = 0;
    for (std::size_t p = 0; p < 200000; ++p) {
        const double b0 = bs[p * 2], b1 = bs[p * 2 + 1];
        for (std::size_t n = 0; n < 4; ++n) {
            bool in_node = true, in_half = true;
            for (std::size_t j = 0; j < 2; ++j) {
                const double z = R[j * 2] * b0 + R[j * 2 + 1] * b1 + c[j] + dr[j] * ds[p * 2 + j];
                // the output y = z (active) or 0 (inactive) within its error of its affine form
                const double y = Ro[j * 2] * b0 + Ro[j * 2 + 1] * b1 + co[j];
                const bool on = sv[n * 2 + j] < 0;
                in_half = in_half && (on ? z >= 0 : z <= 0);
                in_node =
                    in_node && (on ? z >= 0 : z <= 0) && std::abs((on ? z : 0.0) - y) <= dro[j];
            }
            for (std::size_t k = 0; k < 2; ++k) {
                const double v = wv[k * 2] * b0 + wv[k * 2 + 1] * b1;
                if (in_node) {
                    sound = sound && phases[n * 2 + k] <= v + 1e-9;
                }
                if (in_half) {
                    sound = sound && signs[n * 2 + k] <= v + 1e-9;
                }
            }
            hits += in_node ? 1 : 0;
        }
    }
    check(sound && hits > 0, b + ": the bounds of rows of very different norms hold the samples");
}

/// Fourier-Motzkin in both orders holds the feasible points, and the orders agree closely.
void fourier_motzkin(const std::string &b) {
    Rng rng(9);
    const int64_t M = 4, p = 5, q = 6;
    std::vector<double> A(std::size_t(M * p * q)), x0(std::size_t(M * q)), d(std::size_t(M * p));
    rng.normal(A.data(), A.size(), 1.0);
    rng.uniform(x0.data(), x0.size(), -0.5, 0.5);
    // the offsets: a feasible point x0 and a slack
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t i = 0; i < p; ++i) {
            double s = 0.2;
            for (int64_t j = 0; j < q; ++j) {
                s += A[std::size_t((m * p + i) * q + j)] * x0[std::size_t(m * q + j)];
            }
            d[std::size_t(m * p + i)] = s;
        }
    }
    const Tensor At = Tensor::from_data(A, {M, p, q}), bt = Tensor::from_data(d, {M, p});
    const Tensor one = Tensor::ones({M, q});
    const auto [l1, u1] = priv_fourier_motzkin(At, bt, -one, one, 6, FmOrder::cora, 0.0);
    const auto [l2, u2] = priv_fourier_motzkin(At, bt, -one, one, 6, FmOrder::coralean, 0.0);
    const Tensor x = Tensor::from_data(x0, {M, q});
    check(l1.less_equal(x).min().item() > 0 && x.less_equal(u1).min().item() > 0 &&
              l2.less_equal(x).min().item() > 0 && x.less_equal(u2).min().item() > 0,
          b + ": both orders hold the feasible point");
    check(test::close(l1, l2, 1e-10) && test::close(u1, u2, 1e-10),
          b + ": the orders agree up to rounding");
    check(l1.less_equal(u1).min().item() > 0 && u1.less_equal(one).min().item() > 0,
          b + ": the bounds tighten the unit box");
}

/// The switches of CORA's verify run: every split remembered, naive, fgsm, neuron splits, the
/// dual-iter name. With every split remembered (variant 1) the sets beyond a side they hold must be
/// dropped as empty: without that this safe instance stays "unknown".
void switches(const std::string &b) {
    Rng rng(11);
    const NeuralNetwork nn = aux_network(rng, {3, 6, 6, 2}, Activation::relu);
    const double least = aux_least_output(nn, rng, 3, -0.3, 0.3);
    for (int variant = 0; variant < 11; ++variant) {
        NnVerifyOptions o = aux_options("conzonotope", b);
        o.falsification_order = "bound-first";
        o.falsification_method = "center";
        o.num_neuron_splits = 1;
        o.num_relu_constraints = 4;
        o.num_approx_err = 3;
        if (variant == 1) {
            o.remember_point_splits_only = false;
        }
        // one switch per variant, none in the first
        if (variant == 2) {
            o.refinement_method = "naive";
        }
        if (variant == 3) {
            o.bab_falsification_method = "fgsm";
        }
        if (variant == 4) {
            o.neuron_split_position = "middle";
        }
        if (variant == 5) {
            o.verify_enqueue_type = "append";
        }
        if (variant == 6) {
            o.fourier_motzkin_order = "coralean";
        }
        if (variant == 7) {
            o.num_init_gens = 2;
        }
        if (variant == 8) {
            o.exact_backprop = false;
        }
        if (variant == 9) {
            o.verify_dequeue_type = "front";
        }
        if (variant == 10) {
            o.refinement_min_move = 0.05;
        }
        // close enough to the outputs that the first interval needs the refinement
        const NnVerifyResult r = nn.verify(aux_below(3, 2, -0.3, 0.3, least - 0.1), 20, o);
        check(r.status == "unsat" && r.stats.count("artifacts_seconds") == 1,
              b + ": the variant " + std::to_string(variant) + " verifies after a refinement");
        check(variant != 1 || r.stats.at("beyond_side_sets") > 0,
              b + ": the sets beyond a side they hold are dropped");
    }
}

/// The sets that priv_sides_empty drops hold no sampled input on their sides; some are dropped.
void sides_empty(const std::string &b) {
    Rng rng(29);
    const int64_t B = 200, points = 50;
    int dropped = 0, kept = 0, wrong = 0;
    for (const int64_t slots : {2, 5}) { // with and without an interval center
        const NeuralNetwork nn = aux_network(rng, {3, 5, 5, 2}, Activation::relu);
        const ZonoNet net(nn, 3, double(slots), "bounds", "length");
        std::vector<double> xs(std::size_t(B * 3)), at(std::size_t(points * B * 3)), sides;
        rng.uniform(xs.data(), xs.size(), -1.0, 1.0);
        rng.uniform(at.data(), at.size(), -1.0, 1.0);
        for (int64_t i = 0; i < B; ++i) { // a side in the first layer and one in the second
            sides.push_back(double(1 + i % 5) * (i % 2 == 0 ? 1.0 : -1.0));
            sides.push_back(double(6 + i % 4) * (i % 3 == 0 ? 1.0 : -1.0));
        }
        const Tensor x = Tensor::from_data(xs, {B, 3}), r = x.full_like({B, 3}, 0.2);
        const Tensor s = Tensor::from_data(sides, {B, 2});
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out = net.forward(in.c, in.dr, in.G, s, nullptr, true);
        const std::vector<double> empty = priv_sides_empty(out.layers, s).data();
        // the samples' inputs of the neurons: the centers of point sets
        const Tensor p = Tensor::from_data(at, {points, B, 3}) * 0.2 + x.expand_dims(0);
        const Tensor flat = p.reshape({points * B, 3});
        const ZonoInput pin = net.input_zonotope(flat, flat.zeros_like());
        const ZonoPropagation v = net.forward(pin.c, pin.dr, pin.G, Tensor(), nullptr, true);
        const std::vector<double> v1 = v.layers[0].c_in.data(), v2 = v.layers[1].c_in.data();
        for (int64_t i = 0; i < B; ++i) {
            (empty[std::size_t(i)] > 0 ? dropped : kept) += 1;
            for (int64_t k = 0; k < points && empty[std::size_t(i)] > 0; ++k) {
                const auto row = std::size_t(5 * (k * B + i));
                const double a = v1[row + std::size_t(i % 5)] * (i % 2 == 0 ? 1.0 : -1.0);
                const double c = v2[row + std::size_t(i % 4)] * (i % 3 == 0 ? 1.0 : -1.0);
                wrong += a <= 0 && c <= 0 ? 1 : 0; // on both sides: +id holds v <= 0
            }
        }
        check(priv_sides_empty(out.layers, s.zeros_like()).max().item() == 0.0,
              b + ": a set that holds no side is not empty");
    }
    check(wrong == 0 && dropped > 20 && kept > 20,
          b + ": a set dropped as beyond its sides holds no sampled input on them");
}

/// An attack and a bounding that are always late (check_deadline of a passed time).
class LateAttack : public Attack {
  public:
    AttackResult run(NnProblem &, double, int64_t) override {
        check_deadline(now_seconds() - 1.0);
        return {};
    }
};
class LateBounding : public Bounding {
  public:
    bool prepare(NnProblem &) override { return true; }
    std::string branch_and_bound(NnProblem &, double, std::map<std::string, double> &,
                                 AttackResult &) override {
        check_deadline(now_seconds() - 1.0);
        return "unsat";
    }
};

/// A deadline that passed stops a pass at its next layer (check_deadline), and verify on a wide
/// network answers within a second of a short timeout.
void deadlines(const std::string &b) {
    Rng rng(9);
    const NeuralNetwork nn = aux_network(rng, {3, 6, 5, 2}, Activation::relu);
    ZonoNet net(nn, 2, 2, "bounds", "length");
    const Tensor x = Tensor({{0.1, -0.2, 0.3}}), r = Tensor({{0.2, 0.1, 0.3}});
    const ZonoInput in = net.input_zonotope(x, r);
    const auto stops = [](const auto &f) {
        try {
            f();
        } catch (const Error &error) {
            return is_deadline(error);
        }
        return false;
    };
    check(!stops([&] { net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true); }),
          b + ": no deadline, no stop");
    net.deadline = now_seconds() - 1.0;
    check(stops([&] { net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true); }) &&
              stops([&] { net.sensitivity(x); }) && stops([&] { net.evaluate(x); }),
          b + ": a passed deadline stops forward, sensitivity and evaluate");
    // a strategy that is late leaves the verdict open
    register_attack("late", [](const NnVerifyOptions &) { return std::make_unique<LateAttack>(); });
    register_bounding("late",
                      [](const NnVerifyOptions &) { return std::make_unique<LateBounding>(); });
    NnVerifyOptions late = aux_options("conzonotope", b);
    late.falsification_method = late.bounding_method = "late";
    const NnVerifyResult open = nn.verify(aux_below(3, 2, -0.2, 0.2, -100.0), 5, late);
    check(open.status == "unknown" && open.stats.at("attack_cut") == 2 &&
              open.stats.at("bab_cut") == 1,
          b + ": a late attack and bounding leave the verdict open");
    // the candidates in chunks of one (a memory budget of one byte)
    NnVerifyOptions tiny = aux_options("conzonotope", b);
    tiny.memory_budget = 1;
    const Tensor pts = Tensor({{0.1, -0.2, 0.3}, {0.0, 0.1, 0.0}, {-0.1, 0.2, 0.1}});
    const Tensor cases = pts.zeros_like({3});
    for (const double t : {-1000.0, 1000.0}) {
        NnProblem problem(nn, aux_below(3, 2, -0.2, 0.2, t), tiny, ConfirmFn{});
        AttackResult found;
        check(priv_check_points(problem, pts, cases, found) == (t > 0),
              b + ": the candidates in chunks, a counterexample only below +1000");
    }
    // past the deadline the first chunk alone is evaluated, and its point confirmed: no error
    for (const double t : {-1000.0, 1000.0}) {
        int64_t asked = 0;
        const auto count = [&](const std::vector<double> &) -> std::optional<std::vector<double>> {
            ++asked;
            return std::nullopt;
        };
        NnProblem past(nn, aux_below(3, 2, -0.2, 0.2, t), tiny, count);
        past.deadline = now_seconds() - 1.0;
        AttackResult none;
        check(!priv_check_points(past, pts, cases, none) && asked == (t > 0 ? 1 : 0),
              b + ": a passed deadline stops the chunks, the evaluated point is asked");
    }
    // PGD: a step past the deadline ends the search with its counts; too slow, fewer restarts
    NnVerifyOptions pgd = aux_options("conzonotope", b);
    NnProblem cut(nn, aux_below(3, 2, -0.2, 0.2, -1000.0), pgd, ConfirmFn{});
    cut.deadline = now_seconds() - 1.0;
    check(make_attack("pgd", pgd)->run(cut, now_seconds() + 10.0, 1).iterations == 0,
          b + ": a PGD step past the deadline ends the search");
    pgd.pgd_min_steps = int64_t{1} << 40;
    NnProblem slow(nn, aux_below(3, 2, -0.2, 0.2, -1000.0), pgd, ConfirmFn{});
    const AttackResult shrunk = make_attack("pgd", pgd)->run(slow, now_seconds() + 10.0, 1);
    check(shrunk.iterations == pgd.pgd_steps &&
              shrunk.evaluations == pgd.pgd_restarts + (pgd.pgd_steps - 1),
          b + ": PGD keeps one restart when its steps would not fit");
    if (b == "lean") {
        return; // the wide network is slow on lean
    }
    // a wide network whose interval is not decided quickly: back within a second of the timeout
    const NeuralNetwork wide = aux_network(rng, {40, 400, 400, 400, 400, 2}, Activation::relu);
    const double least = aux_least_output(wide, rng, 40, -1.0, 1.0);
    NnVerifyOptions o = vnncomp_options("test");
    o.memory_budget = int64_t{1} << 28;
    const double start = now_seconds();
    const NnVerifyResult res = wide.verify(aux_below(40, 2, -1.0, 1.0, least - 3.0), 0.5, o);
    check(res.status != "sat" && now_seconds() - start < 1.5,
          b + ": verify answers within a second of its timeout");
}

/// PGD toward a target polytope: its gradient is that polytope's alone, and the targeted restarts
/// find a counterexample of one disjunct.
void targeted_attacks(const std::string &b) {
    Rng rng(5);
    const NeuralNetwork nn = aux_network(rng, {3, 8, 8, 2}, Activation::relu);
    // y_0 <= b0 or y_1 <= b1, both polytopes in case 0, and the second one alone
    NnProperty both = aux_below(3, 2, -0.2, 0.2, -1000.0);
    both.A = Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 1, 2});
    both.b = Tensor::from_data({-1000.0, 1000.0}, {2, 1});
    both.poly_case = {0, 0};
    NnProperty second = both;
    second.A = Tensor::from_data({0.0, 1.0}, {1, 1, 2});
    second.b = Tensor::from_data({1000.0}, {1, 1});
    second.poly_case = {0};
    NnVerifyOptions o = aux_options("conzonotope", b);
    o.pgd_targeted = true;
    // the gradient toward polytope 1 is the gradient of the property with polytope 1 only
    NnProblem pb(nn, both, o, ConfirmFn{}), ps(nn, second, o, ConfirmFn{});
    const Tensor x = (pb.lo + pb.hi) * 0.5;
    const Tensor targets = Tensor::like(x, {1.0}, {1, 1});
    check(test::close(pb.objective_gradient(x, pb.search_case, nullptr, &targets),
                      ps.objective_gradient(x, ps.search_case), 1e-6),
          b + ": the gradient toward a target polytope is that polytope's");
    // the least sampled y_1: just above it, only the second disjunct is reachable
    std::vector<double> xs(4000 * 3);
    rng.uniform(xs.data(), xs.size(), -0.2, 0.2);
    const std::vector<double> y = nn.evaluate(Tensor::from_data(xs, {4000, 3})).data();
    double low = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < 4000; ++i) {
        low = std::min(low, y[i * 2 + 1]);
    }
    both.b = Tensor::from_data({-1000.0, low + 0.01}, {2, 1});
    NnProblem reach(nn, both, o, ConfirmFn{});
    check(!make_attack("pgd", o)->run(reach, now_seconds() + 10.0, 2).x.empty(),
          b + ": targeted PGD finds the counterexample of one disjunct");
    // one group per polytope: twice the samples of an untargeted round, and nothing found
    NnVerifyOptions plain = o;
    plain.pgd_targeted = false;
    both.b = Tensor::from_data({-1000.0, -1000.0}, {2, 1});
    NnProblem none_t(nn, both, o, ConfirmFn{}), none_p(nn, both, plain, ConfirmFn{});
    const AttackResult t = make_attack("pgd", o)->run(none_t, now_seconds() + 10.0, 1);
    const AttackResult u = make_attack("pgd", plain)->run(none_p, now_seconds() + 10.0, 1);
    check(t.x.empty() && u.x.empty() && t.evaluations == 2 * u.evaluations,
          b + ": targeted PGD runs its restarts per polytope");
}

/// A sign network's straight-through gradient lives on |z| <= pgd_sign_windows' window: none where
/// no pre-activation is that close to 0, all of them in a wide one; the rounds take the windows in
/// turn.
void sign_windows(const std::string &b) {
    Rng rng(8);
    const NeuralNetwork nn = aux_network(rng, {3, 8, 2}, Activation::sign);
    NnVerifyOptions o = aux_options("conzonotope", b);
    o.pgd_sign_windows = {1e-9, 1e9};
    NnProblem p(nn, aux_below(3, 2, -3.0, 3.0, -1000.0), o, ConfirmFn{});
    const Tensor x = (p.lo + p.hi) * 0.5 + 0.7;
    const double narrow =
        p.objective_gradient(x, p.search_case, nullptr, nullptr, 1e-9).abs().sum().data()[0];
    const double wide =
        p.objective_gradient(x, p.search_case, nullptr, nullptr, 1e9).abs().sum().data()[0];
    check(narrow == 0.0 && wide > 0.0, b + ": the sign's gradient window");
    // sign(sign(x) + 0.1) is merged (a factor 2 is no merge: its outer inputs lie beyond window 1)
    Rng other(9);
    std::vector<double> w1(24), eye(64, 0.0), twice(64, 0.0);
    other.normal(w1.data(), w1.size(), 1.0);
    for (std::size_t i = 0; i < 8; ++i) {
        eye[i * 9] = 1.0;
        twice[i * 9] = 2.0;
    }
    // the three layers, the middle one the identity or twice it, with the bias 0.1
    std::vector<double> w3(16);
    other.normal(w3.data(), w3.size(), 1.0);
    const auto chain = [&](const std::vector<double> &mid) {
        return NeuralNetwork(
            {{Tensor::from_data(w1, {8, 3}), Tensor::from_data(std::vector<double>(8, 0.3), {8})},
             Sign(),
             {Tensor::from_data(mid, {8, 8}), Tensor::from_data(std::vector<double>(8, 0.1), {8})},
             Sign(),
             {Tensor::from_data(w3, {2, 8}), Tensor::from_data({0.0, 0.0}, {2})}});
    };
    const NeuralNetwork merged = chain(eye), plain = chain(twice);
    NnProblem pm(merged, aux_below(3, 2, -3.0, 3.0, -1000.0), o, ConfirmFn{});
    NnProblem pp(plain, aux_below(3, 2, -3.0, 3.0, -1000.0), o, ConfirmFn{});
    // the gradient's mass at the window 1
    const auto mass = [&](const NnProblem &prob) {
        return prob.objective_gradient(x, prob.search_case, nullptr, nullptr, 1.0)
            .abs()
            .sum()
            .data()[0];
    };
    check(mass(pm) > 0.0 && mass(pp) == 0.0, b + ": a merged sign passes its outer gradient");
    // two rounds, the windows in turn: the attack runs on both and finds nothing in an empty set
    const AttackResult r = make_attack("pgd", o)->run(p, now_seconds() + 10.0, 2);
    check(r.x.empty() && r.iterations == 2 * o.pgd_steps, b + ": PGD takes a window per round");
    // an empty list is the default window; a window must be positive
    o.pgd_sign_windows = {};
    NnProblem q(nn, aux_below(3, 2, -3.0, 3.0, -1000.0), o, ConfirmFn{});
    check(make_attack("pgd", o)->run(q, now_seconds() + 10.0, 1).iterations == o.pgd_steps,
          b + ": no windows: the default one");
    o.pgd_sign_windows = {0.0};
    bool failed = false;
    try {
        o.validate();
    } catch (const Error &) {
        failed = true;
    }
    check(failed, b + ": a window must be positive");
}

/// PGD with a momentum, a step per restart and a step decay (alpha-beta-CROWN's attack): it runs
/// its steps, finds a counterexample where every point is one (confirmed on the network), nothing
/// where none is, and rejects wrong options.
void pgd_momentum_steps(const std::string &b) {
    Rng rng(12);
    const NeuralNetwork nn = aux_network(rng, {3, 8, 2}, Activation::relu);
    NnVerifyOptions o = aux_options("conzonotope", b);
    o.pgd_momentum = 0.9;
    o.pgd_step_sizes = {0.01, 0.1, 0.5};
    o.pgd_step_decay = 0.99;
    o.pgd_decay_at = {};
    o.pgd_restarts = 7;
    // no counterexample: all the steps of every restart, and the restarts' sizes cycle (7 over 3)
    NnProblem none(nn, aux_below(3, 2, -0.2, 0.2, -1000.0), o, ConfirmFn{});
    const AttackResult r = make_attack("pgd", o)->run(none, now_seconds() + 10.0, 1);
    check(r.x.empty() && r.iterations == o.pgd_steps &&
              r.evaluations == o.pgd_restarts * o.pgd_steps,
          b + ": PGD with momentum and a step per restart runs its steps");
    // every point is a counterexample below +1000
    NnProblem all(nn, aux_below(3, 2, -0.2, 0.2, 1000.0), o, ConfirmFn{});
    check(!make_attack("pgd", o)->run(all, now_seconds() + 10.0, 1).x.empty(),
          b + ": PGD with momentum finds a counterexample");
    // hops: the best points jump and descend again, each hop its steps, in a round
    NnVerifyOptions hop = o;
    hop.pgd_hops = 3;
    hop.pgd_hop_steps = 5;
    hop.pgd_hop_keep = 4;
    hop.pgd_hop_jumps = {0.3, 0.6};
    const AttackResult h = make_attack("pgd", hop)->run(none, now_seconds() + 10.0, 1);
    check(h.x.empty() && h.iterations == hop.pgd_steps + 3 * hop.pgd_hop_steps,
          b + ": PGD hops after its round");
    NnProblem hall(nn, aux_below(3, 2, -0.2, 0.2, 1000.0), hop, ConfirmFn{});
    check(!make_attack("pgd", hop)->run(hall, now_seconds() + 10.0, 1).x.empty(),
          b + ": PGD with hops finds a counterexample");
    hop.pgd_hop_jumps = {};
    check(make_attack("pgd", hop)->run(none, now_seconds() + 10.0, 1).iterations ==
              hop.pgd_steps + 3 * hop.pgd_hop_steps,
          b + ": PGD hops with the default jump");
    // the polish near the unsafe set (the check rejects every point below +1000), not far from it
    NnVerifyOptions pol = o;
    pol.pgd_polish_steps = 6;
    pol.pgd_polish_keep = 3;
    const ConfirmFn reject = [](const std::vector<double> &) -> std::optional<std::vector<double>> {
        return std::nullopt;
    };
    NnProblem within(nn, aux_below(3, 2, -0.2, 0.2, 1000.0), pol, reject);
    check(make_attack("pgd", pol)->run(within, now_seconds() + 10.0, 1).iterations ==
              pol.pgd_steps + pol.pgd_polish_steps,
          b + ": PGD polishes the best points near the unsafe set");
    NnProblem beyond(nn, aux_below(3, 2, -0.2, 0.2, -1000.0), pol, ConfirmFn{});
    check(make_attack("pgd", pol)->run(beyond, now_seconds() + 10.0, 1).iterations == pol.pgd_steps,
          b + ": no polish far from the unsafe set");
    // too slow for the steps: fewer restarts, the momentum with them
    o.pgd_min_steps = int64_t{1} << 40;
    NnProblem slow(nn, aux_below(3, 2, -0.2, 0.2, -1000.0), o, ConfirmFn{});
    check(make_attack("pgd", o)->run(slow, now_seconds() + 10.0, 1).iterations == o.pgd_steps,
          b + ": PGD with momentum shrinks its restarts");
    // the options must be in range, each tried by itself
    const auto invalid = [&](const NnVerifyOptions &q) {
        try {
            q.validate();
        } catch (const Error &) {
            return true;
        }
        return false;
    };
    NnVerifyOptions bad = o;
    bad.pgd_step_sizes = {0.1, 0.0};
    // each option out of range alone
    const bool sizes = invalid(bad);
    bad = o;
    bad.pgd_step_decay = 1.5;
    const bool decay = invalid(bad);
    bad = o;
    bad.pgd_momentum = 1.0;
    const bool momentum = invalid(bad);
    bad = o;
    bad.pgd_hop_jumps = {0.0};
    const bool jumps = invalid(bad);
    bad = o;
    bad.pgd_polish_step = 0.0;
    const bool polish = invalid(bad);
    bad = o;
    bad.pgd_hop_keep = 0;
    check(sizes && decay && momentum && jumps && polish && invalid(bad) && !invalid(o),
          b + ": the PGD step options must be in range");
}

/// relu-bab on random ReLU networks over an interval: never unsat where a sampled point violates
/// the property or zonotack confirms a counterexample; unsat where the margin is wide; nodes pruned
/// as infeasible (Farkas) on some networks.
void relu_bab_verdicts(const std::string &b) {
    if (b == "lean") {
        return; // many small verifications: slow on lean
    }
    Rng rng(31);
    int wrong = 0, against_zonotack = 0, proved = 0, wide = 0;
    bool slotted = true;
    double infeasible = 0;
    for (int net_i = 0; net_i < 6; ++net_i) {
        const NeuralNetwork nn = aux_network(rng, {2, 10, 10, 2}, Activation::relu);
        // the least sampled y_0 over [-1, 1]^2, and the samples to judge an unsat by
        std::vector<double> xs(std::size_t(20000 * 2));
        rng.uniform(xs.data(), xs.size(), -1.0, 1.0);
        const std::vector<double> y = nn.evaluate(Tensor::from_data(xs, {20000, 2})).data();
        double least = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < 20000; ++i) {
            least = std::min(least, y[i * 2]);
        }
        // relu-bab, zonotack, and relu-bab without faces from a net of one slot per layer
        NnVerifyOptions o = aux_options("zonotope-alpha", b);
        o.refinement_method = "relu-bab";
        o.num_approx_err = 1000; // a slot for every neuron's error: the phases pin the outputs
        NnVerifyOptions z = aux_options("zonotope-alpha", b), plain = o;
        plain.relu_bab_faces = 0; // the nodes' splits only: Farkas prunes some of them
        plain.num_approx_err = 1; // the root's own net: a slot per crossing neuron
        plain.relu_bab_order = "error";
        plain.relu_bab_alpha_iterations = 0; // the slopes may make more neurons cross
        plain.relu_bab_farkas_steps = 10;
        plain.relu_bab_crown_rounds = 0; // the zonotope's bounds: more nodes for Farkas to prune
        o.relu_bab_crown_rounds = 2;     // CROWN's bounds of the root twice, alpha-CROWN's
        o.relu_bab_crown_iterations = 5;
        for (const double t : {least - 0.5, least - 0.02, least + 0.02}) {
            // the wide margin with time to spare: its verdict depends on the nodes, not the load
            const double timeout = t == least - 0.5 ? 120 : 3;
            const NnVerifyResult r = nn.verify(aux_below(2, 2, -1.0, 1.0, t), timeout, o);
            // a sample at most t makes an unsat wrong
            if (r.status == "unsat") {
                for (std::size_t i = 0; i < 20000; ++i) {
                    wrong += y[i * 2] <= t ? 1 : 0;
                }
            }
            if (r.status == "unsat") {
                against_zonotack +=
                    nn.verify(aux_below(2, 2, -1.0, 1.0, t), 3, z).status == "sat" ? 1 : 0;
            }
            // the wide margin: proved; without faces from the root's own net, Farkas prunes
            if (t != least - 0.5) {
                continue;
            }
            ++wide;
            proved += r.status == "unsat" ? 1 : 0;
            const NnVerifyResult r0 = nn.verify(aux_below(2, 2, -1.0, 1.0, t), timeout, plain);
            if (r0.status == "unsat") {
                for (std::size_t i = 0; i < 20000; ++i) {
                    wrong += y[i * 2] <= t ? 1 : 0;
                }
            }
            // every crossing neuron with a slot, and the nodes Farkas pruned
            slotted = slotted && r0.stats.count("relu_bab_slotless") &&
                      r0.stats.at("relu_bab_slotless") == 0;
            if (r0.stats.count("relu_bab_infeasible_nodes")) {
                infeasible += r0.stats.at("relu_bab_infeasible_nodes");
            }
        }
    }
    check(wrong == 0, b + ": relu-bab is never unsat where a sample violates the property");
    check(against_zonotack == 0, b + ": relu-bab is never unsat where zonotack finds a sat");
    check(2 * proved >= wide, b + ": relu-bab proves most properties of a wide margin");
    check(infeasible > 0, b + ": relu-bab prunes nodes infeasible by Farkas' certificate");
    check(slotted,
          b + ": relu-bab's root has a slot for every crossing neuron, whatever the options");
}

/// Wrong inputs are refused; the checks off give the same verdict.
void checks_and_their_switch() {
    Rng rng(2);
    const NeuralNetwork nn = aux_network(rng, {2, 3, 2}, Activation::relu);
    check(test::raises([&] { nn.verify(aux_below(3, 2, 0, 1, 0), 1); }, Error::dimension_mismatch),
          "verify: an interval of another dimension");
    check(test::raises([&] { nn.verify(aux_below(2, 3, 0, 1, 0), 1); }, Error::dimension_mismatch),
          "verify: a polytope of another output dimension");
    NnProperty p = aux_below(2, 2, 0, 1, 0);
    p.poly_case = {1};
    check(test::raises([&] { nn.verify(p, 1); }, Error::wrong_value), "verify: a missing case");
    check(test::raises([&] { nn.verify(aux_below(2, 2, 0, 1, 0), -1); }, Error::wrong_value),
          "verify: a negative timeout");
    const NnProperty far = aux_below(2, 2, 0, 1, -100);
    const std::string on = nn.verify(far, 5, cora_vnncomp_options("x")).status;
    ChecksScope off(false);
    check(nn.verify(far, 5, cora_vnncomp_options("x")).status == on,
          "verify: the same with the checks off");
}

/// nn4sys' lindex shape: C cases, each a small interval [x_k, x_k + w] with its own two polytopes
/// y <= f(x_k) - d and y >= f(x_k) + d; with sat_case >= 0 that case's first polytope holds f.
NnProperty aux_many_cases(const NeuralNetwork &nn, int64_t C, double w, double d,
                          int64_t sat_case) {
    std::vector<double> lo, hi, A, b;
    NnProperty p;
    for (int64_t k = 0; k < C; ++k) {
        const double x = -1.0 + 2.0 * double(k) / double(C);
        lo.push_back(x);
        hi.push_back(x + w);
        const double f = nn.evaluate(Tensor({{x + w / 2}})).reshape({1}).item();
        const double below = k == sat_case ? f + d : f - d;
        // y <= below and -y <= -(f + d)
        A.insert(A.end(), {1.0, -1.0});
        b.insert(b.end(), {below, -(f + d)});
        p.poly_case.insert(p.poly_case.end(), {k, k});
    }
    p.lo = Tensor::from_data(lo, {C, 1});
    p.hi = Tensor::from_data(hi, {C, 1});
    p.A = Tensor::from_data(A, {2 * C, 1, 1});
    p.b = Tensor::from_data(b, {2 * C, 1});
    return p;
}

/// The search dtype: float32, on lean float64; a set one is taken as it is, or refused.
void search_dtypes(const std::string &b) {
    Rng rng(41);
    const NeuralNetwork nn = aux_network(rng, {2, 5, 5, 2}, Activation::relu);
    const NnProperty p = aux_below(2, 2, -0.2, 0.2, aux_least_output(nn, rng, 2, -0.2, 0.2) - 1.0);
    const DType usual = b == "lean" ? DType::float64 : DType::float32;
    NnVerifyOptions o;
    check(!o.dtype && NnProblem(nn, p, o, nullptr).search_dtype() == usual,
          b + ": the search dtype that is not set");
    o.dtype = DType::float64;
    check(NnProblem(nn, p, o, nullptr).search_dtype() == DType::float64, b + ": float64 is taken");
    // float32, which lean does not have
    o.dtype = DType::float32;
    if (b == "lean") {
        check(test::raises([&] { nn.verify(p, 20, o); }, Error::not_supported, "float64 only"),
              "lean refuses float32");
    } else {
        check(NnProblem(nn, p, o, nullptr).search_dtype() == DType::float32,
              b + ": float32 is taken");
    }
    // the presets of every refinement leave it open and run on every backend
    for (const std::string name :
         {"acasxu_2023", "sat_relu", "safenlp_2024", "relusplitter_2026", "vit_2023", "yolo_2023",
          "cifar100_2024", "nn4sys", "vggnet16_2022", "lsnc_relu"}) {
        NnVerifyOptions preset = vnncomp_options(name);
        check(!preset.dtype, name + ": the preset sets no search dtype");
        preset.memory_budget = 0;
        preset.falsification_order = "bound-first";
        check(nn.verify(p, 60, preset).status == "unsat", b + ": the preset of " + name + " runs");
    }
    check(nn.verify(p, 20, cora_vnncomp_options("test")).status == "unsat",
          b + ": CORA's preset runs");
}

/// Many cases of few polytopes (300, 600 rows): the attack's margins per case and the branch and
/// bound in chunks of cases decide as with all polytopes at once, within the memory budget.
void many_cases(const std::string &b) {
    Rng rng(11);
    const NeuralNetwork nn = aux_network(rng, {1, 16, 16, 1}, Activation::relu);
    for (const std::string bounding : {"conzonotope", "zonotope-alpha"}) {
        NnVerifyOptions o = aux_options(bounding, b);
        o.backward_bound = false;
        const NnVerifyResult unsat = nn.verify(aux_many_cases(nn, 300, 1e-4, 0.5, -1), 60, o);
        check(unsat.status == "unsat" && unsat.stats.count("case_chunks") > 0,
              b + " " + bounding + ": 300 cases of two polytopes are unsat, chunk by chunk");
        const NnVerifyResult sat = nn.verify(aux_many_cases(nn, 300, 1e-4, 0.5, 177), 60, o);
        check(sat.status == "sat" && std::abs(sat.x[0] - (-1.0 + 2.0 * 177 / 300.0)) < 2e-4,
              b + " " + bounding + ": a violated case is sat, the point in its interval");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        verdicts(b);
        batched_zonotopes(b);
        frad_gradients(b);
        alpha_gradients(b);
        slope_steps(b);
        backward_bounds(b);
        backward_bit_identical(b);
        crown_split_nodes(b);
        product_planes(b);
        lean_root(b);
        crown_windows(b);
        native_convolutions(b);
        affine_forms(b);
        affine_bab_verdicts(b);
        crown_bab_other_layers(b);
        bab_one_interval(b);
        crown_bounds(b);
        softmax_lse(b);
        // the dual certificates, on rows of very different norms too
        optional_checks(b);
        dual_bounds(b);
        dual_unscaled_rows(b);
        relu_chord_both_ends(b);
        dual_bounds_unscaled(b);
        dual_chord_face(b);
        fourier_motzkin(b);
        switches(b);
        sides_empty(b);
        deadlines(b);
        many_cases(b);
        search_dtypes(b);
        targeted_attacks(b);
        sign_windows(b);
        pgd_momentum_steps(b);
        relu_bab_verdicts(b);
        crown_bab_verdicts(b);
    });
    checks_and_their_switch();
    return test::finish("neuralNetwork verify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
