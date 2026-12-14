// test_lean_nn_relaxation - the lines and bounds of NeuralNetwork::verify against CORALean
//
// Bit for bit against the oracle, every rounding cost of CORALean's definitions zero at nearest:
// the lines of sign, the square, exp, 1 / max(x, 1), x^3, 1 / x, sin and cos over intervals (narrow
// ones and intervals of many periods; nnLayer.relaxation), the ReLU line at optimized slopes alpha,
// the monotone lines of softplus, root and inv_sqrt_root at both slopes on intervals of every
// scale, the product line on a zonotope (nnLayer.productLine), the interval enclosure of a
// softmax's sums (nnLayer.softmaxSumBounds), the dual certificate (conZonotope.dualBound), a
// convolution's map (the layer conv of nnLayer.evaluateZonotope) and CROWN's backward bound
// (neuralNetwork.backwardBound). Another backend compares a line by its values at the interval's
// ends, not by its slope, which is ill-conditioned on a narrow interval.

// Authors:       Claude Opus 5.5
// Written:       23-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: tests verify's lines (CORA has no zonotope line of these activations)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Intervals [l, u] as columns (n, 1): random ones of every scale, plus points and intervals at
/// zero.
std::pair<Tensor, Tensor> aux_boxes(oracle::Random &rnd, int64_t n) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double scale = std::pow(10.0, double(i % 7) - 3.0);
        const double a = rnd.scalar() * scale, b = rnd.scalar() * scale;
        l.push_back(std::min(a, b));
        u.push_back(std::max(a, b));
    }
    // a point, an interval ending at zero, one starting at zero
    l.insert(l.end(), {0.75, -2.0, 0.0});
    u.insert(u.end(), {0.75, 0.0, 3.0});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// Intervals for sin and cos: ends up to 1000, widths from 1e-9 to many periods, and around pi / 2.
std::pair<Tensor, Tensor> aux_trig_boxes(oracle::Random &rnd, int64_t n) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double a = rnd.uniform(-1000.0, 1000.0), w = std::pow(10.0, rnd.uniform(-9.0, 2.5));
        l.push_back(a);
        u.push_back(a + w);
    }
    // an interval of 50 periods, one at the maximum of sin, one ending a hair past it
    l.insert(l.end(), {-157.0, 1.5707963267948966, 1.0});
    u.insert(u.end(), {157.0, 1.5707963267948966, 1.5707963267948968});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// Intervals for exp: u at most 40 (no overflow), widths from 0 to 30, and two subnormal widths.
std::pair<Tensor, Tensor> aux_exp_boxes(oracle::Random &rnd, int64_t n) {
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        const double a = rnd.uniform(-30.0, 30.0), w = std::pow(10.0, rnd.uniform(-9.0, 1.4));
        l.push_back(a);
        u.push_back(std::min(a + w, 40.0));
    }
    l.insert(l.end(), {0.5, 1e-310, -700.0});
    u.insert(u.end(), {0.5, 2e-310, -690.0});
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// Intervals for the monotone lines: softplus anywhere up to 40, root at x >= 0 and inv_sqrt_root
/// at x > 0 from 1e-6 to 1e4; widths from 1e-9 (1e-8 off lean, where an ulp of torch's sqrt moves
/// the line fitted to a narrower interval beyond tol) to 100 times the scale, plus points, edges.
std::pair<Tensor, Tensor> aux_monotone_boxes(oracle::Random &rnd, int64_t n, Activation a) {
    const double narrowest = oracle::pass() == "lean" ? -9.0 : -8.0;
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        if (a == Activation::softplus) {
            const double x = rnd.uniform(-40.0, 30.0);
            l.push_back(x);
            u.push_back(std::min(x + std::pow(10.0, rnd.uniform(narrowest, 1.5)), 40.0));
        } else {
            const double x = std::pow(10.0, rnd.uniform(-6.0, 4.0));
            l.push_back(x);
            u.push_back(x + x * std::pow(10.0, rnd.uniform(narrowest, 2.0)));
        }
    }
    // a point, then the intervals at the edges of each domain
    if (a == Activation::softplus) {
        l.insert(l.end(), {0.75, -2.0, 0.0, -700.0, -1e-300});
        u.insert(u.end(), {0.75, 0.0, 3.0, -690.0, 1e-300});
    } else if (a == Activation::root) {
        l.insert(l.end(), {4.0, 0.0, 0.0, 0.0});
        u.insert(u.end(), {4.0, 0.0, 3.0, 1e-300});
    } else {
        l.insert(l.end(), {4.0, 1e-6, 0.5});
        u.insert(u.end(), {4.0, 1e-6 * (1.0 + std::pow(10.0, narrowest)), 1e4});
    }
    const auto m = int64_t(l.size());
    return {Tensor::from_data(l, {m, 1}), Tensor::from_data(u, {m, 1})};
}

/// The line against the oracle's over the intervals [l, u]: bit for bit on lean; on another backend
/// by its values at both ends and its radius within the pass's tolerance of the line's scale (an
/// ulp of exp makes a narrow interval's slope ill-conditioned, not its values).
void aux_check(const std::string &kind, const PrivLine &line, const lean::NnLine &lean,
               const Tensor &l, const Tensor &u) {
    if (oracle::pass() == "lean") {
        // + 0.0: the wire prints -0 as 0 (a ReLU off below has the zero line -0)
        oracle::check(kind + " slope", line.slope + 0.0, lean.slope);
        oracle::check(kind + " offset", line.offset + 0.0, lean.offset);
        oracle::check(kind + " radius", line.radius + 0.0, lean.error);
        return;
    }
    // the values at the ends and the radius, per interval
    const std::vector<double> lv = l.data(), uv = u.data(), m = line.slope.data(),
                              o = line.offset.data(), r = line.radius.data();
    const std::vector<double> m2 = lean.slope.gather().data(), o2 = lean.offset.gather().data(),
                              r2 = lean.error.gather().data();
    const double tol = resolve_tol(oracle::tolerance());
    bool ok = m.size() == m2.size() && o.size() == o2.size() && r.size() == r2.size();
    for (std::size_t i = 0; ok && i < m.size(); ++i) {
        const double scale = std::max(
            {1.0, std::abs(m[i] * lv[i]), std::abs(m[i] * uv[i]), std::abs(o[i]), std::abs(r[i])});
        const auto near = [&](double a, double b) { return std::abs(a - b) <= tol * scale; };
        ok = near(m[i] * lv[i] + o[i], m2[i] * lv[i] + o2[i]) &&
             near(m[i] * uv[i] + o[i], m2[i] * uv[i] + o2[i]) && near(r[i], r2[i]);
    }
    test::check(ok, oracle::op_name() + ": " + kind + ", the oracle's line within tol on " +
                        oracle::pass());
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nnLayer.relaxation")) {
        return 0;
    }
    oracle::run("nnLayer.relaxation", [&](oracle::Random &rnd) {
        for (const int64_t n : {1, 6, 40}) {
            const auto [l, u] = aux_boxes(rnd, n);
            aux_check("sign", priv_sign_line(l, u), lean::relaxation("sign", l, u), l, u);
            aux_check("square", priv_square_line(l, u), lean::relaxation("square", l, u), l, u);
            aux_check("reciprocal", priv_reciprocal_line(l, u),
                      lean::relaxation("reciprocal", l, u), l, u);
            // x^3, and 1 / x on intervals above zero
            aux_check("cube", priv_cube_line(l, u), lean::relaxation("cube", l, u), l, u);
            const Tensor pl = l.abs() + 1e-3, pu = pl + (u - l);
            aux_check("inverse", priv_inverse_line(pl, pu), lean::relaxation("inverse", pl, pu), pl,
                      pu);
            // sin and cos on the same intervals, and on intervals of up to many periods
            const auto [tl, tu] = aux_trig_boxes(rnd, n);
            for (const auto &[bl, bu] : {std::pair{l, u}, std::pair{tl, tu}}) {
                aux_check("sin", priv_trig_line(bl, bu, false), lean::relaxation("sin", bl, bu), bl,
                          bu);
                aux_check("cos", priv_trig_line(bl, bu, true), lean::relaxation("cos", bl, bu), bl,
                          bu);
            }
            const auto [el, eu] = aux_exp_boxes(rnd, n);
            aux_check("exp", priv_exp_line(el, eu), lean::relaxation("exp", el, eu), el, eu);
            // the ReLU at slopes alpha in [0, 1] (CORALean's line where a neuron does not cross)
            const Tensor a = (rnd.vector(l.shape()[0]) * 0.5 + 0.5).clip(0.0, 1.0);
            const PrivLine base = priv_verify_line(Activation::relu, l, u, "singh");
            aux_check("alpha", priv_alpha_line(base, l, u, a), lean::relaxation("relu", l, u, a), l,
                      u);
        }
    });

    // the monotone lines at both slopes (the default is regression) on intervals of every scale
    oracle::run("nnLayer.relaxation", [&](oracle::Random &rnd) {
        for (const int64_t n : {1, 6, 60}) {
            for (const auto &[kind, a] : std::vector<std::pair<std::string, Activation>>{
                     {"softplus", Activation::softplus},
                     {"root", Activation::root},
                     {"invSqrt", Activation::inv_sqrt_root}}) {
                const auto [l, u] = aux_monotone_boxes(rnd, n, a);
                aux_check(kind + " singh", priv_monotone_line(a, l, u, false),
                          lean::relaxation(kind, l, u, Tensor(), "singh"), l, u);
                const PrivLine line = priv_monotone_line(a, l, u, true);
                aux_check(kind + " regression", line,
                          lean::relaxation(kind, l, u, Tensor(), "regression"), l, u);
                aux_check(kind + " default", line, lean::relaxation(kind, l, u), l, u);
            }
        }
    });

    // the monotone layers on a zonotope in their domains, at both methods
    oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &rnd) {
        const Tensor c = rnd.point(4).abs() + 2.0, G = rnd.matrix(4, 3) * 0.3;
        const Zonotope Z(c, G.matrix_transpose());
        for (const auto &[kind, a] : std::vector<std::pair<std::string, Activation>>{
                 {"softplus", Activation::softplus},
                 {"root", Activation::root},
                 {"invSqrt", Activation::inv_sqrt_root}}) {
            const NeuralNetwork nn(cora::nn::detail::Pairs{},
                                   {{Tensor::eye(4), Tensor::zeros({4})}}, {a});
            for (const PolyMethod method : {PolyMethod::singh, PolyMethod::regression}) {
                NnOptions options;
                options.poly_method = method;
                const std::string name = method == PolyMethod::singh ? "singh" : "regression";
                oracle::check(
                    kind + " " + name, nn.evaluate(Z, options),
                    lean::evaluate_layer(lean::NnLayer::line(kind), lean::Zonotope(Z), name));
            }
        }
    });

    // the sign and square layers on a small zonotope (NeuralNetwork::evaluate's lines)
    oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &rnd) {
        const Zonotope Z(rnd.point(3), rnd.matrix(3, 4).matrix_transpose());
        for (const auto &[layer, activation] : std::vector<std::pair<lean::NnLayer, Activation>>{
                 {lean::NnLayer::sign(), Activation::sign},
                 {lean::NnLayer::square(), Activation::square}}) {
            const NeuralNetwork nn(cora::nn::detail::Pairs{},
                                   {{Tensor::eye(3), Tensor::zeros({3})}}, {activation});
            const lean::Zonotope Y = lean::evaluate_layer(layer, lean::Zonotope(Z), "singh");
            const Zonotope mine = nn.evaluate(Z);
            oracle::check(layer.kind + " center", mine.center().reshape({3, 1}), Y.center());
        }
    });

    // the product line on zonotopes with and without an interval center
    oracle::run("nnLayer.productLine", [&](oracle::Random &rnd) {
        for (const auto &[n, q] :
             std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {3, 4}, {6, 9}}) {
            const Tensor c = rnd.vector(2 * n), G = rnd.matrix(2 * n, q);
            const Tensor dr = rnd.vector(2 * n).abs() * 0.1;
            // CORA.cpp's batch: c (1, 2 n), G (1, q, 2 n), dr (1, 2 n)
            const Tensor cb = c.reshape({1, 2 * n}), Gb = G.matrix_transpose().expand_dims(0);
            for (const bool center : {false, true}) {
                const PrivLine line =
                    priv_product_line(cb, Gb, center ? dr.reshape({1, 2 * n}) : Tensor());
                const lean::NnLine lean = lean::product_line(c, G, center ? dr : Tensor());
                oracle::check("product slope", line.slope.reshape({2 * n, 1}), lean.slope);
                oracle::check("product offset", line.offset.slice(-1, 0, n).reshape({n, 1}),
                              lean.offset);
                oracle::check("product radius", line.radius.slice(-1, 0, n).reshape({n, 1}),
                              lean.error);
            }
        }
    });

    // the interval enclosure of a softmax's sums: the exps' interval through the sum layer's map
    oracle::run("nnLayer.softmaxSumBounds", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : std::vector<std::pair<int64_t, int64_t>>{{2, 1}, {5, 3}}) {
            const Tensor W = rnd.matrix(m, n), b = rnd.vector(m) * 0.1;
            const NeuralNetwork nn(
                {{rnd.matrix(n, n), Tensor::zeros({n})}, Exp(), {W, b.squeeze(-1)}, Reciprocal()});
            const ZonoNet net(nn, kInf, kInf, "singh", "length");
            const Tensor l = rnd.vector(n) - 1.0, u = l + rnd.vector(n).abs();
            const auto [lo, hi] =
                priv_box_image(net, 1, l.exp().reshape({1, n}), u.exp().reshape({1, n}));
            const auto [inf, sup] = lean::softmax_sum_bounds(W, b, l, u);
            oracle::check("softmax inf", lo.reshape({m, 1}), inf);
            oracle::check("softmax sup", hi.reshape({m, 1}), sup);
        }
    });

    // the dual certificate at multipliers of both signs (the negative ones clamp to zero)
    oracle::run("conZonotope.dualBound", [&](oracle::Random &rnd) {
        for (const auto &[p, q] :
             std::vector<std::pair<int64_t, int64_t>>{{1, 2}, {4, 3}, {7, 6}}) {
            const Tensor C = rnd.matrix(p, q), d = rnd.vector(p), w = rnd.vector(q);
            const Tensor lambda = rnd.vector(p);
            const Tensor h = priv_dual_certificate(w.reshape({1, 1, q}), C.expand_dims(0),
                                                   d.reshape({1, p}), lambda.reshape({1, 1, p}));
            oracle::check("dual certificate", h.item(), lean::dual_bound(C, d, w, lambda));
        }
    });

    // a convolution's map of the center and of the generator rows (the generator axis a batch)
    oracle::run("nnLayer.evaluateZonotope", [&](oracle::Random &rnd) {
        Conv2dOptions strided, grouped;
        strided.stride = {2, 1};
        strided.pads = {1, 0, 0, 1};
        grouped.dilation = {2, 1};
        grouped.groups = 2;
        for (const auto &[spec, out] : std::vector<std::pair<Conv2dOptions, int64_t>>{
                 {Conv2dOptions{}, 3}, {strided, 2}, {grouped, 4}}) {
            const std::vector<int64_t> input{2, 4, 3};
            const int64_t n = 24, h = 5;
            const Tensor kernel =
                rnd.matrix(out, (2 / spec.groups) * 4).reshape({out, 2 / spec.groups, 2, 2});
            // the output (out, Ho, Wo) of the 2 x 2 kernel
            const int64_t Ho =
                (4 + spec.pads[0] + spec.pads[2] - spec.dilation[0] - 1) / spec.stride[0] + 1;
            const int64_t Wo =
                (3 + spec.pads[1] + spec.pads[3] - spec.dilation[1] - 1) / spec.stride[1] + 1;
            const int64_t m = out * Ho * Wo;
            const Tensor bias = rnd.vector(m).squeeze(-1) * 0.1;
            const Layer L = Conv2d(kernel, bias, input, spec);
            const Tensor c = rnd.vector(n), G = rnd.matrix(n, h);
            const Tensor mine_c = L.rows(c.reshape({1, n})).reshape({m, 1}) + bias.reshape({m, 1});
            const Tensor mine_G = L.rows(G.matrix_transpose()).matrix_transpose();
            const lean::Zonotope Y = lean::evaluate_layer(
                lean::NnLayer::conv(kernel, bias, input, spec), lean::Zonotope(c, G), "singh");
            oracle::check("conv center", mine_c, Y.center());
            oracle::check("conv generators", mine_G, Y.generators().gather().slice(1, 0, h));
        }
    });
    // CROWN's backward bound of a ReLU network at the forward pass's intervals
    oracle::run("neuralNetwork.backwardBound", [&](oracle::Random &rnd) {
        for (const auto &[n0, n1, m] :
             std::vector<std::tuple<int64_t, int64_t, int64_t>>{{2, 3, 2}, {3, 8, 4}}) {
            const Tensor W1 = rnd.matrix(n1, n0), b1 = rnd.vector(n1) * 0.3;
            const Tensor W2 = rnd.matrix(m, n1), b2 = rnd.vector(m) * 0.3;
            const NeuralNetwork nn({{W1, b1.squeeze(-1)}, ReLU(), {W2, b2.squeeze(-1)}});
            const ZonoNet net(nn, kInf, kInf, "singh", "length");
            const Tensor x = rnd.vector(n0), r = rnd.vector(n0).abs() * 0.5;
            const ZonoInput in = net.input_zonotope(x.reshape({1, n0}), r.reshape({1, n0}));
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
            const Tensor &lb = out.layers[0].l, &ub = out.layers[0].u;
            // the rows, and slopes alpha besides CROWN's lower slopes
            const Tensor C = rnd.matrix(m + 1, m);
            const Tensor a = (rnd.vector(n1) * 0.5 + 0.5).clip(0.0, 1.0);
            const std::vector<Tensor> alpha{a.reshape({1, n1}), Tensor()};
            for (const bool slopes : {false, true}) {
                const Tensor mine =
                    priv_backward_lower(out, net, Tensor(), x.reshape({1, n0}), r.reshape({1, n0}),
                                        C, slopes ? &alpha : nullptr);
                const lean::Tensor lean_lower =
                    lean::backward_bound({lean::CrownLayer::linear(W1, b1),
                                          lean::CrownLayer::relu(lb, ub, slopes ? a : Tensor()),
                                          lean::CrownLayer::linear(W2, b2)},
                                         x, r, C);
                oracle::check(slopes ? "backward bound at alpha" : "backward bound",
                              mine.reshape({m + 1, 1}) + 0.0, lean_lower);
            }
        }
    });
    return test::finish("lean nn relaxation");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
