// test_lean_nn_backward_lines - the planes and lines of the backward pass against CORALean
//
// Bit for bit against the oracle, every rounding cost of CORALean's definitions zero at nearest:
// the planes above and below a product at mixes in [0, 1] and beyond (nnLayer.productPlanes), also
// at bounds that are infinite, and a softmax's upper line, also at sums without one
// (nnLayer.softmaxUpperLine). Then the pass itself: through products (nnLayer.productBackward) and
// a softmax, over the input interval by neuralNetwork.backwardBound, and with a split's multiplier
// below zero. A bound beyond the float range is none.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: tests verify's backward lines (CORA has no backward pass through these layers)
// ORACLE: coracpp/neuralNetwork/product_planes
// ORACLE: coracpp/neuralNetwork/crown_product_planes
// ORACLE: coracpp/neuralNetwork/softmax_upper_line
// CORA.cpp: coracpp/neuralNetwork/backward_bounds
// CORA.cpp: coracpp/neuralNetwork/slope_steps

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The planes of products on zonotopes with an interval center, above and below.
void product_planes(oracle::Random &rnd) {
    for (const auto &[n, q] : std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {3, 4}, {6, 9}}) {
        const Tensor c = rnd.vector(2 * n), G = rnd.matrix(2 * n, q);
        const Tensor dr = rnd.vector(2 * n).abs() * 0.1;
        const Tensor r = G.abs().sum(1, true) + dr, l = c - r, u = c + r * 0.75;
        const Tensor mix = rnd.vector(n).abs() * 1.5, side = rnd.vector(n) + 0.5;
        // CORA.cpp's batch: one set, one row of the sign of `up`
        const auto row = [](const Tensor &t) { return t.reshape({1, t.numel()}); };
        const PrivLine line =
            priv_product_line(row(c), G.matrix_transpose().expand_dims(0), row(dr));
        for (const bool up : {false, true}) {
            const Tensor lam = row(c).full_like({1, 1, 2 * n}, up ? -1.0 : 1.0);
            const ProductPlanes P = priv_product_planes(
                row(l), row(u), line.slope, line.offset - line.radius, line.offset + line.radius,
                lam, mix.reshape({1, 1, n}), side.reshape({1, 1, n}));
            const lean::NnPlanes lean = lean::product_planes(c, G, dr, l, u, mix, side, up);
            oracle::check("plane slope a", P.sa.reshape({n, 1}), lean.slope_a);
            oracle::check("plane slope b", P.sb.reshape({n, 1}), lean.slope_b);
            oracle::check("plane offset", P.off.reshape({n, 1}), lean.offset);
        }
    }
}

/// The planes where a bound of an operand is infinite: McCormick's planes need all four, so the
/// pair takes the set's line alone, the oracle's plane at the mix 0, whose bounds then do not
/// matter.
void infinite_planes(oracle::Random &rnd) {
    const int64_t n = 5, q = 4;
    const Tensor c = rnd.vector(2 * n), G = rnd.matrix(2 * n, q);
    const Tensor r = G.abs().sum(1, true);
    std::vector<double> l = (c - r).data(), u = (c + r * 0.75).data(), l0 = l, u0 = u;
    const Tensor mix = rnd.vector(n).abs() * 0.5 + 0.25, side = rnd.vector(n).abs();
    std::vector<double> mix0 = mix.data();
    // one bound each: a below, a above, b below, b above; the last pair keeps its bounds
    l[0] = l[std::size_t(n) + 2] = -kInf;
    u[1] = u[std::size_t(n) + 3] = kInf;
    for (std::size_t i = 0; i < 4; ++i) {
        l0[i] = l0[std::size_t(n) + i] = u0[i] = u0[std::size_t(n) + i] = mix0[i] = 0.0;
    }
    const auto row = [](const Tensor &t) { return t.reshape({1, t.numel()}); };
    const auto column = [&](const std::vector<double> &v) {
        return Tensor::like(c, v, {int64_t(v.size()), 1});
    };
    const Tensor dr = r * 0.0;
    const PrivLine line = priv_product_line(row(c), G.matrix_transpose().expand_dims(0), row(dr));
    for (const bool up : {false, true}) {
        const ProductPlanes P = priv_product_planes(
            row(column(l)), row(column(u)), line.slope, line.offset - line.radius,
            line.offset + line.radius, row(c).full_like({1, 1, 2 * n}, up ? -1.0 : 1.0),
            mix.reshape({1, 1, n}), side.reshape({1, 1, n}));
        const lean::NnPlanes lean =
            lean::product_planes(c, G, dr, column(l0), column(u0), column(mix0), side, up);
        oracle::check("infinite bound: slope a", P.sa.reshape({n, 1}), lean.slope_a);
        oracle::check("infinite bound: slope b", P.sb.reshape({n, 1}), lean.slope_b);
        oracle::check("infinite bound: offset", P.off.reshape({n, 1}), lean.offset);
    }
}

/// CROWN's backward pass over W x -> products: the rows through the oracle's step, then over the
/// input interval by its backward bound, the two constants added. By the set's line, by planes
/// mixed per row, and by alpha-CROWN (no slope is free: the line's bound at every step).
void product_pass(oracle::Random &rnd) {
    for (const auto &[n, n0, R] :
         std::vector<std::tuple<int64_t, int64_t, int64_t>>{{1, 2, 2}, {3, 3, 5}, {4, 6, 3}}) {
        // 1. the network, the last map the identity, and the record of its propagation
        const Tensor W = rnd.matrix(2 * n, n0), zero = Tensor::zeros({2 * n});
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{W, zero}, {Tensor::eye(2 * n), zero}},
                               {Activation::product, Activation::identity});
        // few input generators: the others' radii form an interval center
        for (const double gens : {kInf, 1.0}) {
            const ZonoNet net(nn, gens, kInf, "singh", "length");
            const Tensor x = rnd.vector(n0), r = rnd.vector(n0).abs() * 0.5;
            const Tensor xb = x.reshape({1, n0}), rb = r.reshape({1, n0});
            const ZonoInput in = net.input_zonotope(xb, rb);
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
            const ZonoLayerRecord &rec = out.layers[0];
            const auto column = [&](const Tensor &t) {
                return t.defined() ? t.reshape({2 * n, 1}) : Tensor();
            };
            const Tensor rows = rnd.matrix(R, 2 * n);
            const Tensor mix = rnd.matrix(R, n).abs(), side = rnd.matrix(R, n).abs();
            // 2. the oracle's bound of the rows, by the line or the planes
            const auto expected = [&](const Tensor &m, const Tensor &s) {
                const auto [lam, c] = lean::product_backward(
                    column(rec.c_in), rec.G_in.squeeze(0).matrix_transpose(), column(rec.dr_in),
                    column(rec.l), column(rec.u), rows, m, s);
                const lean::Tensor lower = lean::backward_bound(
                    {lean::CrownLayer::linear(W, zero.reshape({2 * n, 1}))}, x, r, lam.gather());
                return lower.gather() + c.gather();
            };
            const std::string at = gens > 1.0 ? "" : ", interval center";
            // 3. the three passes
            const Tensor line = expected(Tensor(), Tensor());
            oracle::check("pass by the line" + at,
                          priv_backward_lower(out, net, Tensor(), xb, rb, rows).reshape({R, 1}),
                          lean::Tensor(line));
            oracle::check(
                "alpha-CROWN" + at,
                priv_backward_alpha(out, net, Tensor(), xb, rb, rows, 2, 0.1).reshape({R, 1}),
                lean::Tensor(line));
            const std::vector<Tensor> mixes{mix.expand_dims(0), Tensor()},
                sides{side.expand_dims(0), Tensor()};
            ZonoBackward opt;
            opt.product_mix = &mixes;
            opt.product_side = &sides;
            oracle::check("pass by planes" + at,
                          priv_backward_lower(out, net, Tensor(), xb, rb, rows, nullptr, &opt)
                              .reshape({R, 1}),
                          lean::Tensor(expected(mix, side)));
            // the planes as crown-bab hands them to its pass
            std::vector<Tensor> hmix = mixes, hside = sides;
            ZonoBackward handed;
            priv_set_planes(handed, hmix, hside, x.dtype(), nullptr, nullptr);
            oracle::check("pass by planes handed over" + at,
                          priv_backward_lower(out, net, Tensor(), xb, rb, rows, nullptr, &handed)
                              .reshape({R, 1}),
                          lean::Tensor(expected(mix, side)));
        }
    }
}

/// A node of splits (beta-CROWN) with a multiplier below zero is the node at the multiplier zero:
/// the oracle's bound at the bounds of the neurons' sides.
void negative_multiplier(oracle::Random &rnd) {
    // 1. a network whose neurons cross zero, the record of its propagation
    const int64_t n0 = 3, n = 6, m = 2, R = 4;
    const Tensor W1 = rnd.matrix(n, n0), b1 = rnd.vector(n) * 0.1, W2 = rnd.matrix(m, n),
                 b2 = rnd.vector(m) * 0.3;
    const NeuralNetwork nn({{W1, b1.squeeze(-1)}, ReLU(), {W2, b2.squeeze(-1)}});
    const ZonoNet net(nn, kInf, kInf, "singh", "length");
    const Tensor x = rnd.vector(n0) * 0.1, r = rnd.vector(n0).abs() + 0.5;
    const Tensor xb = x.reshape({1, n0}), rb = r.reshape({1, n0});
    const ZonoInput in = net.input_zonotope(xb, rb);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    // 2. the neurons 0 and 1 at least zero, 2 and 3 at most zero, 4 and 5 not split
    const Tensor sign = Tensor::like(xb, {-1.0, -1.0, 1.0, 1.0, 0.0, 0.0}, {1, n});
    const Tensor zero = sign.zeros_like(), l = out.layers[0].l, u = out.layers[0].u;
    const Tensor lc = Tensor::where(sign.less(zero), l.maximum(zero), l),
                 uc = Tensor::where(sign.greater(zero), u.minimum(zero), u);
    const Tensor rows = rnd.matrix(R, m);
    const lean::Tensor lower = lean::backward_bound(
        {lean::CrownLayer::linear(W1, b1),
         lean::CrownLayer::relu(lc.reshape({n, 1}), uc.reshape({n, 1}), Tensor()),
         lean::CrownLayer::linear(W2, b2)},
        x, r, rows);
    // 3. the bound at multipliers of zero and below
    const std::vector<Tensor> signs{sign, Tensor()};
    for (const double beta : {0.0, -0.5}) {
        const std::vector<Tensor> betas{sign.full_like({1, R, n}, beta), Tensor()};
        ZonoBackward opt;
        opt.split_sign = &signs;
        opt.beta = &betas;
        oracle::check(
            "multiplier " + std::to_string(beta),
            priv_backward_lower(out, net, Tensor(), xb, rb, rows, nullptr, &opt).reshape({R, 1}) +
                0.0,
            lower);
    }
}

/// Rows whose bound leaves the float range have none: -inf, not +inf and not NaN.
void overflow() {
    const Tensor big = Tensor({{1e200, 0.0}, {0.0, 1e200}});
    const NeuralNetwork nn({{big, Tensor::zeros({2})}, ReLU(), {big, Tensor::zeros({2})}});
    const ZonoNet net(nn, kInf, kInf, "singh", "length");
    const Tensor x = Tensor({{1.0, 2.0}}), r = Tensor({{0.5, 0.25}});
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    // y = 1e400 x overflows to +inf, its difference of two outputs to NaN; the other row is finite
    const Tensor rows = Tensor({{1.0, 0.0}, {1.0, -1.0}, {0.0, 0.0}});
    for (const bool steps : {false, true}) {
        const std::vector<double> lower =
            (steps ? priv_backward_alpha(out, net, Tensor(), x, r, rows, 1, 0.1)
                   : priv_backward_lower(out, net, Tensor(), x, r, rows))
                .data();
        test::check(lower[0] == -kInf && lower[1] == -kInf,
                    "a bound beyond the float range is none");
    }
}

/// A softmax's upper line; a sum whose lower bound is not positive has none.
void softmax_line(oracle::Random &rnd) {
    for (const auto &[n, m] :
         std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {2, 1}, {5, 3}, {8, 8}}) {
        const Tensor W = rnd.matrix(m, n).abs(), b = rnd.vector(m).abs() * 0.1;
        const NeuralNetwork nn(
            {{rnd.matrix(n, n), Tensor::zeros({n})}, Exp(), {W, b.squeeze(-1)}, Reciprocal()});
        const ZonoNet net(nn, kInf, kInf, "singh", "length");
        for (const double width : {0.0, 1e-9, 0.5, 4.0}) {
            const Tensor ld = rnd.vector(n) - 1.0, ud = ld + rnd.vector(n).abs() * width;
            const Tensor lc = W.matmul(ld.exp()) + b, uc = W.matmul(ud.exp()) + b;
            // the first row's sum at the wide intervals down to zero: no line
            const Tensor first = lc.arange_like(m).reshape({m, 1}).equal(0.0 * lc);
            const Tensor l = width == 4.0 ? Tensor::where(first, 0.0 * lc, lc) : lc;
            const SoftmaxLine line =
                priv_softmax_line(net, 1, l.reshape({1, m}), uc.reshape({1, m}), ld.reshape({1, n}),
                                  ud.reshape({1, n}));
            const lean::NnSoftmaxLine lean = lean::softmax_upper_line(W, b, l, uc, ld, ud);
            const std::vector<double> ok = line.ok.data();
            bool same = ok.size() == lean.exists.size();
            for (std::size_t i = 0; same && i < ok.size(); ++i) {
                same = (ok[i] > 0) == lean.exists[i];
            }
            test::check(same, "the rows with a line are the oracle's");
            oracle::check("softmax line offset", line.a.reshape({m, 1}), lean.offset);
            oracle::check("softmax line scale", line.g.reshape({m, 1}), lean.scale);
            // without a line in any row the oracle has no exponentials to give
            if (line.ok.max().item() > 0) {
                oracle::check("softmax line exps", line.e0.reshape({n, 1}), lean.e);
            }
        }
    }
}

/// CROWN's backward pass through a softmax by its upper line: rows below zero on the reciprocals
/// take the oracle's line of each sum, whose slopes go to the exps' inputs, then the input interval
/// by the oracle's backward bound. A sum with a negative weight is no softmax: its lines stay.
void softmax_pass(oracle::Random &rnd) {
    const int64_t n0 = 3, n = 4, m = 3, R = 4;
    const Tensor V = rnd.matrix(n, n0), W = rnd.matrix(m, n).abs(), b = rnd.vector(m).abs() + 1.0;
    std::vector<double> mixed = W.data();
    mixed[1] = -mixed[1];
    for (const bool softmax : {true, false}) {
        // 1. the network and the record of its propagation
        const Tensor sums = softmax ? W : Tensor::like(W, mixed, {m, n});
        const NeuralNetwork nn(
            {{V, Tensor::zeros({n})}, Exp(), {sums, b.squeeze(-1)}, Reciprocal()});
        const ZonoNet net(nn, kInf, kInf, "singh", "length");
        test::check(net.softmax[1] == softmax, "a softmax has no negative weight");
        const Tensor x = rnd.vector(n0) * 0.5, r = rnd.vector(n0).abs() * 0.25;
        const Tensor xb = x.reshape({1, n0}), rb = r.reshape({1, n0});
        const ZonoInput in = net.input_zonotope(xb, rb);
        const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
        // 2. the pass of rows below zero, with the line and without
        const Tensor rows = (rnd.matrix(R, m).abs() + 0.1).negative();
        ZonoBackward opt;
        opt.softmax_lse = true;
        const Tensor mine =
            priv_backward_lower(out, net, Tensor(), xb, rb, rows, nullptr, &opt).reshape({R, 1});
        if (!softmax) {
            const Tensor plain = priv_backward_lower(out, net, Tensor(), xb, rb, rows);
            test::check(mine.reshape({R}).data() == plain.data(), "no softmax: the layers' lines");
            continue;
        }
        // 3. the oracle's line, its rows on the exps' inputs and its constants
        const ZonoLayerRecord &e = out.layers[0], &s = out.layers[1];
        const auto column = [](const Tensor &t) { return t.reshape({t.numel(), 1}); };
        const lean::NnSoftmaxLine line =
            lean::softmax_upper_line(W, b, column(s.l), column(s.u), column(e.l), column(e.u));
        for (const bool exists : line.exists) {
            test::check(exists, "every sum has its line");
        }
        const Tensor lam = rows.negative()
                               .multiply(line.scale.gather().reshape({1, m}))
                               .matmul(W)
                               .multiply(line.e.gather().reshape({1, n}));
        const lean::Tensor lower =
            lean::backward_bound({lean::CrownLayer::linear(V, V.zeros_like({n, 1}))}, x, r, lam);
        oracle::check("pass through a softmax", mine,
                      lean::Tensor(lower.gather() + rows.matmul(line.offset.gather())));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nnLayer.productPlanes", [](oracle::Random &rnd) {
        product_planes(rnd);
        infinite_planes(rnd);
    });
    oracle::run("nnLayer.softmaxUpperLine", softmax_line);
    oracle::run("nnLayer.productBackward", product_pass);
    oracle::run("neuralNetwork.backwardBound", [](oracle::Random &rnd) {
        negative_multiplier(rnd);
        softmax_pass(rnd);
        overflow();
    });
    return test::finish("the lines of the backward pass against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
