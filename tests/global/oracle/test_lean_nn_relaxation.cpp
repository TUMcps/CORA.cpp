// test_lean_nn_relaxation - the lines and bounds of NeuralNetwork::verify against CORALean
//
// Bit for bit against the oracle, every rounding cost of CORALean's definitions zero at nearest:
// the ReLU line at optimized slopes alpha (nnLayer.relaxation; the other activations' lines:
// test_lean_nn_zono_lines), the monotone lines of softplus, root and inv_sqrt_root at both slopes
// on intervals of every scale, the product line on a zonotope (nnLayer.productLine), the interval
// enclosure of a softmax's sums (nnLayer.softmaxSumBounds), the dual certificate
// (conZonotope.dualBound), a convolution's map (the layer conv of nnLayer.evaluateZonotope) and
// CROWN's backward bound (neuralNetwork.backwardBound). Another backend compares a line by its
// values at the interval's ends, not by its slope, which is ill-conditioned on a narrow interval.

// Authors:       Claude Opus 5.5
// Written:       23-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: tests verify's lines (CORA has no zonotope line of these activations)
// ORACLE: coracpp/neuralNetwork/backward_bounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_line_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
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
namespace lines = test::nn_lines;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nnLayer.relaxation")) {
        return 0;
    }
    oracle::run("nnLayer.relaxation", [&](oracle::Random &rnd) {
        for (const int64_t n : {1, 6, 40}) {
            const auto [l, u] = lines::boxes(rnd, n);
            // the ReLU at slopes alpha in [0, 1] (CORALean's line where a neuron does not cross)
            const Tensor a = (rnd.vector(l.shape()[0]) * 0.5 + 0.5).clip(0.0, 1.0);
            const PrivLine base = priv_verify_line(Activation::relu, l, u, "singh");
            lines::check("alpha", priv_alpha_line(base, l, u, a), lean::relaxation("relu", l, u, a),
                         l, u);
        }
    });

    // the monotone lines at both slopes (the default is regression) on intervals of every scale
    oracle::run("nnLayer.relaxation", [&](oracle::Random &rnd) {
        for (const int64_t n : {1, 6, 60}) {
            for (const auto &[kind, a] : std::vector<std::pair<std::string, Activation>>{
                     {"softplus", Activation::softplus},
                     {"root", Activation::root},
                     {"invSqrt", Activation::inv_sqrt_root}}) {
                const auto [l, u] = lines::monotone_boxes(rnd, n, a);
                lines::check(kind + " singh", priv_monotone_line(a, l, u, false),
                             lean::relaxation(kind, l, u, Tensor(), "singh"), l, u);
                const PrivLine line = priv_monotone_line(a, l, u, true);
                lines::check(kind + " regression", line,
                             lean::relaxation(kind, l, u, Tensor(), "regression"), l, u);
                lines::check(kind + " default", line, lean::relaxation(kind, l, u), l, u);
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
