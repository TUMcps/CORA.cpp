// test_zonotope_gradients_property - the gradients of a zonotope's propagation
//
// Checked against central differences, which show an error of 1e-6: the reverse pass of
// priv_zono_gradients.cpp, that is the gradients in the input's center and generators, in the
// biases, in each input generator's value and in the slopes of the ReLUs' lines, which choose the
// splits and the slopes of verify. The networks are a chain, one with residuals and one with a
// convolution, with generators for few errors (the rest in the interval center's radius) or for
// all, their activations those whose lines move with the bounds (priv_other_jacobian holds the
// others'). The sensitivity: its Jacobian by differences, its sums and maxima by the Jacobian.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/neuralNetwork/zonotope_gradients
// PROPERTY: nn/@neuralNetwork/calcSensitivity.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "../../../src/nn/neural_network/private/priv_zono_batch.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Random values in [-scale, scale] of a shape.
Tensor aux_random(Rng &rng, const std::vector<int64_t> &shape, double scale) {
    int64_t n = 1;
    for (const int64_t s : shape) {
        n *= s;
    }
    std::vector<double> v(static_cast<std::size_t>(n));
    for (double &x : v) {
        x = rng.uniform(-scale, scale);
    }
    return Tensor::from_data(v, shape);
}

/// The networks from 4 inputs to 2 outputs: 0 a chain, 1 residuals of the input and of a layer, 2 a
/// convolution second; the activation a at the first layer, a ReLU at the second.
NeuralNetwork aux_network(Rng &rng, int kind, Activation a) {
    const auto layer = [&](int64_t m, int64_t n) {
        return Layer{aux_random(rng, {m, n}, 0.6), aux_random(rng, {m}, 0.3)};
    };
    const Activation R = Activation::relu, I = Activation::identity;
    if (kind == 2) {
        const Layer conv =
            Conv2d(aux_random(rng, {2, 1, 2, 1}, 0.8), aux_random(rng, {6}, 0.2), {1, 4, 1});
        return {cora::nn::detail::Pairs{}, {layer(4, 4), conv, layer(2, 6)}, {a, R, I}};
    }
    Layer l0 = layer(5, 4), l1 = layer(5, 5), l2 = layer(2, 5);
    if (kind == 1) {
        l1.residuals = {{0, nullptr}, {-1, std::make_shared<Layer>(layer(5, 4))}};
        l2.residuals = {{0, std::make_shared<Layer>(layer(2, 5))}};
    }
    return {cora::nn::detail::Pairs{}, {l0, l1, l2}, {a, R, I}};
}

/// The derivative of f in each entry of x by central differences.
Tensor aux_differences(const Tensor &x, const std::function<double(const Tensor &)> &f) {
    const double h = 1e-5;
    const std::vector<double> at = x.data();
    std::vector<double> d(at.size());
    for (std::size_t i = 0; i < at.size(); ++i) {
        std::vector<double> up = at, down = at;
        up[i] += h;
        down[i] -= h;
        d[i] =
            (f(Tensor::from_data(up, x.shape())) - f(Tensor::from_data(down, x.shape()))) / (2 * h);
    }
    return Tensor::from_data(d, x.shape());
}

/// The gradient equals the differences to 5e-8 of the largest entry, and it is not all zero.
void aux_check(const std::string &what, const Tensor &gradient, const Tensor &differences) {
    const double scale = differences.abs().reshape({differences.numel()}).max(0).item();
    const Tensor off = (gradient.reshape(differences.shape()) - differences).abs();
    const double worst = off.reshape({off.numel()}).max(0).item();
    test::check(scale > 1e-3, what + ": a gradient other than 0");
    test::check(worst <= 5e-8 * scale, what + ": the central difference");
}

/// The sum of the products of the entries, 0 for an undefined tensor.
double aux_dot(const Tensor &a, const Tensor &b) {
    return a.defined() ? a.multiply(b).sum().item() : 0.0;
}

/// One propagation and the random weights of a loss of its output.
struct Case {
    ZonoNet net;
    ZonoInput in;
    Tensor w_c, w_G, w_dr;

    /// The loss <w_c, c> + <w_G, G> + <w_dr, dr> of an output.
    double loss(const ZonoPropagation &out) const {
        return aux_dot(out.c, w_c) + aux_dot(out.G, w_G) + aux_dot(out.dr, w_dr);
    }
};

/// The network's propagation from a box of radius 0.4 with 3 of 4 input generators.
Case aux_case(Rng &rng, const NeuralNetwork &nn, double num_approx_err) {
    ZonoNet net(nn, 3, num_approx_err, "bounds", "sequential");
    const Tensor x = aux_random(rng, {2, 4}, 0.5), r = aux_random(rng, {2, 4}, 0.1) + 0.4;
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    return {net, in, aux_random(rng, out.c.shape(), 1.0), aux_random(rng, out.G.shape(), 1.0),
            out.dr.defined() ? aux_random(rng, out.dr.shape(), 1.0) : Tensor()};
}

/// The exact gradients in the input's center and generators and in every bias.
void aux_check_backprop(const std::string &what, Rng &rng, const Case &s) {
    ZonoNet net = s.net;
    net.record_inputs = true;
    // every entry of the generators other than 0, where a radius has no derivative
    ZonoInput in = s.in;
    in.G = in.G + aux_random(rng, in.G.shape(), 0.05);
    const auto forward = [&](const Tensor &c, const Tensor &G) {
        return s.loss(net.forward(c, in.dr, G, Tensor(), nullptr, false));
    };
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    WeightGradients weights;
    const bool dense = net.W[1].defined() && net.residuals[1].empty();
    const ZonotopeBatch g =
        priv_backprop_set(out, net, s.w_c, s.w_G, s.w_dr, true, dense ? &weights : nullptr);
    aux_check(what + " in c", g.c,
              aux_differences(in.c, [&](const Tensor &c) { return forward(c, in.G); }));
    aux_check(what + " in G", g.G,
              aux_differences(in.G, [&](const Tensor &G) { return forward(in.c, G); }));
    for (std::size_t k = 0; dense && k < net.W.size(); ++k) {
        const Tensor b = net.b[k];
        const Tensor d = aux_differences(b, [&](const Tensor &moved) {
            net.b[k] = moved;
            return forward(in.c, in.G);
        });
        net.b[k] = b;
        aux_check(what + " in b " + std::to_string(k), weights.b[k], d);
    }
}

/// A given bound that replaced the zonotope's does not move with the set.
void aux_check_given_bounds(const std::string &what, const Case &s) {
    const ZonoInput &in = s.in;
    const ZonoPropagation free = s.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    ZonoBounds given;
    given.l.resize(s.net.W.size());
    given.u.resize(s.net.W.size());
    for (const ZonoLayerRecord &rec : free.layers) {
        const Tensor cut = (rec.u - rec.l) * 0.1;
        given.l[std::size_t(rec.index)] = rec.l + cut;
        given.u[std::size_t(rec.index)] = rec.u - cut * 2.0;
    }
    const auto forward = [&](const Tensor &c, bool record) {
        return s.net.forward(c, in.dr, in.G, Tensor(), nullptr, record, nullptr, &given);
    };
    const ZonotopeBatch g =
        priv_backprop_set(forward(in.c, true), s.net, s.w_c, s.w_G, s.w_dr, true);
    aux_check(what + " at given bounds", g.c,
              aux_differences(in.c, [&](const Tensor &c) { return s.loss(forward(c, false)); }));
}

/// The gradients in the slopes of the crossing ReLUs, at slopes of 0.2 to 0.8.
void aux_check_alpha(const std::string &what, Rng &rng, const Case &s) {
    const ZonoInput &in = s.in;
    std::vector<Tensor> alpha(s.net.W.size());
    for (std::size_t k = 0; k < alpha.size(); ++k) {
        if (s.net.activations[k] == Activation::relu) {
            alpha[k] = aux_random(rng, {2, s.net.widths[k]}, 0.3) + 0.5;
        }
    }
    const auto forward = [&](bool record) {
        return s.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, record, &alpha);
    };
    const std::vector<Tensor> g =
        priv_alpha_gradients(forward(true), s.net, Tensor(), alpha, s.w_c, s.w_G, s.w_dr);
    for (std::size_t k = 0; k < alpha.size(); ++k) {
        if (alpha[k].defined()) {
            const Tensor at = alpha[k];
            const Tensor d = aux_differences(at, [&](const Tensor &moved) {
                alpha[k] = moved;
                return s.loss(forward(false));
            });
            alpha[k] = at;
            aux_check(what + " in alpha " + std::to_string(k), g[k], d);
        }
    }
}

/// The F-radius' gradient in the value of each input generator.
void aux_check_frad(const std::string &what, const Case &s) {
    const ZonoInput &in = s.in;
    ZonoPropagation out = s.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const Tensor g = priv_frad_gradients(out, in, s.net, Tensor(), true);
    // one value on each row of the input's generators
    const Tensor hot = priv_onehot(in.dims, in.c.shape()[1]);
    for (int64_t b = 0; b < 2; ++b) {
        const Tensor d = aux_differences(in.values, [&](const Tensor &values) {
            const Tensor G = hot.multiply(values.expand_dims(-1));
            const ZonoPropagation at = s.net.forward(in.c, in.dr, G, Tensor(), nullptr, false);
            return at.G.slice(0, b, b + 1).square().sum(-1).sum(-1).sqrt().item();
        });
        aux_check(what + ": the F-radius of row " + std::to_string(b), g.slice(0, b, b + 1),
                  d.slice(0, b, b + 1));
    }
}

/// With the lines held each generator of the output keeps its direction and scales with its value.
void aux_check_held_frad(const std::string &what, const Case &s) {
    const ZonoInput &in = s.in;
    ZonoPropagation out = s.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const Tensor g = priv_frad_gradients(out, in, s.net, Tensor(), false);
    const int64_t q0 = in.values.shape()[1];
    const Tensor size = out.G.square().sum(-1);
    const Tensor rest = size.slice(1, q0, size.shape()[1]).sum(1);
    const Tensor unit = size.slice(1, 0, q0).divide(in.values.square());
    aux_check(what + ": the F-radius of the held lines", g,
              aux_differences(in.values, [&](const Tensor &values) {
                  return (rest + unit.multiply(values.square()).sum(1)).sqrt().sum().item();
              }));
}

/// The Jacobian by differences of the points' image; the input's and the layers' values by it: a
/// first layer of the identity makes the layer's derivatives the Jacobian itself.
void aux_check_sensitivity(Rng &rng, Activation a) {
    const std::string what = "sensitivity (activation " + std::to_string(int(a)) + ")";
    const Layer first{Tensor::eye(4), aux_random(rng, {4}, 0.3)};
    const Layer last{aux_random(rng, {3, 4}, 0.9), aux_random(rng, {3}, 0.3)};
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {first, last}, {a, Activation::identity});
    const ZonoNet net(nn, kInf, kInf, "bounds", "sequential");
    const Tensor x = aux_random(rng, {1, 4}, 0.5);
    const ZonoSensitivity s = net.sensitivity(x);
    for (int64_t j = 0; j < 3; ++j) {
        const Tensor d = aux_differences(
            x, [&](const Tensor &at) { return nn.evaluate(at).slice(1, j, j + 1).item(); });
        aux_check(what + " row " + std::to_string(j), s.jacobian.slice(1, j, j + 1), d);
    }
    const Tensor size = s.jacobian.abs();
    test::check(test::close(s.layer_sum[0], size.sum(1).data(), 1e-14), what + ": the sums");
    test::check(test::close(s.layer_max[0], size.max(1).data(), 1e-14), what + ": the maxima");
    test::check(test::close(s.input, size.max(1).data(), 1e-14), what + ": the input's maxima");
    test::check(test::close(net.evaluate(x), nn.evaluate(x).data(), 1e-14),
                what + ": the image of the points");
}

/// The backward bound's gradients in the slopes per row, a node's multipliers, and the mix and the
/// side of the products' planes, over a ReLU layer below three products.
void aux_check_backward(Rng &rng) {
    const auto layer = [&](int64_t m, int64_t n) {
        return Layer{aux_random(rng, {m, n}, 0.6), aux_random(rng, {m}, 0.3)};
    };
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {layer(8, 4), layer(6, 8), layer(2, 6)},
                           {Activation::relu, Activation::product, Activation::identity});
    const ZonoNet net(nn, kInf, kInf, "bounds", "sequential");
    const Tensor x = aux_random(rng, {1, 4}, 0.5), r = aux_random(rng, {1, 4}, 0.1) + 0.4;
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const Tensor rows = aux_random(rng, {3, 2}, 1.0);
    // the crossing neurons of the first half split, each to one side
    const Tensor l = out.layers[0].l, u = out.layers[0].u;
    const Tensor half = Tensor({{1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0}});
    const std::vector<Tensor> sign{
        half.multiply(l.less(l.zeros_like())).multiply(u.greater(u.zeros_like())), Tensor(),
        Tensor()};
    // the variables: 0 the slopes, 1 the multipliers, 2 the mix, 3 the side
    std::vector<std::vector<Tensor>> at(4, std::vector<Tensor>(3)), g(4);
    at[0][0] = aux_random(rng, {1, 3, 8}, 0.3) + 0.5;
    at[1][0] = aux_random(rng, {1, 3, 8}, 0.05) + 0.1;
    at[2][1] = aux_random(rng, {1, 3, 3}, 0.3) + 0.5;
    at[3][1] = aux_random(rng, {1, 3, 3}, 0.3) + 0.5;
    // the pass at the variables
    ZonoBackward opt;
    opt.split_sign = &sign;
    opt.row_alpha = &at[0];
    opt.beta = &at[1];
    opt.product_mix = &at[2];
    opt.product_side = &at[3];
    const auto bound = [&] {
        return priv_backward_lower(out, net, Tensor(), x, r, rows, nullptr, &opt).sum().item();
    };
    opt.g_alpha = &g[0];
    opt.g_beta = &g[1];
    opt.g_product_mix = &g[2];
    opt.g_product_side = &g[3];
    bound();
    opt.g_alpha = opt.g_beta = opt.g_product_mix = opt.g_product_side = nullptr;
    // each variable's gradient against the differences of the bound
    const std::vector<std::string> names{"slopes", "multipliers", "mix", "side"};
    for (std::size_t i = 0; i < at.size(); ++i) {
        Tensor &v = at[i][i < 2 ? 0 : 1];
        const Tensor keep = v;
        const Tensor d = aux_differences(keep, [&](const Tensor &moved) {
            v = moved;
            return bound();
        });
        v = keep;
        aux_check("the backward bound in the " + names[i], g[i][i < 2 ? 0 : 1], d);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(26);
    for (int kind = 0; kind < 3; ++kind) {
        for (const Activation a :
             {Activation::relu, Activation::square, Activation::sigmoid, Activation::tanh}) {
            const NeuralNetwork nn = aux_network(rng, kind, a);
            for (const double errors : {2.0, kInf}) {
                const std::string what = "network " + std::to_string(kind) + ", activation " +
                                         std::to_string(int(a)) + ", errors " +
                                         std::to_string(errors);
                const Case s = aux_case(rng, nn, errors);
                aux_check_backprop(what, rng, s);
                aux_check_given_bounds(what, s);
                aux_check_alpha(what, rng, s);
                aux_check_frad(what, s);
                aux_check_held_frad(what, s);
            }
        }
    }
    for (const Activation a : {Activation::sigmoid, Activation::exp, Activation::square}) {
        aux_check_sensitivity(rng, a);
    }
    aux_check_backward(rng);
    return test::finish("the gradients of a propagated zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
