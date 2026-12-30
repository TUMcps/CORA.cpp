// test_neural_network_outward - with outward rounding the stored sets contain the exact images
//
// Points of the stored sets (corners of the factors and radii) go through random small networks in
// exact arithmetic (sums of doubles without rounding). A linear layer maps every point of its
// stored input set into its stored output set; a ReLU network without error slots contains the
// exact output of every input; the lower bounds of the output's rows stay below the exact values.
// Without outward rounding some of the same points lie outside, so the points are near the border.
// Every bound is at least as wide with outward rounding. The helper is infinite where it has no
// bound.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA rounds to nearest and does not count the error
// PROPERTY: coracpp/neuralNetwork/outward_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/conv_transpose2d.h"
#include "cora/nn/neural_network/neural_network.h"
#include "exact_points.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_outward_rows.h"
#include "nn/neural_network/private/priv_refine_steps.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::Exact;
using test::exact_inside;
using test::exact_linear;
using test::exact_point;
using test::Outside;
using test::Point;
using test::Random;
using test::Vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// The networks ------------------------------------------------------------------------------------

/// A network of the sizes with ReLUs between its layers.
NeuralNetwork aux_network(Random &rnd, const std::vector<int64_t> &sizes) {
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back({rnd.matrix(sizes[k + 1], sizes[k]),
                          rnd.matrix(sizes[k + 1], 1).reshape({sizes[k + 1]})});
        acts.push_back(k + 2 < sizes.size() ? Activation::relu : Activation::identity);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// The product of two numbers.
Exact aux_times(const Exact &a, const Exact &b) {
    Exact y;
    for (const double p : a.parts) {
        y.add(p, b);
    }
    return y;
}

/// The exact values of an activation: a ReLU's, a product's [a o b; 0], or z itself.
Point aux_activation(Activation act, Point z) {
    if (act == Activation::product) {
        const std::size_t half = z.size() / 2;
        for (std::size_t j = 0; j < half; ++j) {
            z[j] = aux_times(z[j], z[half + j]);
            z[half + j] = Exact{};
        }
        return z;
    }
    for (Exact &v : z) {
        v = act == Activation::relu && v.sign() < 0 ? Exact{} : v;
    }
    return z;
}

/// The same network with a product in place of its second activation.
NeuralNetwork aux_with_product(const NeuralNetwork &nn) {
    std::vector<Activation> acts = nn.pairs().activations;
    acts[1] = Activation::product;
    return {cora::nn::detail::Pairs{}, nn.pairs().layers, acts};
}

/// The net with `slots` errors as generators per layer.
ZonoNet aux_net(const NeuralNetwork &nn, double slots, bool outward) {
    ZonoNet net(nn, kInf, slots, "singh", "length");
    net.outward = outward;
    return net;
}


// The checks --------------------------------------------------------------------------------------

/// A linear layer on random stored sets.
Outside aux_check_linear(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 60; ++trial) {
        const NeuralNetwork nn = aux_network(rnd, {5, 4});
        const Tensor c = rnd.matrix(1, 5), G = rnd.matrix(3, 5).expand_dims(0),
                     dr = rnd.matrix(1, 5).abs();
        for (const bool outward : {true, false}) {
            const ZonoPropagation out =
                aux_net(nn, kInf, outward).forward(c, dr, G, Tensor(), nullptr, false);
            for (int i = 0; i < 8; ++i) {
                const Vec beta = rnd.corner(3);
                const Point z = exact_point(c, G, dr, beta, rnd.corner(5));
                const Point y = exact_linear(nn.pairs().layers[0].W, nn.pairs().layers[0].b, z);
                (outward ? count.on : count.off) += !exact_inside(y, out.c, out.G, out.dr, beta);
            }
        }
    }
    return count;
}

/// A layer from 8 to 8 values by its kind: 0 a matrix, 1 a convolution, 2 a transposed one.
Layer aux_layer(Random &rnd, int kind) {
    const Tensor b = rnd.matrix(1, 8).reshape({8});
    if (kind == 0) {
        return {rnd.matrix(8, 8), b};
    }
    // 2 channels of 2 x 2 pixels, a kernel of 2 x 2 with a border of one pixel below and right
    const Tensor kernel = rnd.matrix(2, 8).reshape({2, 2, 2, 2});
    Conv2dOptions options;
    options.pads = {0, 0, 1, 1};
    return kind == 1 ? Layer(Conv2d(kernel, b, {2, 2, 2}, options))
                     : Layer(ConvTranspose2d(kernel, b, {2, 2, 2}, options));
}

/// The most nonzero entries of a row.
double aux_row_terms(const Tensor &W) {
    return W.not_equal(W.zeros_like()).multiply(W.ones_like()).sum(1).max().item();
}

/// A layer of each kind with residuals: y = W1 z0 + b1 + R x + (x or nothing), z0 = W0 x + b0. The
/// stored output set holds the images of the input set's points, and what a point input adds to the
/// radius counts all terms: those of W1, the bias, those of R and the identity's one.
Outside aux_check_graph(Random &rnd, int kind, bool native) {
    // the points outside, and whether every term counts
    Outside count;
    bool counted = true;
    for (int trial = 0; trial < 20; ++trial) {
        // the graph: its last layer reads the first one's output and, twice, the input
        Layer first = aux_layer(rnd, kind), last = aux_layer(rnd, kind),
              skip = aux_layer(rnd, kind);
        skip.b = skip.b * 0.0;
        last.residuals = {{-1, std::make_shared<Layer>(skip)}, {-1, nullptr}};
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, {first, last},
                               {Activation::identity, Activation::identity});
        const Tensor c = rnd.matrix(1, 8), G = rnd.matrix(3, 8).expand_dims(0),
                     dr = rnd.matrix(1, 8).abs() * 0x1p-60;
        const Tensor W0 = first.dense(), W1 = last.dense(), R = skip.dense();
        const Tensor none = last.b * 0.0;
        // the stored output set and the exact images
        for (const bool outward : {true, false}) {
            const ZonoNet net = priv_zono_net_to(aux_net(nn, kInf, outward), c.dtype(), native);
            const ZonoPropagation out = net.forward(c, dr, G, Tensor(), nullptr, false);
            for (int i = 0; i < 8; ++i) {
                const Vec beta = rnd.corner(3);
                const Point x = exact_point(c, G, dr, beta, rnd.corner(8));
                Point y = exact_linear(W1, last.b, exact_linear(W0, first.b, x));
                const Point r = exact_linear(R, none, x);
                for (std::size_t j = 0; j < 8; ++j) {
                    y[j].add(1.0, r[j]);
                    y[j].add(1.0, x[j]);
                }
                (outward ? count.on : count.off) += !exact_inside(y, out.c, out.G, out.dr, beta);
            }
        }
        // the terms, on an input without a radius whose generators are 0
        const ZonoNet net = aux_net(nn, kInf, true);
        const Tensor m = c.abs() + 1.0;
        const Tensor e = priv_linear_rounding(net, 1, {m, m, m}, 3);
        const Tensor M = m.matmul(W1.abs().matrix_transpose()) + last.b.abs() +
                         m.matmul(R.abs().matrix_transpose()) + m;
        const double k = aux_row_terms(W1) + 1 + aux_row_terms(R) + 1;
        counted = counted && (e - M * (2 * (k + 3 + 8) * 0x1p-53 * (1 - 1e-9))).min().item() >= 0;
    }
    check(counted, "the rounding of a graph's layer counts all its terms");
    return count;
}

/// The errors that wait for the next layer count for its rounding as those that are generators:
/// the pass without a record has the radius of the pass with one.
void aux_check_pending(Random &rnd) {
    bool same = true;
    for (int trial = 0; trial < 20; ++trial) {
        const ZonoNet net = aux_net(aux_network(rnd, {3, 6, 4}), kInf, true);
        const ZonoInput in = net.input_zonotope(rnd.matrix(1, 3), rnd.matrix(1, 3).abs());
        const Tensor a = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true).dr,
                     b = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, false).dr;
        same = same && ((a - b).abs() - a * 1e-9).max().item() <= 0;
    }
    check(same, "errors that wait for the next layer count for its rounding");
}

/// Networks without error slots, of ReLUs or (`product`) also of a product: every factor of the
/// output set is one of the input's.
Outside aux_check_relu(Random &rnd, bool product) {
    Outside count;
    for (int trial = 0; trial < 60; ++trial) {
        const NeuralNetwork relus = aux_network(rnd, {3, 6, 6, 2});
        const NeuralNetwork nn = product ? aux_with_product(relus) : relus;
        const Tensor c = rnd.matrix(1, 3), r = rnd.matrix(1, 3).abs() * 0x1p-30;
        for (const bool outward : {true, false}) {
            const ZonoNet net = aux_net(nn, 0, outward);
            const ZonoInput in = net.input_zonotope(c, r);
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, false);
            for (int i = 0; i < 8; ++i) {
                const Vec beta = rnd.corner(3);
                Point z = exact_point(in.c, in.G, in.dr, beta, Vec(3, 0.0));
                // the exact output
                for (std::size_t k = 0; k < 3; ++k) {
                    z = exact_linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b, z);
                    z = aux_activation(nn.pairs().activations[k], z);
                }
                (outward ? count.on : count.off) += !exact_inside(z, out.c, out.G, out.dr, beta);
            }
        }
    }
    return count;
}

/// The errors of a ReLU layer as slots, which wait for the next linear layer without a record: that
/// layer maps every point of the stored set behind the ReLUs into its stored output set.
Outside aux_check_slots(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 60; ++trial) {
        const NeuralNetwork nn = aux_network(rnd, {3, 6, 4});
        const Tensor c = rnd.matrix(1, 3), r = rnd.matrix(1, 3).abs();
        for (const bool outward : {true, false}) {
            // some of the errors as slots, the others in the radius
            const ZonoNet net = aux_net(nn, trial % 2 == 0 ? kInf : 3, outward);
            const ZonoInput in = net.input_zonotope(c, r);
            const ZonoPropagation set = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, false);
            const ZonoLayerRecord &rec = set.layers[0];
            for (int i = 0; i < 8; ++i) {
                const Vec beta = rnd.corner(std::size_t(rec.G_out.shape()[1]));
                const Point z = exact_point(rec.c_out, rec.G_out, rec.dr_out, beta, rnd.corner(6));
                const Point y = exact_linear(nn.pairs().layers[1].W, nn.pairs().layers[1].b, z);
                (outward ? count.on : count.off) += !exact_inside(y, out.c, out.G, out.dr, beta);
            }
        }
    }
    return count;
}

/// The lower bounds of rows A y - b over a stored set, at the corner that has the least value.
Outside aux_check_rows(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 200; ++trial) {
        const Tensor A = rnd.matrix(1, 4), b = rnd.matrix(1, 1).reshape({1});
        const Tensor c = rnd.matrix(1, 4), G = rnd.matrix(3, 4).expand_dims(0),
                     dr = rnd.matrix(1, 4).abs();
        const Tensor AT = A.matrix_transpose();
        // the bound as verify computes it
        const Tensor lower = c.matmul(AT) - G.matmul(AT).abs().sum(1) - b - dr.matmul(AT.abs());
        const double e = priv_output_rounding(c, G, dr, AT.abs(), b).item();
        // the exact value at the signs of the row's coefficients
        const Vec a = A.data(), g = G.data();
        Vec beta(3), side(4);
        for (std::size_t i = 0; i < 3; ++i) {
            Exact s;
            for (std::size_t j = 0; j < 4; ++j) {
                s.add(a[j], Exact{{g[i * 4 + j]}});
            }
            beta[i] = s.sign() > 0 ? -1.0 : 1.0;
        }
        for (std::size_t j = 0; j < 4; ++j) {
            side[j] = a[j] > 0 ? -1.0 : 1.0;
        }
        const Point y = exact_point(c, G, dr, beta, side);
        for (const bool outward : {true, false}) {
            // the value less the bound is at least 0
            Exact gap = exact_linear(A, b.negative(), y)[0];
            gap.add(-(outward ? lower.item() - e : lower.item()));
            (outward ? count.on : count.off) += gap.sign() < 0;
        }
    }
    return count;
}

/// The interval of a layer's input: the exact ends of the stored set are inside.
Outside aux_check_interval(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 200; ++trial) {
        const Tensor c = rnd.matrix(1, 4), G = rnd.matrix(3, 4).expand_dims(0),
                     dr = rnd.matrix(1, 4).abs();
        // the ends as forward computes them
        const auto on = priv_set_interval(c, G, dr, true), off = priv_set_interval(c, G, dr, false);
        const Vec cv = c.data(), g = G.data(), d = dr.data();
        for (std::size_t j = 0; j < 4; ++j) {
            // the exact radius, then what the center has beyond either end
            Exact radius{{d[j]}};
            for (std::size_t i = 0; i < 3; ++i) {
                radius.add(std::abs(g[i * 4 + j]));
            }
            for (const bool outward : {true, false}) {
                Exact above = radius, below = radius;
                above.add(cv[j]);
                above.add(-(outward ? on : off).second.data()[j]);
                below.add(-cv[j]);
                below.add((outward ? on : off).first.data()[j]);
                (outward ? count.on : count.off) += above.sign() > 0 || below.sign() > 0;
            }
        }
    }
    return count;
}

/// A ReLU's line: relu(z) - a z - o is within the radius at both ends and at 0, where it is
/// extreme.
Outside aux_check_line(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 200; ++trial) {
        const Tensor l = rnd.matrix(1, 4) - 0.25, u = l + rnd.matrix(1, 4).abs();
        PrivLine line = priv_verify_line(Activation::relu, l, u, "singh");
        if (trial % 2 == 1) {
            line = priv_alpha_line(line, l, u, rnd.matrix(1, 4).abs().minimum(1.0));
        }
        // the line with its radius widened, and the three points
        const PrivLine wide = priv_rounded_relu_line(line, l, u);
        const Vec a = line.slope.data(), o = line.offset.data(), lv = l.data(), uv = u.data();
        for (const bool outward : {true, false}) {
            const Vec radius = (outward ? wide : line).radius.data();
            for (std::size_t j = 0; j < 4; ++j) {
                bool inside = true;
                for (const double z : {lv[j], uv[j], std::min(std::max(0.0, lv[j]), uv[j])}) {
                    for (const double sign : {1.0, -1.0}) {
                        Exact gap{{-radius[j]}};
                        gap.add(sign * std::max(z, 0.0));
                        gap.add(-sign * a[j], Exact{{z}});
                        gap.add(-sign * o[j]);
                        inside = inside && gap.sign() <= 0;
                    }
                }
                (outward ? count.on : count.off) += !inside;
            }
        }
    }
    return count;
}

/// A product's line: a b - c_b a - c_a b - o is within the radius at the corners of the set, of
/// which one is extreme (few factors, some of them of operands that nearly cancel). Without: the
/// radius of the line itself, less the few digits by which every line is widened.
Outside aux_check_product(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 400; ++trial) {
        const Tensor c = rnd.matrix(1, 2), dr = rnd.matrix(1, 2).abs() * (trial % 2);
        Tensor G = rnd.matrix(3, 2);
        if (trial % 4 < 2) {
            // b = +- a up to a few digits: one of the two squares cancels
            const Tensor a = G.slice(1, 0, 1);
            const double sign = trial % 8 < 4 ? 1.0 : -1.0;
            G = Tensor::concat({a, a.multiply(rnd.matrix(3, 1) * 0x1p-40 + sign)}, 1);
        }
        for (const bool outward : {true, false}) {
            const PrivLine line = priv_product_line(c, G.expand_dims(0), dr, outward);
            const double radius = line.radius.data()[0] * (outward ? 1.0 : 1.0 - 0x1p-46);
            // the corners of the three factors and the two radii
            bool inside = true;
            for (unsigned i = 0; i < 32; ++i) {
                const auto side = [&](unsigned bit) { return (i >> bit) % 2 ? 1.0 : -1.0; };
                const Point z =
                    exact_point(c, G, dr, {side(0), side(1), side(2)}, {side(3), side(4)});
                Exact gap = aux_times(z[0], z[1]);
                gap.add(-line.slope.data()[0], z[0]);
                gap.add(-line.slope.data()[1], z[1]);
                gap.add(-line.offset.data()[0]);
                const double sign = gap.sign() > 0 ? 1.0 : -1.0;
                Exact beyond{{-radius}};
                beyond.add(sign, gap);
                inside = inside && beyond.sign() <= 0;
            }
            (outward ? count.on : count.off) += !inside;
        }
    }
    return count;
}

/// The step of an activation: a z + o +- d of the points z of a stored set, in the stored image.
Outside aux_check_activation(Random &rnd, Activation act) {
    Outside count;
    for (int trial = 0; trial < 200; ++trial) {
        const Tensor c = rnd.matrix(1, 4), G = rnd.matrix(3, 4).expand_dims(0),
                     dr = rnd.matrix(1, 4).abs();
        const PrivLine line{rnd.matrix(1, 4).abs(), rnd.matrix(1, 4), rnd.matrix(1, 4).abs()};
        const Tensor e = priv_activation_rounding(act, line, c, G, dr);
        // the image as forward computes it, the error in the radius
        const Tensor lo = line.offset - line.radius, hi = line.offset + line.radius;
        const Tensor middle = (lo + hi) * 0.5, reach = (hi - middle).maximum(middle - lo);
        const Tensor to = priv_slope_times(act, line.slope, c) + 0.0 + middle;
        const Tensor image = priv_slope_times(act, line.slope.expand_dims(1), G);
        const Tensor radius = priv_slope_times(act, line.slope, dr) + reach;
        const Vec beta = rnd.corner(3), side = rnd.corner(4);
        const Point z = exact_point(c, G, dr, beta, side);
        const Vec a = line.slope.data(), o = line.offset.data(), d = line.radius.data();
        Point y(4);
        for (std::size_t j = 0; j < 4; ++j) {
            // a product's row j < 2 reads both halves, the others none
            const bool product = act == Activation::product;
            y[product ? j % 2 : j].add(a[j], z[j]);
            y[j].add(o[j]);
            y[j].add(side[j] * d[j]);
        }
        count.on += !exact_inside(y, to, image, radius + e, beta);
        count.off += !exact_inside(y, to, image, radius, beta);
    }
    return count;
}

/// The exact output of the network at x, and whether its ReLUs' inputs keep the signs (-1: at
/// least 0, 1: at most 0).
bool aux_output(const NeuralNetwork &nn, Point &z, const std::vector<Tensor> &signs) {
    bool kept = true;
    const std::size_t L = nn.pairs().layers.size();
    for (std::size_t k = 0; k < L; ++k) {
        z = exact_linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b, z);
        for (std::size_t j = 0; j < z.size() && k + 1 < L; ++j) {
            kept = kept && (signs.empty() || signs[k].data()[j] * z[j].sign() <= 0);
        }
        z = aux_activation(nn.pairs().activations[k], z);
    }
    return kept;
}

/// The network of one input with its first `n` neurons zero at x, up to the rounding, and the
/// biases of the later layers times `later`.
NeuralNetwork aux_on_border(const NeuralNetwork &nn, double x, std::size_t n = 2,
                            double later = 1.0) {
    std::vector<Layer> layers = nn.pairs().layers;
    const Tensor &W = layers[0].W;
    Vec b = layers[0].b.data();
    for (std::size_t j = 0; j < n; ++j) {
        b[j] = -W.data()[j] * x;
    }
    layers[0] = {W, Tensor::from_data(b, {4})};
    for (std::size_t k = 1; k < layers.size(); ++k) {
        layers[k].b = layers[k].b * later;
    }
    return {cora::nn::detail::Pairs{}, layers, nn.pairs().activations};
}

/// Backward passes on networks of one input (`product`: through a product): bounds of random rows
/// against the exact values at both ends, where a chord is tight. `mode` 0: CROWN, 1: a node of
/// splits with multipliers (at the ends on its sides), 2: the optimized slopes.
Outside aux_check_backward(Random &rnd, int mode, bool product) {
    Outside count;
    for (int trial = 0; trial < 150; ++trial) {
        NeuralNetwork nn = aux_network(rnd, {1, 4, 4, 2});
        const double small = product ? 1e-10 : 1e-6;
        const Tensor x = rnd.matrix(1, 1);
        const Tensor rad = rnd.matrix(1, 1).abs() * (trial % 2 ? 1.0 : small);
        nn = product ? aux_with_product(nn) : nn;
        const Tensor rows = rnd.matrix(3, 2);
        // a node: two neurons that cross zero at the interval's end are split there (no slack)
        std::vector<Tensor> signs, beta;
        if (mode == 1) {
            nn = aux_on_border(nn, x.item() + rad.item());
            Point end(1);
            end[0].add(x.item());
            end[0].add(rad.item());
            const Point z = exact_linear(nn.pairs().layers[0].W, nn.pairs().layers[0].b, end);
            signs = {Tensor({{z[0].sign() > 0 ? -1.0 : 1.0, z[1].sign() > 0 ? -1.0 : 1.0, 0, 0}}),
                     Tensor::zeros({1, 4}), Tensor::zeros({1, 2})};
            beta = {rnd.matrix(3, 4).abs().expand_dims(0), Tensor(), Tensor()};
        }
        for (const bool outward : {true, false}) {
            const ZonoNet net = aux_net(nn, kInf, outward);
            const ZonoInput in = net.input_zonotope(x, rad);
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
            // the bounds of the pass
            ZonoBackward opt;
            opt.split_sign = mode == 1 ? &signs : nullptr;
            opt.beta = mode == 1 ? &beta : nullptr;
            const Tensor none = x.zeros_like({1, 0});
            const Vec low =
                (mode == 2 ? priv_backward_alpha(out, net, none, x, rad, rows, 3, 0.1)
                           : priv_backward_lower(out, net, none, x, rad, rows, nullptr, &opt))
                    .data();
            for (const double side : {1.0, -1.0}) {
                // the exact values of the rows at this end
                Point y(1);
                y[0].add(x.item());
                y[0].add(side * rad.item());
                if (!aux_output(nn, y, signs)) {
                    continue;
                }
                const Point value = exact_linear(rows, rows.zeros_like({3}), y);
                for (std::size_t i = 0; i < 3; ++i) {
                    Exact gap = value[i];
                    gap.add(-low[i]);
                    (outward ? count.on : count.off) += gap.sign() < 0;
                }
            }
        }
    }
    return count;
}

/// Whether |exact - (coefficients z + constant)| is above `lost`.
bool aux_beyond(Exact exact, const Vec &coefficients, double constant, const Vec &z, double lost) {
    exact.add(-constant);
    for (std::size_t j = 0; j < z.size(); ++j) {
        exact.add(-coefficients[j], Exact{{z[j]}});
    }
    const double sign = exact.sign() > 0 ? 1.0 : -1.0;
    Exact gap{{-lost}};
    gap.add(sign, exact);
    return gap.sign() > 0;
}

/// The steps of a backward pass one by one, each with its own share alone: `step` 0: a linear
/// layer, 1: the lines, 2: a split's multipliers, 3: the constants, 4: the input interval.
Outside aux_check_shares(Random &rnd, int step) {
    Outside count;
    const Tensor zero = Tensor::zeros({1, 1, 4}), none = Tensor::zeros({1, 4});
    for (int trial = 0; trial < 200; ++trial) {
        const NeuralNetwork nn = aux_network(rnd, step == 0 ? std::vector<int64_t>{4, 4}
                                                            : std::vector<int64_t>{4, 4, 1});
        const Tensor x = rnd.matrix(1, 4), L = rnd.matrix(1, 4).expand_dims(0);
        const Tensor a = rnd.matrix(1, 4), o = rnd.matrix(1, 4), s = rnd.matrix(1, 4).sign();
        const ZonoNet net = aux_net(nn, kInf, true);
        PrivBackwardRounding pass(net, 1, x, none, {{x.abs().negative(), x.abs()}});
        Exact exact;
        Tensor coefficients = zero;
        double constant = 0;
        // the computed coefficients and constant, and the exact value at x
        if (step == 0) {
            const Layer &layer = nn.pairs().layers[0];
            coefficients = L.matmul(layer.W);
            constant = L.squeeze(1).multiply(layer.b).sum().item();
            pass.linear(0, L);
            Point z(4);
            for (std::size_t j = 0; j < 4; ++j) {
                z[j].add(x.data()[j]);
            }
            exact = exact_linear(L.squeeze(1), Tensor({0.0}), exact_linear(layer.W, layer.b, z))[0];
        } else if (step == 1 || step == 2) {
            // the lines' slopes a and offsets o, or the multipliers L beside the slopes' product
            const Tensor beta = L.abs();
            coefficients = L.multiply(a.expand_dims(1));
            constant = step == 1 ? L.squeeze(1).multiply(o).sum().item() : 0;
            for (std::size_t j = 0; j < 4; ++j) {
                const double l = L.data()[j], z = x.data()[j];
                Exact line;
                line.add(a.data()[j], Exact{{z}});
                line.add(step == 1 ? o.data()[j] : 0.0);
                exact.add(step == 1 ? l : l * 0x1p-60, line);
                exact.add(step == 1 ? 0.0 : std::abs(l) * s.data()[j], Exact{{z}});
            }
            coefficients = step == 1 ? coefficients
                                     : (L * 0x1p-60).multiply(a.expand_dims(1)) +
                                           beta.multiply(s.expand_dims(1));
            pass.activation(0, step == 1 ? L : L * 0x1p-60, a.abs(), step == 1 ? o.abs() : none,
                            step == 1 ? Tensor() : beta);
        } else if (step == 3) {
            // the sum of four numbers
            for (const double c : o.data()) {
                constant += c;
                exact.add(c);
                pass.constant(Tensor({{c}}));
            }
        } else {
            // L x to nearest, against no coefficients
            constant = L.squeeze(1).multiply(x).sum().item();
            for (std::size_t j = 0; j < 4; ++j) {
                exact.add(L.data()[j], Exact{{x.data()[j]}});
            }
        }
        // what the step loses, with the input's own error for the last one alone
        const double lost = pass.lost(step == 4 ? L : zero).item();
        const Vec v = coefficients.data();
        count.on += aux_beyond(exact, v, constant, x.data(), lost);
        count.off += aux_beyond(exact, v, constant, x.data(), 0.0);
    }
    return count;
}

/// The same for the steps of a product layer: its lines, or (`behind`) the linear layer that reads
/// its output [a o b; 0] at the values [a; b] of x, where every b is a power of 2.
Outside aux_check_product_shares(Random &rnd, bool behind) {
    Outside count;
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<Layer> layers = aux_network(rnd, {4, 4, 4}).pairs().layers;
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers,
                               {Activation::product, Activation::identity});
        const Tensor L = rnd.matrix(1, 4).expand_dims(0), a = rnd.matrix(1, 4),
                     o = rnd.matrix(1, 4);
        // large operands: the output is far larger than the input
        const Tensor factor = Tensor({{1.0, 1.0}}) * std::ldexp(1.0, trial % 2 == 0 ? 0 : 12);
        const Tensor x = behind ? Tensor::concat({rnd.matrix(1, 2), factor}, 1) : rnd.matrix(1, 4);
        // the pass over both layers
        const ZonoNet net = aux_net(nn, kInf, true);
        PrivBackwardRounding pass(net, 2, x, x.zeros_like(), {{x.abs().negative(), x.abs()}, {}});
        // the numbers of both
        const Vec l = L.data(), v = x.data(), slope = a.data(), offset = o.data();
        // the computed coefficients and constant, the exact value, and the values they multiply
        Tensor coefficients;
        double constant = 0;
        Exact exact;
        Vec at = v;
        // each step as the pass computes it
        if (behind) {
            coefficients = L.matmul(layers[1].W);
            constant = L.squeeze(1).multiply(layers[1].b).sum().item();
            pass.linear(1, L);
            at = {v[0] * v[2], v[1] * v[3], 0.0, 0.0};
            Point z(4);
            z[0].add(at[0]);
            z[1].add(at[1]);
            exact = exact_linear(L.squeeze(1), Tensor({0.0}),
                                 exact_linear(layers[1].W, layers[1].b, z))[0];
        } else {
            coefficients = priv_slope_times_t(Activation::product, a.expand_dims(1), L);
            constant = L.squeeze(1).multiply(o).sum().item();
            pass.activation(0, L, a.abs(), o.abs(), Tensor());
            for (std::size_t j = 0; j < 4; ++j) {
                Exact line{{offset[j]}};
                if (j < 2) {
                    line.add(slope[j], Exact{{v[j]}});
                    line.add(slope[j + 2], Exact{{v[j + 2]}});
                }
                exact.add(l[j], line);
            }
        }
        // what the step loses
        const double lost = pass.lost(Tensor::zeros({1, 1, 4})).item();
        count.on += aux_beyond(exact, coefficients.data(), constant, at, lost);
        count.off += aux_beyond(exact, coefficients.data(), constant, at, 0.0);
    }
    return count;
}

/// The offsets of the chords in the pass: at least relu(z) - a z at both ends of the bounds.
Outside aux_check_chords(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 100; ++trial) {
        const NeuralNetwork nn = aux_network(rnd, {3, 6, 2});
        const Tensor x = rnd.matrix(1, 3), rad = rnd.matrix(1, 3).abs();
        for (const bool outward : {true, false}) {
            const ZonoNet net = aux_net(nn, kInf, outward);
            const ZonoInput in = net.input_zonotope(x, rad);
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
            // the chords of all neurons
            const std::vector<std::vector<int64_t>> at{{0, 1, 2, 3, 4, 5}, {}};
            ZonoAffineRows rows;
            ZonoBackward opt;
            opt.affine_at = &at;
            opt.affine = &rows;
            priv_backward_lower(out, net, x.zeros_like({1, 0}), x, rad, rnd.matrix(1, 2), nullptr,
                                &opt);
            const Vec a = rows.slope[0].data(), o = rows.offset[0].data();
            const Vec l = out.layers[0].l.data(), u = out.layers[0].u.data();
            for (std::size_t j = 0; j < 6; ++j) {
                bool above = true;
                for (const double z : {l[j], u[j]}) {
                    Exact gap{{-std::max(z, 0.0)}};
                    gap.add(a[j], Exact{{z}});
                    gap.add(o[j]);
                    above = above && gap.sign() >= 0;
                }
                (outward ? count.on : count.off) += !above;
            }
        }
    }
    return count;
}

/// The exact inputs of the table's neurons (layer by layer: 1 at most 0, else -1) at the point z of
/// the input, which becomes the output.
Vec aux_sides(const NeuralNetwork &nn, const AffineTable &t, Point &z) {
    Vec sides;
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        z = exact_linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b, z);
        for (const int64_t j : t.pos[k]) {
            sides.push_back(z[std::size_t(j)].sign() > 0 ? -1.0 : 1.0);
        }
        for (Exact &v : z) {
            v = nn.pairs().activations[k] == Activation::relu && v.sign() < 0 ? Exact{} : v;
        }
    }
    return sides;
}

/// affine-bab at points of networks of one input: the exact value of the row is at least the root's
/// bound and that of the point's node, which is not empty. Large values cancel, which the forms
/// alone round: in the neurons' inputs, or (`output`) in the row.
Outside aux_check_affine(Random &rnd, bool output) {
    Outside count;
    int compared = 0;
    for (int trial = 0; trial < 150; ++trial) {
        const Tensor x = rnd.matrix(1, 1);
        const double small = std::ldexp(1.0, -int(rnd.rng.uniform(0.0, 49.0)));
        const Tensor rad = (x.abs() + 0x1p-20) * small;
        const NeuralNetwork any = aux_network(rnd, {1, 4, 3, 1});
        const NeuralNetwork nn =
            output ? aux_on_border(any, x.item(), 1) : aux_on_border(any, x.item(), 4, small);
        // every other row's offset is far above its value: the pass's own loss does not hide it
        const double far = trial % 2 == 0 ? 1.0 : rnd.rng.uniform(1e3, 1e4);
        const Tensor row = Tensor({{1.0}}),
                     offset = output ? nn.evaluate(x).reshape({1}) * far : Tensor({0.0});
        for (const bool outward : {true, false}) {
            const ZonoNet net = aux_net(nn, kInf, outward);
            const ZonoInput in = net.input_zonotope(x, rad);
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
            const AffineTable t = priv_affine_table(out, net, ZonoBounds{}, x, rad, {}, 1 << 30);
            if (!t.applicable || t.U == 0) {
                continue;
            }
            // the root's bound (no node: the margin is below every bound), the order of the splits
            std::map<std::string, double> stats;
            AffineBabOptions options;
            options.margin = -kInf;
            priv_affine_bab(t, out, net, ZonoBounds{}, row, offset, options, stats);
            std::vector<int64_t> order;
            priv_affine_node_bounds(t, out, net, ZonoBounds{}, row, offset, Tensor::ones({1, t.U}),
                                    0, &order);
            for (const double at : {-1.0, 0.0, 1.0}) {
                Point z(1);
                z[0].add(x.item());
                z[0].add(at * rad.item());
                const Vec sides = aux_sides(nn, t, z);
                // the node's bound where the call has the order of these sides (near ties may swap)
                const auto bound = [&](int64_t steps) {
                    for (int i = 0; i < 4; ++i) {
                        Vec sg;
                        for (const int64_t j : order) {
                            sg.push_back(sides[std::size_t(j)]);
                        }
                        // the bound counts if the call had the order of these sides
                        std::vector<int64_t> used;
                        const double low =
                            priv_affine_node_bounds(t, out, net, ZonoBounds{}, row, offset,
                                                    Tensor::from_data(sg, {1, t.U}), steps, &used)
                                .item();
                        if (used == order) {
                            ++compared;
                            return low;
                        }
                        order = used;
                    }
                    return -kInf;
                };
                // without steps, with steps, and the root's
                for (const double low : {bound(0), bound(6), stats["affine_bab_root_margin"]}) {
                    Exact gap = z[0];
                    gap.add(-offset.item());
                    gap.add(-std::clamp(low, -1e300, 1e300));
                    (outward ? count.on : count.off) += gap.sign() < 0;
                }
            }
        }
    }
    check(compared > 1000, "most of affine-bab's nodes are compared");
    return count;
}

/// Every bound of a layer's input and of the output is at least as wide with outward rounding.
void aux_check_wider(Random &rnd) {
    bool wider = true;
    for (int trial = 0; trial < 20; ++trial) {
        const NeuralNetwork nn = aux_network(rnd, {3, 6, 6, 2});
        const Tensor c = rnd.matrix(1, 3), r = rnd.matrix(1, 3).abs();
        std::vector<ZonoPropagation> runs;
        std::vector<Tensor> radius;
        for (const bool outward : {true, false}) {
            const ZonoNet net = aux_net(nn, kInf, outward);
            const ZonoInput in = net.input_zonotope(c, r);
            runs.push_back(net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true));
            const ZonoPropagation &out = runs.back();
            radius.push_back(out.G.abs().sum(1) + (out.dr.defined() ? out.dr : c.zeros_like({1})));
        }
        // the bounds of the layers' inputs, then the output's radius
        for (std::size_t k = 0; k < runs[0].layers.size(); ++k) {
            const ZonoLayerRecord &on = runs[0].layers[k], &off = runs[1].layers[k];
            wider =
                wider && on.l.less(off.l).min().item() > 0 && on.u.greater(off.u).min().item() > 0;
        }
        wider = wider && radius[0].greater(radius[1]).min().item() > 0;
    }
    check(wider, "every bound is wider with outward rounding");
}

/// The helper at the ends of its range.
void aux_check_helper() {
    const Tensor M({1.0, 0.0, kInf, std::nan(""), 1e308});
    const Vec e = priv_rounding(10, 10, M).data();
    check(e[0] >= 28 * 0x1p-53 && e[0] < 29 * 0x1p-53, "the error of 10 terms of size 1");
    check(e[1] == 40 * 0x1p-1022, "without a size what a flush to zero loses");
    check(e[2] == kInf && e[3] == kInf, "no bound where the size is not finite");
    check(e[4] > 0 && e[4] < kInf, "a bound for every finite size");
    // (k + 4) u <= 2^-10 up to k = 2^43 - 4
    const double most = 0x1p43 - 4;
    check(priv_rounding(most, 1, M).data()[0] < kInf, "the most terms");
    check(priv_rounding(most + 1, 1, M).data()[0] == kInf, "more terms: no bound");
    check(priv_rounding(std::nan(""), 1, M).data()[0] == kInf, "no number of terms: no bound");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_check_helper();
    Rng rng(4);
    Random rnd{rng};
    for (const bool wide : {false, true}) {
        rnd.wide = wide;
        const std::string at = wide ? " (sizes from 2^-20 to 2^20)" : "";
        // the steps, one by one
        const auto step = [&](const std::string &what, const Outside &count) {
            check(count.on == 0,
                  what + at + ": every point is inside, " + std::to_string(count.on) + " are not");
            check(count.off > 0, what + at + ": without outward rounding some are outside");
            printf("%s%s: %d outside without outward rounding\n", what.c_str(), at.c_str(),
                   count.off);
        };
        step("a linear layer", aux_check_linear(rnd));
        const std::vector<std::string> kinds{"matrix", "convolution", "transposed convolution"};
        for (int kind = 0; kind < 3; ++kind) {
            step("a graph, " + kinds[std::size_t(kind)], aux_check_graph(rnd, kind, false));
        }
        step("a graph, native convolution", aux_check_graph(rnd, 1, true));
        aux_check_pending(rnd);
        step("a ReLU network", aux_check_relu(rnd, false));
        // (a product's line is widened without outward rounding too: no point outside then)
        check(aux_check_relu(rnd, true).on == 0, "a network with a product: every point is inside");
        step("errors as generators", aux_check_slots(rnd));
        step("the interval of a layer's input", aux_check_interval(rnd));
        step("a ReLU's line", aux_check_line(rnd));
        step("a product's line", aux_check_product(rnd));
        step("the step of an activation", aux_check_activation(rnd, Activation::relu));
        step("the step of a product", aux_check_activation(rnd, Activation::product));
        step("the rows of the output", aux_check_rows(rnd));
        // the backward pass: each step's own share, the chords, then whole passes
        const std::vector<std::string> shares{"weights", "lines", "multipliers", "constants",
                                              "input interval"};
        for (std::size_t k = 0; k < shares.size(); ++k) {
            step("the backward pass's " + shares[k], aux_check_shares(rnd, int(k)));
        }
        step("the backward pass's product", aux_check_product_shares(rnd, false));
        step("the backward pass behind a product", aux_check_product_shares(rnd, true));
        step("the backward pass's chords", aux_check_chords(rnd));
        step("CROWN's backward pass", aux_check_backward(rnd, 0, false));
        step("CROWN's backward pass, a product", aux_check_backward(rnd, 0, true));
        step("a node's backward pass", aux_check_backward(rnd, 1, false));
        step("a node's backward pass, a product", aux_check_backward(rnd, 1, true));
        step("the optimized slopes", aux_check_backward(rnd, 2, false));
        step("the optimized slopes, a product", aux_check_backward(rnd, 2, true));
        step("affine-bab, large neurons", aux_check_affine(rnd, false));
        step("affine-bab, a large row", aux_check_affine(rnd, true));
        aux_check_wider(rnd);
    }
    return test::finish("outward rounding of the network's sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
