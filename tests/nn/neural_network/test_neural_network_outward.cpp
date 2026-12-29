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
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
using Vec = std::vector<double>;


// Exact numbers -----------------------------------------------------------------------------------

/// A real number as a sum of doubles that do not overlap, the least first (Shewchuk's expansions):
/// sums and products without rounding while nothing leaves the float range.
struct Exact {
    Vec parts;

    /// Adds a double.
    void add(double x) {
        Vec out;
        for (const double p : parts) {
            const double s = x + p, t = s - x;
            const double rest = (x - (s - t)) + (p - t);
            if (rest != 0) {
                out.push_back(rest);
            }
            x = s;
        }
        if (x != 0) {
            out.push_back(x);
        }
        parts = out;
    }

    /// Adds a times the number z.
    void add(double a, const Exact &z) {
        for (const double p : z.parts) {
            const double m = a * p;
            add(std::fma(a, p, -m));
            add(m);
        }
    }

    /// The sign: that of the largest part (0 for a part of 0 alone).
    double sign() const { return parts.empty() ? 0 : parts.back(); }
};

/// The points of a set are exact vectors.
using Point = std::vector<Exact>;

/// The rows W z + b.
Point aux_linear(const Tensor &W, const Tensor &b, const Point &z) {
    const Vec w = W.data(), offset = b.data();
    Point y(offset.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
        y[i].add(offset[i]);
        for (std::size_t j = 0; j < z.size(); ++j) {
            y[i].add(w[i * z.size() + j], z[j]);
        }
    }
    return y;
}

/// The point c + sum_i beta_i G_i + side dr of the set (side per entry; undefined dr: none).
Point aux_point(const Tensor &c, const Tensor &G, const Tensor &dr, const Vec &beta,
                const Vec &side) {
    const Vec cv = c.data(), g = G.data(), d = dr.defined() ? dr.data() : Vec(cv.size(), 0.0);
    Point z(cv.size());
    for (std::size_t j = 0; j < z.size(); ++j) {
        z[j].add(cv[j]);
        for (std::size_t i = 0; i < beta.size(); ++i) {
            z[j].add(beta[i], Exact{{g[i * z.size() + j]}});
        }
        z[j].add(side[j], Exact{{d[j]}});
    }
    return z;
}

/// Whether z - c - sum_i beta_i G_i is within dr in every entry.
bool aux_inside(const Point &z, const Tensor &c, const Tensor &G, const Tensor &dr,
                const Vec &beta) {
    const Point at = aux_point(c, G, dr, beta, Vec(z.size(), 0.0));
    const Vec d = dr.defined() ? dr.data() : Vec(z.size(), 0.0);
    for (std::size_t j = 0; j < z.size(); ++j) {
        for (const double sign : {1.0, -1.0}) {
            // sign (z - at) - dr <= 0
            Exact gap;
            gap.add(sign, z[j]);
            gap.add(-sign, at[j]);
            gap.add(-d[j]);
            if (gap.sign() > 0) {
                return false;
            }
        }
    }
    return true;
}


// The networks ------------------------------------------------------------------------------------

/// Random numbers; `wide`: of sizes 2^-20 to 2^20, so that sums cancel.
struct Random {
    Rng rng = Rng(4);
    bool wide = false;

    double number() {
        const double x = rng.uniform(-1.0, 1.0);
        return wide ? std::ldexp(x, int(std::floor(rng.uniform(-20.0, 21.0)))) : x;
    }
    Tensor matrix(int64_t m, int64_t n) {
        Vec v(std::size_t(m * n));
        for (double &x : v) {
            x = number();
        }
        return Tensor::from_data(v, {m, n});
    }
    /// n signs.
    Vec corner(std::size_t n) {
        Vec v(n);
        for (double &x : v) {
            x = rng.uniform(-1.0, 1.0) > 0 ? 1.0 : -1.0;
        }
        return v;
    }
};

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

/// The net with `slots` errors as generators per layer.
ZonoNet aux_net(const NeuralNetwork &nn, double slots, bool outward) {
    ZonoNet net(nn, kInf, slots, "singh", "length");
    net.outward = outward;
    return net;
}


// The checks --------------------------------------------------------------------------------------

/// How many of the points lie outside, with outward rounding and without.
struct Outside {
    int on = 0, off = 0;
};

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
                const Point z = aux_point(c, G, dr, beta, rnd.corner(5));
                const Point y = aux_linear(nn.pairs().layers[0].W, nn.pairs().layers[0].b, z);
                (outward ? count.on : count.off) += !aux_inside(y, out.c, out.G, out.dr, beta);
            }
        }
    }
    return count;
}

/// ReLU networks without error slots: every factor of the output set is one of the input's.
Outside aux_check_relu(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 60; ++trial) {
        const NeuralNetwork nn = aux_network(rnd, {3, 6, 6, 2});
        const Tensor c = rnd.matrix(1, 3), r = rnd.matrix(1, 3).abs() * 0x1p-30;
        for (const bool outward : {true, false}) {
            const ZonoNet net = aux_net(nn, 0, outward);
            const ZonoInput in = net.input_zonotope(c, r);
            const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, false);
            for (int i = 0; i < 8; ++i) {
                const Vec beta = rnd.corner(3);
                Point z = aux_point(in.c, in.G, in.dr, beta, Vec(3, 0.0));
                // the exact output
                for (std::size_t k = 0; k < 3; ++k) {
                    z = aux_linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b, z);
                    for (Exact &x : z) {
                        x = k < 2 && x.sign() < 0 ? Exact{} : x;
                    }
                }
                (outward ? count.on : count.off) += !aux_inside(z, out.c, out.G, out.dr, beta);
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
                const Point z = aux_point(rec.c_out, rec.G_out, rec.dr_out, beta, rnd.corner(6));
                const Point y = aux_linear(nn.pairs().layers[1].W, nn.pairs().layers[1].b, z);
                (outward ? count.on : count.off) += !aux_inside(y, out.c, out.G, out.dr, beta);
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
        const Point y = aux_point(c, G, dr, beta, side);
        for (const bool outward : {true, false}) {
            // the value less the bound is at least 0
            Exact gap = aux_linear(A, b.negative(), y)[0];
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
        const Tensor s = G.abs().sum(1), e = priv_interval_rounding(c, G, dr);
        const Vec l = (c - s - dr).data(), u = (c + s + dr).data(), ev = e.data();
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
                above.add(-(outward ? u[j] + ev[j] : u[j]));
                below.add(-cv[j]);
                below.add(outward ? l[j] - ev[j] : l[j]);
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

/// The step of an activation: a z + o +- d of the points z of a stored set, in the stored image.
Outside aux_check_activation(Random &rnd) {
    Outside count;
    for (int trial = 0; trial < 200; ++trial) {
        const Tensor c = rnd.matrix(1, 4), G = rnd.matrix(3, 4).expand_dims(0),
                     dr = rnd.matrix(1, 4).abs();
        const PrivLine line{rnd.matrix(1, 4).abs(), rnd.matrix(1, 4), rnd.matrix(1, 4).abs()};
        const Tensor e = priv_activation_rounding(line, c, G, dr);
        // the image as forward computes it, the error in the radius
        const Tensor lo = line.offset - line.radius, hi = line.offset + line.radius;
        const Tensor middle = (lo + hi) * 0.5, reach = (hi - middle).maximum(middle - lo);
        const Tensor to = line.slope.multiply(c) + 0.0 + middle;
        const Tensor image = line.slope.expand_dims(1).multiply(G);
        const Tensor radius = line.slope.multiply(dr) + reach;
        const Vec beta = rnd.corner(3), side = rnd.corner(4);
        const Point z = aux_point(c, G, dr, beta, side);
        const Vec a = line.slope.data(), o = line.offset.data(), d = line.radius.data();
        Point y(4);
        for (std::size_t j = 0; j < 4; ++j) {
            y[j].add(a[j], z[j]);
            y[j].add(o[j]);
            y[j].add(side[j] * d[j]);
        }
        count.on += !aux_inside(y, to, image, radius + e, beta);
        count.off += !aux_inside(y, to, image, radius, beta);
    }
    return count;
}

/// The exact output of the network at x, and whether its ReLUs' inputs keep the signs (-1: at
/// least 0, 1: at most 0).
bool aux_output(const NeuralNetwork &nn, Point &z, const std::vector<Tensor> &signs) {
    bool kept = true;
    const std::size_t L = nn.pairs().layers.size();
    for (std::size_t k = 0; k < L; ++k) {
        z = aux_linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b, z);
        for (std::size_t j = 0; j < z.size() && k + 1 < L; ++j) {
            kept = kept && (signs.empty() || signs[k].data()[j] * z[j].sign() <= 0);
            z[j] = z[j].sign() < 0 ? Exact{} : z[j];
        }
    }
    return kept;
}

/// The network of one input with the first two neurons zero at x, up to the rounding.
NeuralNetwork aux_on_border(const NeuralNetwork &nn, double x) {
    std::vector<Layer> layers = nn.pairs().layers;
    const Tensor &W = layers[0].W;
    Vec b = layers[0].b.data();
    b[0] = -W.data()[0] * x;
    b[1] = -W.data()[1] * x;
    layers[0] = {W, Tensor::from_data(b, {4})};
    return {cora::nn::detail::Pairs{}, layers, nn.pairs().activations};
}

/// The backward passes on networks of one input: their bounds of random rows are at most the exact
/// values at both ends of the interval, where a chord is tight. `mode` 0: CROWN, 1: a node of
/// splits with multipliers (at the ends on its sides), 2: the optimized slopes.
Outside aux_check_backward(Random &rnd, int mode) {
    Outside count;
    for (int trial = 0; trial < 150; ++trial) {
        NeuralNetwork nn = aux_network(rnd, {1, 4, 4, 2});
        const Tensor x = rnd.matrix(1, 1), rad = rnd.matrix(1, 1).abs() * (trial % 2 ? 1.0 : 1e-6);
        const Tensor rows = rnd.matrix(3, 2);
        // a node: two neurons that cross zero at the interval's end are split there (no slack)
        std::vector<Tensor> signs, beta;
        if (mode == 1) {
            nn = aux_on_border(nn, x.item() + rad.item());
            Point end(1);
            end[0].add(x.item());
            end[0].add(rad.item());
            const Point z = aux_linear(nn.pairs().layers[0].W, nn.pairs().layers[0].b, end);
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
                const Point value = aux_linear(rows, rows.zeros_like({3}), y);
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
            exact = aux_linear(L.squeeze(1), Tensor({0.0}), aux_linear(layer.W, layer.b, z))[0];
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
    Random rnd;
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
        step("a ReLU network", aux_check_relu(rnd));
        step("errors as generators", aux_check_slots(rnd));
        step("the interval of a layer's input", aux_check_interval(rnd));
        step("a ReLU's line", aux_check_line(rnd));
        step("the step of an activation", aux_check_activation(rnd));
        step("the rows of the output", aux_check_rows(rnd));
        // the backward pass: each step's own share, the chords, then whole passes
        const std::vector<std::string> shares{"weights", "lines", "multipliers", "constants",
                                              "input interval"};
        for (std::size_t k = 0; k < shares.size(); ++k) {
            step("the backward pass's " + shares[k], aux_check_shares(rnd, int(k)));
        }
        step("the backward pass's chords", aux_check_chords(rnd));
        step("CROWN's backward pass", aux_check_backward(rnd, 0));
        step("a node's backward pass", aux_check_backward(rnd, 1));
        step("the optimized slopes", aux_check_backward(rnd, 2));
        aux_check_wider(rnd);
    }
    return test::finish("outward rounding of the network's sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
