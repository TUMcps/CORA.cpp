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
        aux_check_wider(rnd);
    }
    return test::finish("outward rounding of the network's sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
