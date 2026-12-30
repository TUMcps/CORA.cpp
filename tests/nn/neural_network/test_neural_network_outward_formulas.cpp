// test_neural_network_outward_formulas - each bound of a step's rounding is its formula's value
//
// The functions of priv_outward.h and priv_outward_rows.h are called directly at random sizes, from
// the subnormal range to 2^400, and compared with the formulas of docs/nn_verification.md ("Outward
// rounding") in rational arithmetic: they agree to a relative 2^-44, so that no count of terms or
// operations is off by one. The helper also covers random sums of products, with or without fused
// multiply-adds and flushes to zero, whose exact value is known.

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA rounds to nearest and does not count the error
// PROPERTY: coracpp/neuralNetwork/outward_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "global/exact_rational.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_outward.h"
#include "nn/neural_network/private/priv_outward_rows.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "sets/con_zonotope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using Vec = std::vector<double>;
using Q = ExactRational;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// The formulas ------------------------------------------------------------------------------------

Q aux_q(double x) { return Q::from_double(x); }
Q aux_abs(double x) { return aux_q(std::abs(x)); }

/// e(k, M; N) = 2 (k + 4) u M + 4 N t.
Q aux_e(int64_t k, const Q &M, int64_t N) {
    return Q(2 * (k + 4)) * Q::pow2(-53) * M + Q(4 * N) * Q::pow2(-1022);
}

/// up(S) of a sum of k terms.
Q aux_up(int64_t k, const Q &S) { return S + aux_e(k, S, k); }

/// The sum of the magnitudes.
Q aux_norm(const Vec &v) {
    Q s(0);
    for (const double x : v) {
        s = s + aux_abs(x);
    }
    return s;
}

/// Whether the computed number is the formula's up to a relative 2^-44.
bool aux_near(double got, const Q &want) {
    if (!std::isfinite(got)) {
        return false;
    }
    const Q gap = aux_q(got) - want, room = want * Q::pow2(-44);
    return gap <= room && -gap <= room;
}

/// Every entry of a tensor against its formula.
bool aux_all_near(const Tensor &got, const std::vector<Q> &want) {
    const Vec g = got.data();
    bool near = g.size() == want.size();
    for (std::size_t i = 0; near && i < g.size(); ++i) {
        near = aux_near(g[i], want[i]);
    }
    return near;
}


// The random numbers ------------------------------------------------------------------------------

/// Random tensors of the size 2^exponent, the entries spread over 2^-8 to 1 of it.
struct Sizes {
    Rng &rng;

    int64_t between(int64_t lo, int64_t hi) {
        return std::min(hi, lo + int64_t(rng.uniform(0.0, double(hi - lo + 1))));
    }
    double number(int exponent) {
        const double sign = rng.uniform(-1.0, 1.0) > 0 ? 1.0 : -1.0;
        return std::ldexp(sign * rng.uniform(0.5, 1.0) * 0.7, exponent - int(between(0, 8)));
    }
    Tensor tensor(const std::vector<int64_t> &shape, int exponent) {
        int64_t count = 1;
        for (const int64_t n : shape) {
            count *= n;
        }
        Vec v(std::size_t(count), 0.0);
        for (double &x : v) {
            x = number(exponent);
        }
        return Tensor::from_data(v, shape);
    }
};

/// The exponents of the sizes: ordinary, large, near the least normal number and below it.
const std::vector<int> kExponents{0, 20, 400, -300, -960, -1010, -1021, -1040};


// The helper --------------------------------------------------------------------------------------

/// The formula at any number of terms and operations, and the sum that is rounded up.
void aux_check_helper(Sizes &s) {
    bool formula = true, up = true;
    for (const int at : kExponents) {
        for (int trial = 0; trial < 100; ++trial) {
            const int64_t k = s.between(0, trial % 2 == 0 ? 20 : 1000000), N = s.between(1, 50);
            const Tensor M = s.tensor({3}, at).abs();
            // e, entry by entry
            const Tensor e = priv_rounding(double(k), double(N), M);
            std::vector<Q> want;
            for (const double m : M.data()) {
                want.push_back(aux_e(k, aux_q(m), N));
            }
            formula = formula && aux_all_near(e, want);
            // S + e(k, S; k), bit by bit
            up = up && priv_rounded_up(double(k), M).data() ==
                           (M + priv_rounding(double(k), double(k), M)).data();
        }
    }
    check(formula, "the helper's formula");
    check(up, "a sum rounded up");
    // no bound where the size is not finite, or for too many terms
    const Vec none = priv_rounding(3.0, 3.0, Tensor({kInf, std::nan("")})).data();
    check(none == Vec{kInf, kInf}, "no bound without a finite size");
    check(priv_rounding(0x1p43 - 3, 1.0, Tensor({1.0})).item() == kInf, "nor for more terms");
}

/// How a kernel rounds: with fused multiply-adds, with flushes to zero.
struct Kernel {
    bool fused, flushes;

    double keep(double x) const { return flushes && std::abs(x) < 0x1p-1022 ? 0.0 : x; }

    /// The sum of the products a_i b_i in the order given.
    double sum(const Vec &a, const Vec &b) const {
        double y = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            y = fused ? keep(std::fma(a[i], b[i], y)) : keep(y + keep(a[i] * b[i]));
        }
        return y;
    }
};

/// The magnitudes.
Vec aux_magnitudes(Vec v) {
    for (double &x : v) {
        x = std::abs(x);
    }
    return v;
}

/// The computed sum of products -+ e encloses the exact one.
void aux_check_sums(Sizes &s) {
    int outside = 0, without = 0;
    for (const int at : kExponents) {
        for (int trial = 0; trial < 200; ++trial) {
            const Kernel kernel{trial % 2 == 0, trial % 4 < 2};
            const int64_t k = s.between(1, 30);
            const int half = at / 2;
            const Vec a = s.tensor({k}, half).data(), b = s.tensor({k}, at - half).data();
            // the exact sum, the computed one and its error's bound
            Q exact(0);
            for (std::size_t i = 0; i < a.size(); ++i) {
                exact = exact + aux_q(a[i]) * aux_q(b[i]);
            }
            const double y = kernel.sum(a, b);
            const Tensor M({kernel.sum(aux_magnitudes(a), aux_magnitudes(b))});
            const double e = priv_rounding(double(k), double(k), M).item();
            // the ends as computed
            outside += aux_q(kernel.keep(y + e)) < exact || exact < aux_q(kernel.keep(y - e));
            without += aux_q(y) != exact;
        }
    }
    check(outside == 0, "the helper covers sums of products, not " + std::to_string(outside));
    check(without > 0, "which are not exact");
}


// The set and its rows ----------------------------------------------------------------------------

/// The sizes |c| + sum |G_i| + dr + more of each entry of the set.
std::vector<Q> aux_sizes(const Tensor &c, const Tensor &G, const Vec &dr, const Vec &more) {
    const Vec cv = c.data(), g = G.data();
    std::vector<Q> M;
    for (std::size_t j = 0; j < cv.size(); ++j) {
        Q m = aux_abs(cv[j]);
        for (std::size_t i = j; i < g.size(); i += cv.size()) {
            m = m + aux_abs(g[i]);
        }
        m = dr.empty() ? m : m + aux_q(dr[j]);
        M.push_back(more.empty() ? m : m + aux_q(more[j]));
    }
    return M;
}

/// The product |A| m of a matrix (rows, n) with sizes, plus |b|.
std::vector<Q> aux_through(const Tensor &A, const std::vector<Q> &m, const Vec &b) {
    const Vec a = A.data();
    std::vector<Q> y;
    for (std::size_t i = 0; i < b.size(); ++i) {
        Q s = aux_abs(b[i]);
        for (std::size_t j = 0; j < m.size(); ++j) {
            s = s + aux_abs(a[i * m.size() + j]) * m[j];
        }
        y.push_back(s);
    }
    return y;
}

/// Applies f to every entry.
template <class F>
std::vector<Q> aux_map(std::vector<Q> v, const F &f) {
    for (Q &x : v) {
        x = f(x);
    }
    return v;
}

/// The size and the interval of a set, and the rows on it.
void aux_check_set(Sizes &s, int at) {
    const int64_t r = s.between(1, 6), n = 4;
    const Tensor c = s.tensor({1, n}, at), G = s.tensor({1, r, n}, at),
                 dr = s.tensor({1, n}, at).abs(), more = s.tensor({1, n}, at).abs();
    const Vec d = dr.data();
    const auto up = [&](const Q &x) { return aux_up(r + 3, x); };
    // m, with and without the radii
    check(aux_all_near(priv_set_size(c, G, dr), aux_map(aux_sizes(c, G, d, {}), up)) &&
              aux_all_near(priv_set_size(c, G, Tensor()), aux_map(aux_sizes(c, G, {}, {}), up)),
          "the size of a set");
    check(aux_all_near(priv_set_size(c, G, dr, more), aux_map(aux_sizes(c, G, d, more.data()), up)),
          "with a radius on top");
    // the interval
    const auto ends = [&](const Q &x) { return aux_e(r + 3, x, r + 3); };
    const Tensor e = priv_interval_rounding(c, G, dr);
    check(aux_all_near(e, aux_map(aux_sizes(c, G, d, {}), ends)), "the interval of a set");
    const Tensor radius = G.abs().sum(1) + dr;
    const auto [lo, hi] = priv_set_interval(c, G, dr, true);
    check(lo.data() == (c - radius - e).data() && hi.data() == (c + radius + e).data(), "its ends");
    // the rows A y - b, the entries of A of size 1
    const Tensor A = s.tensor({3, n}, 0), b = s.tensor({3}, at);
    const std::vector<Q> M = aux_through(A, aux_map(aux_sizes(c, G, d, {}), up), b.data());
    check(
        aux_all_near(priv_output_rounding(c, G, dr, A.abs().matrix_transpose(), b),
                     aux_map(M, [&](const Q &x) { return aux_e(n + r + 4, x, n * (r + 2) + 2); })),
        "the rows of the output");
}

/// The ends of a ReLU's line, the line applied, and a subtraction.
void aux_check_lines(Sizes &s, int at) {
    const int64_t r = s.between(1, 6), n = 4;
    const Tensor a = s.tensor({1, n}, 0), l = s.tensor({1, n}, at).abs().negative(),
                 u = s.tensor({1, n}, at).abs();
    // e(8, (1 + |a|) max(|l|, |u|); 8) of a crossing neuron
    std::vector<Q> ends;
    for (std::size_t j = 0; j < 4; ++j) {
        const double most = std::max(-l.data()[j], u.data()[j]);
        ends.push_back(aux_e(8, (Q(1) + aux_abs(a.data()[j])) * aux_q(most), 8));
    }
    check(aux_all_near(priv_relu_ends_rounding(a, l, u), ends), "the ends of a ReLU's line");
    check(priv_relu_ends_rounding(a, u, u * 2.0).max().item() == 0, "a stable neuron has none");
    // on the line's radius
    const PrivLine line{a, s.tensor({1, n}, at), l.zeros_like()};
    check(aux_all_near(priv_rounded_relu_line(line, l, u).radius, ends), "the line's radius");
    // the image of a set by the lines, a product's over both operands
    const Tensor c = s.tensor({1, n}, at), G = s.tensor({1, r, n}, at);
    const PrivLine on{a, line.offset, u};
    const std::vector<Q> m =
        aux_map(aux_sizes(c, G, u.data(), {}), [&](const Q &x) { return aux_up(r + 3, x); });
    for (const Activation act : {Activation::relu, Activation::product}) {
        std::vector<Q> want;
        for (std::size_t j = 0; j < 4; ++j) {
            Q M = aux_abs(on.offset.data()[j]) + aux_q(u.data()[j]);
            if (act == Activation::relu || j < 2) {
                M = M + aux_abs(a.data()[j]) * m[j];
            }
            if (act == Activation::product && j < 2) {
                M = M + aux_abs(a.data()[j + 2]) * m[j + 2];
            }
            want.push_back(aux_e(r + 6, M, 3 * r + 6));
        }
        check(aux_all_near(priv_activation_rounding(act, on, c, G, u), want), "a line applied");
    }
    // v - b
    const Tensor lower = priv_lower_minus(c, l, true);
    check(lower.data() == ((c - l) - priv_rounding(2.0, 2.0, c.abs() + l.abs())).data() &&
              priv_lower_minus(c, l, false).data() == (c - l).data(),
          "a lower bound less a number");
}


// The network -------------------------------------------------------------------------------------

/// A network 3 -> 4 (ReLU) -> 4 (product) -> 2, its weights of size 1 and its biases of 2^at.
NeuralNetwork aux_network(Sizes &s, int at) {
    std::vector<Layer> layers;
    layers.reserve(3);
    for (const auto &[m, n] : std::vector<std::pair<int64_t, int64_t>>{{4, 3}, {4, 4}, {2, 4}}) {
        layers.emplace_back(s.tensor({m, n}, 0), s.tensor({m}, at));
    }
    return {cora::nn::detail::Pairs{},
            layers,
            {Activation::relu, Activation::product, Activation::identity}};
}

/// The larger magnitudes of the bounds.
std::vector<Q> aux_reach(const std::pair<Tensor, Tensor> &bounds) {
    std::vector<Q> m;
    for (std::size_t j = 0; j < 4; ++j) {
        const double l = bounds.first.data()[j], u = bounds.second.data()[j];
        m.push_back(aux_q(std::max(std::abs(l), std::abs(u))));
    }
    return m;
}

/// A step's share: |lam| e plus what the products lose by flushes to zero at the sizes m.
Q aux_share(const Tensor &lam, const std::vector<Q> &e, int64_t n, const std::vector<Q> &m) {
    Q sum(lam.numel());
    for (const Q &x : m) {
        sum = sum + x;
    }
    return aux_through(lam, e, {0.0})[0] + Q(4 * n) * Q::pow2(-1022) * sum;
}

/// A linear layer, and a backward pass over all steps.
void aux_check_network(Sizes &s, int at) {
    const NeuralNetwork nn = aux_network(s, at);
    const ZonoNet net(nn, kInf, kInf, "singh", "length");
    const auto &layers = nn.pairs().layers;
    // the first layer: 3 inputs and the bias on r rows
    const int64_t r = s.between(1, 9);
    const Tensor size = s.tensor({1, 3}, at).abs();
    std::vector<Q> m0;
    for (const double x : size.data()) {
        m0.push_back(aux_q(x));
    }
    const std::vector<Q> M = aux_through(layers[0].W, m0, layers[0].b.data());
    check(aux_all_near(priv_linear_rounding(net, 0, {size}, r),
                       aux_map(M, [&](const Q &x) { return aux_e(r + 8, x, 4 * (r + 2)); })),
          "a linear layer");
    // the pass: the input and the bounds of the two activations' inputs
    const Tensor x = s.tensor({1, 3}, at), rad = s.tensor({1, 3}, at).abs();
    std::vector<std::pair<Tensor, Tensor>> bounds(3);
    for (std::size_t k = 0; k < 2; ++k) {
        bounds[k] = {s.tensor({1, 4}, at), s.tensor({1, 4}, at)};
    }
    PrivBackwardRounding pass(net, 3, x, rad, bounds);
    // the sizes of the input, and of what each activation reads
    std::vector<Q> reach;
    reach.reserve(3);
    for (std::size_t j = 0; j < 3; ++j) {
        reach.push_back(aux_abs(x.data()[j]) + aux_q(rad.data()[j]));
    }
    const std::vector<Q> first = aux_reach(bounds[0]), second = aux_reach(bounds[1]);
    const std::vector<Q> product{aux_up(1, second[0] * second[2]), aux_up(1, second[1] * second[3]),
                                 Q(0), Q(0)};
    Q lost(0);
    // a linear layer of n outputs in a net of 3 layers: e(n + 3 + 4, |W| m + |b|; n + 3)
    const auto linear = [&](std::size_t k, int64_t n, const std::vector<Q> &m) {
        const Tensor lam = s.tensor({1, 1, n}, 0);
        pass.linear(k, lam);
        const std::vector<Q> e = aux_map(aux_through(layers[k].W, m, layers[k].b.data()),
                                         [&](const Q &v) { return aux_e(n + 7, v, n + 3); });
        lost = lost + aux_share(lam, e, n + 3, m);
    };
    // the lines of slopes a and offsets o, with a split's multipliers
    const auto lines = [&](std::size_t k, const std::vector<Q> &m) {
        const Tensor lam = s.tensor({1, 1, 4}, 0), a = s.tensor({1, 4}, 0),
                     o = s.tensor({1, 4}, at), beta = s.tensor({1, 1, 4}, 0);
        pass.activation(k, lam, a, o, beta);
        std::vector<Q> e;
        for (std::size_t j = 0; j < 4; ++j) {
            Q size_j = aux_abs(o.data()[j]);
            if (k == 0 || j < 2) {
                size_j = size_j + aux_abs(a.data()[j]) * m[j];
            }
            if (k == 1 && j < 2) {
                size_j = size_j + aux_abs(a.data()[j + 2]) * m[j + 2];
            }
            e.push_back(aux_e(10, size_j, 4));
        }
        const auto split = [](const Q &v) { return aux_e(10, v, 4); };
        lost = lost + aux_share(lam, e, 8, m) + aux_share(beta, aux_map(m, split), 1, m);
    };
    // from the output to the input
    linear(2, 2, product);
    lines(1, second);
    linear(1, 4, first);
    lines(0, first);
    linear(0, 4, aux_map(reach, [](const Q &v) { return aux_up(2, v); }));
    // two constants, and the input interval: 2 n0 + 4 terms, 14 for the shares and the constants 2
    const Tensor c1 = s.tensor({1, 1}, at), c2 = s.tensor({1, 1}, at),
                 lam0 = s.tensor({1, 1, 3}, 0);
    pass.constant(c1);
    pass.constant(c2);
    const Q sum = aux_through(lam0, reach, {0.0})[0] + aux_abs(c1.item()) + aux_abs(c2.item());
    lost = lost + aux_e(6 + 16 + 4, sum, 6 + 16);
    check(aux_near(pass.lost(lam0).item(), aux_up(4 + 3 + 16 + 8, lost)), "a backward pass");
}


// The constraints ---------------------------------------------------------------------------------

/// The errors of intervals and of rows, seen beside a radius or an offset 2^-52 of the sizes.
void aux_check_intervals(Sizes &s, int at) {
    // (above 0: a point has no radius)
    const auto small = [&] { return s.tensor({1, 1}, at - 52).abs() + 0x1p-1074; };
    const auto size = [&] { return s.tensor({1, 1}, at); };
    // an interval of a few units in the last place
    const Tensor lo = size(), hi = lo + small() * 16.0;
    if (hi.item() > lo.item()) {
        const Q wide = (aux_q(hi.item()) - aux_q(lo.item())) / Q(2);
        check(aux_near(priv_center_radius(lo, hi, true).second.item(),
                       wide + aux_e(2, aux_abs(lo.item()) + aux_abs(hi.item()), 3)),
              "the radius of an interval");
    }
    // its pieces
    const Tensor x = size(), r = small();
    check(
        aux_near(priv_pieces(x, r, 4, true).second.item(),
                 aux_q(r.item()) / Q(4) + aux_e(6, aux_abs(x.item()) + Q(2) * aux_q(r.item()), 6)),
        "the radius of a piece");
    // of a wide interval too, bit by bit
    const Tensor wide = x.abs() * 2.0;
    check(priv_pieces(x, wide, 4, true).second.item() ==
              (wide / 4.0 + priv_rounding(6.0, 6.0, x.abs() + wide * 2.0)).item(),
          "the radius of a wide piece");
    // the unsafe rows
    const Tensor d = small();
    const double margin = std::abs(size().item());
    check(aux_near(priv_raised_offsets(d, margin).item(),
                   aux_q(d.item()) + aux_e(3, aux_q(d.item()) + aux_q(margin), 3)),
          "an offset with a margin");
    // a remembered split of two offsets
    const Tensor offsets = s.tensor({1, 1, 2}, at);
    const double most = std::max(std::abs(offsets.data()[0]), std::abs(offsets.data()[1]));
    check(aux_near(priv_raised_split(d, offsets).item(),
                   aux_q(d.item()) + aux_e(3, aux_q(most) + aux_q(d.item()), 3)),
          "a split's rows");
    check(priv_raised_split(d.zeros_like(), offsets).item() == 0, "none that is not remembered");
    // the rows of a ReLU
    const Tensor sizes = size().abs();
    check(aux_near(priv_raised_relu(d, sizes, 7).item(),
                   aux_q(d.item()) + aux_e(13, aux_q(sizes.item()), 20)),
          "a ReLU's rows");
}

/// The bound of a factor, and the set and its rows on new factors.
void aux_check_factors(Sizes &s, int at) {
    // one entry 2^at in a row of 5 factors: the bound is the raised offset over it
    const double entry = std::ldexp(1.0, at);
    const Tensor A = Tensor::from_data({0.0, entry, 0.0, 0.0, 0.0}, {1, 1, 5}),
                 b = s.tensor({1, 1}, at - 52).abs();
    const Q raised = aux_q(b.item()) + aux_e(13, aux_q(b.item()) + aux_q(entry), 28);
    // (below the least normal number the raise is larger than the entry: no bound)
    if (at >= -960) {
        const Tensor hi = priv_factor_bounds(A, b, 1, sets::FmOrder::cora, true).second;
        check(aux_near(hi.data()[1], raised / aux_q(entry)), "the bound of a factor");
    }
    // rows of small integers: d - C bc = 0 without rounding, over 2 factors of the set and 2 more
    const Tensor bc({{0.5, -0.25, 0.5, 0.25}}), br({{0.5, 0.25, 0.125, 0.5}});
    const Tensor C = Tensor::from_data({3.0, -2.0, 5.0, 4.0}, {1, 1, 4}) * entry,
                 d = Tensor({{5.5}}) * entry;
    const Tensor c = s.tensor({1, 3}, at), G = s.tensor({1, 2, 3}, at),
                 dr = s.tensor({1, 3}, at - 52).abs();
    const PrivRefined to = priv_rescaled({c, G, dr, C, d}, bc, br, true);
    // |d| + |C| (|bc| + br) = 5.5 + 3 + 1 + 3.125 + 3, and the other factors' share 0.625 + 2
    const Q M = aux_q(15.625) * aux_q(entry), share = aux_q(2.625) * aux_q(entry);
    check(aux_near(to.d.item(), share + aux_e(12, M, 12)), "the rows on new factors");
    // without that share the error alone is left: 2 - 2 at the sizes 2 + 3 + 1
    const Tensor C0 = Tensor::from_data({3.0, -2.0, 0.0, 0.0}, {1, 1, 4}) * entry;
    const PrivRefined own = priv_rescaled({c, G, dr, C0, Tensor({{2.0}}) * entry}, bc, br, true);
    check(aux_near(own.d.item(), aux_e(12, aux_q(6.0) * aux_q(entry), 12)), "their error alone");
    // the set: e(2 + 4, |c| + |G| (|bc| + br) + dr; 4)
    std::vector<Q> want;
    for (std::size_t j = 0; j < 3; ++j) {
        const Q rad = aux_q(dr.data()[j]);
        const Q size = aux_abs(c.data()[j]) + aux_abs(G.data()[j]) +
                       aux_abs(G.data()[3 + j]) * aux_q(0.5) + rad;
        want.push_back(rad + aux_e(6, size, 4));
    }
    check(aux_all_near(to.dr, want), "the set on new factors");
}

/// The sizes of the neurons' rows and what a bound at their multipliers rounds.
void aux_check_multipliers(Sizes &s, int at) {
    const int64_t U = 3, q = s.between(1, 6);
    const auto column = [&] { return s.tensor({U}, at); };
    PrivSplitTable t;
    t.rows = s.tensor({U, q}, at);
    t.rows_out = s.tensor({U, q}, at);
    t.c = column();
    t.c_out = column();
    t.dr = column().abs();
    t.dr_out = column().abs();
    t.l = column().abs().negative();
    t.u = column().abs();
    // (1 + slope) (|G_in| + |c| + dr + max(|l|, |h|)) + |G_out| + |c_out| + dr_out
    const Vec slope = priv_chord_slopes(t.l, t.u).data();
    const auto row = [&](const Tensor &rows, std::size_t j) {
        const Vec v = rows.data();
        const auto begin = v.begin() + std::ptrdiff_t(j) * q;
        return aux_norm(Vec(begin, begin + q));
    };
    std::vector<Q> sizes;
    for (std::size_t j = 0; j < 3; ++j) {
        const double most = std::max(-t.l.data()[j], t.u.data()[j]);
        const Q in = row(t.rows, j) + aux_abs(t.c.data()[j]) + aux_q(t.dr.data()[j]) + aux_q(most);
        sizes.push_back((Q(1) + aux_q(slope[j])) * in + row(t.rows_out, j) +
                        aux_abs(t.c_out.data()[j]) + aux_q(t.dr_out.data()[j]));
    }
    // (their products are exact above the subnormal range alone; e covers what is lost)
    const Tensor size = priv_split_sizes(t);
    if (at >= -960) {
        check(aux_all_near(size, sizes), "the sizes of the neurons' rows");
    }
    // e(q + 9 + 24, |base| + |w| + v s; (q + 1) (9 + 4)), and the flushes times the multipliers
    const Tensor w = s.tensor({1, q}, at), base = s.tensor({1}, at),
                 mu = s.tensor({1, 1, 3 * U}, 0).abs();
    Q M = aux_norm(w.data()), sum(0);
    for (std::size_t i = 0; i < 9; ++i) {
        M = M + aux_q(mu.data()[i]) * aux_q(size.data()[i % 3]);
        sum = sum + aux_q(mu.data()[i]);
    }
    const auto lost = [&](const Q &all) {
        return aux_up(13, aux_e(q + 51, all, (q + 1) * 31) + sum * aux_e(0, Q(0), 3 * q + 16));
    };
    check(aux_near(priv_dual_rounding(w, base, size, mu).item(), lost(M + aux_abs(base.item()))) &&
              aux_near(priv_dual_rounding(w, Tensor(), size, mu).item(), lost(M)),
          "a bound at multipliers");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    Sizes s{rng};
    aux_check_helper(s);
    aux_check_sums(s);
    // each function at every size
    for (const int at : kExponents) {
        for (int trial = 0; trial < 20; ++trial) {
            aux_check_set(s, at);
            aux_check_lines(s, at);
            aux_check_network(s, at);
            // the constraints
            aux_check_intervals(s, at);
            aux_check_factors(s, at);
            aux_check_multipliers(s, at);
        }
    }
    return test::finish("the formulas of outward rounding");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
