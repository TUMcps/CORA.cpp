// test_neural_network_outward_rows - with outward rounding no step of the constraints loses a point
//
// The refinement of zonotack bounds the factors of a set by rows and rescales the set. In exact
// arithmetic: intervals and their pieces cover what they stand for, the rows hold at every point at
// which they hold before the step, the bounds of the factors contain every such point, the rescaled
// set contains the points, and no set that reaches the side it holds is empty. Without outward
// rounding some of the same points are lost. Points (intervals without a radius) stay points.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA rounds to nearest and does not count the error
// PROPERTY: coracpp/neuralNetwork/outward_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "exact_points.h"
#include "nn/neural_network/private/priv_outward_rows.h"
#include "nn/neural_network/private/priv_refine_steps.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "sets/con_zonotope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::Exact;
using test::exact_inside;
using test::exact_point;
using test::Outside;
using test::Point;
using test::Random;
using test::Vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The exact sum of the numbers.
Exact aux_sum(const Vec &numbers) {
    Exact s;
    for (const double x : numbers) {
        s.add(x);
    }
    return s;
}

/// The least double that is at least s.
double aux_above(const Exact &s) {
    const double top = s.sign();
    Exact rest = s;
    rest.add(-top);
    return rest.sign() > 0 ? std::nextafter(top, kInf) : top;
}

/// The signs of the numbers, times `side`.
Vec aux_signs(const Vec &v, double side) {
    Vec s(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        s[i] = v[i] > 0 ? side : -side;
    }
    return s;
}


// The intervals -----------------------------------------------------------------------------------

/// The center and the radius reach both ends of the interval.
bool aux_center(Random &rnd, bool outward) {
    const Tensor lo = rnd.matrix(1, 1), hi = lo + rnd.matrix(1, 1).abs();
    const auto [c, r] = priv_center_radius(lo, hi, outward);
    return aux_sum({c.item(), r.item(), -hi.item()}).sign() >= 0 &&
           aux_sum({lo.item(), -c.item(), r.item()}).sign() >= 0;
}

/// The pieces of an interval leave no gap: ends, and neighbors that touch.
bool aux_cover(Random &rnd, bool outward) {
    const Tensor x = rnd.matrix(1, 1), r = rnd.matrix(1, 1).abs();
    const auto [c, w] = priv_pieces(x, r, 3, outward);
    bool covered = aux_sum({x.item(), -r.item(), -c[0].item(), w.item()}).sign() >= 0 &&
                   aux_sum({c[2].item(), w.item(), -x.item(), -r.item()}).sign() >= 0;
    for (std::size_t p = 0; p < 2; ++p) {
        covered =
            covered && aux_sum({c[p].item(), w.item(), -c[p + 1].item(), w.item()}).sign() >= 0;
    }
    return covered;
}


// The rows ----------------------------------------------------------------------------------------

/// The unsafe rows' offsets: b + margin.
bool aux_offsets(Random &rnd, bool outward) {
    const Tensor b = rnd.matrix(1, 1);
    const double margin = std::abs(rnd.number());
    const Tensor d = b + margin;
    const double got = (outward ? priv_raised_offsets(d, margin) : d).item();
    return aux_sum({got, -b.item(), -margin}).sign() >= 0;
}

/// A remembered split's rows: +-(p - c) + dr, by either side.
bool aux_split(Random &rnd, bool outward) {
    const double p = rnd.number(), c = rnd.number(), dr = std::abs(rnd.number());
    const Tensor offset = Tensor::from_data({p - c}, {1, 1, 1}),
                 raise = Tensor::from_data({dr}, {1, 1});
    const double up = (outward ? priv_raised_split(raise, offset) : raise).item();
    return aux_sum({(p - c) + up, -p, c, -dr}).sign() >= 0 &&
           aux_sum({-(p - c) + up, p, -c, -dr}).sign() >= 0;
}

/// The row relu(z) >= z on the factors: C = -G_out + G_in, d from the centers and radii.
bool aux_relu(Random &rnd, bool outward) {
    const Tensor go = rnd.matrix(1, 5).negative(), gi = rnd.matrix(1, 5), C = go + gi;
    const double co = rnd.number(), ci = rnd.number(), dro = std::abs(rnd.number()),
                 dri = std::abs(rnd.number());
    const Tensor plain = Tensor::from_data({(co + dro) - (ci - dri)}, {1, 1});
    const Tensor sizes =
        go.abs().sum(1, true) + gi.abs().sum(1, true) + (std::abs(co) + dro + std::abs(ci) + dri);
    const double d = (outward ? priv_raised_relu(plain, sizes, 5) : plain).item();
    // at every corner of the factors the row has at least the exact slack
    const Vec beta = rnd.corner(5);
    Exact gap = aux_sum({d, -co, -dro, ci, -dri});
    for (std::size_t i = 0; i < 5; ++i) {
        gap.add(-beta[i], Exact{{C.data()[i]}});
        gap.add(beta[i], Exact{{go.data()[i]}});
        gap.add(beta[i], Exact{{gi.data()[i]}});
    }
    return gap.sign() >= 0;
}

/// The bounds of the factors by rows that hold at a point: it is inside. The others of its factors
/// are where the first row has its least value, so that this row's bound is tight.
bool aux_factors(Random &rnd, bool outward, sets::FmOrder order) {
    const Tensor A = rnd.matrix(3, 5);
    const Vec a = A.data();
    Vec beta = aux_signs(Vec(a.begin(), a.begin() + 5), -1.0);
    beta[std::size_t(rnd.rng.uniform(0.0, 4.999))] = rnd.rng.uniform(-1.0, 1.0);
    // the least offsets at which the rows hold there
    Vec b(3);
    for (std::size_t i = 0; i < 3; ++i) {
        Exact s;
        for (std::size_t j = 0; j < 5; ++j) {
            s.add(a[i * 5 + j], Exact{{beta[j]}});
        }
        b[i] = aux_above(s);
    }
    // the bounds after a few passes
    const auto [lo, hi] =
        priv_factor_bounds(A.expand_dims(0), Tensor::from_data(b, {1, 3}), 4, order, outward);
    bool inside = true;
    for (std::size_t j = 0; j < 5; ++j) {
        inside = inside && lo.data()[j] <= beta[j] && beta[j] <= hi.data()[j];
    }
    return inside;
}


// The rescaling -----------------------------------------------------------------------------------

/// The set and the rows on new factors b' with b = bc + br b': the point stays in the set (`rows`
/// false), and a row's slack does not shrink (`rows`), the last two factors at their worst.
bool aux_rescale(Random &rnd, bool outward, bool rows) {
    const PrivRefined set{rnd.matrix(1, 4), rnd.matrix(3, 4).expand_dims(0),
                          rnd.matrix(1, 4).abs() * 0x1p-60, rnd.matrix(1, 5).expand_dims(0),
                          rnd.matrix(1, 1)};
    const Tensor lo = Tensor::from_data(rnd.rng.uniform(5, -1.0, 0.0), {1, 5}),
                 hi = Tensor::from_data(rnd.rng.uniform(5, 0.0, 1.0), {1, 5});
    const Tensor bc = (hi + lo) * 0.5, br = (hi - lo) * 0.5;
    const PrivRefined to = priv_rescaled(set, bc, br, outward);
    // the new factors: a corner, the dropped ones at the row's least value
    Vec at = rnd.corner(5);
    const Vec C = set.C.data();
    for (std::size_t k = 3; k < 5; ++k) {
        at[k] = C[k] > 0 ? -1.0 : 1.0;
    }
    // the old factors, exactly
    Point old(5);
    for (std::size_t k = 0; k < 5; ++k) {
        old[k].add(bc.data()[k]);
        old[k].add(at[k], Exact{{br.data()[k]}});
    }
    if (rows) {
        // d' - C' b' >= d - C b
        Exact gap = aux_sum({to.d.item(), -set.d.item()});
        for (std::size_t k = 0; k < 5; ++k) {
            gap.add(C[k], old[k]);
            gap.add(-at[k], Exact{{to.C.data()[k]}});
        }
        return gap.sign() >= 0;
    }
    // the point c + G b + dr of the old set
    const Vec g = set.G.data();
    Point z = exact_point(set.c, set.G, set.dr, Vec(3, 0.0), rnd.corner(4));
    for (std::size_t j = 0; j < 4; ++j) {
        for (std::size_t k = 0; k < 3; ++k) {
            z[j].add(g[k * 4 + j], old[k]);
        }
    }
    return exact_inside(z, to.c, to.G, to.dr, Vec(at.begin(), at.begin() + 3));
}

/// A set that reaches the side that it holds (its largest value is at least 0) is not empty.
bool aux_side(Random &rnd, bool outward) {
    const Tensor G = rnd.matrix(6, 1).expand_dims(0), dr = rnd.matrix(1, 1).abs();
    Exact reach = aux_sum({dr.item()});
    for (const double g : G.data()) {
        reach.add(std::abs(g));
    }
    // the least center at which the largest value is not negative
    Exact center;
    center.add(-1.0, reach);
    ZonoLayerRecord rec;
    rec.c_in = Tensor({{aux_above(center)}});
    rec.G_in = G;
    rec.dr_in = dr;
    rec.first_id = 1;
    return priv_sides_empty({rec}, Tensor({{-1.0}}), outward).item() == 0;
}


// The multipliers ---------------------------------------------------------------------------------

/// A row C beta <= d of a neuron's factors in exact arithmetic: a in + g out over the factors, with
/// the offset's coefficients of the input's center, the output's, and the radii.
struct ExactRow {
    double a, g, c, c_out, dr, dr_out;
};

/// The three rows of a neuron at the state s (1: at most 0, -1: at least 0, 0: neither) and the
/// chord's slope (priv_dual_lower_phases).
std::vector<ExactRow> aux_neuron_rows(double s, double slope) {
    if (s > 0) {
        return {{1, 0, -1, 0, 1, 0}, {0, 1, 0, -1, 0, 1}, {0, -1, 0, 1, 0, 1}};
    }
    if (s < 0) {
        return {{-1, 0, 1, 0, 1, 0}, {-1, 1, 1, -1, 1, 1}, {1, -1, -1, 1, 1, 1}};
    }
    return {{0, -1, 0, 1, 0, 1}, {1, -1, -1, 1, 1, 1}, {-slope, 1, slope, -1, slope, 1}};
}

/// Three random neurons on five factors.
PrivSplitTable aux_table(Random &rnd) {
    PrivSplitTable t;
    t.rows = rnd.matrix(3, 5);
    t.rows_out = rnd.matrix(3, 5);
    const auto column = [&] { return rnd.matrix(1, 3).reshape({3}); };
    t.c = column();
    t.c_out = column();
    t.dr = column().abs();
    t.dr_out = column().abs();
    t.l = column().abs().negative();
    t.u = column().abs();
    return t;
}

/// The sizes of the neurons' rows: at least the sum of all magnitudes in each of their rows.
void aux_check_sizes(Random &rnd) {
    bool enough = true;
    for (int trial = 0; trial < 100; ++trial) {
        const PrivSplitTable t = aux_table(rnd);
        const Vec size = priv_split_sizes(t).data(), slope = priv_chord_slopes(t.l, t.u).data();
        for (std::size_t j = 0; j < 3; ++j) {
            for (const double s : {1.0, -1.0, 0.0}) {
                const std::vector<ExactRow> rows = aux_neuron_rows(s, slope[j]);
                for (std::size_t b = 0; b < 3; ++b) {
                    const ExactRow &r = rows[b];
                    double sum = std::abs(r.c * t.c.data()[j]) + r.dr * t.dr.data()[j] +
                                 std::abs(r.c_out * t.c_out.data()[j]) +
                                 r.dr_out * t.dr_out.data()[j];
                    for (std::size_t k = 0; k < 5; ++k) {
                        sum += std::abs(r.a * t.rows.data()[j * 5 + k]) +
                               std::abs(r.g * t.rows_out.data()[j * 5 + k]);
                    }
                    // the chord's ends: u and slope u, or slope l
                    if (s == 0 && b == 2) {
                        sum += std::max(-slope[j] * t.l.data()[j], (1 + slope[j]) * t.u.data()[j]);
                    }
                    enough = enough && sum <= size[j] * (1 + 1e-12);
                }
            }
        }
    }
    check(enough, "the sizes of the neurons' rows");
}

/// The bound base + L(mu) of random rows on random neurons is at most the exact Lagrangian at the
/// factors that minimize it.
bool aux_dual(Random &rnd, bool outward) {
    // one neuron of each state; the first two far from their sides: multipliers raise the bound
    PrivSplitTable t = aux_table(rnd);
    t.c = t.c.abs().multiply(Tensor({0x1p6, -0x1p6, 1.0}));
    const Tensor s({{1.0, -1.0, 0.0}}), w = rnd.matrix(1, 5),
                                        base = rnd.matrix(1, 1).reshape({1}) * 0x1p12;
    // the bound at random multipliers
    Tensor at, mu;
    const Tensor low = priv_dual_lower_phases(
        w, t, s, 0, 0.1, w.dtype(), rnd.matrix(1, 9).abs().expand_dims(0), nullptr, &at, &mu);
    if (low.item() <= -w.abs().sum().item()) {
        return aux_dual(rnd, outward); // the bound without multipliers: draw again
    }
    Tensor bound = base + low;
    if (outward) {
        bound = bound - priv_dual_rounding(w, base, priv_split_sizes(t), mu);
    }
    // base + w beta + sum mu (C beta - d), exactly
    const Vec beta = at.data(), m = mu.data(), slope = priv_chord_slopes(t.l, t.u).data();
    Exact value = aux_sum({base.item(), -bound.item()});
    for (std::size_t k = 0; k < 5; ++k) {
        value.add(beta[k], Exact{{w.data()[k]}});
    }
    for (std::size_t j = 0; j < 3; ++j) {
        const std::vector<ExactRow> rows = aux_neuron_rows(s.data()[j], slope[j]);
        for (std::size_t b = 0; b < 3; ++b) {
            const ExactRow &r = rows[b];
            Exact slack;
            for (std::size_t k = 0; k < 5; ++k) {
                slack.add(r.a * beta[k], Exact{{t.rows.data()[j * 5 + k]}});
                slack.add(r.g * beta[k], Exact{{t.rows_out.data()[j * 5 + k]}});
            }
            slack.add(-r.c, Exact{{t.c.data()[j]}});
            slack.add(-r.c_out, Exact{{t.c_out.data()[j]}});
            slack.add(-r.dr, Exact{{t.dr.data()[j]}});
            slack.add(-r.dr_out, Exact{{t.dr_out.data()[j]}});
            // the chord's offset: the larger of -a l and u - a u
            if (s.data()[j] == 0 && b == 2) {
                Exact left, right;
                left.add(-slope[j], Exact{{t.l.data()[j]}});
                right.add(t.u.data()[j]);
                right.add(-slope[j], Exact{{t.u.data()[j]}});
                Exact gap = left;
                gap.add(-1.0, right);
                slack.add(-1.0, gap.sign() > 0 ? left : right);
            }
            value.add(m[b * 3 + j], slack);
        }
    }
    return value.sign() >= 0;
}

/// Intervals without a radius: no step gives them one.
void aux_check_points(Random &rnd) {
    const Tensor x = rnd.matrix(1, 3), zero = x.zeros_like(), G = zero.expand_dims(0);
    check(priv_center_radius(x, x, true).second.max().item() == 0, "a point's radius is 0");
    check(priv_pieces(x, zero, 2, true).second.max().item() == 0, "so is its pieces'");
    const auto [lo, hi] = priv_set_interval(x, G, zero, true);
    check((hi - lo).max().item() == 0, "a set without generators is a point");
    // the rescaling
    const PrivRefined to =
        priv_rescaled({x, G, zero, rnd.matrix(1, 1).expand_dims(0), rnd.matrix(1, 1)},
                      Tensor({{0.25}}), Tensor({{0.5}}), true);
    // no radius appears
    check(to.dr.max().item() == 0, "it stays a point on new factors");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // each step: whether it keeps a random point
    using Step = std::function<bool(Random &, bool)>;
    const std::vector<std::pair<std::string, Step>> steps{
        {"center and radius", aux_center},
        {"pieces", aux_cover},
        {"unsafe rows", aux_offsets},
        {"split rows", aux_split},
        {"ReLU rows", aux_relu},
        // the bounds of the factors, then the rescaling
        {"factor bounds",
         [](Random &r, bool on) { return aux_factors(r, on, sets::FmOrder::cora); }},
        {"factor bounds, CORALean's order",
         [](Random &r, bool on) { return aux_factors(r, on, sets::FmOrder::coralean); }},
        {"rescaled set", [](Random &r, bool on) { return aux_rescale(r, on, false); }},
        {"rescaled rows", [](Random &r, bool on) { return aux_rescale(r, on, true); }},
        {"held sides", aux_side},
        {"multipliers", aux_dual}};
    Rng rng(4);
    Random rnd{rng};
    for (const bool wide : {false, true}) {
        rnd.wide = wide;
        for (const auto &[name, step] : steps) {
            Outside lost;
            for (int trial = 0; trial < 300; ++trial) {
                lost.on += !step(rnd, true);
                lost.off += !step(rnd, false);
            }
            // none is lost with outward rounding, some are without
            const std::string at = name + (wide ? " (sizes from 2^-20 to 2^20)" : "");
            check(lost.on == 0, at + ": no point is lost, " + std::to_string(lost.on) + " are");
            check(lost.off > 0, at + ": without outward rounding some are");
            printf("%s: %d lost without outward rounding\n", at.c_str(), lost.off);
        }
        aux_check_points(rnd);
        aux_check_sizes(rnd);
    }
    return test::finish("outward rounding of the constraints");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
