// test_hybrid_automaton_guard_cut - the proven guard cut against linear programs
//
// priv_sound_cut encloses the points of its sets on a guard. A linear program over the factors of
// a set and its error box gives the exact bounds of those points in any direction, so each value of
// the cut has a meaning to be held against: with one hyperplane, ZonoGirard's box is exact (the
// bounds of a zonotope on a hyperplane), in the axes and in the basis pca; every other method must
// hold the points that attain the bounds, and miss the guard when the program is infeasible. The
// sets are chosen so that the center, the generators and the error box each dominate once, the
// error box off center, and the guard is touched closely from both sides.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's guard cuts are those of location/guardIntersect

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double dot(const HostVec &a, const HostVec &b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

struct Point {
    double value;
    HostVec x;
};

/// The point of Z on the rows with the largest l' x; none where Z misses them.
std::optional<Point> aux_highest(const FloatZono &Z, const HostRows &H, const HostVec &l) {
    const std::size_t n = Z.c.size(), m = Z.G.size();
    LinProg lp;
    lp.n = int(m + n);
    lp.f.assign(m + n, 0.0);
    lp.lb.assign(m, -1.0);
    lp.ub.assign(m, 1.0);
    lp.lb.insert(lp.lb.end(), Z.e.first.begin(), Z.e.first.end());
    lp.ub.insert(lp.ub.end(), Z.e.second.begin(), Z.e.second.end());
    const auto row = [&](const HostVec &a) {
        HostVec r(m + n);
        for (std::size_t j = 0; j < m; ++j) {
            r[j] = dot(a, Z.G[j]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            r[m + i] = a[i];
        }
        return r;
    };
    // maximize l' x, the rows of H over the factors beta and e
    const HostVec cost = row(l);
    for (std::size_t j = 0; j < m + n; ++j) {
        lp.f[j] = -cost[j];
    }
    for (std::size_t k = 0; k < H.A.size(); ++k) {
        const HostVec r = row(H.A[k]);
        lp.Aineq.insert(lp.Aineq.end(), r.begin(), r.end());
        lp.bineq.push_back(H.b[k] - dot(H.A[k], Z.c));
    }
    for (std::size_t k = 0; k < H.Ae.size(); ++k) {
        const HostVec r = row(H.Ae[k]);
        lp.Aeq.insert(lp.Aeq.end(), r.begin(), r.end());
        lp.beq.push_back(H.be[k] - dot(H.Ae[k], Z.c));
    }
    // the optimal factors give the point
    const LinProgResult res = linprog(lp, false);
    if (res.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    Point p{0.0, Z.c};
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            p.x[i] += res.x[j] * Z.G[j][i];
        }
        p.x[i] += res.x[m + i];
    }
    p.value = dot(l, p.x);
    return p;
}

/// The largest l' x over the points of every set on the rows (a set: its members' first one).
std::optional<double> aux_support(const std::vector<FloatBundle> &sets, const HostRows &H,
                                  const HostVec &l) {
    std::optional<double> out;
    for (const FloatBundle &B : sets) {
        if (const std::optional<Point> p = aux_highest(B.front(), H, l)) {
            out = out ? std::max(*out, p->value) : p->value;
        }
    }
    return out;
}

/// A random set of n states with m generators: center, generators and error box of the given
/// sizes, the box off center.
FloatZono aux_set(Rng &rng, std::size_t n, std::size_t m, double center, double width,
                  double error) {
    const auto draw = [&](std::size_t k) { return rng.uniform(k, -1.0, 1.0); };
    FloatZono Z{draw(n), {}, {HostVec(n), HostVec(n)}};
    for (double &c : Z.c) {
        c *= center;
    }
    for (std::size_t j = 0; j < m; ++j) {
        HostVec g = draw(n);
        for (double &v : g) {
            v *= width;
        }
        Z.G.push_back(g);
    }
    // the error box between two draws, so off center
    const HostVec a = draw(n), b = draw(n);
    for (std::size_t i = 0; i < n; ++i) {
        Z.e.first[i] = error * std::min(a[i], b[i]);
        Z.e.second[i] = error * std::max(a[i], b[i]);
    }
    return Z;
}

HostVec aux_axis(std::size_t n, std::size_t i, double sign) {
    HostVec e(n, 0.0);
    e[i] = sign;
    return e;
}

std::optional<FloatBundle> aux_cut(const std::vector<FloatBundle> &sets, const HostRows &H,
                                   const alg::GuardIntersect &method) {
    std::optional<HostPlane> plane;
    if (!H.Ae.empty()) {
        plane = HostPlane{H.Ae.front(), H.be.front()};
    }
    return priv_sound_cut(sets, H, plane, method);
}

/// The set as ZonoGirard reads it on the hyperplane n' x = d towards l: the generators, and the
/// error box mapped to the two coordinates n' e and l' e, each an interval of its own.
FloatZono aux_read(const FloatZono &Z, const HostVec &n, const HostVec &l) {
    FloatZono S{{dot(n, Z.c), dot(l, Z.c)}, {}, {HostVec(2), HostVec(2)}};
    for (const HostVec &g : Z.G) {
        S.G.push_back({dot(n, g), dot(l, g)});
    }
    for (std::size_t i = 0; i < Z.c.size(); ++i) {
        const double a = n[i] * Z.e.first[i], b = n[i] * Z.e.second[i];
        const double c = l[i] * Z.e.first[i], d = l[i] * Z.e.second[i];
        S.e.first[0] += std::min(a, b);
        S.e.second[0] += std::max(a, b);
        S.e.first[1] += std::min(c, d);
        S.e.second[1] += std::max(c, d);
    }
    return S;
}

/// The sets and hyperplanes of one kind: ZonoGirard in the axes, its bounds are those of the
/// program, one bundle per enclosure.
void exact_box(const std::string &kind, double center, double width, double error) {
    Rng rng(17);
    int cut = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const std::size_t n = 2 + std::size_t(trial % 3), m = 1 + std::size_t(trial % 5);
        const FloatZono Z = aux_set(rng, n, m, center, width, error);
        const std::string at = kind + " " + std::to_string(trial);
        HostRows H{{}, {}, {rng.uniform(n, -1.0, 1.0)}, {0.0}};
        // the guard across the set, then just inside and just outside of its largest value
        const HostVec &normal = H.Ae[0];
        const double top = aux_highest(Z, {}, normal)->value;
        const double bottom = -aux_highest(Z, {}, priv_float_negated(normal))->value;
        const double span = top - bottom;
        for (const double share : {0.5, 0.03, 1.0 - 1e-6, 1e-6, 1.0 + 1e-6, -1e-6}) {
            H.be[0] = bottom + share * span;
            const bool meets = 0.0 < share && share < 1.0;
            const auto out = aux_cut({{Z}}, H, alg::ZonoGirard{{alg::Enclose::box}});
            // an error box is read wider than it is in two coordinates, so a near miss may stay
            check(meets ? out.has_value() : error > 0 || !out, at + ": meets the guard");
            if (!out || !meets) {
                continue;
            }
            ++cut;
            for (std::size_t i = 0; i < n; ++i) {
                for (const double sign : {1.0, -1.0}) {
                    const HostVec l = aux_axis(n, i, sign);
                    const HostRows flat{{}, {}, {{1.0, 0.0}}, {H.be[0]}};
                    const double exact =
                        aux_highest(aux_read(Z, normal, l), flat, {0.0, 1.0})->value;
                    const double mine = priv_float_support((*out)[0], l);
                    check(std::abs(mine - exact) <= 1e-7 * (1.0 + std::abs(exact)),
                          at + ": bound " + std::to_string(i) + " " + std::to_string(mine) +
                              " of " + std::to_string(exact));
                }
            }
        }
    }
    check(cut == 240, kind + ": the guards that meet, " + std::to_string(cut));
}

/// ZonoGirard over two sets and two enclosures: the box of the sets on the hyperplane in the axes
/// and in the basis pca, whose first direction is the normal.
void two_sets_and_pca() {
    Rng rng(5);
    for (int trial = 0; trial < 40; ++trial) {
        const std::size_t n = 2 + std::size_t(trial % 3);
        const std::vector<FloatBundle> sets{{aux_set(rng, n, 3, 0.2, 1.0, 0.0)},
                                            {aux_set(rng, n, 4, 1.0, 0.5, 0.0)}};
        const std::string at = "two sets " + std::to_string(trial);
        HostRows H{{}, {}, {rng.uniform(n, -1.0, 1.0)}, {0.0}};
        H.be[0] = dot(H.Ae[0], sets[std::size_t(trial % 2)][0].c);
        const auto out = aux_cut(sets, H, alg::ZonoGirard{{alg::Enclose::box, alg::Enclose::pca}});
        check(out && out->size() == 2, at + ": one member per enclosure");
        if (!out || out->size() != 2) {
            continue;
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (const double sign : {1.0, -1.0}) {
                const HostVec l = aux_axis(n, i, sign);
                const double exact = *aux_support(sets, H, l);
                check(std::abs(priv_float_support((*out)[0], l) - exact) <= 1e-7,
                      at + ": the hull in the axes");
            }
        }
        // the member of the basis pca: its generators are its box directions
        const FloatZono &P = (*out)[1];
        for (const HostVec &g : P.G) {
            const double length = std::sqrt(dot(g, g));
            for (const double sign : {1.0, -1.0}) {
                HostVec l = g;
                for (double &v : l) {
                    v *= sign / length;
                }
                if (length < 1e-9) {
                    continue;
                }
                const double exact = *aux_support(sets, H, l);
                check(std::abs(priv_float_support(P, l) - exact) <= 1e-7,
                      at + ": the bounds along a direction of pca");
            }
        }
        const double width =
            priv_float_support(P, H.Ae[0]) + priv_float_support(P, priv_float_negated(H.Ae[0]));
        check(std::abs(width) <= 1e-9, at + ": pca is flat along the normal of the guard");
    }
}

/// Every method on guards with a hyperplane, halfspaces or both: the cut holds the points of the
/// sets that attain their bounds on the guard, and there is none when no point is on it.
void holds_the_points() {
    Rng rng(29);
    const std::vector<alg::GuardIntersect> methods{
        alg::ZonoGirard{{alg::Enclose::box}}, alg::ZonoGirard{{alg::Enclose::pca}},
        alg::NondetGuard{{alg::Enclose::box, alg::Enclose::pca}, alg::CutBox::fm, 4},
        alg::ConZonotopeGuard{{alg::Enclose::box, alg::Enclose::pca}, 3, alg::CutBox::fm, 4},
        alg::ConZonotopeGuard{{alg::Enclose::box}, 1, alg::CutBox::fm, 4}};
    int cut = 0, missed = 0;
    for (int trial = 0; trial < 90; ++trial) {
        const std::size_t n = 2 + std::size_t(trial % 3), m = 2 + std::size_t(trial % 9);
        const FloatZono Z = aux_set(rng, n, m, 0.5, 0.7, trial % 2 == 0 ? 0.3 : 0.0);
        const auto row = [&] { return rng.uniform(n, -1.0, 1.0); };
        HostRows H;
        if (trial % 3 != 0) {
            H.Ae = {row()};
            H.be = {dot(H.Ae[0], Z.c) + (trial % 7 == 1 ? 40.0 : 0.1)};
        }
        if (trial % 3 != 1) {
            H.A = {row()};
            H.b = {dot(H.A[0], Z.c) - (trial % 7 == 2 ? 40.0 : 0.2)};
        }
        // whether some point of the set is on the guard
        const bool meets = aux_highest(Z, H, HostVec(n, 0.0)).has_value();
        for (std::size_t k = 0; k < methods.size(); ++k) {
            const bool girard = std::holds_alternative<alg::ZonoGirard>(methods[k]);
            if (girard && H.Ae.empty()) {
                continue;
            }
            const std::string at =
                "method " + std::to_string(k) + " trial " + std::to_string(trial);
            const auto out = aux_cut({{Z}}, H, methods[k]);
            check(!meets || out.has_value(), at + ": a set on the guard is cut");
            missed += !meets && !out;
            if (!meets || !out) {
                continue;
            }
            ++cut;
            // the axes and four other directions
            for (std::size_t d = 0; d < 2 * n + 4; ++d) {
                const HostVec l = d < 2 * n ? aux_axis(n, d / 2, d % 2 == 0 ? 1.0 : -1.0) : row();
                const double exact = aux_highest(Z, H, l)->value;
                for (const FloatZono &member : *out) {
                    check(priv_float_support(member, l) >= exact - 1e-7,
                          at + ": a member holds the point of direction " + std::to_string(d));
                }
            }
        }
    }
    check(cut > 150 && missed > 20,
          "cut and missed: " + std::to_string(cut) + ", " + std::to_string(missed));
}

/// The order of the reduction before a cut by constrained zonotopes: with room for one generator
/// per state the box is another one than with room for every generator.
void guard_order() {
    Rng rng(41);
    double wider = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        const FloatZono Z = aux_set(rng, 3, 12, 0.5, 0.7, 0.0);
        HostRows H{{}, {}, {rng.uniform(3, -1.0, 1.0)}, {0.0}};
        H.be[0] = dot(H.Ae[0], Z.c) + 0.1;
        const auto all =
            aux_cut({{Z}}, H, alg::ConZonotopeGuard{{alg::Enclose::box}, 100, alg::CutBox::fm, 4});
        const auto one =
            aux_cut({{Z}}, H, alg::ConZonotopeGuard{{alg::Enclose::box}, 1, alg::CutBox::fm, 4});
        check(all && one, "order: both cut");
        if (!all || !one) {
            continue;
        }
        for (std::size_t i = 0; i < 3; ++i) {
            const HostVec l = aux_axis(3, i, 1.0);
            const double full = priv_float_support((*all)[0], l);
            check(full >= *aux_support({{Z}}, H, l) - 1e-7, "order 100: holds the points");
            wider += priv_float_support((*one)[0], l) - full;
        }
    }
    // tighter or wider: the elimination is not exact, so fewer factors can bound better
    check(std::abs(wider) > 1.0, "order 1: reduced before the cut, by " + std::to_string(wider));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. ZonoGirard in the axes, exact: each term of the set dominates once
    exact_box("state", 10.0, 0.1, 0.0);
    exact_box("generators", 0.1, 2.0, 0.0);
    exact_box("error box", 0.1, 0.05, 1.5);
    exact_box("all", 1.0, 1.0, 1.0);
    // 2. several sets, the basis pca, and every method
    two_sets_and_pca();
    holds_the_points();
    guard_order();
    return test::finish("hybrid automaton guard cut");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
