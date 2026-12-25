// test_lean_location_guard_intersect_polytope - the polytope guards of nondetGuard and conZonotope
//
// A halfspace guard and a hyperplane guard with a halfspace: the parallelotope (nondetGuard) or the
// reduced set (conZonotope) is cut by rows on the factors, the cut is boxed by k Fourier-Motzkin
// passes in each basis, and the boxes are joined and mapped back. The bundle is CORALean's
// `Location.guardIntersectNondetHFloat` and `Location.guardIntersectPolytopeHFloat`, bit for bit.
// The box of the dual certificates ("cert", and "both" with the passes) is bit for bit where
// the dual solution of each program is unique and exact in binary (sets and guard of dyadic
// numbers), since CORA.cpp's simplex and the oracle's exact one then agree; random sets are in the
// test `_agreement`. The cut of the proven reach is `location.guardCut`, also where a set, a bundle
// or all of them miss the guard: every constrained zonotope that is boxed is the oracle's, value
// for value, and its box of the certificates is conZonotope.intervalCert at the multipliers of
// CORA.cpp's linear programs.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       10-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/guardIntersect_nondetGuard.m
// ORACLE: hybridDynamics/@location/guardIntersect_conZonotope.m
// ORACLE: coracpp/location/box_cut
// ORACLE: coracpp/conZonotope/interval_cert

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/global/json.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A guard that cuts every set: rows a'x <= a'x0 + u through the common center region x0, and
/// with `hyperplane` also a'x = a'x0 for the first row.
Polytope aux_guard(test::oracle::Random &rnd, const Tensor &x0, int64_t n, bool hyperplane) {
    const Tensor A = rnd.matrix(2, n);
    std::vector<double> b(2);
    for (std::size_t i = 0; i < 2; ++i) {
        const Tensor row = A.slice(-2, int64_t(i), int64_t(i) + 1);
        b[i] = row.matmul(x0.expand_dims(-1)).item() + rnd.uniform(0.0, 0.3);
    }
    if (!hyperplane) {
        return {A, Tensor::from_data(b, {2})};
    }
    const Tensor Ae = A.slice(-2, 0, 1);
    return {A, Tensor::from_data(b, {2}), Ae, Ae.matmul(x0.expand_dims(-1)).squeeze(-1)};
}

/// Sets of n dimensions with centers near x0 and generators wide enough to cross the guard.
void aux_sets(test::oracle::Random &rnd, const Tensor &x0, int64_t n, std::vector<Zonotope> &sets,
              std::vector<Set> &reach) {
    for (int k = 0; k < 4; ++k) {
        sets.emplace_back(x0 + 0.1 * rnd.point(n), rnd.matrix(n, n + 2).matrix_transpose());
        reach.emplace_back(sets.back());
    }
}

/// Two sets of dyadic numbers, a halfspace cutting both, and the bases of the identity and a swap:
/// every dual solution of the programs is unique and exact.
void aux_dyadic(std::vector<Zonotope> &sets, std::vector<Set> &reach, Polytope &guard,
                std::vector<Tensor> &bases) {
    sets.emplace_back(Tensor::from_data({0.25, 0.125}, {2}),
                      Tensor::from_data({0.5, 0.0, 0.125, 0.25}, {2, 2}));
    sets.emplace_back(Tensor::from_data({0.125, 0.25}, {2}),
                      Tensor::from_data({0.25, 0.125, 0.0, 0.5}, {2, 2}));
    for (const Zonotope &Z : sets) {
        reach.emplace_back(Z);
    }
    guard = Polytope(Tensor::from_data({1.0, 1.0}, {1, 2}), Tensor::from_data({0.3125}, {1}));
    bases = {Tensor::eye(2), Tensor::from_data({0.0, 1.0, 1.0, 0.0}, {2, 2})};
}

/// The identity, a random matrix (a defect far from rounding) and, in the plane, a rotation
/// computed in floats (B B' = I up to rounding, as a pca basis).
std::vector<Tensor> aux_bases(test::oracle::Random &rnd, int64_t n) {
    std::vector<Tensor> bases = {Tensor::eye(n), rnd.matrix(n, n)};
    if (n == 2) {
        const double c = std::ldexp(3024443490356641.0, -52),
                     s = std::ldexp(3336937394871383.0, -52);
        bases.push_back(Tensor::from_data({c, s, s, -c}, {2, 2}));
    }
    return bases;
}


// The certified cut -------------------------------------------------------------------------------

/// priv_sound_cut against location.guardCut: empty in both, else member by member.
/// The values of a matrix of a reply, row-major.
std::vector<double> aux_values(const std::string &dtype, const Json &j) {
    return lean::Tensor::from_json(dtype, j).gather().data();
}

/// The rows one after the other.
std::vector<double> aux_joined_rows(const std::vector<HostVec> &rows) {
    std::vector<double> out;
    for (const HostVec &row : rows) {
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

/// The constrained zonotope K is the oracle's, value for value, and the box of the multipliers of
/// CORA.cpp's linear programs is the oracle's intervalCert at them, widened by the error box.
void aux_same_cut(const std::string &name, const FloatConZono &K, const lean::ConZonotope &theirs) {
    // 1. the parts of the set, the generators as columns on the wire
    const Json j = theirs.to_json();
    const Json &P = j.at("P");
    const std::string &dt = theirs.dtype();
    std::vector<double> G;
    for (std::size_t i = 0; i < K.c.size(); ++i) {
        for (const HostVec &g : K.G) {
            G.push_back(g[i]);
        }
    }
    test::check(aux_values(dt, j.at("c")) == K.c && aux_values(dt, j.at("G")) == G,
                name + ": c and G");
    test::check(aux_values(dt, P.at("A")) == aux_joined_rows(K.P.A) &&
                    aux_values(dt, P.at("b")) == K.P.b &&
                    aux_values(dt, P.at("b_error")) == K.slack,
                name + ": the inequalities and their slack");
    test::check(aux_values(dt, P.at("Ae")) == aux_joined_rows(K.P.Ae) &&
                    aux_values(dt, P.at("be")) == K.P.be,
                name + ": the equalities");
    test::check(aux_values(dt, j.at("E").at("inf")) == K.e.first &&
                    aux_values(dt, j.at("E").at("sup")) == K.e.second,
                name + ": the error box");
    // 2. the box of the multipliers
    const auto matrix = [](const std::vector<HostVec> &rows, std::size_t cols) {
        return Tensor::from_data(aux_joined_rows(rows), {int64_t(rows.size()), int64_t(cols)});
    };
    const auto vector = [](const HostVec &v) { return Tensor::from_data(v, {int64_t(v.size())}); };
    HostVec widened = K.P.b;
    for (std::size_t i = 0; i < widened.size(); ++i) {
        widened[i] += std::abs(K.slack[i]);
    }
    const ConZonotope::Cut cut{
        vector(K.c),    matrix(K.G, K.c.size()),   matrix(K.P.Ae, K.G.size()),
        vector(K.P.be), matrix(K.P.A, K.G.size()), vector(widened)};
    // the multipliers of the linear programs
    const std::optional<ConZonotope::Certificate> w = cut.certificate();
    if (!w) {
        return;
    }
    const Box mine = priv_float_box(K, alg::CutBox::cert, 0);
    const lean::ConZonotope::Cert at_w = lean::ConZonotope(cut).interval_cert(*w);
    std::vector<double> lo = at_w.I.inf().gather().data(), hi = at_w.I.sup().gather().data();
    for (std::size_t i = 0; i < lo.size() && i < K.e.first.size(); ++i) {
        lo[i] += K.e.first[i];
        hi[i] += K.e.second[i];
    }
    test::check(mine.first == lo && mine.second == hi, name + ": the box of the certificates");
}

void aux_certified(const std::string &name, const std::vector<std::vector<Zonotope>> &sets,
                   const Polytope &guard, const alg::GuardIntersect &method) {
    // 1. the bundles and the rows as the proven reach holds them
    std::vector<FloatBundle> bundles;
    for (const std::vector<Zonotope> &bundle : sets) {
        bundles.emplace_back();
        for (const Zonotope &Z : bundle) {
            bundles.back().push_back(priv_float_from(Z));
        }
    }
    const HostRows rows = priv_float_rows(guard);
    const std::optional<HostPlane> plane =
        rows.A.empty() && rows.Ae.size() == 1
            ? std::optional(HostPlane{rows.Ae.front(), rows.be.front()})
            : std::nullopt;
    // 2. both cuts
    CutSets cuts;
    const std::optional<FloatBundle> mine = priv_sound_cut(bundles, rows, plane, method, &cuts);
    const auto theirs = lean::guard_cut(sets, guard, method);
    const bool none = std::any_of(theirs.begin(), theirs.end(),
                                  [](const auto &basis) { return !basis.member.has_value(); });
    // the sets that are boxed, up to the first basis that has no member
    test::check(cuts.size() <= theirs.size(), name + ": the bases");
    for (std::size_t i = 0; i < cuts.size() && i < theirs.size(); ++i) {
        const std::string at = name + " basis " + std::to_string(i);
        test::check(cuts[i].size() == theirs[i].cuts.size(), at + ": a set per boxed cut");
        for (std::size_t k = 0; k < cuts[i].size() && k < theirs[i].cuts.size(); ++k) {
            aux_same_cut(at + " cut " + std::to_string(k), cuts[i][k], theirs[i].cuts[k]);
        }
    }
    test::check(mine.has_value() == !none, name + ": empty in both or in neither");
    if (!mine || none) {
        return;
    }
    test::check(mine->size() == theirs.size(), name + ": a member per basis");
    for (std::size_t i = 0; i < mine->size() && i < theirs.size(); ++i) {
        const Set Z = priv_float_set({(*mine)[i]}, sets.front().front().center());
        test::oracle::check(Z.as<Zonotope>(), theirs[i].member->Z);
    }
}

/// The three methods of a guard cut, each in the box of the sets and their principal axes.
std::vector<std::pair<std::string, alg::GuardIntersect>> aux_methods(bool equality) {
    const std::vector<alg::Enclose> both{alg::Enclose::box, alg::Enclose::pca};
    std::vector<std::pair<std::string, alg::GuardIntersect>> out{
        {"nondet", alg::NondetGuard{both, alg::CutBox::fm, 2}},
        {"nondet, no pass", alg::NondetGuard{both, alg::CutBox::fm, 0}},
        {"nondet, certificates", alg::NondetGuard{both, alg::CutBox::cert, 0}},
        {"con zonotope", alg::ConZonotopeGuard{both, 1, alg::CutBox::fm, 2}},
        {"con zonotope, certificates", alg::ConZonotopeGuard{both, 1, alg::CutBox::cert, 0}}};
    if (equality) {
        out.emplace_back("girard", alg::ZonoGirard{both});
    }
    return out;
}

/// Sets that reach the guard x_1 <= b (or x_1 = b) to different extent: by a hair, at a corner,
/// not at all; alone, as a union and as the members of one bundle.
void aux_certified_cuts() {
    const auto zono = [](double x, double y, double r) {
        return Zonotope(Tensor::from_data({x, y}, {2}),
                        Tensor::from_data({r, 0.0, r / 2, r}, {2, 2}));
    };
    const Zonotope low = zono(0.0, 0.0, 0.25), mid = zono(0.5, 0.25, 0.25),
                   far = zono(2.0, 0.0, 0.25);
    test::oracle::run("location.guardCut", [&](test::oracle::Random &) {
        // a halfspace and a segment at offsets around the end of the first set
        for (const double b : {-0.375, -0.375 - 1e-12, -0.375 + 1e-12, 0.0, 0.3}) {
            for (const bool equality : {false, true}) {
                const Tensor row = Tensor::from_data({1.0, 0.0}, {1, 2}),
                             off = Tensor::from_data({b}, {1});
                const Polytope guard = equality
                                           ? Polytope(Tensor::from_data({0.0, 1.0}, {1, 2}),
                                                      Tensor::from_data({0.125}, {1}), row, off)
                                           : Polytope(row, off);
                for (const auto &[what, method] : aux_methods(equality)) {
                    // the duals of an infeasible program are not unique: either may keep a box
                    if (b < -0.375 && what == "nondet, certificates") {
                        continue;
                    }
                    const std::string at = what + " at " + std::to_string(b);
                    aux_certified(at + " alone", {{low}}, guard, method);
                    aux_certified(at + " union", {{low}, {mid}, {far}}, guard, method);
                    aux_certified(at + " missing first", {{far}, {low}}, guard, method);
                    aux_certified(at + " bundle", {{low, mid}}, guard, method);
                    aux_certified(at + " disjoint bundle", {{low, far}, {mid}}, guard, method);
                    aux_certified(at + " none", {{far}}, guard, method);
                }
            }
        }
        // more generators than the order keeps, inexact in binary: the passes agree bit for bit
        const auto many = [](double x, double y) {
            return Zonotope(
                Tensor::from_data({x, y}, {2}),
                Tensor::from_data({0.3, 0.1, -0.07, 0.2, 0.11, -0.13, 0.05, 0.09, 0.021, 0.017},
                                  {5, 2}));
        };
        const Polytope slant(Tensor::from_data({1.0, 0.3}, {1, 2}), Tensor::from_data({0.1}, {1}));
        for (const auto &[what, method] : aux_methods(false)) {
            if (what == "nondet, certificates" || what == "con zonotope, certificates") {
                continue;
            }
            aux_certified(what + " many", {{many(0.1, 0.2)}}, slant, method);
            aux_certified(what + " many bundle", {{many(0.1, 0.2), many(0.15, 0.1)}}, slant,
                          method);
        }
        // rows that each reach the box of the set but not together: the factors have no range
        const Polytope corner(Tensor::from_data({1.0, 1.0, -1.0, 1.0}, {2, 2}),
                              Tensor::from_data({-0.3, -0.3}, {2}));
        // x_1 <= -0.1 and x_1 >= 0.1: the set reaches either row, no point of it both
        const Polytope strip(Tensor::from_data({1.0, 0.0, -1.0, 0.0}, {2, 2}),
                             Tensor::from_data({-0.1, -0.1}, {2}));
        for (const auto &[what, method] : aux_methods(false)) {
            aux_certified(what + " strip", {{low}}, strip, method);
            aux_certified(
                what + " strip on a line", {{low}},
                Polytope(Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({-0.1}, {1}),
                         Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({0.1}, {1})),
                method);
            aux_certified(what + " corner", {{low}}, corner, method);
            aux_certified(what + " corner union", {{low}, {mid}}, corner, method);
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    aux_certified_cuts();
    // nondetGuard: the parallelotope of the sets, cut and boxed in two bases
    test::oracle::run("location.guardIntersect_nondetGuard", [](test::oracle::Random &rnd) {
        for (const int64_t n : {2, 3}) {
            for (const bool hyperplane : {false, true}) {
                const Tensor x0 = rnd.point(n);
                std::vector<Zonotope> sets;
                std::vector<Set> reach;
                aux_sets(rnd, x0, n, sets, reach);
                const Polytope guard = aux_guard(rnd, x0, n, hyperplane);
                const std::vector<Tensor> bases = aux_bases(rnd, n);
                // no pass, one, and several (the oracle's cost grows like (factors)^k)
                for (const int k : {0, 2}) {
                    const std::optional<Set> mine = priv_guard_intersect_nondet_guard(
                        reach, guard, bases, alg::CutBox::fm, k, true);
                    const lean::ZonoBundle theirs = lean::Location::guard_intersect_nondet_guard(
                        bases, sets.front(), sets, guard, k);
                    test::check(mine.has_value(), "nondetGuard: the cut is not empty");
                    if (mine) {
                        test::oracle::check(mine->as<ZonoBundle>(), theirs);
                    }
                }
            }
        }
    });
    // conZonotope: each reduced set cut and boxed, the boxes joined
    test::oracle::run("location.guardIntersect_conZonotope", [](test::oracle::Random &rnd) {
        for (const int64_t n : {2, 3}) {
            for (const bool hyperplane : {false, true}) {
                const Tensor x0 = rnd.point(n);
                std::vector<Zonotope> sets;
                std::vector<Set> reach;
                aux_sets(rnd, x0, n, sets, reach);
                const Polytope guard = aux_guard(rnd, x0, n, hyperplane);
                const std::vector<Tensor> bases = aux_bases(rnd, n);
                for (const int k : {0, 2}) {
                    // reduced to order 1 first: n + 2 generators of n dimensions are order > 1
                    const std::optional<Set> mine = priv_guard_intersect_con_zonotope(
                        reach, guard, bases, 1, alg::CutBox::fm, k, true);
                    const lean::ZonoBundle theirs = lean::Location::guard_intersect_con_zonotope(
                        bases, sets.front(), sets, guard, 1, k);
                    test::check(mine.has_value(), "conZonotope: the cut is not empty");
                    if (mine) {
                        test::oracle::check(mine->as<ZonoBundle>(), theirs);
                    }
                }
            }
        }
    });
    // the certificate boxes: exactly where the dual solution is unique and dyadic
    test::oracle::run("location.guardIntersect_nondetGuard", [](test::oracle::Random &) {
        // the dyadic sets, the guard and the bases
        std::vector<Zonotope> sets;
        std::vector<Set> reach;
        Polytope guard = Polytope(Tensor::eye(2), Tensor::zeros({2}));
        std::vector<Tensor> bases;
        aux_dyadic(sets, reach, guard, bases);
        const std::optional<Set> cert =
            priv_guard_intersect_nondet_guard(reach, guard, bases, alg::CutBox::cert, 0, true);
        test::check(cert.has_value(), "nondetGuard cert: the cut is not empty");
        if (cert) {
            test::oracle::check(cert->as<ZonoBundle>(),
                                lean::Location::guard_intersect_nondet_guard(
                                    bases, sets.front(), sets, guard, 0, "cert"));
        }
        // both boxes: the certificates cut with two passes
        const std::optional<Set> both =
            priv_guard_intersect_nondet_guard(reach, guard, bases, alg::CutBox::both, 2, true);
        test::check(both.has_value(), "nondetGuard both: the cut is not empty");
        if (both) {
            test::oracle::check(both->as<ZonoBundle>(),
                                lean::Location::guard_intersect_nondet_guard(
                                    bases, sets.front(), sets, guard, 2, "both"));
        }
    });
    // flat sets: the second coordinate of the cut box is one point, which is not empty
    test::oracle::run("location.guardIntersect_nondetGuard", [](test::oracle::Random &) {
        const std::vector<Zonotope> sets = {
            Zonotope(Tensor::from_data({0.25, 0.125}, {2}),
                     Tensor::from_data({0.5, 0.0, 0.125, 0.0}, {2, 2})),
            Zonotope(Tensor::from_data({0.125, 0.125}, {2}),
                     Tensor::from_data({0.25, 0.0, 0.5, 0.0}, {2, 2}))};
        const std::vector<Set> reach(sets.begin(), sets.end());
        const Polytope guard(Tensor::from_data({1.0, 0.0}, {1, 2}),
                             Tensor::from_data({0.3125}, {1}));
        const std::vector<Tensor> bases = {Tensor::eye(2),
                                           Tensor::from_data({0.0, 1.0, 1.0, 0.0}, {2, 2})};
        const std::optional<Set> both =
            priv_guard_intersect_nondet_guard(reach, guard, bases, alg::CutBox::both, 2, true);
        test::check(both.has_value(), "nondetGuard flat: the cut is not empty");
        if (both) {
            test::oracle::check(both->as<ZonoBundle>(),
                                lean::Location::guard_intersect_nondet_guard(
                                    bases, sets.front(), sets, guard, 2, "both"));
        }
    });
    test::oracle::run("location.guardIntersect_conZonotope", [](test::oracle::Random &) {
        // the dyadic sets, the guard and the bases
        std::vector<Zonotope> sets;
        std::vector<Set> reach;
        Polytope guard = Polytope(Tensor::eye(2), Tensor::zeros({2}));
        std::vector<Tensor> bases;
        aux_dyadic(sets, reach, guard, bases);
        const std::optional<Set> cert =
            priv_guard_intersect_con_zonotope(reach, guard, bases, 1, alg::CutBox::cert, 0, true);
        test::check(cert.has_value(), "conZonotope cert: the cut is not empty");
        if (cert) {
            test::oracle::check(cert->as<ZonoBundle>(),
                                lean::Location::guard_intersect_con_zonotope(
                                    bases, sets.front(), sets, guard, 1, 0, "cert"));
        }
        // both boxes: the certificates cut with two passes
        const std::optional<Set> both =
            priv_guard_intersect_con_zonotope(reach, guard, bases, 1, alg::CutBox::both, 2, true);
        test::check(both.has_value(), "conZonotope both: the cut is not empty");
        if (both) {
            test::oracle::check(both->as<ZonoBundle>(),
                                lean::Location::guard_intersect_con_zonotope(
                                    bases, sets.front(), sets, guard, 1, 2, "both"));
        }
    });
    return test::finish("lean location guardIntersect with polytope guards");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
