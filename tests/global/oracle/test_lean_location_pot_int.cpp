// test_lean_location_pot_int - the guards a set may meet against the CORALean oracle
//
// The (transition, set) pairs of CORA.cpp's potInt are the oracle's `location.potInt`: a set meets
// a guard unless a row of the guard lies strictly beyond its support function. The transitions into
// the final location are skipped, and the pairs come guard by guard. A guard with an equality row
// separates a set on either side of the hyperplane (CORALean tests both halves of the row).
//
// potOut of boxes under a box invariant is the oracle's `location.potOut`, bit for bit the bounds:
// the sets in the ranges cut, the last one dropped if it misses the invariant, in a range
// or not (`Location.potOut`, `Location.potOut_outer`). Boxes only.
//
// The time point that the reach takes for a hyperplane crossed by a linear flow (priv_pin_crossing,
// CORA's time-triggered branch of potInt) is the oracle's `location.pinCrossing`, bit for bit: the
// widened set and the times of the crossing, and both find none where the flow has no sign across
// the guard or the sets are too far from it.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       09-November-2026
// Last update:   30-December-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/potInt.m [one-sided]
// ORACLE: hybridDynamics/@location/potOut.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A guard of p random rows, each offset near the lowest value of a set of the batch along it: some
/// rows cut the sets and some lie beyond them; with `equality` a hyperplane through the region of
/// the sets, so that some sets lie on either side of it.
Polytope aux_guard(test::oracle::Random &rnd, const std::vector<Zonotope> &sets, int64_t n,
                   int64_t p, bool equality) {
    const Tensor A = rnd.matrix(p, n);
    std::vector<double> b(static_cast<std::size_t>(p));
    for (int64_t i = 0; i < p; ++i) {
        const Zonotope &S = sets[std::size_t(i) % sets.size()];
        const Tensor row = A.slice(-2, i, i + 1).squeeze(-2);
        b[std::size_t(i)] = -S.support_function(-row).item() + rnd.uniform(-1, 1);
    }
    if (!equality) {
        return {A, Tensor::from_data(b, {p})};
    }
    const Tensor Ae = rnd.matrix(1, n);
    const Tensor be =
        Ae.matmul(sets.front().center().expand_dims(-1)).squeeze(-1) + rnd.uniform(-2.0, 2.0);
    return {A, Tensor::from_data(b, {p}), Ae, be};
}

/// The bounds of a cut set: the tightest of the rows +-e_i x <= b of the polytope.
std::pair<std::vector<double>, std::vector<double>> aux_bounds(const Polytope &P, int64_t n) {
    const Polytope::Constraints C = P.constraints();
    const std::vector<double> A = C.A.data(), b = C.b.data();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> lo(static_cast<std::size_t>(n), -inf), up(static_cast<std::size_t>(n), inf);
    for (std::size_t i = 0; i < b.size(); ++i) {
        for (std::size_t j = 0; j < std::size_t(n); ++j) {
            const double a = A[i * std::size_t(n) + j];
            if (a == 1) {
                up[j] = std::min(up[j], b[i]);
            } else if (a == -1) {
                lo[j] = std::max(lo[j], -b[i]);
            }
        }
    }
    return {lo, up};
}

/// A box of the invariant x in [-1, 1]^n: meeting it, or beyond it along one axis.
Interval aux_box(test::oracle::Random &rnd, int64_t n, bool meets) {
    std::vector<double> lo, up;
    for (int64_t j = 0; j < n; ++j) {
        const double c = !meets && j == 0 ? 4.0 : rnd.uniform(-1.0, 1.0);
        const double r = rnd.uniform(0.1, 1.5);
        lo.push_back(c - r);
        up.push_back(c + r);
    }
    return Interval(Tensor::from_data(lo, {n}), Tensor::from_data(up, {n}));
}

void aux_pot_out(test::oracle::Random &rnd) {
    const std::vector<std::vector<std::array<int64_t, 2>>> ranges{
        {{0, 3}}, {{1, 2}}, {{0, 0}, {3, 3}}, {{2, 3}}, {{0, 1}}};
    for (int trial = 0; trial < 20; ++trial) {
        const int64_t n = 2 + trial % 2;
        const auto &cut = ranges[std::size_t(trial) % ranges.size()];
        std::vector<double> rows(static_cast<std::size_t>(2 * n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            rows[std::size_t(j * n + j)] = 1;
            rows[std::size_t((n + j) * n + j)] = -1;
        }
        const Polytope inv(Tensor::from_data(rows, {2 * n, n}), Tensor::ones({2 * n}));
        const Location loc("l", inv, {}, LinearSys(Tensor::zeros({n, n})));
        // every third set of the others misses the invariant, every second time the last one
        std::vector<Set> R;
        std::vector<double> lo(static_cast<std::size_t>(4 * n)), up(lo.size());
        for (int k = 0; k < 4; ++k) {
            const bool meets = k == 3 ? trial % 4 < 2 : (k + trial) % 3 != 0;
            const Interval I = aux_box(rnd, n, meets);
            R.emplace_back(I);
            for (std::size_t j = 0; j < std::size_t(n); ++j) {
                lo[j * 4 + std::size_t(k)] = I.inf().data()[j];
                up[j * 4 + std::size_t(k)] = I.sup().data()[j];
            }
        }
        // both sides cut the same ranges, CORA.cpp set by set and the oracle on one matrix
        const std::vector<Set> mine = loc.pot_out(R, cut);
        std::vector<std::vector<int64_t>> pairs;
        for (const auto &range : cut) {
            pairs.push_back({range[0], range[1]});
        }
        const Interval boxes(Tensor::from_data(lo, {n, 4}), Tensor::from_data(up, {n, 4}));
        const lean::Reply reply = lean::ask(
            "location.potOut",
            {{"invariant", lean::Interval(Interval(-Tensor::ones({n}), Tensor::ones({n})))},
             {"R", lean::Interval(boxes)},
             {"ranges", pairs}});
        // the sets that are left, each by its bounds
        const std::vector<lean::Reply> theirs = reply.list("R");
        test::check(mine.size() == theirs.size(), "potOut: the count of sets");
        for (std::size_t k = 0; k < mine.size() && k < theirs.size(); ++k) {
            std::pair<std::vector<double>, std::vector<double>> bounds;
            if (mine[k].class_id() == ClassId::interval) {
                const Interval &I = mine[k].as<Interval>();
                bounds = {I.inf().data(), I.sup().data()};
            } else {
                bounds = aux_bounds(mine[k].as<Polytope>(), n);
            }
            test::check(bounds.first == theirs[k].get<lean::Tensor>("inf").gather().data(),
                        "potOut: the lower bounds");
            test::check(bounds.second == theirs[k].get<lean::Tensor>("sup").gather().data(),
                        "potOut: the upper bounds");
        }
    }
}

/// A set near the point p: one zonotope with small generators, or a bundle of two.
Set aux_near(test::oracle::Random &rnd, const Tensor &p, double radius, bool bundle) {
    const auto one = [&] { return Zonotope(p, rnd.matrix(3, p.shape()[0]) * radius); };
    return bundle ? priv_bundle({one(), one()}) : Set(one());
}

/// The generators of Z without the zero ones, one after the other: the oracle's box keeps them.
std::vector<double> aux_nonzero(const Zonotope &Z) {
    const std::vector<double> G = Z.generators().data();
    const auto n = std::size_t(Z.dim());
    std::vector<double> out;
    for (std::size_t g = 0; g < G.size(); g += n) {
        const auto first = G.begin() + std::ptrdiff_t(g);
        if (std::any_of(first, first + std::ptrdiff_t(n), [](double v) { return v != 0.0; })) {
            out.insert(out.end(), first, first + std::ptrdiff_t(n));
        }
    }
    return out;
}

/// One crossing of n states, pinned or not on both sides alike; whether it is pinned. With
/// `clock`, x1' = 1 reaches the guard x1 = dt exactly, so the set there is not widened.
bool aux_pin_case(test::oracle::Random &rnd, int64_t n, bool near, bool bundle,
                  bool clock = false) {
    // 1. a flow that moves along the normal: x' = A x + v with v about 3 normal
    const Tensor e1 = Tensor::eye(n).slice(-2, 0, 1).squeeze(-2);
    const Tensor normal = clock ? e1 : rnd.point(n) + 0.25;
    const Tensor A = rnd.matrix(n, n) * (clock ? 0.0 : 0.0625);
    const Zonotope U(clock ? e1 : normal * 3.0,
                     clock ? Tensor::zeros({0, n}) : rnd.matrix(2, n) * 0.0625);
    // 2. two steps of 0.25 around the hyperplane, which lies at the end of the first one
    const double dt = 0.25;
    const double speed = clock ? 1.0 : 3.0;
    const Tensor x0 = rnd.point(n) * (clock ? 0.0 : 0.125), x1 = x0 + normal * (speed * dt);
    const Tensor x2 = x1 + normal * (speed * dt);
    const double radius = clock ? 0.0 : 1e-6;
    ReachSet<Set> R;
    R.time_point = {aux_near(rnd, x0, radius, bundle), aux_near(rnd, x1, radius, bundle),
                    aux_near(rnd, x2, radius, bundle)};
    R.time_point_times = {{0, 0}, {dt, dt}, {2 * dt, 2 * dt}};
    R.time_interval = {aux_near(rnd, (x0 + x1) * 0.5, 0.125, bundle),
                       aux_near(rnd, (x1 + x2) * 0.5, 0.125, bundle)};
    R.time_interval_times = {{0, dt}, {dt, 2 * dt}};
    const double off = clock ? 0.0 : 1e-5;
    const double gamma =
        normal.expand_dims(0).matmul(x1.expand_dims(-1)).sum(0).item() + (near ? off : 0.25);
    const Polytope plane(Tensor::from_data({}, {0, n}), Tensor::from_data({}, {0}),
                         normal.expand_dims(0), Tensor::from_data({gamma}, {1}));
    const Location loc("l", Polytope::inf(n), {Transition(plane, LinearReset(rnd.matrix(n, n)), 1)},
                       LinearSys(A));
    const GuardHits hits{{0, 0}, {0, 1}, false};
    // 3. CORA.cpp's pin
    const auto mine = priv_pin_crossing(loc, R, hits, U, false);
    // 4. the oracle's, on the members of the same windows
    std::vector<Zonotope> sets, stops;
    std::vector<int64_t> counts;
    for (std::size_t j = 0; j < 2; ++j) {
        const std::vector<Zonotope> over = priv_zonotopes(R.time_interval[j]);
        const std::vector<Zonotope> at = priv_zonotopes(R.time_point[j + 1]);
        counts.push_back(int64_t(over.size()));
        sets.insert(sets.end(), over.begin(), over.end());
        stops.insert(stops.end(), at.begin(), at.end());
    }
    const auto theirs =
        lean::Location::pin_crossing(A, U, normal, gamma, dt, priv_zonotopes(R.time_point[0]),
                                     counts, sets, stops, {0, dt}, {dt, 2 * dt});
    test::check(mine.has_value() == theirs.has_value(), "pinCrossing: pinned on both or neither");
    if (!mine || !theirs) {
        return false;
    }
    // 5. the set member by member, and the times
    const std::vector<Zonotope> parts = priv_zonotopes(mine->R.time_point.front());
    const std::vector<lean::Zonotope> &others = theirs->first.zonotopes();
    test::check(parts.size() == others.size(), "pinCrossing: as many members");
    for (std::size_t k = 0; k < std::min(parts.size(), others.size()); ++k) {
        const Zonotope Z = others[k].gather().first;
        test::check(parts[k].center().data() == Z.center().data(), "pinCrossing: the center");
        test::check(aux_nonzero(parts[k]) == aux_nonzero(Z), "pinCrossing: the generators");
    }
    test::check(mine->R.time_point_times[0][0] == theirs->second.first &&
                    mine->R.time_point_times[0][1] == theirs->second.second,
                "pinCrossing: the times of the crossing");
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("location.potInt", [](test::oracle::Random &rnd) {
        std::size_t hit = 0, scanned = 0; // the pairs found, and those of the two scanned guards
        for (const int64_t n : {2, 3}) {
            std::vector<Zonotope> sets;
            std::vector<Set> reach;
            for (int k = 0; k < 6; ++k) {
                sets.push_back(rnd.zonotope(n, n + 2));
                reach.emplace_back(sets.back());
            }
            // three guards into the locations 1, 2 and 3; the transitions into 2 are skipped
            std::vector<Polytope> guards;
            std::vector<Transition> transitions;
            const std::vector<int64_t> targets = {1, 2, 3};
            for (const int64_t target : targets) {
                guards.push_back(aux_guard(rnd, sets, n, 2 + target % 2, target != 2));
                transitions.emplace_back(guards.back(), LinearReset(rnd.matrix(n, n)), target);
            }
            const Location loc("l", Polytope::inf(n), transitions, LinearSys(rnd.matrix(n, n)));
            ReachSet<Set> R;
            R.time_interval = reach;
            R.time_point = reach;
            // CORA.cpp's scan of every guard against every set
            const GuardHits hits = priv_pot_int(loc, R, {2});
            // the pairs, flattened
            std::vector<int64_t> mine, theirs;
            for (std::size_t k = 0; k < hits.sets.size(); ++k) {
                mine.push_back(hits.transitions[k]);
                mine.push_back(hits.sets[k]);
            }
            for (const std::vector<int64_t> &pair :
                 lean::Location::pot_int(guards, targets, 2, sets)) {
                theirs.insert(theirs.end(), pair.begin(), pair.end());
            }
            // the same pairs in the same order
            test::oracle::check(mine, theirs);
            hit += mine.size() / 2;
            scanned += 2 * sets.size();
        }
        test::check(hit > 0 && hit < scanned,
                    "location.potInt: some sets meet a guard and some do not");
    });
    test::oracle::run("location.pinCrossing", [](test::oracle::Random &rnd) {
        int pinned = 0;
        for (const int64_t n : {2, 3}) {
            for (const bool bundle : {false, true}) {
                pinned += aux_pin_case(rnd, n, true, bundle) ? 1 : 0;
                test::check(!aux_pin_case(rnd, n, false, bundle),
                            "pinCrossing: none for sets far from the guard");
            }
        }
        test::check(pinned > 0, "pinCrossing: a crossing at a step is pinned");
        test::check(aux_pin_case(rnd, 2, true, false, true),
                    "pinCrossing: a clock at its step is pinned");
    });
    test::oracle::run("location.potOut", aux_pot_out);
    return test::finish("lean location potInt");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
