// test_lean_location_pot_int - the guards a set may meet against the CORALean oracle
//
// The (transition, set) pairs of CORA.cpp's potInt are the oracle's `location.potInt`: a set meets
// a guard unless a row of the guard lies strictly beyond its support function. The transitions into
// the final location are skipped, and the pairs come guard by guard. A guard with an equality row
// separates a set on either side of the hyperplane (CORALean tests both halves of the row).
//
// potOut of boxes under a box invariant is the oracle's `location.potOut`, bit for bit the bounds:
// the sets in the ranges cut, the last one dropped if it is cut to nothing (`Location.potOut`,
// `Location.potOut_outer`). Boxes only; a last set outside the ranges always meets the invariant
// here, since the oracle would drop one that does not and CORA.cpp keeps it.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       09-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/potInt.m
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
        // every second set in the middle misses the invariant, the last one where it is cut
        bool last_cut = false;
        for (const auto &range : cut) {
            last_cut = last_cut || range[1] == 3;
        }
        std::vector<Set> R;
        std::vector<double> lo(static_cast<std::size_t>(4 * n)), up(lo.size());
        for (int k = 0; k < 4; ++k) {
            const bool meets = k == 3 ? !(last_cut && trial % 2 == 0) : (k + trial) % 3 != 0;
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
            test::oracle::check(mine, theirs);
            hit += mine.size() / 2;
            scanned += 2 * sets.size();
        }
        test::check(hit > 0 && hit < scanned,
                    "location.potInt: some sets meet a guard and some do not");
    });
    test::oracle::run("location.potOut", aux_pot_out);
    return test::finish("lean location potInt");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
