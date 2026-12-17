// parallel_hybrid_automaton_testing - what the tests of ParallelHybridAutomaton share
//
// Syntax:
//           ParallelHybridAutomaton P = test::thermostats();   HybridAutomaton F = test::flat();
//
// Automata:
//           two thermostats, the second reading the state of the first and the first the global
//           input 0, and the flat automaton of four locations built from them by hand
//
// See also: testing.h

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace test {

/// The polytope a x <= b of one row.
inline cora::sets::Polytope half(const std::vector<double> &a, double b) {
    return cora::sets::Polytope(cora::Tensor::from_data(a, {1, int64_t(a.size())}), vec({b}));
}

/// The hyperplane a x = b, a guard of the method zonoGirard.
inline cora::sets::Polytope plane(const std::vector<double> &a, double b) {
    const auto n = int64_t(a.size());
    return cora::sets::Polytope(cora::Tensor::zeros({0, n}), cora::Tensor::zeros({0}),
                                cora::Tensor::from_data(a, {1, n}), vec({b}));
}

/// A 1-D matrix [v].
inline cora::Tensor m1(double v) { return cora::Tensor::from_data({v}, {1, 1}); }

/// The thermostats: x' = -x + 3 + u when on (x <= 2), x' = -x when off (x >= 1); y' = -y + 4 +
/// 0.5 x when on (y <= 3), y' = -0.5 y + 0.5 x when off (y >= 1.5); each switches at its bound.
inline cora::dynamics::ParallelHybridAutomaton thermostats() {
    const cora::dynamics::LinearReset id(cora::Tensor::eye(1));
    const cora::dynamics::HybridAutomaton A(
        "A", {cora::dynamics::Location("on", half({1}, 2),
                                       {cora::dynamics::Transition(plane({1}, 2), id, 1)},
                                       cora::dynamics::LinearSys(m1(-1), m1(1)), vec({3.0})),
              cora::dynamics::Location("off", half({-1}, -1),
                                       {cora::dynamics::Transition(plane({1}, 1), id, 0)},
                                       cora::dynamics::LinearSys(m1(-1)))});
    const cora::dynamics::HybridAutomaton B(
        "B", {cora::dynamics::Location("on", half({1}, 3),
                                       {cora::dynamics::Transition(plane({1}, 3), id, 1)},
                                       cora::dynamics::LinearSys(m1(-1), m1(0.5)), vec({4.0})),
              cora::dynamics::Location("off", half({-1}, -1.5),
                                       {cora::dynamics::Transition(plane({1}, 1.5), id, 0)},
                                       cora::dynamics::LinearSys(m1(-0.5), m1(0.5)))});
    return cora::dynamics::ParallelHybridAutomaton(
        "thermostats", {A, B},
        {{cora::dynamics::InputBind{-1, 0}}, {cora::dynamics::InputBind{0, 0}}});
}

/// The same automaton built by hand: location l1 + 2 l2, the jumps of A first.
inline cora::dynamics::HybridAutomaton flat() {
    const double a1[2] = {-1, -1}, c1[2] = {3, 0}, a2[2] = {-1, -0.5}, c2[2] = {4, 0};
    const cora::sets::Polytope inv1[2] = {half({1, 0}, 2), half({-1, 0}, -1)};
    const cora::sets::Polytope inv2[2] = {half({0, 1}, 3), half({0, -1}, -1.5)};
    const cora::sets::Polytope g1[2] = {plane({1, 0}, 2), plane({1, 0}, 1)};
    const cora::sets::Polytope g2[2] = {plane({0, 1}, 3), plane({0, 1}, 1.5)};
    const cora::dynamics::LinearReset id(cora::Tensor::eye(2));
    std::vector<cora::dynamics::Location> locs;
    for (int l2 = 0; l2 < 2; ++l2) {
        // the locations of A for this location of B
        for (int l1 = 0; l1 < 2; ++l1) {
            const cora::Tensor A = cora::Tensor::from_data({a1[l1], 0, 0.5, a2[l2]}, {2, 2});
            const cora::Tensor B = cora::Tensor::from_data({l1 == 0 ? 1.0 : 0.0, 0}, {2, 1});
            locs.emplace_back("flat", inv1[l1].intersect(inv2[l2]),
                              std::vector<cora::dynamics::Transition>{
                                  cora::dynamics::Transition(g1[l1], id, (1 - l1) + 2 * l2),
                                  cora::dynamics::Transition(g2[l2], id, l1 + 2 * (1 - l2))},
                              cora::dynamics::LinearSys(A, B), vec({c1[l1], c2[l2]}));
        }
    }
    return cora::dynamics::HybridAutomaton("flat", locs);
}

/// One step size, the zonotope-Girard guard intersection.
inline cora::dynamics::alg::HybridStandard hybrid_alg() {
    cora::dynamics::alg::HybridStandard a;
    a.time_step = {0.01};
    a.guard_intersect = cora::dynamics::alg::ZonoGirard{};
    return a;
}

/// One location of x' = c in the box [-1, 1]^2, left through the guard by the reset x + w.
inline cora::dynamics::Location box_location(const std::string &name, const std::vector<double> &c,
                                             const cora::sets::Polytope &guard,
                                             const std::vector<double> &w, int64_t target) {
    return cora::dynamics::Location(
        name, cora::sets::Polytope(cora::sets::Interval(vec({-1, -1}), vec({1, 1}))),
        {cora::dynamics::Transition(
            guard, cora::dynamics::LinearReset(cora::Tensor::eye(2), std::nullopt, vec(w)),
            target)},
        cora::dynamics::LinearSys(cora::Tensor::zeros({2, 2}), cora::Tensor::zeros({2, 1})),
        vec(c));
}

/// Whether some time-interval set of R whose time range holds t contains the point p (2-D).
inline bool covered(const cora::dynamics::HybridReachSet &R, double t, const cora::Tensor &p) {
    for (const cora::dynamics::ReachSet<cora::sets::Set> &b : R.branches) {
        for (std::size_t k = 0; k < b.time_interval.size(); ++k) {
            const cora::dynamics::TimeRange &range = b.time_interval_times[k];
            if (t >= range[0] - 1e-12 && t <= range[1] + 1e-12 &&
                cora::sets::contains(*b.time_interval[k],
                                     cora::sets::Zonotope(p, p.zeros_like({0, 2})), 1e-9)) {
                return true;
            }
        }
    }
    return false;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
