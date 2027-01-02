// test_parallel_hybrid_automaton_reach - reachable sets of a parallel hybrid automaton
//
// The reachable sets of the thermostats are those of the flat automaton built by hand, and they
// hold random runs (fixed seed). CORA's unit test reach_02: instant transitions equal the resets
// merged by hand. A cycle of instant jumps is a livelock that stops the analysis; the method
// zonoGirard refuses a guard without a hyperplane.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/reach.m
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_instantTransition.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/private/priv_instantTransition.m
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_checkLivelock.m
// CORA: hybridDynamics/@location/instantReset.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/reach.m
// PROPERTY: hybridDynamics/@location/instantReset.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/private/priv_checkLivelock.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The same sets as the flat automaton.
void sets_equal_flat() {
    const Zonotope R0(vec({1.5, 2.0}), Tensor::from_data({0.05, 0.0, 0.0, 0.05}, {2, 2}));
    const Zonotope U(vec({0.2}), Tensor::from_data({0.05}, {1, 1}));
    // no proven reach for a parallel automaton: without the swap the flat one takes the same steps
    auto options = test::hybrid_alg();
    options.time_point_swap = false;
    const HybridReachSet Rp = test::thermostats().reach(
        {.initial_set = R0, .start_locations = {0, 0}, .t_final = 2.0, .input_set = U}, options);
    const HybridReachSet Rf =
        test::flat().reach({.initial_set = R0, .t_final = 2.0, .input_set = {U}}, options);
    bool same = Rp.branches.size() == Rf.branches.size();
    // branch by branch: the location and the last time-interval set
    for (std::size_t b = 0; same && b < Rp.branches.size(); ++b) {
        const ReachSet<Set> &p = Rp.branches[b], &f = Rf.branches[b];
        const Interval Ip = p.time_interval.back()->interval();
        const Interval If = f.time_interval.back()->interval();
        same = p.location == f.location && p.time_interval.size() == f.time_interval.size() &&
               close(Ip.inf(), If.inf(), 1e-10) && close(Ip.sup(), If.sup(), 1e-10);
    }
    check(same && Rp.branches.size() >= 3, "reach: the branches of the flat automaton");
}

/// The sets hold random runs from the initial set under the input set.
void sets_hold_runs() {
    const ParallelHybridAutomaton P = test::thermostats();
    const ParallelReachProblem problem{
        .initial_set = Zonotope(vec({1.8, 2.8}), Tensor::from_data({0.05, 0, 0, 0.05}, {2, 2})),
        .start_locations = {0, 0},
        .t_final = 2.5,
        .input_set = Zonotope(vec({0.2}), Tensor::from_data({0.05}, {1, 1}))};
    const HybridReachSet R = P.reach(problem, test::hybrid_alg());
    Rng rng(31);
    const Trajectory T = P.simulate_random(problem, 20, rng, 0.05);
    const std::vector<double> x = T.x()->data();
    const auto K = int64_t(T.t().size());
    bool all = true;
    // every point of every run
    for (int64_t k = 0; k < 20 * K; ++k) {
        const auto at = std::size_t(k);
        all = all && test::covered(R, T.t()[std::size_t(k % K)], vec({x[2 * at], x[2 * at + 1]}));
    }
    check(all, "reach: the sets hold the random runs");
}

/// CORA's reach_02: a component with instant transitions equals the resets merged by hand.
void cora_instant_transitions() {
    const Polytope g1 = test::plane({1, 0}, 1), g3 = test::plane({-1, 0}, 1);
    const Polytope full = Polytope::inf(2);
    const HybridAutomaton H1("H1", {test::box_location("right", {1, 0}, g1, {0, 0.15}, 1),
                                    test::box_location("up", {0, 1}, full, {-0.5, 0}, 2),
                                    test::box_location("left", {-1, 0}, g3, {0, 0.15}, 3),
                                    test::box_location("down", {0, -1}, full, {0.5, 0}, 0)});
    const HybridAutomaton H2("H2", {test::box_location("right", {1, 0}, g1, {-0.5, 0.15}, 1),
                                    test::box_location("left", {-1, 0}, g3, {0.5, 0.15}, 0)});
    const ParallelReachProblem problem{
        .initial_set = Zonotope(vec({0, -0.75}), Tensor::from_data({0.05, 0, 0, 0.05}, {2, 2})),
        .start_locations = {0},
        .t_final = 4.0};
    const HybridReachSet R1 = ParallelHybridAutomaton("p1", {H1}, {{InputBind{-1, 0}}})
                                  .reach(problem, test::hybrid_alg());
    const HybridReachSet R2 = ParallelHybridAutomaton("p2", {H2}, {{InputBind{-1, 0}}})
                                  .reach(problem, test::hybrid_alg());
    std::vector<const ReachSet<Set> *> flowed;
    // the branches that flow (not the instant ones)
    for (const ReachSet<Set> &b : R1.branches) {
        if (b.algorithm != "instant") {
            flowed.push_back(&b);
        }
    }
    bool same = flowed.size() == R2.branches.size() && R1.branches.size() > R2.branches.size();
    for (std::size_t i = 0; same && i < flowed.size(); ++i) {
        same = close(flowed[i]->time_point.back()->interval().inf(),
                     R2.branches[i].time_point.back()->interval().inf(), 1e-9);
    }
    check(same, "reach: CORA's unit test 02, instant transitions");
}

/// Instant transitions without label of two components fire together: the resets read the states
/// before any of them, so x_a := x_b and x_b := x_a swap the states (one after the other they
/// would end with both equal).
void instant_jumps_together() {
    const Tensor zero = Tensor::zeros({1, 1});
    const auto component = [&](const std::string &name) {
        const LinearSys still(zero, zero);
        const LinearReset other(zero, test::m1(1), vec({0.0}));
        const Polytope full = Polytope::inf(1);
        return HybridAutomaton(name, {Location("a", full, {Transition(full, other, 1)}, still),
                                      Location("b", full, {}, still)});
    };
    const ParallelHybridAutomaton P("swap", {component("A"), component("B")},
                                    {{InputBind{1, 0}}, {InputBind{0, 0}}});
    const HybridReachSet R =
        P.reach({.initial_set = Zonotope(vec({1.0, 2.0}), Tensor::eye(2) * 0.1),
                 .start_locations = {0, 0},
                 .t_final = 1.0},
                test::hybrid_alg());
    // one jump swaps the states
    const Interval end = R.branches.back().time_point.back()->interval();
    check(R.branches.size() == 2 && R.branches.back().location == P.location_index({1, 1}),
          "reach: both instant transitions in one jump");
    check(close(end.inf(), vec({1.9, 0.9}), 1e-12) && close(end.sup(), vec({2.1, 1.1}), 1e-12),
          "reach: the states are swapped");
    const Location product = P.location_product({0, 0});
    check(product.transitions().size() == 3 && product.transitions().front().is_instant() &&
              product.transitions().front().target() == P.location_index({1, 1}),
          "location_product: the joint jump first");
}

/// A problem without one initial set of the joint dimension, with a wrong input set, with two step
/// sizes or with a tuple out of range is refused; the final tuples stop the analysis.
void refusals_and_final_locations() {
    const ParallelHybridAutomaton P = test::thermostats();
    const Zonotope R0(vec({1.5, 2.0}), Tensor::from_data({0.05, 0.0, 0.0, 0.05}, {2, 2}));
    const Zonotope U(vec({0.2}), Tensor::from_data({0.05}, {1, 1}));
    const ParallelReachProblem good{
        .initial_set = R0, .start_locations = {0, 0}, .t_final = 2.0, .input_set = U};
    const auto refused = [&](ParallelReachProblem p, alg::HybridStandard a, Error::Id id) {
        return test::raises([&] { (void)P.reach(p, a); }, id);
    };
    ParallelReachProblem none = good;
    none.initial_set.reset();
    check(refused(none, test::hybrid_alg(), Error::wrong_value), "reach: no initial set");
    ParallelReachProblem wrong_dim = good;
    wrong_dim.initial_set = Zonotope(vec({1.0}), Tensor::from_data({0.05}, {1, 1}));
    check(refused(wrong_dim, test::hybrid_alg(), Error::wrong_value), "reach: the initial set");
    ParallelReachProblem wrong_input = good;
    wrong_input.input_set = Zonotope(vec({0.0, 0.0}), Tensor::eye(2));
    check(refused(wrong_input, test::hybrid_alg(), Error::dimension_mismatch),
          "reach: the input set");
    // two step sizes and a final tuple out of range
    alg::HybridStandard two = test::hybrid_alg();
    two.time_step = {0.01, 0.02};
    check(refused(good, two, Error::wrong_value), "reach: two step sizes");
    ParallelReachProblem bad_tuple = good;
    bad_tuple.final_locations = {{0, 5}};
    check(refused(bad_tuple, test::hybrid_alg(), Error::wrong_value), "reach: a final tuple");

    // a final tuple is entered but not left: no branch is analysed in it
    ParallelReachProblem stop = good;
    stop.final_locations = {{1, 0}};
    const HybridReachSet all = P.reach(good, test::hybrid_alg());
    const HybridReachSet cut = P.reach(stop, test::hybrid_alg());
    const int64_t index = P.location_index({1, 0});
    bool in_all = false, in_cut = false;
    for (const ReachSet<Set> &b : all.branches) {
        in_all = in_all || b.location == index;
    }
    for (const ReachSet<Set> &b : cut.branches) {
        in_cut = in_cut || b.location == index;
    }
    check(in_all && !in_cut && cut.branches.size() < all.branches.size(),
          "reach: the analysis stops at a final tuple");
}

/// A cycle of instant jumps is a livelock: the analysis stops there.
void livelock_stops() {
    const Polytope full = Polytope::inf(2);
    const HybridAutomaton loop("loop", {test::box_location("a", {0, 0}, full, {0, 0}, 1),
                                        test::box_location("b", {0, 0}, full, {0, 0}, 0)});
    const ParallelReachProblem problem{
        .initial_set = Zonotope(vec({0, -0.75}), Tensor::from_data({0.05, 0, 0, 0.05}, {2, 2})),
        .start_locations = {0},
        .t_final = 4.0};
    const HybridReachSet L = ParallelHybridAutomaton("l", {loop}, {{InputBind{-1, 0}}})
                                 .reach(problem, test::hybrid_alg());
    check(L.branches.size() == 3 && !L.branches.back().completed, "priv_checkLivelock: stops");
}

/// Random chains of instant jumps that end in a cycle: the analysis stops as not completed exactly
/// when a location comes back at the same time, after each location once. A jump that waits for its
/// guard passes time, so the same cycle with one such jump is no livelock and reaches the horizon.
void random_cycles_of_jumps() {
    Rng rng(32);
    const Polytope full = Polytope::inf(2);
    for (int t = 0; t < 12; ++t) {
        // count locations; the last jumps back to `back`
        const int64_t count = 1 + t % 4;
        const int64_t back = int64_t(rng.uniform(0, 1) * double(count)) % count;
        const int64_t start = int64_t(rng.uniform(0, 1) * double(count)) % count;
        std::vector<Location> instant, waiting;
        for (int64_t i = 0; i < count; ++i) {
            const int64_t next = i + 1 < count ? i + 1 : back;
            const std::string name = "l" + std::to_string(i);
            const std::vector<double> w{rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)};
            instant.push_back(test::box_location(name, {0, 0}, full, w, next));
            // x1' = 1 from 0: the guard x1 = 0.5 is met after the time 0.5, the reset sets x1 = 0
            waiting.push_back(
                Location(name, Polytope(Interval(vec({-1, -1}), vec({1, 1}))),
                         {Transition(test::plane({1, 0}, 0.5),
                                     LinearReset(Tensor::from_data({0, 0, 0, 1}, {2, 2})), next)},
                         LinearSys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1})), vec({1, 0})));
        }
        const ParallelReachProblem problem{
            .initial_set = Zonotope(vec({0, 0}), Tensor::from_data({0.01, 0, 0, 0.01}, {2, 2})),
            .start_locations = {start},
            .t_final = 1.8};
        const HybridReachSet L =
            ParallelHybridAutomaton("l", {HybridAutomaton("loop", instant)}, {{InputBind{-1, 0}}})
                .reach(problem, test::hybrid_alg());
        // every location from the start to the end of the chain once, the cycle's first one twice
        const int64_t visited = start <= back ? count - start : count - back;
        bool stops = int64_t(L.branches.size()) == visited + 1 && !L.branches.back().completed;
        for (std::size_t b = 0; stops && b + 1 < L.branches.size(); ++b) {
            stops = L.branches[b].completed && L.branches[b].time_point_times[0][1] == 0.0;
        }
        check(stops, "priv_checkLivelock: a cycle without progress stops");
        const HybridReachSet P =
            ParallelHybridAutomaton("w", {HybridAutomaton("loop", waiting)}, {{InputBind{-1, 0}}})
                .reach(problem, test::hybrid_alg());
        bool runs = P.branches.size() >= 3;
        for (const ReachSet<Set> &b : P.branches) {
            runs = runs && b.completed;
        }
        check(runs, "priv_checkLivelock: a cycle with progress in time runs on");
    }
}

/// The method zonoGirard refuses a halfspace guard.
void halfspace_guard_refused() {
    const HybridAutomaton H(
        "H", {Location("on", test::half({1}, 2),
                       {Transition(test::half({-1}, -2), LinearReset(Tensor::eye(1)), 0)},
                       LinearSys(test::m1(-1), test::m1(1)), vec({3.0}))});
    // a start set below the guard x >= 2
    const ParallelReachProblem problem{.initial_set = Zonotope(vec({1.9}), test::m1(0.05)),
                                       .start_locations = {0},
                                       .t_final = 1.0,
                                       .input_set = Zonotope(vec({0.0}), test::m1(0.0))};
    check(test::raises(
              [&] {
                  ParallelHybridAutomaton("h", {H}, {{InputBind{-1, 0}}})
                      .reach(problem, test::hybrid_alg());
              },
              Error::wrong_value),
          "reach: zonoGirard needs a hyperplane guard");
}

/// With the checks off a valid problem gives the same branches.
void checks_off() {
    const ParallelReachProblem problem{
        .initial_set = Zonotope(vec({1.5, 2.0}), Tensor::from_data({0.05, 0, 0, 0.05}, {2, 2})),
        .start_locations = {0, 0},
        .t_final = 0.5,
        .input_set = Zonotope(vec({0.2}), Tensor::from_data({0.05}, {1, 1}))};
    const std::size_t on = test::thermostats().reach(problem, test::hybrid_alg()).branches.size();
    check(test::raises(
              [&] {
                  ParallelReachProblem wrong = problem;
                  wrong.t_final = -1.0;
                  test::thermostats().reach(wrong, test::hybrid_alg());
              },
              Error::wrong_value),
          "reach: t_final before t_start");
    // a start tuple and a specification location out of range
    check(test::raises(
              [&] {
                  ParallelReachProblem wrong = problem;
                  wrong.start_locations = {0, 2};
                  test::thermostats().reach(wrong, test::hybrid_alg());
              },
              Error::wrong_value) &&
              test::raises(
                  [&] {
                      test::thermostats().reach(
                          problem, test::hybrid_alg(),
                          {{specification::Specification::safe_set(Polytope::inf(2)), {7}}});
                  },
                  Error::wrong_value),
          "reach: a start tuple or a specification location out of range");
    ChecksScope off(false);
    check(test::thermostats().reach(problem, test::hybrid_alg()).branches.size() == on,
          "reach: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    sets_equal_flat();
    sets_hold_runs();
    refusals_and_final_locations();
    cora_instant_transitions();
    instant_jumps_together();
    livelock_stops();
    random_cycles_of_jumps();
    halfspace_guard_refused();
    checks_off();
    return test::finish("parallel hybrid automaton: reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
