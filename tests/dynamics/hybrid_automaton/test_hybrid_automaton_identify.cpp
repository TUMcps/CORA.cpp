// test_hybrid_automaton_identify - hybridAutomaton identify and bestInitialMode
//
// From exact runs of the bouncing ball (the runs of the MATLAB reference): one location with the
// flow of the ball, its floor as the exit surface and the reset v := -0.75 v; the runs of the
// automaton are closer to the data than those of MATLAB CORA's identify. From runs of CORA's room
// heating (fixed seed): its four locations, the flow in three of them (in the fourth, room 1 stays
// between 20 and 21, which leaves its row of A barely determined), and runs close to the data over
// a second and near it over six. best_initial_location picks the location a run starts in
// where two invariants hold its first state. Wrong data are refused.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/identify.m
// CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTreeLearning.m
// PROPERTY: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTreeLearning.m
// CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_clustering.m
// CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTree2automaton.m
// CORA: hybridDynamics/@hybridAutomaton/bestInitialMode.m
// PROPERTY: hybridDynamics/@hybridAutomaton/identify.m
// PROPERTY: hybridDynamics/@hybridAutomaton/bestInitialMode.m
// PROPERTY: hybridDynamics/@hybridAutomaton/private/priv_identify_clustering.m
// PROPERTY: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTree2automaton.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/hybrid_automaton/hybrid_testing.h"
#include "dynamics/hybrid_automaton/matlab_reference_identify.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

namespace ref = matlab_reference_identify;

/// The mean distance over the first `seconds` of the runs of HA from the first states of the data
/// x (M, K, n) under u (M, K - 1, m) to the data, each run from its best initial location.
double aux_error(const HybridAutomaton &HA, const Tensor &x, const std::optional<Tensor> &u,
                 double dt, double seconds) {
    const int64_t M = x.shape()[0], K = int64_t(std::round(seconds / dt)) + 1;
    double total = 0;
    for (int64_t m = 0; m < M; ++m) {
        const Tensor run = x.slice(0, m, m + 1).squeeze(0);
        std::optional<Tensor> um;
        if (u) {
            um = u->slice(0, m, m + 1).squeeze(0);
        }
        const int64_t l = HA.best_initial_location(run, dt, um);
        const Trajectory s =
            HA.simulate({.initial_state = run.slice(0, 0, 1).squeeze(0),
                         .start_location = l,
                         .t_final = seconds,
                         .input = um ? std::optional<Tensor>(um->slice(0, 0, K - 1)) : std::nullopt,
                         .time_step = dt});
        const Tensor diff = s.x()->reshape(Shape{K, x.shape()[2]}) - run.slice(0, 0, K);
        total += diff.square().sum(1).sqrt().sum().item();
    }
    return total / double(M * K);
}

/// Finds the ball.
void finds_the_ball(const std::string &b) {
    std::vector<double> runs;
    for (int i = 0; i < 6; ++i) {
        const std::vector<double> r = test::hybrid::ball_run(
            ref::x0[2 * std::size_t(i)], ref::x0[2 * std::size_t(i) + 1], 0.01, 201);
        runs.insert(runs.end(), r.begin(), r.end());
    }
    const Tensor x = test::vec(runs).reshape(Shape{6, 201, 2});
    const HybridAutomaton HA = HybridAutomaton::identify(
        Trajectory(std::nullopt, x.expand_dims(1), std::nullopt, {}, 0.01));
    check(HA.locations().size() == 1, b + ": one location");
    const Location &L = HA.locations().front();
    const LinearSys &flow = std::get<LinearSys>(L.flow());
    check(test::close(flow.A(), {0, 1, 0, 0}, 1e-6) && test::close(L.c(), {0, -9.81}, 1e-6),
          b + ": the flow of the ball");
    // the jump: through the floor, v := -0.75 v
    check(L.transitions().size() == 1, b + ": one transition");
    const auto &R = std::get<LinearReset>(L.transitions().front().reset());
    check(std::abs(R.A().data()[3] + 0.75) < 0.05,
          b + ": the reset of v, " + std::to_string(R.A().data()[3]));
    // the algorithm by its name gives the same automaton; an unknown name is refused
    const Trajectory data(std::nullopt, x.expand_dims(1), std::nullopt, {}, 0.01);
    const HybridAutomaton named = HybridAutomaton::identify(data, "clustering");
    check(
        named.locations().size() == 1 &&
            test::close(std::get<LinearSys>(named.locations().front().flow()).A(), flow.A(), 0.0) &&
            test::close(named.locations().front().c(), L.c(), 0.0),
        b + ": by name, the same flow");
    check(test::raises([&] { (void)HybridAutomaton::identify(data, "dmd"); }, Error::wrong_value),
          b + ": an unknown name is refused");
    const double e = aux_error(HA, x, std::nullopt, 0.01, 1.0);
    check(e < ref::error, b + ": closer than MATLAB CORA, " + std::to_string(e) + " vs " +
                              std::to_string(ref::error));
}

/// Finds the room heating.
void finds_the_room_heating(const std::string &b) {
    const HybridAutomaton truth = test::hybrid::room_heating();
    Rng rng(12);
    const int64_t M = 8;
    std::vector<double> x0(static_cast<std::size_t>(2 * M)), u(static_cast<std::size_t>(M));
    rng.uniform(x0.data(), x0.size(), 15, 25);
    rng.uniform(u.data(), u.size(), 18, 22);
    // the runs from the location whose invariant holds the start (on when both are below 20)
    std::vector<Tensor> xs, us;
    for (int64_t m = 0; m < M; ++m) {
        const double a = x0[std::size_t(2 * m)], c = x0[std::size_t(2 * m + 1)];
        const int64_t start = (a < 21 ? 0 : 1) + (c < 21 ? 0 : 2);
        const Tensor um = (Tensor::ones({600, 1}) * u[std::size_t(m)]);
        const Trajectory s = truth.simulate({.initial_state = test::vec({a, c}),
                                             .start_location = start,
                                             .t_final = 6,
                                             .input = um,
                                             .time_step = 0.01});
        xs.push_back(s.x()->reshape(Shape{601, 2}));
        us.push_back(um);
    }
    const Tensor x = Tensor::stack(xs, 0), uu = Tensor::stack(us, 0);
    const HybridAutomaton HA =
        HybridAutomaton::identify(Trajectory(uu, x.expand_dims(1), std::nullopt, {}, 0.01));
    check(HA.locations().size() == 4,
          b + ": four locations, " + std::to_string(HA.locations().size()));
    // the A of the room heating in three of the four locations (see the docstring)
    int64_t flows = 0;
    for (const Location &L : HA.locations()) {
        const LinearSys &f = std::get<LinearSys>(L.flow());
        flows += test::close(f.A(), {-0.9, 0.5, 0.5, -0.8}, 0.1) ? 1 : 0;
    }
    check(flows >= 3, b + ": the flows, " + std::to_string(flows));
    // the runs: close over the first second, near over six (the switches drift in phase)
    const double e1 = aux_error(HA, x, uu, 0.01, 1.0), e6 = aux_error(HA, x, uu, 0.01, 6.0);
    check(e1 < 0.05, b + ": the runs follow the data, " + std::to_string(e1));
    check(e6 < 0.2, b + ": the runs stay near the data, " + std::to_string(e6));
}

/// The decision tree on the ball: the floor is a plane of the tree, its jump the reset.
void tree_finds_the_ball(const std::string &b) {
    std::vector<double> runs;
    for (int i = 0; i < 6; ++i) {
        const std::vector<double> r = test::hybrid::ball_run(
            ref::x0[2 * std::size_t(i)], ref::x0[2 * std::size_t(i) + 1], 0.01, 201);
        runs.insert(runs.end(), r.begin(), r.end());
    }
    const Tensor x = test::vec(runs).reshape(Shape{6, 201, 2});
    const Trajectory data(std::nullopt, x.expand_dims(1), std::nullopt, {}, 0.01);
    // the floor is a reset with velocity factor -0.75
    const HybridAutomaton HA = HybridAutomaton::identify(data, {.surfaces = "decision_tree"});
    const double e = aux_error(HA, x, std::nullopt, 0.01, 1.0);
    int64_t resets = 0;
    for (const Location &L : HA.locations()) {
        for (const Transition &t : L.transitions()) {
            const auto &R = std::get<LinearReset>(t.reset());
            resets += std::abs(R.A().data()[3] + 0.75) < 0.05 ? 1 : 0;
        }
    }
    check(resets >= 1, b + ": the reset of the floor, " + std::to_string(resets));
    check(e < ref::error, b + ": tree, closer than MATLAB CORA, " + std::to_string(e) + ", " +
                              std::to_string(HA.locations().size()) + " locations");
    check(test::raises([&] { (void)HybridAutomaton::identify(data, {.surfaces = "tree"}); },
                       Error::wrong_value),
          b + ": unknown surfaces");
    check(test::raises([&] { (void)HybridAutomaton::identify(data, {.depth = 0}); },
                       Error::wrong_value),
          b + ": depth");
}

/// The decision tree on two half planes with different flows and no jumps: the runs cross x1 = 0
/// once, so one plane separates them.
void tree_finds_a_switching_plane(const std::string &b) {
    // x' = (1, -x2) left of x1 = 0, x' = (1, -4 x2 + 4) right of it
    std::vector<double> runs;
    const int K = 201;
    for (int i = 0; i < 8; ++i) {
        double p = -1.0 - 0.1 * i, q = -1.0 + 0.3 * i;
        for (int k = 0; k < K; ++k) {
            runs.insert(runs.end(), {p, q});
            const double h = 0.01 / 20;
            for (int s = 0; s < 20; ++s) {
                q += h * (p < 0 ? -q : 4 - 4 * q);
                p += h;
            }
        }
    }
    const Tensor x = test::vec(runs).reshape(Shape{8, K, 2});
    const HybridAutomaton HA = HybridAutomaton::identify(
        Trajectory(std::nullopt, x.expand_dims(1), std::nullopt, {}, 0.01),
        {.surfaces = "decision_tree"});
    const double e = aux_error(HA, x, std::nullopt, 0.01, 2.0);
    check(HA.locations().size() >= 2, b + ": tree, " + std::to_string(HA.locations().size()));
    check(e < 0.05, b + ": tree, the runs follow the data, " + std::to_string(e));
}

/// The best initial location.
void the_best_initial_location(const std::string &b) {
    // in the hysteresis band both "on" and "off" hold the start; the run of "off" falls
    const HybridAutomaton HA = test::hybrid::room_heating();
    const Tensor u = (Tensor::ones({100, 1}) * 10.0);
    const Trajectory s = HA.simulate({.initial_state = test::vec({20.5, 20.5}),
                                      .start_location = 3,
                                      .t_final = 1,
                                      .input = u,
                                      .time_step = 0.01});
    const Tensor run = s.x()->reshape(Shape{101, 2});
    check(HA.best_initial_location(run, 0.01, u) == 3, b + ": off");
    const Trajectory t = HA.simulate({.initial_state = test::vec({20.5, 20.5}),
                                      .start_location = 0,
                                      .t_final = 1,
                                      .input = u,
                                      .time_step = 0.01});
    check(HA.best_initial_location(t.x()->reshape(Shape{101, 2}), 0.01, u) == 0, b + ": on");
}

/// Wrong data are refused.
void wrong_data_are_refused(const std::string &b) {
    const Trajectory no_states(std::nullopt, std::nullopt, Tensor::zeros({1, 1, 10, 2}), {}, 0.1);
    check(test::raises([&] { HybridAutomaton::identify(no_states); }, Error::wrong_value),
          b + ": the states are needed");
    const Trajectory short_run(std::nullopt, Tensor::zeros({1, 1, 2, 2}), std::nullopt, {}, 0.1);
    check(test::raises([&] { HybridAutomaton::identify(short_run); }, Error::wrong_value),
          b + ": three points");
    check(test::raises([&] { HybridAutomaton::identify(short_run, {.max_locations = 0}); },
                       Error::wrong_value),
          b + ": the options");
    check(test::raises([&] { test::hybrid::ball().best_initial_location(Tensor::zeros({3}), 0.1); },
                       Error::dimension_mismatch),
          b + ": the run of best_initial_location");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        finds_the_ball(b);
        finds_the_room_heating(b);
        tree_finds_the_ball(b);
        tree_finds_a_switching_plane(b);
        the_best_initial_location(b);
        wrong_data_are_refused(b);
    });
    return test::finish("hybridAutomaton identify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
