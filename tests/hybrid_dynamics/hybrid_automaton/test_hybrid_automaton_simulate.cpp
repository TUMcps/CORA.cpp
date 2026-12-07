// test_hybrid_automaton_simulate - hybridAutomaton simulate: exact runs, switches, stops
//
// The bouncing ball's runs equal the exact solution (the flow is the matrix exponential and the
// time of a bounce is found by bisection) to 1e-7 at every point, over several bounces; the room
// heating
// switches between its locations, every point lies in the invariant of its location, and the
// temperatures stay in the hysteresis band once they reach it; a run that leaves its invariant
// where no guard holds it stops (NaN after); several runs at once, one input per step, and the
// start location of each; wrong problems are refused, the checks off change nothing.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/simulate.m
// PROPERTY: hybridDynamics/@hybridAutomaton/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "hybrid_dynamics/hybrid_automaton/hybrid_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The ball is exact.
void the_ball_is_exact(const std::string &b) {
    const HybridAutomaton HA = test::hybrid::ball();
    const Trajectory s = HA.simulate(
        {.initial_state = Tensor({{1.0, 0.0}, {1.5, 0.5}}), .t_final = 2.0, .time_step = 0.01});
    const Tensor x = s.x()->squeeze(1); // (2, 201, 2)
    const std::vector<double> e1 = test::hybrid::ball_run(1.0, 0.0, 0.01, 201);
    const std::vector<double> e2 = test::hybrid::ball_run(1.5, 0.5, 0.01, 201);
    check(test::close(x.slice(0, 0, 1).reshape(Shape{201, 2}), e1, 1e-7), b + ": run 1");
    check(test::close(x.slice(0, 1, 2).reshape(Shape{201, 2}), e2, 1e-7), b + ": run 2");
    check(test::close(*s.locations(), std::vector<double>(402, 0.0), 0), b + ": one location");
    check(s.t().size() == 201 && std::abs(s.t().back() - 2.0) < 1e-12, b + ": times");
}

/// Random balls are exact.
void random_balls_are_exact(const std::string &b) {
    Rng rng(4);
    std::vector<double> h(5), v(5);
    rng.uniform(h.data(), h.size(), 0.2, 2.0);
    rng.uniform(v.data(), v.size(), -2.0, 2.0);
    std::vector<double> x0, want;
    for (std::size_t i = 0; i < 5; ++i) {
        x0.insert(x0.end(), {h[i], v[i]});
        const std::vector<double> e = test::hybrid::ball_run(h[i], v[i], 0.01, 151);
        want.insert(want.end(), e.begin(), e.end());
    }
    const Trajectory s = test::hybrid::ball().simulate(
        {.initial_state = test::vec(x0).reshape(Shape{5, 2}), .t_final = 1.5, .time_step = 0.01});
    check(test::close(s.x()->reshape(Shape{5, 151, 2}), want, 1e-7), b + ": random runs");
}

/// The room heating switches.
void the_room_heating_switches(const std::string &b) {
    const HybridAutomaton HA = test::hybrid::room_heating();
    const Trajectory s = HA.simulate({.initial_state = Tensor({{5.0, 19.0}, {18.0, 10.0}}),
                                      .start_locations = {0, 0},
                                      .t_final = 6,
                                      .input = test::vec({20.0}),
                                      .time_step = 0.01});
    const std::vector<double> x = s.x()->data(), loc = s.locations()->data();
    bool inside = true, switched = false, band = true;
    for (std::size_t i = 0; i < loc.size(); ++i) {
        const int64_t l = int64_t(loc[i]);
        const Tensor point = test::vec({x[2 * i], x[2 * i + 1]});
        const Polytope &inv = std::get<Polytope>(HA.locations()[std::size_t(l)].invariant());
        inside = inside && inv.contains(point, "exact", 1e-6);
        switched = switched || (i % 601 > 0 && loc[i] != loc[i - 1]);
        // once room 1 is at 20, it stays in [20 - eps, 21 + eps]
        if (i % 601 > 300) {
            band = band && x[2 * i] > 19.9 && x[2 * i] < 21.1;
        }
    }
    check(inside, b + ": every point in its invariant");
    check(switched, b + ": the heaters switch");
    check(band, b + ": the hysteresis band holds");
}

/// A run without a guard stops.
void a_run_without_a_guard_stops(const std::string &b) {
    // the ball without its transition leaves its invariant at the floor and stops there
    const Location fall("fall", Polytope(Tensor({{-1.0, 0.0}}), test::vec({0.0})), {},
                        LinearSys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor::zeros({2, 1})),
                        test::vec({0.0, -test::hybrid::kG}));
    const HybridAutomaton HA("drop", {fall});
    const Trajectory s =
        HA.simulate({.initial_state = test::vec({1.0, 0.0}), .t_final = 1, .time_step = 0.1});
    const std::vector<double> x = s.x()->data(), loc = s.locations()->data();
    check(!std::isnan(x[8]) && std::isnan(x[10]), b + ": NaN after the floor");
    check(loc[4] == 0 && loc[5] == -1, b + ": the location -1 after it stops");
}

/// Inputs per step and runs.
void inputs_per_step_and_runs(const std::string &b) {
    // one input per step, the same for every run, against a constant input of the same value
    const HybridAutomaton HA = test::hybrid::room_heating();
    const Tensor x0 = Tensor({{19.0, 19.5}});
    const Trajectory c = HA.simulate(
        {.initial_state = x0, .t_final = 1, .input = test::vec({19.0}), .time_step = 0.1});
    const Trajectory p = HA.simulate({.initial_state = x0,
                                      .t_final = 1,
                                      .input = (Tensor::ones({10, 1}) * 19.0),
                                      .time_step = 0.1});
    check(test::close(*c.x(), *p.x(), 1e-14), b + ": the same run");
    check(c.u()->shape() == Shape{1, 10, 1}, b + ": the inputs of the steps");
}

/// Wrong problems are refused.
void wrong_problems_are_refused(const std::string &b) {
    const HybridAutomaton HA = test::hybrid::ball();
    check(test::raises([&] { HA.simulate({.initial_state = test::vec({1, 2, 3}), .t_final = 1}); },
                       Error::dimension_mismatch),
          b + ": the state");
    check(test::raises(
              [&] {
                  HA.simulate(
                      {.initial_state = test::vec({1, 0}), .start_location = 2, .t_final = 1});
              },
              Error::wrong_value),
          b + ": the location");
    check(test::raises([&] { HA.simulate({.initial_state = test::vec({1, 0}), .t_final = 0}); },
                       Error::wrong_value),
          b + ": the horizon");
    const HybridSimulationProblem P{.initial_state = test::vec({1, 0}), .t_final = 1};
    const Tensor on = *HA.simulate(P).x();
    ChecksScope off(false);
    check(test::close(*HA.simulate(P).x(), on, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_ball_is_exact(b);
        random_balls_are_exact(b);
        the_room_heating_switches(b);
        a_run_without_a_guard_stops(b);
        inputs_per_step_and_runs(b);
        wrong_problems_are_refused(b);
    });
    return test::finish("hybridAutomaton simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
