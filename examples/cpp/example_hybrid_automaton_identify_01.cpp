// example_hybrid_automaton_identify_01 - a hybrid automaton identified from runs of room heating
//
// CORA's room heating: two rooms, each heater switched off at 21 degrees and on at 20 (hysteresis),
// four locations. Runs from random temperatures under random outside temperatures are simulated;
// identify finds the locations by clustering local affine models, and their exit surfaces from
// the observed switches. The identified automaton is simulated from the first states of the runs
// and compared with them (a run that leaves a location where no guard takes it stops, and is
// counted). With --long there are more and longer runs.
//
// Syntax:
//           build/examples/cpp/example_hybrid_automaton_identify_01 [--long]
//
// Outputs:
//           the locations and their flows, the error of the identified runs, the times
//
// See also: example_nonlinear_sys_dt_identify_01, example_nonlinear_sys_dt_conform_01

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's room heating: the heater of a room is off above 21 and on below 20 (four locations).
HybridAutomaton aux_room_heating() {
    const Tensor A({{-0.9, 0.5}, {0.5, -0.8}}), B({{0.4}, {0.3}});
    const auto plane = [](double e1, double e2, double d) {
        return Polytope(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{e1, e2}}), Tensor({d}));
    };
    const LinearReset I(Tensor::eye(2));
    // a location of the flow x' = A x + B u + c, its invariant and its switches
    const auto loc = [&](const char *name, const Tensor &inv_a, const Tensor &inv_b,
                         std::vector<Transition> trans, const Tensor &c) {
        return Location(name, Polytope(inv_a, inv_b), std::move(trans), LinearSys(A, B), c);
    };
    // both heaters on, room 1 off, room 2 off, both off
    return HybridAutomaton(
        "roomHeating", {loc("on", Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({21.0, 21.0}),
                            {Transition(plane(1, 0, 21), I, 1), Transition(plane(0, 1, 21), I, 2)},
                            Tensor({6.0, 7.0})),
                        loc("off1", Tensor({{-1.0, 0.0}, {0.0, 1.0}}), Tensor({-20.0, 21.0}),
                            {Transition(plane(1, 0, 20), I, 0), Transition(plane(0, 1, 21), I, 3)},
                            Tensor({0.0, 7.0})),
                        loc("off2", Tensor({{1.0, 0.0}, {0.0, -1.0}}), Tensor({21.0, -20.0}),
                            {Transition(plane(1, 0, 21), I, 3), Transition(plane(0, 1, 20), I, 0)},
                            Tensor({6.0, 0.0})),
                        loc("off", Tensor({{-1.0, 0.0}, {0.0, -1.0}}), Tensor({-20.0, -20.0}),
                            {Transition(plane(1, 0, 20), I, 2), Transition(plane(0, 1, 20), I, 1)},
                            Tensor({0.0, 0.0}))});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const bool long_run = argc > 1 && std::string(argv[1]) == "--long";
    const int64_t M = long_run ? 20 : 8;
    const double dt = 0.01, horizon = long_run ? 10.0 : 6.0;
    const int64_t K = int64_t(std::round(horizon / dt));


    // Data ------------------------------------------------------------------------------------

    // runs from random temperatures in [15, 25], the outside at a random constant in [18, 22]
    const HybridAutomaton truth = aux_room_heating();
    Rng rng(12);
    std::vector<double> x0(static_cast<std::size_t>(2 * M)), out(static_cast<std::size_t>(M));
    rng.uniform(x0.data(), x0.size(), 15, 25);
    rng.uniform(out.data(), out.size(), 18, 22);
    std::vector<Tensor> xs, us;
    for (int64_t m = 0; m < M; ++m) {
        const double a = x0[std::size_t(2 * m)], b = x0[std::size_t(2 * m + 1)];
        const Tensor u = Tensor::ones({K, 1}) * out[std::size_t(m)];
        const Trajectory s = truth.simulate({.initial_state = Tensor({a, b}),
                                             .start_location = (a < 21 ? 0 : 1) + (b < 21 ? 0 : 2),
                                             .t_final = horizon,
                                             .input = u,
                                             .time_step = dt});
        xs.push_back(s.x()->reshape(Shape{K + 1, 2}));
        us.push_back(u);
    }
    const Tensor x = Tensor::stack(xs, 0), u = Tensor::stack(us, 0);


    // Identification --------------------------------------------------------------------------

    const auto start = std::chrono::steady_clock::now();
    const HybridAutomaton HA =
        HybridAutomaton::identify(Trajectory(u, x.expand_dims(1), std::nullopt, {}, dt));
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "computation time of identify: " << seconds << " s\n";
    std::cout << "identified locations: " << HA.locations().size() << "\n";
    for (const Location &L : HA.locations()) {
        const std::vector<double> A = std::get<LinearSys>(L.flow()).A().data(), c = L.c().data();
        std::cout << "  " << L.name() << ": A = [" << A[0] << " " << A[1] << "; " << A[2] << " "
                  << A[3] << "], c = [" << c[0] << " " << c[1] << "], " << L.transitions().size()
                  << " transitions\n";
    }


    // Evaluation ------------------------------------------------------------------------------

    // the identified runs from the first states, in their best initial locations (NaN once stopped)
    double total = 0;
    int64_t points = 0, stopped = 0;
    for (int64_t m = 0; m < M; ++m) {
        const Tensor run = x.slice(0, m, m + 1).squeeze(0), um = u.slice(0, m, m + 1).squeeze(0);
        const Trajectory s = HA.simulate({.initial_state = run.slice(0, 0, 1).squeeze(0),
                                          .start_location = HA.best_initial_location(run, dt, um),
                                          .t_final = horizon,
                                          .input = um,
                                          .time_step = dt});
        // the distance at every point the run reaches
        const std::vector<double> dist =
            (s.x()->reshape(Shape{K + 1, 2}) - run).square().sum(1).sqrt().data();
        for (const double e : dist) {
            if (!std::isnan(e)) {
                total += e;
                ++points;
            }
        }
        stopped += std::isnan(dist.back()) ? 1 : 0;
    }
    std::cout << "mean distance of the identified runs to the data: " << total / double(points)
              << " degrees; runs that stop: " << stopped << " of " << M << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
