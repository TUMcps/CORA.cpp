// test_neur_net_contr_sys_simulate - the runs of a neural network controlled system
//
// The network output is held over a control period: runs sampled at two rates agree at the common
// times, a horizon that is no multiple of the sampling ends with a shorter period, and a missing
// external input is refused.

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "neur_net_contr_sys_fixture.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using namespace fixture;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two sampling rates give the same state, and an odd horizon ends with a shorter period.
void the_output_is_held_over_a_period(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const Tensor x0({{1.4, 2.3}, {1.5, 2.1}}), u({{0.0}, {0.01}}); // rows
    const Trajectory fine = sys.simulate(x0, u, 0.1, 0.025);
    const Trajectory coarse = sys.simulate(x0, u, 0.1, 0.05);
    check(test::close(fine.points_at(4), coarse.points_at(2), 1e-6),
          b + ": the same state after 0.1");
    // a horizon that is no multiple of the sampling
    const Trajectory odd = sys.simulate(x0, u, 0.12, 0.05);
    check(odd.t().back() == 0.12 && odd.num_steps() == 4, b + ": the last period is shorter");
}

/// The output of a control period comes from the state at its start: a state on the flow of the
/// open loop with that output held is reproduced.
void a_period_holds_the_output_of_its_start(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const Tensor x0({{1.4, 2.3}});
    const Tensor held = Tensor::concat({network().evaluate(x0), Tensor({{0.0}})}, -1);
    const Trajectory run = sys.simulate(x0, Tensor({{0.0}}), 0.05, 0.05);
    const Tensor open = plant()
                            .simulate({.initial_state = x0, .input = held, .t_final = 0.05},
                                      alg::RungeKutta4{.time_step = 0.05})
                            .points()
                            .back();
    check(test::close(run.points_at(run.num_steps() - 1), open, 1e-9),
          b + ": the open loop with the output held");
}

/// A simulation problem is the call with its fields, sampled every control period; the fields of
/// discrete-time systems are refused, and start points that are not rows too.
void the_problem_is_the_call(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const Tensor x0({{1.4, 2.3}}), u({{0.0}});
    const Trajectory call = sys.simulate(x0, u, 0.1, 0.05);
    const Trajectory problem = sys.simulate({.initial_state = x0, .input = u, .t_final = 0.1});
    check(call.num_steps() == problem.num_steps() &&
              test::close(call.points_at(call.num_steps() - 1),
                          problem.points_at(problem.num_steps() - 1), 0.0),
          b + ": the problem is the call");
    check(test::raises(
              [&] {
                  sys.simulate(
                      {.initial_state = x0, .input = u, .t_final = 0.1, .with_output = true});
              },
              Error::not_supported),
          b + ": with_output is refused");
    check(test::raises([&] { sys.simulate(Tensor({1.4, 2.3}), u, 0.1, 0.05); },
                       Error::dimension_mismatch),
          b + ": start points that are not rows");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_output_is_held_over_a_period(b);
        a_period_holds_the_output_of_its_start(b);
        the_problem_is_the_call(b);
    });
    const NeurNetContrSys sys(plant(), network(), 0.05);
    check(test::raises([&] { sys.simulate(Tensor({{1.0, 2.0}}), std::nullopt, 0.1, 0.05); },
                       Error::dimension_mismatch),
          "simulate: the external input is missing");
    check(test::raises([&] { sys.simulate(Tensor({{1.0, 2.0}}), Tensor({{0.0}}), -1.0, 0.05); },
                       Error::wrong_value),
          "simulate: a negative horizon");
    ChecksScope off(false);
    check(sys.simulate(Tensor({{1.0, 2.0}}), Tensor({{0.0}}), 0.1, 0.05).num_steps() == 3,
          "simulate: with the checks off");
    return test::finish("neurNetContrSys simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
