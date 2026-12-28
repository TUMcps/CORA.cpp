// test_nonlin_param_sys_simulate - runs at given and at random parameters
//
//   HAND       x' = -p x + u against its solution, one parameter vector for all runs or one per run
//   STATED PROPERTY  the ends of simulate_random lie in the reachable set; equal seeds, equal runs
//   ERROR      no parameters, parameters of another size, no parameter set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinParamSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "param_systems.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The end of x' = -p x + u at time 1.
double aux_end(double p, double x, double u) {
    return std::exp(-p) * x + (1 - std::exp(-p)) * u / p;
}

/// The states at the last time point.
Tensor aux_last(const Trajectory &t) { return t.points_at(int64_t(t.t().size()) - 1); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const NonlinParamSys sys = test::decay();
    const SimulationProblem p{
        .initial_state = Tensor({{2.0}, {3.0}}), .input = vec({1.0}), .t_final = 1};
    SimulationProblem same = p, each = p;
    same.parameter = vec({2.0});
    each.parameter = Tensor({{2.0}, {0.5}});
    check(close(aux_last(sys.simulate(same)), {aux_end(2, 2, 1), aux_end(2, 3, 1)}, 1e-5) &&
              close(aux_last(sys.simulate(each)), {aux_end(2, 2, 1), aux_end(0.5, 3, 1)}, 1e-5),
          "one parameter vector, and one per run");
    // the reachable set holds the random runs
    const Zonotope R0(vec({2.0}), Tensor({{0.5}})), U(vec({1.0}), Tensor({{0.2}}));
    const Interval P(vec({1.0}), vec({2.0}));
    const ReachSet<> R =
        sys.reach({.initial_set = R0, .input_set = U, .t_final = 1, .parameter_set = P},
                  alg::ParamLinearization{.time_step = 0.05});
    const ReachProblem<Set> sets{
        .initial_set = R0, .input_set = U, .t_final = 1, .parameter_set = P};
    const Tensor ends = aux_last(sys.simulate_random(sets, 30));
    for (int64_t i = 0; i < 30; ++i) {
        check(R.time_point.back().contains(ends.slice(0, i, i + 1).squeeze(0), "exact", 1e-5),
              "a random end is inside");
    }
    check(close(ends, aux_last(sys.simulate_random(sets, 30))), "reproducible");
    // errors
    SimulationProblem wrong = p;
    wrong.parameter = vec({1.0, 1.0});
    ReachProblem<Set> none = sets;
    none.parameter_set = std::nullopt;
    check(test::raises([&] { sys.simulate(p); }, Error::wrong_value) &&
              test::raises([&] { sys.simulate(wrong); }, Error::dimension_mismatch) &&
              test::raises([&] { sys.simulate_random(none, 3); }, Error::wrong_value),
          "refused: no parameters, two of them, no parameter set");
    // the same without the checks
    ChecksScope off(false);
    check(close(aux_last(sys.simulate(same)), {aux_end(2, 2, 1), aux_end(2, 3, 1)}, 1e-5),
          "valid with checks off");
    return test::finish("nonlin_param_sys simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
